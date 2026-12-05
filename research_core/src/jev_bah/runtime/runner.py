from __future__ import annotations

import copy
from dataclasses import asdict

from ..common import callable_identity, digest

from ..controller.decision_gate import Action, DecisionGate, GateDecision
from ..controller.features import extract_gate_features
from ..controller.voc import UtilityEstimate, value_of_computation
from ..retrieval.candidate_store import CandidateStore
from ..selection.capability_verifier import extract_constraints
from ..selection.rag_selector import RAGSelector, SelectionResult
from .resume import ResumeStore

_IDENTITY_ATTRIBUTES = ("model", "max_verifications", "no_support_policy", "suspicious_policy", "batch_size",
                        "max_calls", "input_price_per_million")


def _component_identity(component) -> tuple[dict | None, bool]:
    """Stable, content-derived identity of a selector/verifier tree and whether it contains an opaque callable."""
    if component is None:
        return None, False
    identity = {"class": type(component).__module__ + "." + type(component).__qualname__,
                "loaded_implementation": callable_identity(type(component))}
    opaque = False
    for name in _IDENTITY_ATTRIBUTES:
        value = getattr(component, name, None)
        if isinstance(value, (str, int, float, bool)):
            identity[name] = value
    options = getattr(component, "skill_metadata", None)
    if options is not None:
        identity["options_sha256"] = digest(dict(options))
    metadata = getattr(component, "metadata_by_id", None)
    if metadata is not None:
        identity["metadata_sha256"] = digest({key: dict(value) for key, value in metadata.items()})
    gateway = getattr(component, "gateway", None)
    if gateway is not None:
        provider = getattr(gateway, "provider", None)
        identity["provider"] = {"class": type(provider).__module__ + "." + type(provider).__qualname__,
                                "backend": getattr(gateway, "backend", "unknown"),
                                "loaded_implementation": callable_identity(type(provider))}
    for name in ("choice_selector", "verifier"):
        child, child_opaque = _component_identity(getattr(component, name, None))
        if child is not None:
            identity[name] = child
            opaque = opaque or child_opaque
    if getattr(component, "evidence_provider", None) is not None:
        identity["evidence_provider"] = getattr(component.evidence_provider, "__qualname__", "callable")
        opaque = True                       #a callable's behaviour cannot be derived from its name
    return identity, opaque


def _strict_boolean(value, name: str) -> bool:
    if type(value) is not bool:
        raise ValueError(f"{name} must return a boolean")
    return value


def _restore_output_types(value: dict) -> dict:
    """Detach a JSON resume result while restoring the public runtime value types."""
    output = copy.deepcopy(value)
    selection = output.get("selection", {})
    for name in ("candidate_ids", "selected_ids", "ranked_ids", "evidence"):
        if isinstance(selection.get(name), list):
            selection[name] = tuple(selection[name])
    gate = output.get("gate", {})
    for name in ("action", "shadow_action"):
        if isinstance(gate.get(name), str):
            gate[name] = Action(gate[name])
    return output


class V9Runner:
    """One-way runtime: query -> Hybrid store -> fixed-set selector."""

    def __init__(self, store: CandidateStore, gate: DecisionGate, jev_selector=None, verifier=None,
                 *, resume_store: ResumeStore | None = None, config_hash: str = "UNBOUND_ENGINEERING_CONFIG",
                 evidence_by_id: dict | None = None, metadata_by_id: dict | None = None,
                 ood_evaluator=None, budget_evaluator=None, verify_depth: int = 1, verified_selector=None,
                 arm_identity: str | dict | None = None):
        self.store, self.gate = store, gate
        self.rag, self.jev_selector, self.verifier = RAGSelector(), jev_selector, verifier
        self.resume_store, self.config_hash = resume_store, config_hash
        self.evidence_by_id, self.metadata_by_id = evidence_by_id or {}, metadata_by_id or {}
        self.ood_evaluator, self.budget_evaluator = ood_evaluator, budget_evaluator
        if type(verify_depth) is not int or verify_depth < 1 or verify_depth > store.cutoff:
            raise ValueError("verification depth must lie within the frozen candidate cutoff")
        self.verify_depth = verify_depth
        self.verified_selector = verified_selector      #h2c: choice-based capability verification protocol
        #resume records are keyed by what actually produces the result, not only by the action name: two arms
        #that both execute JEV_RERANK (metadata choice vs body-aware choice) must never share a record
        #(claude-v9-bug-01). components whose behaviour is an opaque callable need a caller-declared identity
        components, opaque = {}, False
        for name in ("jev_selector", "verifier", "verified_selector"):
            identity, component_opaque = _component_identity(getattr(self, name))
            components[name] = identity
            opaque = opaque or component_opaque
        components["verify_depth"] = verify_depth
        if self.evidence_by_id:
            components["evidence_sha256"] = digest({key: [getattr(value, "source_hash", None),
                                                           digest(getattr(value, "text", ""))]
                                                     for key, value in self.evidence_by_id.items()})
        if self.metadata_by_id:
            components["metadata_sha256"] = digest({key: dict(value) for key, value in self.metadata_by_id.items()})
        if arm_identity is not None:
            digest(arm_identity)
        elif resume_store is not None and opaque:
            raise ValueError("resume requires an explicit arm_identity for components with opaque evidence providers")
        self._execution_components = {"components": components, "arm_identity": arm_identity}

    def _gateways(self) -> list:
        found = []
        for owner in (self.jev_selector, self.verifier, self.verified_selector,
                      getattr(self.verified_selector, "choice_selector", None),
                      getattr(self.verified_selector, "verifier", None)):
            gateway = getattr(owner, "gateway", None)
            if gateway is not None and all(gateway is not seen for seen in found):
                found.append(gateway)
        return found

    def _physical_dispatches(self) -> int:
        return sum(int(getattr(gateway, "physical_dispatches", 0)) for gateway in self._gateways())

    def run(self, task_id: str, query: str, *, proposed_action: Action = Action.RAG_ONLY,
            mode: str = "SELECTIVE_POLICY", conservative_delta_q: float | None = None,
            in_distribution: bool | None = None, budget_approved: bool | None = None,
            action_utility: UtilityEstimate | None = None, rag_utility: UtilityEstimate | None = None,
            cost_weight: float | None = None, latency_weight: float | None = None) -> dict:
        if not isinstance(task_id, str) or not task_id or not isinstance(query, str) or not query.strip() or len(query) > 32000:
            raise ValueError("bounded nonempty task/query required")
        if not isinstance(proposed_action, Action) or mode not in {"EXPERIMENT_ARMS", "SELECTIVE_POLICY"}:
            raise ValueError("known action and execution mode required")
        candidates = self.store.get("Hybrid", task_id, query)
        features = extract_gate_features(query, list(candidates.ids), list(candidates.scores), list(candidates.provenance))
        if action_utility is not None or rag_utility is not None:
            if action_utility is None or rag_utility is None:
                raise ValueError("paired utility estimates required")
            if cost_weight is None or latency_weight is None:
                #q = e[u] - lambda e[c] - mu e[t]: an implicit lambda = mu = 0 would drop the cost of the jev call
                #from the value of computation without anyone deciding so (claude-v9-bug-04)
                raise ValueError("explicit cost_weight and latency_weight required with utility estimates")
            _, conservative_delta_q = value_of_computation(action_utility, rag_utility,
                                                            cost_weight=cost_weight, latency_weight=latency_weight)
        if mode == "EXPERIMENT_ARMS":
            decision = GateDecision(proposed_action, proposed_action, True, "EXPERIMENT_ARM_DIRECT", conservative_delta_q)
        else:
            observed_ood = (_strict_boolean(self.ood_evaluator(features), "ood_evaluator")
                            if self.ood_evaluator is not None else False)
            observed_budget = (_strict_boolean(self.budget_evaluator(proposed_action), "budget_evaluator")
                               if self.budget_evaluator is not None else False)
            if in_distribution is not None or budget_approved is not None:
                if in_distribution is not None:
                    observed_ood = observed_ood and _strict_boolean(in_distribution, "in_distribution")
                if budget_approved is not None:
                    observed_budget = observed_budget and _strict_boolean(budget_approved, "budget_approved")
            decision = self.gate.decide(proposed_action, conservative_delta_q=conservative_delta_q,
                                        in_distribution=observed_ood, budget_approved=observed_budget)
        query_hash = digest({"exact_query": query})
        arm = decision.action.value + ":" + digest({"mode": mode, "proposed": proposed_action.value,
                                                    "executed": decision.action.value,
                                                    "query_hash": query_hash,
                                                    **self._execution_components})
        if self.resume_store is not None:
            prior = self.resume_store.begin(task_id, arm, model="jev-1.14.0", config_hash=self.config_hash,
                                            candidate_hash=candidates.hash,
                                            request_hash=digest({"candidate_hash": candidates.hash,
                                                                 "query_hash": query_hash,
                                                                 "proposed": proposed_action.value}))
            if prior["state"] == "complete":
                resumed = _restore_output_types(prior["result"])
                resumed["paid_requests"] = 0
                return resumed
        dispatched_before = self._physical_dispatches()
        if decision.action is Action.RAG_ONLY:
            result = self.rag.select(candidates)
        elif decision.action is Action.JEV_RERANK and self.jev_selector is not None:
            result = self.jev_selector.select(query, candidates)
        elif decision.action is Action.JEV_VERIFY and self.verified_selector is not None:
            result = self.verified_selector.select(query, candidates)
        elif decision.action is Action.JEV_VERIFY and self.jev_selector is not None and self.verifier is not None:
            chosen = self.jev_selector.select(query, candidates)
            constraints = extract_constraints(query)
            verdicts = []
            for candidate_id in candidates.ids[:self.verify_depth]:
                if candidate_id not in self.evidence_by_id:
                    raise ValueError("body evidence missing for verification candidate")
                verdicts.append(self.verifier.verify(
                    candidate_id, query, self.evidence_by_id[candidate_id], constraints,
                    metadata=self.metadata_by_id.get(candidate_id, {}), candidate_ids=candidates.ids))
            supported = [verdict.candidate_id for verdict in verdicts if verdict.decision == "SUPPORTED"]
            preferred = chosen.selected_ids[0]
            selected = preferred if preferred in supported else (supported[0] if supported else None)
            status = "ACCEPT" if selected is not None else "ABSTAIN"
            selected_ids = (selected,) if selected is not None else ()
            result = SelectionResult(task_id, candidates.ids, selected_ids, selected_ids, "JEV_VERIFY", status,
                                     evidence=tuple(asdict(verdict) for verdict in verdicts))
        elif decision.action is Action.ABSTAIN:
            result = SelectionResult(task_id, candidates.ids, (), (), "ABSTAIN", "ABSTAIN")
        else:
            raise RuntimeError("configured runtime branch is unavailable")
        if result.candidate_ids != candidates.ids:
            raise RuntimeError("CANDIDATE_DRIFT")
        output = {"selection": asdict(result), "gate": asdict(decision), "candidate_hash": candidates.hash,
                  "config_hash": self.config_hash, "gate_features": features.as_dict(), "execution_mode": mode,
                  "paid_requests": self._physical_dispatches() - dispatched_before,
                  "provider_backends": sorted({gateway.backend for gateway in self._gateways()})}
        if self.resume_store is not None:
            self.resume_store.complete(task_id, arm, output)
        return output

