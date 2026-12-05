from __future__ import annotations

import hashlib
import importlib.util
import json
import math

MODEL_PIN = "jev-1.14.0"
ENDPOINT = "https://api.typesafe.ai/v1/systemone"
FIXTURE_KEY = "jev-local-fixture"   #placeholder, not a credential

FAILURE_KINDS = {
    "server_error": (503, {"detail": "synthetic provider failure"}),
    "rate_limited": (429, {"detail": "synthetic rate limit"}),
    "auth_failed": (401, {"detail": "synthetic authentication failure"}),
    "bad_request": (400, {"detail": "synthetic bad request"}),
    "malformed": (200, {"model": MODEL_PIN, "answers": {"decision": {"type": "choice"}}}),
    "wrong_model": (200, None),
}


def _stable_unit(*parts: str) -> float:
    h = hashlib.sha256("|".join(parts).encode()).hexdigest()
    return int(h[:12], 16) / float(16 ** 12)


def synthetic_answer(query: str, options: dict) -> tuple[str, dict]:
    """Deterministic synthetic choice."""
    keys = list(options)
    u = _stable_unit("jev-bah-public-fake", query)
    weights = [math.exp(-0.45 * i) for i in range(len(keys))]
    total = sum(weights)
    probs = [w / total for w in weights]
    acc, pick = 0.0, keys[-1]
    for k, p in zip(keys, probs):
        acc += p
        if u <= acc:
            pick = k
            break
    probabilities = {k: (0.6 if k == pick else 0.4 / max(1, len(keys) - 1)) for k in keys} if len(keys) > 1 else {pick: 1.0}
    return pick, probabilities


def token_estimate(payload: dict) -> int:
    return min(32768, max(1, len(json.dumps(payload, sort_keys=True)) // 4))


class FakeChoiceService:
    """Shared fake service behaviour."""

    def __init__(self, fail: dict[int, str] | None = None):
        self.calls = 0
        self.fail = dict(fail or {})
        for kind in self.fail.values():
            if kind not in FAILURE_KINDS and kind != "timeout":
                raise ValueError("unknown failure kind: " + kind)

    def respond(self, payload: dict) -> tuple[int, dict, dict]:
        if payload.get("model") != MODEL_PIN or set(payload.get("questions", {})) != {"decision"}:
            raise ValueError("FAKE_REQUEST_CONTRACT_MISMATCH")
        question = payload["questions"]["decision"]
        if question.get("type") != "choice":
            raise ValueError("FAKE_CHOICE_CONTRACT_MISMATCH")
        self.calls += 1
        kind = self.fail.get(self.calls)
        if kind == "timeout":
            raise TimeoutError("synthetic timeout after send")
        if kind == "wrong_model":
            return 200, {"model": "jev-0.0.0", "answers": {}, "usage": {"input_tokens": 1, "output_tokens": 0}}, {}
        if kind:
            status, body = FAILURE_KINDS[kind]
            return status, body, {}
        options = question["criteria"]
        query = payload.get("state", {}).get("user_task", "")
        pick, probs = synthetic_answer(query, options)
        body = {"model": MODEL_PIN,
                "answers": {"decision": {"type": "choice", "choice": pick, "confidence": probs[pick], "probabilities": probs}},
                "usage": {"input_tokens": token_estimate(payload), "output_tokens": 0}}
        return 200, body, {"x-typesafe-request-id": f"fake-{self.calls}"}


def sdk_available() -> bool:
    return importlib.util.find_spec("typesafe_sdk") is not None


class _SdkFixture:
    def __init__(self, service: FakeChoiceService):
        self.service = service

    def __call__(self, request):
        if str(request.url) != ENDPOINT or request.headers.get("authorization") != "Bearer " + FIXTURE_KEY:
            raise ValueError("FAKE_SDK_REQUEST_CONTRACT_MISMATCH")
        if "typesafe-danger-zone-long-context" in request.headers:
            raise ValueError("FAKE_LONG_CONTEXT_HEADER_FORBIDDEN")
        return self.service.respond(json.loads(request.content))


class PureFakeProvider:
    """SDK-free fake provider."""
    backend = "fake-pure-python"
    provider = "fake"
    model = MODEL_PIN
    endpoint = "in-process"
    max_retries = 0

    def __init__(self, service: FakeChoiceService):
        self.service = service
        self.trace: list[dict] = []

    def choice(self, *, query: str, options: dict, context: dict, model: str):
        from jev_bah.provider.typesafe_direct import wire_payload, TypeSafeProviderError
        if model != MODEL_PIN:
            raise ValueError("query/model protocol mismatch")
        wire = wire_payload("choice", {"query": query, "options": options, "context": context, "model": model})
        try:
            status, body, _ = self.service.respond(wire)
        except TimeoutError as exc:
            raise TypeSafeProviderError("TIMEOUT_AFTER_SEND", "TIMEOUT_AFTER_SEND: TimeoutError") from exc
        if status != 200:
            category = {400: "BAD_REQUEST", 401: "AUTHENTICATION_FAILED", 429: "RATE_LIMITED"}.get(status, "SERVER_ERROR")
            raise TypeSafeProviderError(category, f"{category}: HTTP {status}")
        if body.get("model") != MODEL_PIN:
            raise ValueError("response model differs from pinned model")
        answer = body.get("answers", {}).get("decision") or {}
        if answer.get("type") != "choice" or answer.get("choice") not in options:
            raise ValueError("invalid Choice answer")
        usage = body["usage"]
        self.trace.append({"provider": "fake", "input_tokens": usage["input_tokens"], "output_tokens": usage["output_tokens"]})
        return {"selected_choice": answer["choice"], "probabilities": answer["probabilities"], "confidence": answer["confidence"],
                "model": MODEL_PIN, "trace": self.trace[-1],
                "_usage": {"input_tokens": usage["input_tokens"], "output_tokens": usage["output_tokens"]}}


class FakeProviderSession:
    """Context manager yielding a fake provider."""

    def __init__(self, fail: dict[int, str] | None = None, *, force_pure: bool = False):
        self.service = FakeChoiceService(fail)
        self.transport = "pure-python" if force_pure or not sdk_available() else "typesafe-sdk-mock-transport"
        self._client = None

    def __enter__(self):
        if self.transport == "pure-python":
            return PureFakeProvider(self.service)
        from jev_bah.provider.typesafe_direct import make_contract_client, TypeSafeDirectProvider
        import jev_bah.provider.typesafe_direct as td
        #fixture key matches the contract client
        assert FIXTURE_KEY == "jev-local-fixture" and td is not None
        self._client = make_contract_client(_SdkFixture(self.service))
        self._client.__enter__()
        from .secrets_store import RedactingClient
        return TypeSafeDirectProvider(RedactingClient(self._client))

    def __exit__(self, *exc):
        if self._client is not None:
            self._client.__exit__(*exc)
        return False

    @property
    def calls(self) -> int:
        return self.service.calls
