"""Checksummed write-ahead resume records for arm execution."""
from __future__ import annotations

import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

from filelock import FileLock

from ..common import atomic_json, digest


class ResumeUncertainDispatch(RuntimeError):
    pass


class ResumeStore:
    STATES = ("intent", "reserved", "dispatched", "response_received", "settled", "complete")

    def __init__(self, directory: str | Path, run_binding: dict):
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        self.binding_hash = digest(run_binding)

    def _path(self, task_id: str, arm: str) -> Path:
        return self.directory / f"{digest([task_id, arm])}.json"

    @staticmethod
    def _seal(payload: dict) -> dict:
        return {**payload, "checksum": digest(payload)}

    def _read(self, path: Path) -> dict:
        try:
            row = json.loads(path.read_text())
            payload = {key: value for key, value in row.items() if key != "checksum"}
        except (OSError, ValueError, TypeError) as error:
            raise ValueError("RESUME_RECORD_CORRUPT") from error
        if row.get("checksum") != digest(payload) or payload.get("binding_hash") != self.binding_hash:
            raise ValueError("RESUME_BINDING_MISMATCH")
        if payload.get("state") not in self.STATES:
            raise ValueError("RESUME_STATE_INVALID")
        return payload

    def begin(self, task_id: str, arm: str, *, model: str = "", config_hash: str = "",
              candidate_hash: str = "", request_hash: str = "", reservation_id: str = "") -> dict:
        identity = {"model": model, "config_hash": config_hash, "candidate_hash": candidate_hash,
                    "request_hash": request_hash, "reservation_id": reservation_id}
        path = self._path(task_id, arm)
        with FileLock(str(path) + ".lock"):
            if path.exists():
                old = self._read(path)
                if old["identity"] != identity:
                    raise ValueError("RESUME_REQUEST_IDENTITY_MISMATCH")
                return old
            payload = {"binding_hash": self.binding_hash, "task_id": task_id, "arm": arm,
                       "identity": identity, "state": "intent", "result": None, "response": None,
                       "physical_dispatch": False, "settlement_status": "not_settled"}
            atomic_json(path, self._seal(payload))
            return payload

    def _transition(self, task_id: str, arm: str, expected: set[str], state: str, **updates) -> dict:
        path = self._path(task_id, arm)
        with FileLock(str(path) + ".lock"):
            if not path.exists():
                raise ValueError("RESUME_INTENT_REQUIRED")
            payload = self._read(path)
            if payload["state"] == state and all(payload.get(k) == v for k, v in updates.items()):
                return payload
            if payload["state"] not in expected:
                raise ValueError(f"INVALID_RESUME_TRANSITION:{payload['state']}->{state}")
            payload.update(updates, state=state)
            atomic_json(path, self._seal(payload))
            return payload

    def mark_reserved(self, task_id: str, arm: str, reservation_id: str) -> dict:
        if not reservation_id:
            raise ValueError("reservation identity required")
        return self._transition(task_id, arm, {"intent"}, "reserved", reservation_id=reservation_id)

    reserve = mark_reserved

    def mark_dispatched(self, task_id: str, arm: str) -> dict:
        return self._transition(task_id, arm, {"reserved"}, "dispatched", physical_dispatch=True)

    def record_response(self, task_id: str, arm: str, response: dict) -> dict:
        if not isinstance(response, dict):
            raise ValueError("response mapping required")
        return self._transition(task_id, arm, {"dispatched"}, "response_received", response=response)

    def mark_settled(self, task_id: str, arm: str, settlement_status: str = "settled") -> dict:
        if settlement_status not in {"settled", "charged_unknown", "not_sent"}:
            raise ValueError("invalid settlement status")
        return self._transition(task_id, arm, {"response_received", "dispatched"}, "settled",
                                settlement_status=settlement_status)

    def complete(self, task_id: str, arm: str, result: dict) -> dict:
        if not isinstance(result, dict):
            raise ValueError("result mapping required")
        return self._transition(task_id, arm, {"intent", "settled"}, "complete", result=result)

    def put(self, task_id: str, arm: str, result: dict) -> None:
        path = self._path(task_id, arm)
        if not path.exists():
            self.begin(task_id, arm)
        payload = self._read(path)
        if payload["state"] == "complete":
            if payload["result"] != result:
                raise ValueError("NONDETERMINISTIC_RESUME_RESULT")
            return
        self.complete(task_id, arm, result)

    def get_state(self, task_id: str, arm: str) -> dict | None:
        path = self._path(task_id, arm)
        return self._read(path) if path.exists() else None

    def get(self, task_id: str, arm: str) -> dict | None:
        payload = self.get_state(task_id, arm)
        if payload is None:
            return None
        if payload["state"] in {"dispatched"}:
            raise ResumeUncertainDispatch("dispatched request is not automatically resent")
        return payload["result"] if payload["state"] == "complete" else None


class ResponseJournal:
    """Write-ahead store of validated provider answers, keyed by the gateway request identity.

    The gateway writes the answer BEFORE settlement.  After any later crash the same request identity is answered
    from the journal and is never dispatched (or charged) a second time."""

    def __init__(self, directory: str | Path, run_binding: dict):
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        self.binding_hash = digest(run_binding)

    def _path(self, request_id: str) -> Path:
        if not isinstance(request_id, str) or len(request_id) != 64 or any(c not in "0123456789abcdef" for c in request_id):
            raise ValueError("request identity must be a sha256 hex digest")
        return self.directory / f"{request_id}.json"

    def put(self, request_id: str, answer: dict) -> None:
        if not isinstance(answer, dict):
            raise ValueError("answer mapping required")
        path = self._path(request_id)
        payload = {"binding_hash": self.binding_hash, "request_id": request_id, "answer": answer}
        sealed = {**payload, "checksum": digest(payload)}
        with FileLock(str(path) + ".lock"):
            if path.exists():
                if json.loads(path.read_text()) != json.loads(json.dumps(sealed)):
                    raise ValueError("JOURNAL_ANSWER_CONFLICT")
                return
            #journal evidence must reach disk before the ledger can be settled
            temp = None
            try:
                with NamedTemporaryFile(mode="w", encoding="utf-8", dir=self.directory, delete=False) as stream:
                    temp = Path(stream.name)
                    json.dump(sealed, stream, sort_keys=True, ensure_ascii=False, allow_nan=False)
                    stream.flush()
                    os.fsync(stream.fileno())
                os.replace(temp, path)
                directory = os.open(self.directory, os.O_RDONLY)
                try:
                    os.fsync(directory)
                finally:
                    os.close(directory)
            finally:
                if temp is not None:
                    temp.unlink(missing_ok=True)

    def get(self, request_id: str) -> dict | None:
        path = self._path(request_id)
        if not path.exists():
            return None
        try:
            row = json.loads(path.read_text())
            payload = {key: row[key] for key in ("binding_hash", "request_id", "answer")}
        except (OSError, ValueError, KeyError, TypeError) as error:
            raise ValueError("JOURNAL_RECORD_CORRUPT") from error
        if row.get("checksum") != digest(payload) or payload["request_id"] != request_id:
            raise ValueError("JOURNAL_RECORD_CORRUPT")
        if payload["binding_hash"] != self.binding_hash:
            raise ValueError("JOURNAL_BINDING_MISMATCH")
        return payload["answer"]
