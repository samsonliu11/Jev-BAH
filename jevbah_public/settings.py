"""Non-sensitive user settings restored at startup."""
from __future__ import annotations

import json
import os
import tempfile

from .paths import settings_path
from .secrets_store import REDACTOR

#allowed keys and types; anything else is dropped
SCHEMA = {
    "output_dir": str, "skillret_dir": str, "model_dir": str, "theme": str, "env_var_name": str,
    "credential_store_saved": bool, "execution_mode": str, "server": dict, "budget": dict, "experiment": dict,
}
#server fields that may be saved (never passwords or key contents)
SERVER_FIELDS = ("hostname", "port", "username", "auth_method", "key_file", "config_host", "remote_dir", "remote_python",
                 "cpu_threads", "device", "gpu_id", "timeout", "scheduler", "partition", "account", "time_limit", "memory",
                 "gpus", "credential_mode", "server_env_var", "remote_skillret_dir", "remote_model_dir", "process_mode")
BUDGET_FIELDS = ("max_usd", "max_requests", "max_minutes")
EXPERIMENT_FIELDS = ("experiment_mode", "round_id", "custom_task_count", "custom_label", "provider_mode", "candidate_source")
_SUB = {"server": SERVER_FIELDS, "budget": BUDGET_FIELDS, "experiment": EXPERIMENT_FIELDS}


def _scalar(v) -> bool:
    return v is None or isinstance(v, (str, int, float, bool))


def _has_secret(value) -> bool:
    secrets = REDACTOR.values()
    text = json.dumps(value)
    return any(s in text for s in secrets)


def clean(values: dict) -> dict:
    """Keep only allowed, non-secret settings."""
    out = {}
    for key, kind in SCHEMA.items():
        if key not in values or values[key] is None:
            continue
        v = values[key]
        if not isinstance(v, kind):
            continue
        if kind is dict:
            #a field holding a secret is dropped, the rest is kept
            v = {k: x for k, x in v.items() if k in _SUB[key] and _scalar(x) and not _has_secret(x)}
        if not _has_secret(v):
            out[key] = v
    return out


def load(environ=None) -> dict:
    try:
        return clean(json.loads(settings_path(environ).read_text()))
    except Exception:
        return {}


def save(values: dict, environ=None) -> None:
    path = settings_path(environ)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=".settings-", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(clean(values), f, indent=2, sort_keys=True)
        os.chmod(tmp, 0o600)
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)
