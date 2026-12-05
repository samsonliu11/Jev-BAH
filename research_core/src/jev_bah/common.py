from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import sys
from types import CodeType
from typing import Any


def canonical_json(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def digest(value: Any) -> str:
    return hashlib.sha256(canonical_json(value).encode()).hexdigest()


def _code_payload(code: CodeType) -> dict:
    """Path-independent identity of the bytecode actually loaded in this process."""
    constants = []
    for value in code.co_consts:
        if isinstance(value, CodeType):
            constants.append({"code": _code_payload(value)})
        elif isinstance(value, bytes):
            constants.append({"bytes": value.hex()})
        elif value is None or isinstance(value, (str, int, float, bool)):
            constants.append(value)
        elif isinstance(value, tuple):
            constants.append({"tuple": [_constant_payload(item) for item in value]})
        elif isinstance(value, frozenset):
            constants.append({"frozenset": sorted((_constant_payload(item) for item in value),
                                                   key=canonical_json)})
        else:
            constants.append({"type": type(value).__qualname__, "repr": repr(value)})
    return {
        "bytecode": code.co_code.hex(),
        "constants": constants,
        "names": code.co_names,
        "varnames": code.co_varnames,
        "argcount": code.co_argcount,
        "posonlyargcount": code.co_posonlyargcount,
        "kwonlyargcount": code.co_kwonlyargcount,
        "freevars": code.co_freevars,
        "cellvars": code.co_cellvars,
        "flags": code.co_flags,
        "exceptiontable": code.co_exceptiontable.hex(),
    }


def _constant_payload(value: Any) -> Any:
    if isinstance(value, CodeType):
        return {"code": _code_payload(value)}
    if isinstance(value, bytes):
        return {"bytes": value.hex()}
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, tuple):
        return {"tuple": [_constant_payload(item) for item in value]}
    if isinstance(value, frozenset):
        return {"frozenset": sorted((_constant_payload(item) for item in value), key=canonical_json)}
    return {"type": type(value).__qualname__, "repr": repr(value)}


def callable_identity(value: Any) -> dict:
    """Best-effort identity of loaded Python callables without reading mutable source files."""
    if isinstance(value, type):
        rows = []
        for name, member in sorted(vars(value).items()):
            if isinstance(member, (staticmethod, classmethod)):
                member = member.__func__
            code = getattr(member, "__code__", None)
            if isinstance(code, CodeType):
                rows.append((name, _code_payload(code)))
        return {"class": value.__module__ + "." + value.__qualname__, "methods_sha256": digest(rows)}
    function = getattr(value, "__func__", value)
    code = getattr(function, "__code__", None)
    if not isinstance(code, CodeType) and callable(value):
        function = getattr(type(value), "__call__", None)
        code = getattr(function, "__code__", None)
    identity = {"callable": getattr(value, "__module__", type(value).__module__) + "."
                + getattr(value, "__qualname__", type(value).__qualname__)}
    if isinstance(code, CodeType):
        identity["bytecode_sha256"] = digest(_code_payload(code))
    else:
        identity["opaque"] = True
    return identity


def implementation_identity(module_file: str | Path, *, runtime_objects: tuple[Any, ...] = (),
                            **parameters: Any) -> dict:
    """Identity of the code that produces cached results: the module's source bytes plus any module-level
    parameters it reads at call time.  A cache keyed only on declared labels survives an edit of the code it
    describes and would then serve results of the old implementation (CLAUDE-V9-BUG-06)."""
    return {
        "module": Path(module_file).name,
        "module_sha256": checksum(module_file),
        "loaded_runtime_sha256": digest([callable_identity(value) for value in runtime_objects]),
        "python_cache_tag": sys.implementation.cache_tag,
        "parameters": parameters,
    }


def checksum(path: str | Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def atomic_json(path: str | Path, value: Any) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    pending = path.with_suffix(path.suffix + ".pending")
    pending.write_text(json.dumps(value, indent=2, sort_keys=True, ensure_ascii=False) + "\n")
    os.replace(pending, path)


def assert_within(path: str | Path, root: str | Path) -> Path:
    resolved, base = Path(path).resolve(), Path(root).resolve()
    if resolved != base and base not in resolved.parents:
        raise ValueError(f"PATH_OUTSIDE_AUTHORIZED_ROOT:{resolved}")
    return resolved

