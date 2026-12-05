from __future__ import annotations

import hashlib
import json
import os
import shutil
import tempfile
import urllib.request
from pathlib import Path

from . import DATA_DIR, ensure_core_on_path, tls
from .paths import user_data_dir

ensure_core_on_path()

SKILLRET_REPO = "anonymous-ed-benchmark/SKILLRET"
SKILLRET_COMMIT = "2952a620e1ed7cd7037934d96ac918f44da03e1e"
SKILLRET_LICENSE = "Apache-2.0"
SKILLRET_FILES = {  #relative path: (bytes, sha256)
    "data/queries/test.jsonl": (6053507, "4d07a35f40e597f8468c6dab480c95a1f9b40ecbde80274081ba2e7c643d0f6d"),
    "data/skills/test.jsonl": (117606037, "1960453e422e4ba01977197580934ca3c02b2ac302dfa9c0d074707d961b7c81"),
    "data/queries/train.jsonl": (54348716, "e1189e402c74d11ba57af3bbc60308cc4a9b51f29f2de265e541d0599067624c"),
    "data/skills/train.jsonl": (187920814, "b4978863f6c36c1d42af4a779f86b8e5809b4709c353aa698ec494e3ed663a2b"),
}
MODEL_MANIFEST = DATA_DIR / "models" / "minilm_manifest.json"
MODEL_UPSTREAM_GUESS = "sentence-transformers/all-MiniLM-L6-v2"   #hashes decide identity
MODEL_LICENSE = "Apache-2.0"


def sha256_file(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def skillret_url(rel: str) -> str:
    return f"https://huggingface.co/datasets/{SKILLRET_REPO}/resolve/{SKILLRET_COMMIT}/{rel}"


def model_url(rel: str) -> str:
    return f"https://huggingface.co/{MODEL_UPSTREAM_GUESS}/resolve/main/{rel}"


def check_skillret(folder, protocol: dict | None = None, split: str | None = None) -> dict:
    """Verify the SkillRet split files bound by the protocol."""
    if not folder:
        return {"ok": False, "detail": "no folder selected", "files": {}}
    root = Path(folder).expanduser()
    split = split or (protocol["data_split"] if protocol else "test")
    expected = dict(protocol["input_hashes"]) if protocol else {
        "queries_" + split: SKILLRET_FILES[f"data/queries/{split}.jsonl"][1], "skills_" + split: SKILLRET_FILES[f"data/skills/{split}.jsonl"][1]}
    files = {}
    ok = True
    for role, sha in expected.items():
        kind, sp = role.split("_", 1)
        path = root / "data" / kind / f"{sp}.jsonl"
        if path.is_symlink():
            files[role] = "SYMLINK_REFUSED"
            ok = False
        elif not path.is_file():
            files[role] = "MISSING"
            ok = False
        else:
            actual = sha256_file(path)
            files[role] = "VERIFIED" if actual == sha else "HASH_MISMATCH"
            ok = ok and actual == sha
    detail = "all files verified" if ok else ", ".join(f"{k}: {v}" for k, v in files.items() if v != "VERIFIED")
    return {"ok": ok, "detail": detail, "files": files, "split": split}


def check_model(folder) -> dict:
    """Verify a dense model folder against the frozen hashes."""
    if not folder:
        return {"ok": False, "detail": "no folder selected"}
    root = Path(folder).expanduser().resolve()
    frozen = json.loads(MODEL_MANIFEST.read_text())
    bad = {}
    for name, sha in frozen["files"].items():
        path = (root / name)
        if not path.is_file():
            bad[name] = "MISSING"
        elif root not in path.resolve().parents:
            bad[name] = "OUTSIDE_FOLDER"
        elif sha256_file(path) != sha:
            bad[name] = "HASH_MISMATCH"
    manifest = root / "manifest.json"
    has_manifest = manifest.is_file() and json.loads(manifest.read_text()).get("files") == frozen["files"]
    if bad:
        return {"ok": False, "detail": ", ".join(f"{k}: {v}" for k, v in bad.items()), "needs_import": False}
    if not has_manifest:
        return {"ok": False, "detail": "verified; use Import to install",
                "needs_import": True}
    from jev_bah.runtime.preflight import verify_model_manifest
    info = verify_model_manifest(root, manifest)
    return {"ok": True, "detail": f"{info['files_verified']} files verified", "needs_import": False}


def _overlap(a: Path, b: Path) -> bool:
    return a == b or a.is_relative_to(b) or b.is_relative_to(a)


def _model_names(frozen: dict) -> list[str]:
    names = list(frozen["files"])
    for name in names:
        parts = Path(name).parts
        if not name or Path(name).is_absolute() or ".." in parts or "\\" in name or "manifest.json" == name:
            raise ValueError("MODEL_MANIFEST_UNSAFE_NAME:" + name)
    return names


def import_model(source, *, confirmed: bool, dest=None) -> Path:
    """Install a verified model folder; keep the previous one on failure."""
    if not confirmed:
        raise PermissionError("IMPORT_NOT_CONFIRMED")
    frozen = json.loads(MODEL_MANIFEST.read_text())
    names = _model_names(frozen)
    target = Path(os.path.abspath(Path(dest).expanduser() if dest is not None else user_data_dir() / "models" / "minilm"))
    #reject unsafe targets
    if target.is_symlink() or target.parent.is_symlink():
        raise ValueError("MODEL_TARGET_IS_SYMLINK")
    if len(target.parts) < 3 or target == Path.home().absolute():
        raise ValueError("MODEL_TARGET_UNSAFE")
    if target.exists() and not target.is_dir():
        raise ValueError("MODEL_TARGET_NOT_A_DIRECTORY")
    target_real = target.resolve()
    src = Path(source).expanduser().resolve()
    if _overlap(src, target_real):
        raise ValueError("MODEL_SOURCE_TARGET_OVERLAP")
    #verify every source file before copying
    files = {}
    for name in names:
        real = (src / name).resolve()
        if not real.is_file():
            raise ValueError("MODEL_FILE_MISSING:" + name)
        if _overlap(real, target_real):
            raise ValueError("MODEL_SOURCE_TARGET_OVERLAP:" + name)
        if sha256_file(real) != frozen["files"][name]:
            raise ValueError("MODEL_FILE_HASH_MISMATCH:" + name)
        files[name] = real
    target.parent.mkdir(parents=True, exist_ok=True)
    #stage and verify the copies
    staging = Path(tempfile.mkdtemp(dir=target.parent, prefix=".minilm-staging-"))
    backup = None
    try:
        for name in names:
            out = staging / name
            out.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(files[name], out)
            if sha256_file(out) != frozen["files"][name]:
                raise ValueError("MODEL_COPY_HASH_MISMATCH:" + name)
        shutil.copyfile(MODEL_MANIFEST, staging / "manifest.json")
        #swap in; restore the previous install on failure
        if target.exists():
            backup = Path(tempfile.mkdtemp(dir=target.parent, prefix=".minilm-previous-"))
            os.rmdir(backup)
            os.replace(target, backup)
        try:
            os.replace(staging, target)
        except BaseException:
            if backup is not None:
                os.replace(backup, target)
                backup = None
            raise
    except BaseException:
        shutil.rmtree(staging, ignore_errors=True)
        raise
    if backup is not None:
        shutil.rmtree(backup, ignore_errors=True)
    return target


def download_file(url: str, dest: Path, sha256: str, *, confirmed: bool, timeout: float = 60.0, progress=None) -> Path:
    """Download one confirmed file and verify its SHA-256."""
    if not confirmed:
        raise PermissionError("DOWNLOAD_NOT_CONFIRMED")
    if not (url.startswith("https://huggingface.co/") or url.startswith("file://")):
        raise ValueError("DOWNLOAD_SOURCE_NOT_ALLOWED")
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=dest.parent, prefix=".partial-")
    h = hashlib.sha256()
    done = 0
    try:
        opener = tls.urlopen if url.startswith("https://") else urllib.request.urlopen
        with opener(url, timeout=timeout) as r, open(fd, "wb") as out:
            total = int(r.headers.get("Content-Length") or 0)
            for block in iter(lambda: r.read(1 << 20), b""):
                out.write(block)
                h.update(block)
                done += len(block)
                if progress:
                    progress(done, total)
        if h.hexdigest() != sha256:
            raise ValueError("DOWNLOAD_HASH_MISMATCH")
        Path(tmp).replace(dest)
        return dest
    finally:
        if Path(tmp).exists():
            Path(tmp).unlink()


def download_plan(kind: str, split: str = "test") -> list[dict]:
    """Files a download would fetch."""
    if kind == "skillret":
        rels = [f"data/queries/{split}.jsonl", f"data/skills/{split}.jsonl"]
        return [{"url": skillret_url(r), "path": r, "bytes": SKILLRET_FILES[r][0], "sha256": SKILLRET_FILES[r][1],
                 "license": SKILLRET_LICENSE, "source": f"{SKILLRET_REPO}@{SKILLRET_COMMIT}"} for r in rels]
    if kind == "model":
        frozen = json.loads(MODEL_MANIFEST.read_text())
        return [{"url": model_url(n), "path": n, "bytes": None, "sha256": s, "license": MODEL_LICENSE,
                 "source": MODEL_UPSTREAM_GUESS} for n, s in frozen["files"].items()]
    raise ValueError("unknown download kind")


def default_skillret_dir() -> Path:
    return user_data_dir() / "datasets" / "skillret"


def default_model_dir() -> Path:
    return user_data_dir() / "models" / "minilm"


def status() -> dict:
    sk = default_skillret_dir()
    md = default_model_dir()
    return {"skillret_default": str(sk), "skillret_present": (sk / "data/queries/test.jsonl").is_file(),
            "model_default": str(md), "model_present": (md / "manifest.json").is_file()}
