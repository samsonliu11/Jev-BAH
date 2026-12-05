"""Deployment receiver sent over ssh stdin: safe extraction, hash check, atomic switch; stdlib only."""
import hashlib
import json
import os
import re
import shutil
import sys
import tarfile
import time

MARKER = ".jevbah-public-root"
RELEASE_ID = re.compile(r"[A-Za-z0-9._-]{1,80}")


def done(**out):
    print(json.dumps(out))
    sys.exit(0)


def owned_root(root, create):
    """The working directory, created or reused only when empty or already ours."""
    if os.path.islink(root):
        done(ok=False, error="REMOTE_DIR_IS_SYMLINK")
    if os.path.exists(root):
        if not os.path.isdir(root):
            done(ok=False, error="REMOTE_DIR_NOT_A_DIRECTORY")
        if not os.path.isfile(os.path.join(root, MARKER)) and os.listdir(root):
            done(ok=False, error="REMOTE_DIR_IN_USE_BY_OTHER_FILES")
    elif create:
        os.makedirs(root, mode=0o700)
    else:
        done(ok=False, error="REMOTE_DIR_MISSING")
    marker = os.path.join(root, MARKER)
    if not os.path.exists(marker):
        if not create:
            done(ok=False, error="REMOTE_DIR_NOT_OURS")
        with open(marker, "x") as f:
            json.dump({"app": "jev-bah-public-research-edition", "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}, f)
    for d in ("releases", "jobs", "home", "data"):
        os.makedirs(os.path.join(root, d), mode=0o700, exist_ok=True)


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def switch(root, release):
    target = os.path.join(root, "releases", release)
    if not RELEASE_ID.fullmatch(release) or not os.path.isdir(target) or os.path.islink(target):
        done(ok=False, error="RELEASE_NOT_FOUND")
    link = os.path.join(root, "current")
    previous = os.path.basename(os.readlink(link)) if os.path.islink(link) else None
    tmp = os.path.join(root, f".current-{os.getpid()}")
    os.symlink(os.path.join("releases", release), tmp)
    os.replace(tmp, link)
    return previous


def receive(dest, staging, files):
    """Extract the archive on stdin into staging, verify every hash, then move it to dest."""
    data = sys.stdin.buffer
    try:
        os.makedirs(staging, mode=0o700)
        with tarfile.open(fileobj=data, mode="r|gz") as tar:
            for m in tar:
                name = os.path.normpath(m.name)
                if name.startswith(("/", "..")) or "/../" in f"/{name}/" or not (m.isfile() or m.isdir()):
                    raise ValueError("UNSAFE_ARCHIVE_MEMBER")
                target = os.path.join(staging, name)
                if m.isdir():
                    os.makedirs(target, mode=0o755, exist_ok=True)
                    continue
                if name not in files:
                    raise ValueError("ARCHIVE_MEMBER_NOT_IN_MANIFEST")
                os.makedirs(os.path.dirname(target), mode=0o755, exist_ok=True)
                with open(target, "xb") as out:
                    shutil.copyfileobj(tar.extractfile(m), out)
                os.chmod(target, 0o755 if name.endswith(".sh") else 0o644)
        got = {}
        for base, _, names in os.walk(staging):
            for nm in names:
                full = os.path.join(base, nm)
                got[os.path.relpath(full, staging)] = sha256(full)
        if got != files:
            raise ValueError("HASH_VERIFICATION_FAILED")
        if os.path.isdir(dest):
            shutil.rmtree(staging)
        else:
            os.rename(staging, dest)
    except Exception as exc:
        shutil.rmtree(staging, ignore_errors=True)
        done(ok=False, error=str(exc) if str(exc).isupper() else type(exc).__name__)


def read_manifest():
    n = int.from_bytes(sys.stdin.buffer.read(8), "big")
    return json.loads(sys.stdin.buffer.read(n))


def deploy(root):
    manifest = read_manifest()
    release, files = manifest["release_id"], manifest["files"]
    if not RELEASE_ID.fullmatch(release):
        done(ok=False, error="RELEASE_ID_INVALID")
    receive(os.path.join(root, "releases", release), os.path.join(root, "releases", f".staging-{release}-{os.getpid()}"), files)
    previous = switch(root, release)
    done(ok=True, release=release, previous=previous, files=len(files))


def upload_data(root, kind):
    if kind not in ("skillret", "minilm"):
        done(ok=False, error="DATA_KIND_UNKNOWN")
    manifest = read_manifest()
    dest = os.path.join(root, "data", kind)
    if os.path.exists(dest):
        same = all(os.path.isfile(os.path.join(dest, r)) and sha256(os.path.join(dest, r)) == h for r, h in manifest["files"].items())
        done(ok=same, error=None if same else "DATA_TARGET_EXISTS_WITH_OTHER_CONTENT", path=dest, reused=same)
    receive(dest, os.path.join(root, "data", f".staging-{kind}-{os.getpid()}"), manifest["files"])
    done(ok=True, path=dest, files=len(manifest["files"]))


def remove_venv(root):
    venv = os.path.join(root, "venv")
    if os.path.islink(venv) or not os.path.isfile(os.path.join(root, MARKER)):
        done(ok=False, error="REFUSED")
    shutil.rmtree(venv, ignore_errors=True)
    done(ok=True)


def main():
    mode, root = sys.argv[1], os.path.abspath(os.path.expanduser(sys.argv[2]))
    if mode == "prepare":
        owned_root(root, create=True)
        done(ok=True, root=root)
    owned_root(root, create=False)
    if mode == "deploy":
        deploy(root)
    if mode == "switch":
        done(ok=True, previous=switch(root, sys.argv[3]))
    if mode == "remove-venv":
        remove_venv(root)
    if mode == "upload-data":
        upload_data(root, sys.argv[3])
    done(ok=False, error="UNKNOWN_MODE")


main()
