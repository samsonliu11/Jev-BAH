#!/usr/bin/env python3
"""Write or verify the release manifests (FILE_MANIFEST.csv and SHA256SUMS).

  python tools/release_manifest.py verify [ROOT] [--json]
  python tools/release_manifest.py write [ROOT]

verify checks exact membership: every file in the release must be listed in both manifests with the right size
and SHA-256, and every listed file must exist. It also rejects symlinks, invalid or duplicate entries and
directories whose whole content duplicates another directory (a copied source tree). Standard library only.
"""
from __future__ import annotations

import csv
import hashlib
import io
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path, PurePosixPath

MANIFEST = "FILE_MANIFEST.csv"
SUMS = "SHA256SUMS"
SELF = {MANIFEST, SUMS}
HEADER = ["path", "size_bytes", "sha256", "category", "frozen_core_status"]
#runtime artifacts: version control, the installer's venv, python caches
EXCLUDED_ROOT_DIRS = {".git", ".venv"}
EXCLUDED_DIRS = {"__pycache__", ".pytest_cache"}
HEX64 = re.compile(r"^[0-9a-f]{64}$")
SUMS_LINE = re.compile(r"^([0-9a-f]{64})  (.+)$")
MIN_DUPLICATE_TREE_FILES = 2


def default_root() -> Path:
    return Path(__file__).resolve().parent.parent


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def path_problem(rel: str) -> str | None:
    """Reason a manifest path is invalid, or None."""
    if not rel or rel != rel.strip() or "\\" in rel or any(ord(c) < 32 for c in rel):
        return "malformed"
    p = PurePosixPath(rel)
    if p.is_absolute() or rel.startswith("/") or re.match(r"^[A-Za-z]:", rel):
        return "absolute"
    if any(part in ("", ".", "..") for part in rel.split("/")):
        return "traversal or empty component"
    if p.parts[0] in EXCLUDED_ROOT_DIRS or any(part in EXCLUDED_DIRS for part in p.parts):
        return "excluded directory"
    return None


def release_files(root: Path) -> tuple[list[str], list[str]]:
    """Sorted release files (posix paths) and any symlinks found."""
    files, links = [], []

    def walk(d: Path, rel: str) -> None:
        for p in sorted(d.iterdir(), key=lambda x: x.name):
            r = f"{rel}{p.name}"
            if p.is_symlink():
                links.append(r)
            elif p.is_dir():
                if (not rel and p.name in EXCLUDED_ROOT_DIRS) or p.name in EXCLUDED_DIRS:
                    continue
                walk(p, r + "/")
            elif p.is_file():
                files.append(r)
    walk(root, "")
    return sorted(files), sorted(links)


def category(rel: str) -> str:
    top = rel.split("/")[0]
    if "/" not in rel:
        if rel in ("LICENSE", "NOTICE.txt", "THIRD_PARTY_NOTICES.txt"):
            return "LICENCE"
        if rel == "CITATION.cff":
            return "CITATION"
        if rel in (".gitignore", ".gitattributes", "pyproject.toml", "requirements.txt"):
            return "PACKAGING"
        if rel.endswith(".txt") or rel == "README.md":
            return "DOCUMENTATION"
        if rel in ("run.py", "app.py"):
            return "PUBLIC_SOURCE"
        if rel.startswith(("install.", "launch.")):
            return "INSTALL_SCRIPT"
        return "OTHER"
    if top == "requirements":
        return "PACKAGING"
    if top == "tools":
        return "RELEASE_TOOL"
    if top == "jevbah_public":
        return "PUBLIC_SOURCE"
    if top == "tests":
        return "PUBLIC_TEST_FIXTURE" if rel.startswith("tests/fixtures/") else "PUBLIC_TEST"
    if top == "research_core":
        sub = rel.split("/")[1]
        return {"src": "FROZEN_CORE_SOURCE", "tests": "FROZEN_CORE_TEST", "protocol": "PROTOCOL",
                "configs": "CONFIG", "FROZEN_CODE_MANIFEST.json": "MANIFEST"}.get(sub, "OTHER")
    if rel.startswith("data/frozen_records/"):
        return "DERIVED_RECORDS"
    if rel.startswith("data/models/"):
        return "MODEL_METADATA"
    return "OTHER"


def frozen_status(root: Path) -> dict[str, str]:
    path = root / "research_core/FROZEN_CODE_MANIFEST.json"
    if not path.is_file():
        return {}
    m = json.loads(path.read_text(encoding="utf-8"))
    st = {f["path"]: f["status"] for f in m.get("files", [])}
    st.update({f["path"]: "ADDED" for f in m.get("added_files", [])})
    return st


def write(root: Path) -> None:
    files, links = release_files(root)
    if links:
        raise SystemExit(f"symlinks in release: {links}")
    status = frozen_status(root)
    rows = [[rel, (root / rel).stat().st_size, sha256(root / rel), category(rel), status.get(rel, "")]
            for rel in files if rel not in SELF]
    bad = [r[0] for r in rows if r[3] == "OTHER" or path_problem(r[0])]
    if bad:
        raise SystemExit(f"uncategorised or invalid paths: {bad}")
    buf = io.StringIO()
    w = csv.writer(buf, lineterminator="\n")
    w.writerow(HEADER)
    w.writerows(rows)
    (root / MANIFEST).write_text(buf.getvalue(), encoding="utf-8")
    sums = [(sha256(root / rel), rel) for rel in release_files(root)[0] if rel != SUMS]
    (root / SUMS).write_text("".join(f"{h}  {rel}\n" for h, rel in sums), encoding="utf-8")


def _read_sums(root: Path, errors: list[str]) -> dict[str, str]:
    entries: dict[str, str] = {}
    path = root / SUMS
    if not path.is_file():
        errors.append(f"missing manifest: {SUMS}")
        return entries
    for n, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        m = SUMS_LINE.match(line)
        if not m:
            errors.append(f"{SUMS} line {n}: malformed")
            continue
        h, rel = m.groups()
        problem = path_problem(rel)
        if problem:
            errors.append(f"{SUMS} line {n}: invalid path ({problem}): {rel!r}")
        elif rel in entries:
            errors.append(f"{SUMS} line {n}: duplicate entry: {rel}")
        else:
            entries[rel] = h
    return entries


def _read_manifest(root: Path, errors: list[str]) -> dict[str, dict]:
    rows: dict[str, dict] = {}
    path = root / MANIFEST
    if not path.is_file():
        errors.append(f"missing manifest: {MANIFEST}")
        return rows
    with path.open(encoding="utf-8", newline="") as f:
        reader = csv.reader(f)
        header = next(reader, None)
        if header != HEADER:
            errors.append(f"{MANIFEST}: unexpected header {header}")
            return rows
        for n, row in enumerate(reader, 2):
            if len(row) != len(HEADER):
                errors.append(f"{MANIFEST} line {n}: wrong number of fields")
                continue
            rel, size, h = row[0], row[1], row[2]
            problem = path_problem(rel)
            if problem:
                errors.append(f"{MANIFEST} line {n}: invalid path ({problem}): {rel!r}")
            elif rel in rows:
                errors.append(f"{MANIFEST} line {n}: duplicate entry: {rel}")
            elif not size.isdigit() or not HEX64.match(h):
                errors.append(f"{MANIFEST} line {n}: invalid size or hash: {rel}")
            else:
                rows[rel] = {"size": int(size), "sha256": h}
    return rows


def duplicate_trees(root: Path, files: list[str], hashes: dict[str, str]) -> list[list[str]]:
    """Groups of directories whose complete contents (relative paths and hashes) are identical."""
    content: dict[str, list[tuple[str, str]]] = defaultdict(list)
    for rel in files:
        parts = rel.split("/")
        for i in range(1, len(parts)):
            d = "/".join(parts[:i])
            content[d].append(("/".join(parts[i:]), hashes[rel]))
    groups: dict[tuple, list[str]] = defaultdict(list)
    for d, items in content.items():
        if len(items) >= MIN_DUPLICATE_TREE_FILES:
            groups[tuple(sorted(items))].append(d)
    found = []
    for dirs in groups.values():
        dirs = sorted(dirs)
        tops = [d for d in dirs if not any(d.startswith(o + "/") for o in dirs if o != d)]
        if len(tops) > 1:
            found.append(tops)
    #report the top-most directories of each copy, not their subdirectories
    reported = {d for g in found for d in g}
    return sorted(g for g in found if not all(any(d.startswith(o + "/") for o in reported) for d in g))


def verify(root: Path) -> dict:
    errors: list[str] = []
    files, links = release_files(root)
    errors += [f"symlink not allowed: {r}" for r in links]
    present = set(files)
    hashes = {rel: sha256(root / rel) for rel in files}
    sums = _read_sums(root, errors)
    rows = _read_manifest(root, errors)
    for rel in sorted(present - set(sums) - {SUMS}):
        errors.append(f"unregistered file (not in {SUMS}): {rel}")
    for rel in sorted(present - set(rows) - SELF):
        errors.append(f"unregistered file (not in {MANIFEST}): {rel}")
    for rel in sorted(set(sums) | set(rows)):
        if rel in SELF and rel in rows:
            errors.append(f"{MANIFEST} must not list {rel}")
        if rel == SUMS and rel in sums:
            errors.append(f"{SUMS} must not list itself")
        if rel not in present:
            errors.append(f"missing file: {rel}")
            continue
        if rel in sums and sums[rel] != hashes[rel]:
            errors.append(f"modified file (SHA-256 differs from {SUMS}): {rel}")
        if rel in rows:
            if rows[rel]["sha256"] != hashes[rel]:
                errors.append(f"modified file (SHA-256 differs from {MANIFEST}): {rel}")
            if rows[rel]["size"] != (root / rel).stat().st_size:
                errors.append(f"size differs from {MANIFEST}: {rel}")
    dups = duplicate_trees(root, files, hashes)
    errors += [f"duplicate directory tree: {' = '.join(g)}" for g in dups]
    return {"ok": not errors, "files_present": len(present), "sha256sums_entries": len(sums),
            "manifest_rows": len(rows), "duplicate_trees": dups,
            "categories": dict(sorted(Counter(category(r) for r in rows).items())), "errors": errors}


def main(argv: list[str]) -> int:
    args = [a for a in argv if not a.startswith("--")]
    if not args or args[0] not in ("verify", "write"):
        print(__doc__)
        return 2
    root = Path(args[1]).resolve() if len(args) > 1 else default_root()
    if args[0] == "write":
        write(root)
    result = verify(root)
    if "--json" in argv:
        print(json.dumps(result, indent=1))
    else:
        print(f"files {result['files_present']}, {SUMS} entries {result['sha256sums_entries']}, "
              f"{MANIFEST} rows {result['manifest_rows']}")
        for e in result["errors"]:
            print("ERROR", e)
        print("RELEASE MANIFEST OK" if result["ok"] else f"RELEASE MANIFEST FAILED ({len(result['errors'])} errors)")
    return 0 if result["ok"] else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
