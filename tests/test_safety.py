import hashlib
import os
import re

import pytest

from jevbah_public import RELEASE_ROOT
from jevbah_public.paths import safe_child, is_within, writable_dir
from jevbah_public import datasets as D

TEXT_SUFFIXES = {".py", ".txt", ".md", ".json", ".yaml", ".yml", ".toml", ".sh", ".bat", ".csv", ".jsonl", ".cfg"}


def shipped_files():
    for p in RELEASE_ROOT.rglob("*"):
        rel = p.relative_to(RELEASE_ROOT).as_posix()
        if p.is_file() and "__pycache__" not in rel and not rel.startswith(".venv/") and ".pytest_cache" not in rel:
            yield p, rel


def test_path_traversal_and_symlink_escape(tmp_path):
    with pytest.raises(ValueError):
        safe_child(tmp_path, "..", "x")
    with pytest.raises(ValueError):
        safe_child(tmp_path, "/etc")
    (tmp_path / "inside").mkdir()
    os.symlink("/", tmp_path / "inside" / "escape")
    with pytest.raises(ValueError):
        safe_child(tmp_path / "inside", "escape", "etc")
    assert is_within(tmp_path / "inside" / "a", tmp_path)
    assert writable_dir(tmp_path / "new")[0]


def test_download_requires_confirmation_and_allowed_source(tmp_path):
    src = tmp_path / "src.bin"
    src.write_bytes(b"hello")
    good = hashlib.sha256(b"hello").hexdigest()
    with pytest.raises(PermissionError):
        D.download_file(src.as_uri(), tmp_path / "a", good, confirmed=False)
    with pytest.raises(ValueError):
        D.download_file("https://example.com/x", tmp_path / "a", good, confirmed=True)
    assert D.download_file(src.as_uri(), tmp_path / "ok.bin", good, confirmed=True).read_bytes() == b"hello"
    with pytest.raises(ValueError, match="HASH_MISMATCH"):
        D.download_file(src.as_uri(), tmp_path / "bad.bin", "0" * 64, confirmed=True)
    assert not (tmp_path / "bad.bin").exists() and not list(tmp_path.glob(".partial-*"))


def test_import_requires_confirmation(tmp_path):
    with pytest.raises(PermissionError):
        D.import_model(tmp_path, confirmed=False)


def test_dataset_checks_reject_wrong_files(tmp_path):
    (tmp_path / "data/queries").mkdir(parents=True)
    (tmp_path / "data/skills").mkdir(parents=True)
    (tmp_path / "data/queries/test.jsonl").write_text("{}\n")
    r = D.check_skillret(tmp_path)
    assert not r["ok"] and r["files"]["queries_test"] == "HASH_MISMATCH" and r["files"]["skills_test"] == "MISSING"
    assert not D.check_model(tmp_path)["ok"]


def test_download_plan_is_pinned():
    plan = D.download_plan("skillret")
    assert all(D.SKILLRET_COMMIT in i["url"] for i in plan) and all(len(i["sha256"]) == 64 for i in plan)


def test_release_contains_only_readme_markdown_and_no_pickle_or_os_junk():
    bad = [rel for p, rel in shipped_files() if (p.suffix.lower() in (".md", ".markdown") and rel != "README.md")
           or p.suffix.lower() in (".pkl", ".pickle", ".joblib")
           or p.name in (".DS_Store", "Thumbs.db", "desktop.ini") or p.name.startswith("._")]
    assert bad == []


PRIVATE = [re.compile(p) for p in (r"/Users/(?!<|\{|USER|username|name)[A-Za-z][\w.-]+/", r"/home/(?!<|\{|user\b|username)[a-z][\w-]+/",
                                   r"/mnt/data\d", r"\b(?:\d{1,3}\.){3}\d{1,3}\b(?<!127\.0\.0\.1)(?<!0\.0\.0\.0)", r"BEGIN [A-Z ]*PRIVATE KEY",
                                   r"\bssh-(?:rsa|ed25519) AAAA", r"\bgh[pousr]_[A-Za-z0-9]{20,}")]


def test_no_private_paths_hosts_or_keys_in_shipped_text():
    hits = []
    for p, rel in shipped_files():
        if p.suffix.lower() not in TEXT_SUFFIXES or rel.startswith(("tests/test_safety.py", "jevbah_public/environment.py", "tests/test_environment.py")):
            continue
        text = p.read_text(errors="replace")
        for pat in PRIVATE:
            for m in pat.finditer(text):
                line = text[max(0, m.start() - 40): m.end() + 20]
                if pat.pattern.startswith(r"\b(?:\d") and re.search(r"(version|==|>=|\d+\.\d+\.\d+\.\d+\.)", line):
                    continue
                hits.append((rel, m.group(0)))
    assert hits == []
