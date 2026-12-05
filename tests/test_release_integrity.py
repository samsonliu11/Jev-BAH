import hashlib
import importlib.util
import os
import re
import shutil

import pytest

from jevbah_public import RELEASE_ROOT, RESEARCH_CORE, VERSION

APACHE_SHA256 = "cfc7749b96f63bd31c3c42b5c471bf756814053e847c10f3eb003417bc523d30"
_spec = importlib.util.spec_from_file_location("release_manifest", RELEASE_ROOT / "tools/release_manifest.py")
RM = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(RM)


def errors_matching(result, text):
    return [e for e in result["errors"] if text in e]


@pytest.fixture()
def mini(tmp_path):
    """A small release with a copy of the frozen source tree and freshly written manifests."""
    root = tmp_path / "release"
    (root / "jevbah_public").mkdir(parents=True)
    (root / "jevbah_public/__init__.py").write_text("x = 1\n")
    (root / "README.txt").write_text("readme\n")
    shutil.copytree(RESEARCH_CORE / "src", root / "research_core/src",
                    ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    (root / "research_core/protocol").mkdir()
    (root / "research_core/protocol/FINAL_1000_task_ids.txt").write_text("q-00001\n")
    RM.write(root)
    assert RM.verify(root)["ok"], RM.verify(root)["errors"]
    return root


def test_release_matches_its_manifests_exactly():
    result = RM.verify(RELEASE_ROOT)
    assert result["errors"] == []
    assert result["files_present"] == result["sha256sums_entries"] + 1 == result["manifest_rows"] + 2


def test_unexpected_source_file_is_detected(mini):
    (mini / "jevbah_public/extra_module.py").write_text("print('not released')\n")
    result = RM.verify(mini)
    assert not result["ok"]
    assert errors_matching(result, "unregistered file (not in SHA256SUMS): jevbah_public/extra_module.py")
    assert errors_matching(result, "unregistered file (not in FILE_MANIFEST.csv): jevbah_public/extra_module.py")


def test_duplicate_frozen_source_tree_is_detected(mini):
    #github upload defect: a second copy of research_core/src under protocol/
    shutil.copytree(mini / "research_core/src", mini / "research_core/protocol/src")
    result = RM.verify(mini)
    assert not result["ok"]
    assert result["duplicate_trees"] == [["research_core/protocol/src", "research_core/src"]]
    assert len(errors_matching(result, "unregistered file (not in SHA256SUMS): research_core/protocol/src/")) > 60


def test_registered_duplicate_tree_still_fails(mini):
    (mini / "tests/a").mkdir(parents=True)
    for name in ("one.py", "two.py"):
        (mini / "tests/a" / name).write_text(f"#{name}\n")
    shutil.copytree(mini / "tests/a", mini / "tests/b")
    RM.write(mini)
    result = RM.verify(mini)
    assert result["duplicate_trees"] == [["tests/a", "tests/b"]] and not result["ok"]


def test_missing_modified_and_resized_files_are_detected(mini):
    (mini / "README.txt").unlink()
    (mini / "jevbah_public/__init__.py").write_text("x = 2\n")
    result = RM.verify(mini)
    assert errors_matching(result, "missing file: README.txt")
    assert errors_matching(result, "modified file (SHA-256 differs from SHA256SUMS): jevbah_public/__init__.py")
    assert errors_matching(result, "modified file (SHA-256 differs from FILE_MANIFEST.csv): jevbah_public/__init__.py")
    (mini / "jevbah_public/__init__.py").write_text("x = 100\n")
    assert errors_matching(RM.verify(mini), "size differs from FILE_MANIFEST.csv: jevbah_public/__init__.py")


def test_wrong_sha256_value_in_manifest_is_detected(mini):
    text = (mini / "FILE_MANIFEST.csv").read_text()
    h = hashlib.sha256(b"readme\n").hexdigest()
    (mini / "FILE_MANIFEST.csv").write_text(text.replace(h, "0" * 64))
    assert errors_matching(RM.verify(mini), "modified file (SHA-256 differs from FILE_MANIFEST.csv): README.txt")


@pytest.mark.parametrize("line", ["{h}  ../outside.txt", "{h}  /etc/passwd", "{h}  a//b.txt", "{h}  .git/config",
                                  "{h}  .venv/bin/python", "{h}  x\\y.txt", "not a checksum line"])
def test_invalid_sha256sums_entries_are_rejected(mini, line):
    with open(mini / "SHA256SUMS", "a", encoding="utf-8") as f:
        f.write(line.format(h="a" * 64) + "\n")
    result = RM.verify(mini)
    assert not result["ok"] and (errors_matching(result, "invalid path") or errors_matching(result, "malformed"))


def test_duplicate_manifest_entries_are_rejected(mini):
    sums = (mini / "SHA256SUMS").read_text()
    first = sums.splitlines()[0]
    (mini / "SHA256SUMS").write_text(sums + first + "\n")
    man = (mini / "FILE_MANIFEST.csv").read_text()
    (mini / "FILE_MANIFEST.csv").write_text(man + man.splitlines()[1] + "\n")
    result = RM.verify(mini)
    assert errors_matching(result, "SHA256SUMS line") and errors_matching(result, "duplicate entry")
    assert errors_matching(result, "FILE_MANIFEST.csv line")


def test_symlinks_are_rejected(mini):
    os.symlink(mini / "README.txt", mini / "link.txt")
    assert errors_matching(RM.verify(mini), "symlink not allowed: link.txt")


def test_runtime_artifacts_are_excluded(mini):
    for rel in (".git/HEAD", ".venv/pyvenv.cfg", "jevbah_public/__pycache__/x.cpython-312.pyc", ".pytest_cache/v"):
        (mini / rel).parent.mkdir(parents=True, exist_ok=True)
        (mini / rel).write_text("runtime\n")
    assert RM.verify(mini)["ok"]


def test_editor_and_os_files_are_not_excluded(mini):
    (mini / ".DS_Store").write_bytes(b"\0")
    assert errors_matching(RM.verify(mini), "unregistered file (not in SHA256SUMS): .DS_Store")


def test_frozen_source_exists_once():
    assert not (RESEARCH_CORE / "protocol/src").exists()
    py_outside = [p for p in RESEARCH_CORE.rglob("*.py") if p.relative_to(RESEARCH_CORE).parts[0] not in ("src", "tests")]
    assert py_outside == []


def test_licence_and_citation_metadata_are_consistent():
    assert hashlib.sha256((RELEASE_ROOT / "LICENSE").read_bytes()).hexdigest() == APACHE_SHA256
    assert not (RELEASE_ROOT / "LICENSE.txt").exists()
    assert "Copyright 2026 Samson Liu" in (RELEASE_ROOT / "NOTICE.txt").read_text()
    pyproject = (RELEASE_ROOT / "pyproject.toml").read_text()
    for line in ('name = "Jev-BAH"', f'version = "{VERSION}"', 'license = "Apache-2.0"',
                 'license-files = ["LICENSE", "NOTICE.txt"]', "packages = []"):
        assert re.search(rf"^{re.escape(line)}$", pyproject, re.M), line
    url = re.search(r'^Repository = "(https://github\.com/[^"]+)"$', pyproject, re.M).group(1)
    cff = (RELEASE_ROOT / "CITATION.cff").read_text()
    assert re.search(r"^license: Apache-2\.0$", cff, re.M) and re.search(rf'^version: "{re.escape(VERSION)}"$', cff, re.M)
    assert 'orcid: "https://orcid.org/0009-0004-8868-022X"' in cff and "doi:" not in cff
    assert f'repository-code: "{url}"' in cff


def test_no_pending_licence_wording_outside_frozen_core():
    pending = re.compile(r"PENDING_AUTHOR_APPROVAL|All rights reserved|Licen[cs]e pending|awaiting approval|"
                         r"Unapproved redistribution", re.I)
    hits = [p.relative_to(RELEASE_ROOT).as_posix() for p in RELEASE_ROOT.rglob("*")
            if p.is_file() and p.suffix in (".txt", ".py", ".toml", ".cff", ".json", ".sh", ".bat", "")
            and not p.relative_to(RELEASE_ROOT).as_posix().startswith(("research_core/", ".venv/", ".git/", "tests/test_release_integrity.py"))
            and "__pycache__" not in p.parts and p.name != "LICENSE" and pending.search(p.read_text(errors="replace"))]
    assert hits == []
