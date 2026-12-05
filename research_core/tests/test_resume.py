import pytest

from jev_bah.runtime.resume import ResumeStore


def test_resume_is_idempotent(tmp_path):
    store = ResumeStore(tmp_path, {"config": 1})
    store.put("q1", "B2", {"selected": "a"})
    store.put("q1", "B2", {"selected": "a"})
    assert store.get("q1", "B2") == {"selected": "a"}


def test_resume_rejects_nondeterministic_overwrite(tmp_path):
    store = ResumeStore(tmp_path, {"config": 1})
    store.put("q1", "B2", {"selected": "a"})
    with pytest.raises(ValueError, match="NONDETERMINISTIC"):
        store.put("q1", "B2", {"selected": "b"})


def test_resume_binding_mismatch_is_detected(tmp_path):
    ResumeStore(tmp_path, {"config": 1}).put("q1", "B2", {"selected": "a"})
    with pytest.raises(ValueError, match="BINDING"):
        ResumeStore(tmp_path, {"config": 2}).get("q1", "B2")

