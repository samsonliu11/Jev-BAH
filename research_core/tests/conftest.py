import pytest

SKIPPED = {
    "tests/test_audit_regressions.py::test_bug_07_determinism_check_recomputes_counts_in_each_seed": "needs scripts/check_determinism.py (research tooling, not shipped)",
    "tests/test_preflight.py::test_import_parser_extracts_imports": "tests a research-server preflight helper (_imports) removed from the public preflight module",
    "tests/test_preflight.py::test_runenv_disables_gpu_and_paid_credentials_by_construction": "needs the research-server runenv.sh launcher (not shipped)"
}


def pytest_collection_modifyitems(config, items):
    for item in items:
        #match relative to research_core
        nodeid = item.nodeid.replace("\\", "/")
        key = next((k for k in SKIPPED if nodeid == k or nodeid.endswith("/" + k)), None)
        reason = SKIPPED.get(key) if key else None
        if reason:
            item.add_marker(pytest.mark.skip(reason="NOT_SHIPPED_RESEARCH_TOOLING: " + reason))
