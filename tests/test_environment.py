from jevbah_public import RELEASE_ROOT
from jevbah_public.environment import detect, server_dependency_scan, summary_lines, gui_available


def test_detect_reports_independence_without_network(tmp_path):
    rep = detect(tmp_path / "out", import_torch=False)
    ind = rep["independence"]
    assert ind["research_server_required"] == "No" and ind["remote_execution"] == "Optional"
    assert ind["hardcoded_server_dependency"] == "None" and ind["local_execution"] == "Available"
    assert ind["external_api"] == "Not configured" and ind["external_api_connectivity"] == "Not tested"
    assert rep["runtime"]["output_dir_writable"] is True
    assert rep["runtime"]["local_network"].startswith("Not probed")
    assert rep["hardware"]["cpu_fallback"] is True
    assert summary_lines(rep)


def test_release_has_no_forced_server_dependency():
    scan = server_dependency_scan(RELEASE_ROOT)
    assert scan["files_scanned"] > 50
    assert scan["findings"] == [], scan["findings"][:5]
    for r in scan["reviewed"]:
        assert r["review"]


def test_scanner_detects_injected_dependencies(tmp_path):
    (tmp_path / "bad.py").write_text("import paramiko\nsubprocess.run(['ssh', 'host'])\nHOST='10.1.2.3'\nROOT='/mnt/data2/x/'\n")
    scan = server_dependency_scan(tmp_path)
    kinds = {f["pattern"] for f in scan["findings"]}
    assert {"paramiko/fabric remote shell", "ssh/scp/rsync command", "hard-coded IPv4 address", "server absolute path"} <= kinds


def test_force_cli(monkeypatch):
    monkeypatch.setenv("JEVBAH_FORCE_CLI", "1")
    ok, why = gui_available()
    assert not ok and "JEVBAH_FORCE_CLI" in why


def test_supported_python_range_is_consistent():
    from jevbah_public.environment import _python_row
    root = RELEASE_ROOT
    assert 'requires-python = ">=3.10,<3.13"' in (root / "pyproject.toml").read_text()
    for name in ("install.sh", "launch.sh"):
        text = (root / name).read_text()
        assert "python3.13" not in text and "(3, 10) <= sys.version_info[:2] <= (3, 12)" in text, name
    for name in ("install.bat", "launch.bat"):
        text = (root / name).read_text()
        assert "(3.12 3.11 3.10)" in text and "py -3 " not in text, name
    assert "(3,10) <= sys.version_info[:2] <= (3,12)" in (root / "install.bat").read_text()
    for name in ("requirements.txt", "README.txt", "INSTALLATION.txt"):
        text = (root / name).read_text()
        assert "3.10-3.13" not in text and "3.10 or newer" not in text and "3.12" in text, name
    assert _python_row({"python": "3.13.1", "python_ok": True, "python_in_pinned_range": False})[0] == "warn"
    assert _python_row({"python": "3.9.6", "python_ok": False, "python_in_pinned_range": False})[0] == "fail"
    assert _python_row({"python": "3.12.9", "python_ok": True, "python_in_pinned_range": True}) == ("ok", "Python", "3.12.9")
