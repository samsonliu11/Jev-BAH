import os
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
_tmp = Path(tempfile.mkdtemp(prefix="jevbah-public-tests-"))
os.environ.setdefault("JEVBAH_HOME", str(_tmp / "home"))
os.environ.setdefault("JEVBAH_OUTPUT", str(_tmp / "runs"))
os.environ.setdefault("JEVBAH_PROGRAMME_LEDGER", str(_tmp / "unused-canonical-ledger.sqlite"))
os.environ.pop("TYPESAFE_API_KEY", None)

from jevbah_public import ensure_core_on_path  # noqa: E402

ensure_core_on_path()

import pytest  # noqa: E402

FIXTURE_EVENTS = ROOT / "tests/fixtures/fresh1000_events_sanitized.jsonl.gz"
FIXTURE_RECEIPT = ROOT / "tests/fixtures/fresh1000_receipt_sanitized.json"


LOOPBACK = {"127.0.0.1", "::1", "localhost"}


@pytest.fixture(autouse=True)
def _no_network(monkeypatch, request):
    import socket
    real, real_cc = socket.socket.connect, socket.create_connection
    #tests marked loopback may reach this computer only
    loop = request.node.get_closest_marker("loopback") is not None

    def allowed(address):
        return loop and isinstance(address, tuple) and str(address[0]) in LOOPBACK

    def guarded(self, address):
        if isinstance(address, tuple) and not allowed(address):
            raise AssertionError(f"network access attempted: {address!r}")
        return real(self, address)

    def guarded_cc(address, *a, **k):
        if not allowed(address):
            raise AssertionError("network access attempted")
        return real_cc(address, *a, **k)
    monkeypatch.setattr(socket.socket, "connect", guarded)
    monkeypatch.setattr(socket, "create_connection", guarded_cc)
    yield


@pytest.fixture(scope="session")
def tk_root():
    """One Tk root for every window test; a second root in one process can hang on macOS."""
    tk = pytest.importorskip("tkinter")
    try:
        root = tk.Tk()
    except tk.TclError as exc:
        pytest.skip(f"no display: {exc}")
    root.withdraw()
    yield root
    root.destroy()
