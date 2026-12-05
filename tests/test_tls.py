import shutil
import socket
import ssl
import subprocess
import threading
from pathlib import Path

import pytest

from jevbah_public import RELEASE_ROOT, tls

OPENSSL = shutil.which("openssl")
pytestmark = [pytest.mark.skipif(OPENSSL is None, reason="openssl not installed"), pytest.mark.loopback]


def _ossl(*args, cwd):
    subprocess.run([OPENSSL, *args], cwd=cwd, check=True, capture_output=True)


#named curve: libressl otherwise writes explicit params openssl 3 rejects
EC_KEY = ("-newkey", "ec", "-pkeyopt", "ec_paramgen_curve:P-256", "-pkeyopt", "ec_param_enc:named_curve")
CA_CONFIG = """[ca]
default_ca = test_ca
[test_ca]
database = index.txt
serial = serial
new_certs_dir = .
default_md = sha256
policy = any
unique_subject = no
[any]
commonName = supplied
"""


def _leaf(d: Path, name: str, san: str, *, signer=("ca.pem", "ca.key"), dates=None):
    _ossl("req", *EC_KEY, "-nodes", "-keyout", f"{name}.key", "-out", f"{name}.csr",
          "-subj", f"/CN={name}", cwd=d)
    (d / f"{name}.ext").write_text(f"subjectAltName={san}\nbasicConstraints=CA:FALSE\nkeyUsage=digitalSignature\n"
                                   "extendedKeyUsage=serverAuth\n")
    if dates:
        #openssl ca sets past dates with both openssl and macos libressl
        (d / "ca.cnf").write_text(CA_CONFIG)
        (d / "index.txt").write_text("")
        (d / "serial").write_text("01\n")
        _ossl("ca", "-batch", "-config", "ca.cnf", "-cert", signer[0], "-keyfile", signer[1], "-in", f"{name}.csr",
              "-out", f"{name}.pem", "-extfile", f"{name}.ext", "-startdate", dates[0], "-enddate", dates[1], "-notext", cwd=d)
        return
    #explicit sha256: libressl x509 -req signs with sha1 by default
    _ossl("x509", "-req", "-sha256", "-in", f"{name}.csr", "-CA", signer[0], "-CAkey", signer[1], "-CAcreateserial",
          "-out", f"{name}.pem", "-extfile", f"{name}.ext", "-days", "2", cwd=d)


@pytest.fixture(scope="module")
def pki(tmp_path_factory):
    d = tmp_path_factory.mktemp("pki")
    _ossl("req", "-x509", "-sha256", *EC_KEY, "-nodes", "-keyout", "ca.key",
          "-out", "ca.pem", "-days", "2", "-subj", "/CN=Jev-BAH Test CA", "-addext", "basicConstraints=critical,CA:TRUE",
          "-addext", "keyUsage=critical,keyCertSign,cRLSign", cwd=d)
    _leaf(d, "good", "DNS:localhost,IP:127.0.0.1")
    _leaf(d, "wronghost", "DNS:wrong.example")
    _ossl("req", "-x509", "-sha256", *EC_KEY, "-nodes", "-keyout", "self.key",
          "-out", "self.pem", "-days", "2", "-subj", "/CN=localhost", "-addext", "subjectAltName=DNS:localhost", cwd=d)
    try:
        _leaf(d, "expired", "DNS:localhost", dates=("20200101000000Z", "20200102000000Z"))
    except subprocess.CalledProcessError:
        pass
    return d


class TLSServer:
    """Accepts connections and completes (or fails) the handshake; serves one HTTP reply."""

    def __init__(self, cert=None, key=None, plain=False):
        self.sock = socket.socket()
        self.sock.bind(("127.0.0.1", 0))
        self.sock.listen(8)
        self.port = self.sock.getsockname()[1]
        self.ctx = None
        if not plain:
            self.ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
            self.ctx.load_cert_chain(cert, key)
        self.stop = False
        threading.Thread(target=self.loop, daemon=True).start()

    def loop(self):
        while not self.stop:
            try:
                conn, _ = self.sock.accept()
            except OSError:
                return
            try:
                if self.ctx is None:
                    conn.sendall(b"not tls at all\r\n")
                    conn.close()
                    continue
                with self.ctx.wrap_socket(conn, server_side=True) as s:
                    s.settimeout(2)
                    try:
                        data = s.recv(4096)
                        if data.startswith(b"GET"):
                            s.sendall(b"HTTP/1.1 200 OK\r\nContent-Length: 5\r\nConnection: close\r\n\r\nhello")
                    except (OSError, ssl.SSLError):
                        pass
            except (OSError, ssl.SSLError):
                pass

    def close(self):
        self.stop = True
        self.sock.close()


@pytest.fixture
def server(pki):
    made = []

    def make(name=None, plain=False):
        s = TLSServer(pki / f"{name}.pem", pki / f"{name}.key") if not plain else TLSServer(plain=True)
        made.append(s)
        return s
    yield make
    for s in made:
        s.close()


def test_contexts_always_verify():
    ctx, label = tls.create_context()
    assert ctx.verify_mode == ssl.CERT_REQUIRED and ctx.check_hostname and label
    rows = {r["source"]: r for r in tls.sources()}
    assert set(rows) == {"user", "os", "system", "certifi"}
    assert rows["certifi"]["available"]


def test_custom_ca_from_ssl_cert_file(pki, server, monkeypatch):
    s = server("good")
    monkeypatch.setenv("SSL_CERT_FILE", str(pki / "ca.pem"))
    r = tls.free_check("localhost", s.port, timeout=5)
    assert r["ok"] and r["tls"] == "Connected" and r["ca_source"] == "SSL_CERT_FILE"
    assert r["billed"] is False and r["authentication"] == "Unverified"


def test_missing_ca_store_is_reported_not_bypassed(pki, server, monkeypatch):
    #python.org builds on macos start with an empty openssl store
    s = server("good")
    monkeypatch.delenv("SSL_CERT_FILE", raising=False)
    monkeypatch.setattr(tls, "SOURCES", (("system", lambda: (ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT), "empty store")),))
    r = tls.free_check("localhost", s.port, timeout=5)
    assert not r["ok"] and r["error_type"] == "UNTRUSTED_CERTIFICATE_AUTHORITY"


def test_no_source_at_all(monkeypatch):
    monkeypatch.setattr(tls, "SOURCES", (("user", lambda: None),))
    with pytest.raises(tls.TLSConfigError, match="NO_CERTIFICATE_AUTHORITY_SOURCE"):
        tls.create_context()
    assert tls.free_check("localhost", 1, timeout=1)["error_type"] == "NO_CERTIFICATE_AUTHORITY_SOURCE"


def test_pinned_certifi_does_not_trust_a_private_ca(pki, server, monkeypatch):
    s = server("good")
    monkeypatch.delenv("SSL_CERT_FILE", raising=False)
    monkeypatch.setattr(tls, "SOURCES", (("certifi", tls._certifi),))
    r = tls.free_check("localhost", s.port, timeout=5)
    assert r["ca_source"].startswith("certifi ") and r["error_type"] == "UNTRUSTED_CERTIFICATE_AUTHORITY"


def test_os_trust_store_rejects_unknown_ca(pki, server, monkeypatch):
    pytest.importorskip("truststore")
    s = server("good")
    monkeypatch.delenv("SSL_CERT_FILE", raising=False)
    monkeypatch.setattr(tls, "SOURCES", (("os", tls._os_store),))
    r = tls.free_check("localhost", s.port, timeout=10)
    assert not r["ok"] and r["error_type"] in ("UNTRUSTED_CERTIFICATE_AUTHORITY", "CERTIFICATE_VERIFY_FAILED")


def test_self_signed_certificate(pki, server, monkeypatch):
    s = server("self")
    monkeypatch.setenv("SSL_CERT_FILE", str(pki / "ca.pem"))
    r = tls.free_check("localhost", s.port, timeout=5)
    assert not r["ok"] and r["error_type"] in ("SELF_SIGNED_CERTIFICATE", "UNTRUSTED_CERTIFICATE_AUTHORITY")


def test_hostname_mismatch(pki, server, monkeypatch):
    s = server("wronghost")
    monkeypatch.setenv("SSL_CERT_FILE", str(pki / "ca.pem"))
    r = tls.free_check("localhost", s.port, timeout=5)
    assert not r["ok"] and r["error_type"] == "HOSTNAME_MISMATCH"


def test_expired_certificate(pki, server, monkeypatch):
    if not (pki / "expired.pem").exists():
        pytest.skip("openssl cannot set past validity dates")
    s = server("expired")
    monkeypatch.setenv("SSL_CERT_FILE", str(pki / "ca.pem"))
    r = tls.free_check("localhost", s.port, timeout=5)
    assert not r["ok"] and r["error_type"] == "CERTIFICATE_EXPIRED"


def test_handshake_failure_and_refused(server, monkeypatch):
    s = server(plain=True)
    r = tls.free_check("localhost", s.port, timeout=5)
    assert not r["ok"] and r["error_type"] == "TLS_HANDSHAKE_FAILED"
    sock = socket.socket()
    sock.bind(("127.0.0.1", 0))
    port = sock.getsockname()[1]
    sock.close()
    assert tls.free_check("127.0.0.1", port, timeout=3)["error_type"] == "CONNECTION_REFUSED"


def test_missing_ssl_cert_file_is_an_error(monkeypatch, tmp_path):
    monkeypatch.setenv("SSL_CERT_FILE", str(tmp_path / "nope.pem"))
    assert tls.free_check("localhost", 1, timeout=1)["error_type"] == "SSL_CERT_FILE_NOT_FOUND"


def test_downloads_use_the_verified_context(pki, server, monkeypatch):
    s = server("good")
    monkeypatch.setenv("SSL_CERT_FILE", str(pki / "ca.pem"))
    with tls.urlopen(f"https://localhost:{s.port}/x", timeout=5) as r:
        assert r.read() == b"hello"
    bad = server("wronghost")
    with pytest.raises(Exception) as e:
        tls.urlopen(f"https://localhost:{bad.port}/x", timeout=5)
    assert tls.classify(e.value) == "HOSTNAME_MISMATCH"
    from jevbah_public import datasets
    seen = []
    monkeypatch.setattr(tls, "urlopen", lambda url, timeout: seen.append(url) or (_ for _ in ()).throw(OSError("stop")))
    with pytest.raises(OSError):
        datasets.download_file("https://huggingface.co/x", Path(pki) / "dl" / "x", "0" * 64, confirmed=True)
    assert seen == ["https://huggingface.co/x"]


def test_sdk_client_keeps_verification():
    pytest.importorskip("typesafe_sdk")
    from jevbah_public import ensure_core_on_path
    ensure_core_on_path()
    from jev_bah.provider.typesafe_direct import make_live_client
    client = make_live_client("dummy-sdk-key-0123456789")   #built only; no request is sent
    found, seen, stack = [], set(), [(client, 0)]
    while stack:
        obj, depth = stack.pop()
        if id(obj) in seen or depth > 6:
            continue
        seen.add(id(obj))
        if isinstance(obj, ssl.SSLContext):
            found.append(obj)
            continue
        for v in (getattr(obj, "__dict__", {}) or {}).values():
            stack.append((v, depth + 1))
    assert found and all(c.verify_mode == ssl.CERT_REQUIRED and c.check_hostname for c in found)


def test_no_verification_bypass_in_public_code():
    banned = ("verify=False", "_create_unverified_context", "check_hostname = False", "check_hostname=False", "CERT_NONE",
              "StrictHostKeyChecking=no", "StrictHostKeyChecking=accept-new", "shell=True", "pkill", "killall")
    for p in (RELEASE_ROOT / "jevbah_public").rglob("*.py"):
        text = p.read_text()
        for b in banned:
            assert b not in text, (p.name, b)
