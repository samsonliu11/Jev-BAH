"""Verified TLS contexts for the provider check and downloads."""
from __future__ import annotations

import os
import socket
import ssl
import time
import urllib.error
import urllib.request
from pathlib import Path

PROVIDER_HOST = "api.typesafe.ai"


class TLSConfigError(Exception):
    """No usable certificate authority source."""


def _populated(path) -> bool:
    p = Path(path) if path else None
    if p is None or not p.exists():
        return False
    return p.stat().st_size > 0 if p.is_file() else any(p.iterdir())


def _env():
    f, d = os.environ.get("SSL_CERT_FILE"), os.environ.get("SSL_CERT_DIR")
    if not (f or d):
        return None
    if f and not Path(f).is_file():
        raise TLSConfigError("SSL_CERT_FILE_NOT_FOUND")
    if d and not Path(d).is_dir():
        raise TLSConfigError("SSL_CERT_DIR_NOT_FOUND")
    return ssl.create_default_context(cafile=f or None, capath=d or None), "SSL_CERT_FILE" if f else "SSL_CERT_DIR"


def _os_store():
    try:
        import truststore
    except ImportError:
        return None
    return truststore.SSLContext(ssl.PROTOCOL_TLS_CLIENT), "OS trust store"


def _system():
    paths = ssl.get_default_verify_paths()
    if not (_populated(paths.cafile) or _populated(paths.capath)):
        return None
    return ssl.create_default_context(), "system OpenSSL"


def _certifi():
    try:
        import certifi
    except ImportError:
        return None
    return ssl.create_default_context(cafile=certifi.where()), f"certifi {certifi.__version__}"


#trust order: user override, os store, openssl paths, pinned certifi
SOURCES = (("user", _env), ("os", _os_store), ("system", _system), ("certifi", _certifi))


def create_context(skip: tuple = ()) -> tuple[ssl.SSLContext, str]:
    """Verified client context and the name of its certificate source."""
    for name, make in SOURCES:
        if name in skip:
            continue
        got = make()
        if got:
            ctx, label = got
            if ctx.verify_mode != ssl.CERT_REQUIRED or not ctx.check_hostname:
                raise TLSConfigError("UNVERIFIED_CONTEXT_REFUSED")
            return ctx, label
    raise TLSConfigError("NO_CERTIFICATE_AUTHORITY_SOURCE")


def sources() -> list[dict]:
    """Availability of each certificate source."""
    out = []
    for name, make in SOURCES:
        try:
            got = make()
            out.append({"source": name, "available": bool(got), "detail": got[1] if got else "not available"})
        except TLSConfigError as exc:
            out.append({"source": name, "available": False, "detail": str(exc)})
    return out


def classify(exc: BaseException) -> str:
    """Short error type for display."""
    if isinstance(exc, urllib.error.URLError) and isinstance(exc.reason, BaseException):
        return classify(exc.reason)
    if isinstance(exc, TLSConfigError):
        return str(exc)
    if isinstance(exc, ssl.SSLCertVerificationError):
        code, text = getattr(exc, "verify_code", None), str(exc).lower()
        if code == 62 or "hostname" in text or "doesn't match" in text or "not valid for" in text:
            return "HOSTNAME_MISMATCH"
        if code == 10 or "expired" in text:
            return "CERTIFICATE_EXPIRED"
        if code in (18, 19) or "self-signed" in text or "self signed" in text:
            return "SELF_SIGNED_CERTIFICATE"
        if code == 20 or "local issuer" in text or "not trusted" in text:
            return "UNTRUSTED_CERTIFICATE_AUTHORITY"
        return "CERTIFICATE_VERIFY_FAILED"
    if isinstance(exc, ssl.SSLError):
        return "TLS_HANDSHAKE_FAILED"
    if isinstance(exc, socket.gaierror):
        return "DNS_LOOKUP_FAILED"
    if isinstance(exc, (TimeoutError, socket.timeout)):
        return "CONNECTION_TIMEOUT"
    if isinstance(exc, ConnectionRefusedError):
        return "CONNECTION_REFUSED"
    if isinstance(exc, (ConnectionResetError, ConnectionAbortedError)):
        return "TLS_HANDSHAKE_FAILED"
    if isinstance(exc, OSError):
        return "NETWORK_ERROR"
    return type(exc).__name__


def free_check(host: str = PROVIDER_HOST, port: int = 443, timeout: float = 6.0) -> dict:
    """TLS handshake only; no request is sent, so nothing can be billed."""
    t0 = time.perf_counter()
    out = {"host": host, "port": port, "billed": False, "authentication": "Unverified", "ca_source": None}
    try:
        ctx, out["ca_source"] = create_context()
        with socket.create_connection((host, port), timeout=timeout) as raw:
            with ctx.wrap_socket(raw, server_hostname=host) as tls:
                out["tls_version"] = tls.version()
        ms = 1000 * (time.perf_counter() - t0)
        out.update(ok=True, tls="Connected", error_type=None, latency_ms=round(ms),
                   detail=f"TLS handshake with {host}:{port} succeeded ({out['tls_version']}, {ms:.0f} ms, {out['ca_source']})")
    except Exception as exc:  # noqa: BLE001
        kind = classify(exc)
        out.update(ok=False, tls="Failed", error_type=kind, detail=f"{kind} ({host}:{port})")
    return out


def urlopen(url: str, timeout: float = 60.0):
    """Open an https url with a verified context."""
    ctx, _ = create_context()
    opener = urllib.request.build_opener(urllib.request.HTTPSHandler(context=ctx))
    return opener.open(url, timeout=timeout)
