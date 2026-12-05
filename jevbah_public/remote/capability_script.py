"""Process-mode checks run on the server with its own Python (standard library only; arrives on stdin)."""
import json
import os
import shutil
import sys
import time

MARKER = ".jevbah-public-root"
LIFE = 10.0          #seconds the detached probe keeps beating at most
BEAT = 0.25


def out(**body):
    print(json.dumps(body), flush=True)


def evidence():
    """Facts about the session; reported to the user, never used alone to choose a mode."""
    ev = {"platform": sys.platform}
    for key, path in (("pid_namespace", "/proc/self/ns/pid"),):
        try:
            ev[key] = os.readlink(path)
        except OSError:
            pass
    try:
        with open("/proc/1/comm") as f:
            ev["pid1_command"] = f.read().strip()[:40]
        with open("/proc/1/cmdline", "rb") as f:
            args = f.read().split(b"\0")
        ev["pid1_dies_with_parent"] = b"--die-with-parent" in args
        ev["pid1_unshares_pid"] = b"--unshare-pid" in args or b"--unshare-all" in args
        ev["visible_processes"] = sum(1 for n in os.listdir("/proc") if n.isdigit())
    except OSError:
        pass
    return ev


def probe_dir(root, probe):
    if not os.path.isfile(os.path.join(root, MARKER)):
        out(ok=False, error="NOT_DEPLOYED", detail="deploy the release first")
        raise SystemExit(0)
    if not probe.replace("-", "").isalnum() or len(probe) > 40:
        out(ok=False, error="PROBE_ID_INVALID")
        raise SystemExit(0)
    return os.path.join(root, "diagnostics", "capability-" + probe)


def line(path, body):
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
    try:
        os.write(fd, (json.dumps(body) + "\n").encode())
        os.fsync(fd)
    finally:
        os.close(fd)


def launch(root, probe):
    """Start a short heartbeat outside this session, then return at once."""
    d = probe_dir(root, probe)
    os.makedirs(d, mode=0o700)
    r, w = os.pipe()
    pid = os.fork()
    if pid:
        os.close(w)
        with os.fdopen(r) as f:
            f.read()
        os.waitpid(pid, 0)
        out(ok=True, launched=True, returned_epoch=time.time(), evidence=evidence())
        return
    os.close(r)
    os.setsid()
    if os.fork():
        os._exit(0)
    null = os.open(os.devnull, os.O_RDWR)
    for fd in (0, 1, 2):
        os.dup2(null, fd)
    os.write(w, b"ok")
    os.close(w)
    t0 = time.time()
    try:
        while time.time() - t0 < LIFE and not os.path.exists(os.path.join(d, "end")):
            line(os.path.join(d, "beats.jsonl"), {"epoch": time.time()})
            time.sleep(BEAT)
        line(os.path.join(d, "beats.jsonl"), {"epoch": time.time(), "ended": True})
    finally:
        os._exit(0)


def check(root, probe, returned):
    """Verified only if the probe kept beating after the launching session had ended."""
    d = probe_dir(root, probe)
    beats = []
    try:
        with open(os.path.join(d, "beats.jsonl")) as f:
            for raw in f:
                try:
                    beats.append(json.loads(raw))
                except ValueError:
                    pass
    except OSError:
        pass
    last = max((b["epoch"] for b in beats), default=None)
    survived = last is not None and last > returned + 2.0
    open(os.path.join(d, "end"), "w").close()
    t0 = time.time()
    while survived and time.time() - t0 < 3 and not any(b.get("ended") for b in beats):
        time.sleep(BEAT)
        try:
            with open(os.path.join(d, "beats.jsonl")) as f:
                beats = [json.loads(x) for x in f if x.strip()]
        except (OSError, ValueError):
            break
    ended = any(b.get("ended") for b in beats)
    if ended or not survived:
        shutil.rmtree(d, ignore_errors=True)
    out(ok=True, detached="verified" if survived else "unsupported", beats=len(beats),
        seconds_after_session=round(last - returned, 2) if last is not None else None, cleaned=ended or not survived,
        evidence=evidence())


def stream():
    """Bidirectional line exchange inside one session."""
    out(type="ready", epoch=time.time(), evidence=evidence())
    for raw in sys.stdin:
        word = raw.strip()
        if word == "bye":
            break
        out(type="pong", text=word[:20], epoch=time.time())
    out(type="done")


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    if cmd == "launch":
        launch(sys.argv[2], sys.argv[3])
    elif cmd == "check":
        check(sys.argv[2], sys.argv[3], float(sys.argv[4]))
    elif cmd == "stream":
        stream()
    else:
        out(ok=False, error="UNKNOWN_COMMAND")
