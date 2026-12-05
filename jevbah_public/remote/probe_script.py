"""Server probe sent over ssh stdin; standard library only, read-only, prints one JSON object."""
import importlib.util
import json
import os
import platform
import shutil
import socket
import subprocess
import sys
import time

MARKER = ".jevbah-public-root"
REQUIRED = ("numpy", "scipy", "sklearn", "yaml", "filelock", "certifi", "truststore")
OPTIONAL = ("sentence_transformers", "torch", "typesafe_sdk", "keyring")


def run(argv, timeout=10):
    try:
        r = subprocess.run(argv, capture_output=True, text=True, timeout=timeout)
        return r.returncode, r.stdout
    except Exception:
        return None, ""


def ram():
    total = avail = None
    if os.path.exists("/proc/meminfo"):
        for line in open("/proc/meminfo"):
            k, v = line.split(":", 1)
            if k == "MemTotal":
                total = int(v.split()[0]) * 1024
            elif k == "MemAvailable":
                avail = int(v.split()[0]) * 1024
    elif platform.system() == "Darwin":
        code, out = run(["/usr/sbin/sysctl", "-n", "hw.memsize"])
        total = int(out.strip()) if code == 0 and out.strip().isdigit() else None
    return total, avail


def gpus():
    smi = shutil.which("nvidia-smi")
    if not smi:
        return {"detected": False, "detail": "nvidia-smi not found", "devices": []}
    code, out = run([smi, "--query-gpu=index,name,memory.total,memory.used,driver_version", "--format=csv,noheader,nounits"])
    if code != 0:
        return {"detected": False, "detail": "nvidia-smi failed", "devices": []}
    devices = []
    for line in out.strip().splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) == 5:
            devices.append({"index": int(parts[0]), "name": parts[1], "memory_total_mib": int(float(parts[2])),
                            "memory_used_mib": int(float(parts[3])), "driver": parts[4]})
    code, out = run([smi])
    cuda = None
    for line in out.splitlines():
        if "CUDA Version:" in line:
            cuda = line.split("CUDA Version:")[1].split()[0]
    return {"detected": bool(devices), "detail": f"{len(devices)} NVIDIA GPU(s)", "devices": devices, "cuda_driver_version": cuda}


def workdir_state(path):
    if not path:
        return {"state": "not set"}
    p = os.path.expanduser(path)
    out = {"path": p}
    if os.path.islink(p):
        out["state"] = "symlink (refused)"
    elif not os.path.exists(p):
        parent = os.path.dirname(p.rstrip("/")) or "/"
        while parent and not os.path.exists(parent):
            parent = os.path.dirname(parent.rstrip("/")) or "/"
        out.update(state="missing", parent_writable=os.access(parent, os.W_OK))
    elif not os.path.isdir(p):
        out["state"] = "not a directory (refused)"
    elif os.path.isfile(os.path.join(p, MARKER)):
        out.update(state="ours", writable=os.access(p, os.W_OK))
    elif not os.listdir(p):
        out.update(state="empty", writable=os.access(p, os.W_OK))
    else:
        out["state"] = "in use by other files (refused)"
    existing = p if os.path.exists(p) else os.path.dirname(p.rstrip("/"))
    while existing and not os.path.exists(existing):
        existing = os.path.dirname(existing.rstrip("/"))
    try:
        out["disk_free_bytes"] = shutil.disk_usage(existing or "/").free
    except OSError:
        pass
    return out


def deployment(path):
    p = os.path.expanduser(path or "")
    venv = os.path.join(p, "venv", "bin", "python")
    current = os.path.join(p, "current")
    out = {"current": os.path.realpath(current) if os.path.islink(current) else None, "venv_python": venv if os.path.exists(venv) else None}
    py = out["venv_python"]
    if py:
        code, text = run([py, "-I", "-c", "import importlib.util as u,json;print(json.dumps({m:u.find_spec(m) is not None for m in %r}))"
                          % (REQUIRED + OPTIONAL,)], timeout=60)
        out["venv_modules"] = json.loads(text) if code == 0 and text.strip() else None
    return out


def scheduler():
    found = {name: shutil.which(cmd) is not None for name, cmd in (("slurm", "sbatch"), ("pbs_or_sge", "qsub"), ("lsf", "bsub"))}
    in_job = bool(os.environ.get("SLURM_JOB_ID"))
    out = {"slurm": found["slurm"], "other_detected": [k for k in ("pbs_or_sge", "lsf") if found[k]], "inside_slurm_job": in_job}
    out["login_node_likely"] = found["slurm"] and not in_job
    out["supported"] = ["none", "slurm"]
    return out


def main():
    workdir = sys.argv[1] if len(sys.argv) > 1 else ""
    total, avail = ram()
    t0 = time.time()
    out = {"hostname": socket.gethostname(), "os": f"{platform.system()} {platform.release()}", "machine": platform.machine(),
           "python": platform.python_version(), "python_ok": (3, 10) <= sys.version_info[:2] <= (3, 12),
           "python_executable": sys.executable, "home": os.path.expanduser("~"), "cpu_cores": os.cpu_count(),
           "ram_total_bytes": total, "ram_available_bytes": avail, "gpu": gpus(), "workdir": workdir_state(workdir),
           "deployment": deployment(workdir), "scheduler": scheduler(),
           "venv_available": all(importlib.util.find_spec(m) is not None for m in ("venv", "ensurepip")),
           "python_modules": {m: importlib.util.find_spec(m) is not None for m in REQUIRED + OPTIONAL}}
    out["probe_seconds"] = round(time.time() - t0, 3)
    print(json.dumps(out))


main()
