from __future__ import annotations

import importlib.util
import os
import platform
import re
import shutil
import subprocess
import sys
from pathlib import Path

from . import RELEASE_ROOT, RESEARCH_CORE, DATA_DIR, VERSION
from .paths import default_output_dir, writable_dir

DEPENDENCIES = [  #dependency definitions
    ("numpy", "numerics", "core"), ("scipy", "statistics", "core"), ("sklearn", "calibration models", "core"),
    ("yaml", "frozen configuration", "core"), ("filelock", "candidate cache locking", "core"),
    ("matplotlib", "figures", "figures"), ("tkinter", "desktop GUI", "gui"),
    ("sentence_transformers", "dense retrieval (MiniLM)", "real-data candidates"), ("torch", "dense retrieval backend", "real-data candidates"),
    ("typesafe_sdk", "TypeSafe Jev API client", "live provider"), ("keyring", "optional OS credential storage", "optional"),
]

CORE_MODULES = ("numpy", "scipy", "sklearn", "yaml", "filelock")
DENSE_MODULES = ("sentence_transformers", "torch")


def run_modules(provider: str, candidates: str, *, remote: bool = False) -> tuple[str, ...]:
    """Modules a run needs on this computer; a remote run only computes its plan here."""
    need = CORE_MODULES
    if not remote and candidates == "SKILLRET_LOCAL":
        need += DENSE_MODULES
    if not remote and provider == "LIVE":
        need += ("typesafe_sdk",)
    return need


def server_run_modules(provider: str, candidates: str) -> tuple[str, ...]:
    """Modules a run needs in the server's environment."""
    need = CORE_MODULES + (DENSE_MODULES if candidates == "SKILLRET_LOCAL" else ())
    return need + (("typesafe_sdk",) if provider == "LIVE" else ())


def missing_modules(names) -> list[str]:
    """Names that this python cannot import; nothing is imported."""
    return [m for m in names if importlib.util.find_spec(m) is None]


def missing_text(missing: list[str]) -> str:
    """Short local install instruction for missing modules."""
    dense = bool(set(missing) & set(DENSE_MODULES))
    sh, bat = ("./install.sh --realdata", "install.bat realdata") if dense else ("./install.sh", "install.bat")
    return (f"LOCAL_DEPENDENCIES_MISSING: {', '.join(missing)} (Python {sys.executable}).\n\nRun {sh} (Windows: {bat}), "
            "then start the app with ./launch.sh (launch.bat). Nothing was started.")


#server dependency patterns
SERVER_PATTERNS = {
    "ssh/scp/rsync command": re.compile(r"""['"\[\s](ssh|scp|rsync|sftp)['"\s]""", re.I),
    "paramiko/fabric remote shell": re.compile(r"\b(paramiko|fabric|asyncssh)\b"),
    "HPC scheduler": re.compile(r"\b(sbatch|srun|squeue|qsub|SLURM_)\b"),
    "server absolute path": re.compile(r"(/mnt/data\d*/|/home/[a-z][a-z0-9_-]+/|/Users/[A-Za-z][A-Za-z0-9_-]+/|C:\\\\Users\\\\[A-Za-z])"),
    "hard-coded IPv4 address": re.compile(r"\b(?:(?:25[0-5]|2[0-4]\d|1?\d?\d)\.){3}(?:25[0-5]|2[0-4]\d|1?\d?\d)\b"),
    "remote worker": re.compile(r"\b(hca_worker|remote_worker|research-execute|stage_release)\b"),
}
SCAN_SUFFIXES = {".md", ".py", ".sh", ".bat", ".json", ".yaml", ".yml", ".toml", ".txt", ".cfg", ".ini"}
SCAN_EXEMPT = {"jevbah_public/environment.py", "tests/test_environment.py"}
IP_ALLOW = {"127.0.0.1", "0.0.0.0"}
#reviewed findings
REVIEWED = {
    ("research_core/src/jev_bah/calibrated/fake.py", "ssh/scp/rsync command"):
        "frozen file; the word occurs in a docstring of a function this app never calls",
}


def _ram_bytes() -> int | None:
    try:
        system = platform.system()
        if system == "Darwin":
            return int(subprocess.run(["/usr/sbin/sysctl", "-n", "hw.memsize"], capture_output=True, text=True, timeout=5).stdout.strip())
        if system == "Linux":
            for line in Path("/proc/meminfo").read_text().splitlines():
                if line.startswith("MemTotal:"):
                    return int(line.split()[1]) * 1024
        if system == "Windows":
            import ctypes

            class MEMORYSTATUSEX(ctypes.Structure):
                _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong), ("ullTotalPhys", ctypes.c_ulonglong),
                            ("ullAvailPhys", ctypes.c_ulonglong), ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                            ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong), ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]
            stat = MEMORYSTATUSEX(); stat.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
            ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat))
            return int(stat.ullTotalPhys)
    except Exception:
        return None
    return None


def _available_ram_bytes() -> int | None:
    try:
        if platform.system() == "Linux":
            for line in Path("/proc/meminfo").read_text().splitlines():
                if line.startswith("MemAvailable:"):
                    return int(line.split()[1]) * 1024
        if platform.system() == "Darwin":
            out = subprocess.run(["/usr/bin/vm_stat"], capture_output=True, text=True, timeout=5).stdout
            page = int(re.search(r"page size of (\d+)", out).group(1))
            free = sum(int(re.search(rf"{k}:\s+(\d+)", out).group(1)) for k in ("Pages free", "Pages inactive", "Pages speculative"))
            return free * page
    except Exception:
        return None
    return None


def accelerator_status(import_torch: bool = True) -> dict:
    """GPU and accelerator availability."""
    out = {"cpu_fallback": True, "torch_installed": importlib.util.find_spec("torch") is not None, "cuda": False, "cuda_devices": 0,
           "mps": False, "gpu_summary": "CPU only"}
    if out["torch_installed"] and import_torch:
        try:
            import torch
            out["cuda"] = bool(torch.cuda.is_available())
            out["cuda_devices"] = int(torch.cuda.device_count()) if out["cuda"] else 0
            mps = getattr(torch.backends, "mps", None)
            out["mps"] = bool(mps and mps.is_available())
            out["torch_version"] = torch.__version__
        except Exception as exc:  #broken torch must not stop the app
            out["torch_error"] = type(exc).__name__
    if out["cuda"]:
        out["gpu_summary"] = f"CUDA ({out['cuda_devices']} device(s))"
    elif out["mps"]:
        out["gpu_summary"] = "Apple MPS"
    return out


def gui_available() -> tuple[bool, str]:
    if importlib.util.find_spec("tkinter") is None:
        return False, "tkinter not installed"
    if platform.system() == "Linux" and not (os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY")):
        return False, "no display; use --cli"
    if os.environ.get("JEVBAH_FORCE_CLI") == "1":
        return False, "JEVBAH_FORCE_CLI=1"
    return True, "tkinter available"


#never scanned: environments, caches, run folders and downloads
SCAN_SKIP_DIRS = {".venv", "venv", "env", ".env", "site-packages", "dist-packages", "__pycache__", ".pytest_cache", ".mypy_cache",
                  ".ruff_cache", ".git", ".hg", ".svn", ".tox", ".nox", "node_modules", ".ipynb_checkpoints", ".vscode", ".idea",
                  "index_cache", "cache", "downloads", "QUARANTINE_SECRET_FOUND", "build", "dist"}
SCAN_SKIP_PREFIXES = ("public-fake-", "public-live-", "public-remote-")
OPTIONAL_REMOTE = ("jevbah_public/remote/", "jevbah_public/gui/server_page.py", "tests/test_remote")
PRIVATE_SERVER = {"server absolute path", "hard-coded IPv4 address"}
DOC_IPS = re.compile(r"^(192\.0\.2|198\.51\.100|203\.0\.113)\.")


def _scan_files(root: Path):
    """Files to scan and the number of pruned directories."""
    pruned = 0
    out = []
    for base, dirs, names in os.walk(root, followlinks=False):
        keep = []
        for d in dirs:
            full = Path(base) / d
            if (d in SCAN_SKIP_DIRS or d.startswith(SCAN_SKIP_PREFIXES) or full.is_symlink()
                    or (full / "pyvenv.cfg").exists()):
                pruned += 1
            else:
                keep.append(d)
        dirs[:] = sorted(keep)
        out.extend(Path(base) / n for n in sorted(names))
    return out, pruned


def _category(rel: str, pattern: str) -> str:
    if pattern in PRIVATE_SERVER:
        return "hardcoded_private_server"
    if rel.startswith(OPTIONAL_REMOTE):
        return "optional_remote_execution"
    if rel.startswith("research_core/") or rel.endswith(".txt") or rel == "README.md":
        return "third_party_reference"
    return "mandatory_remote_dependency"


def server_dependency_scan(root: Path = RELEASE_ROOT) -> dict:
    """Static scan for server dependencies, classified; local execution must need none."""
    classes = {"mandatory_remote_dependency": [], "optional_remote_execution": [], "hardcoded_private_server": [],
               "third_party_reference": []}
    reviewed = []
    paths, pruned = _scan_files(root)
    files = 0
    for path in paths:
        rel = path.relative_to(root).as_posix()
        if not path.is_file() or path.is_symlink() or path.suffix.lower() not in SCAN_SUFFIXES or rel in SCAN_EXEMPT:
            continue
        files += 1
        try:
            text = path.read_text(errors="replace")
        except OSError:
            continue
        for lineno, line in enumerate(text.splitlines(), 1):
            for name, pattern in SERVER_PATTERNS.items():
                m = pattern.search(line)
                if not m:
                    continue
                if name == "hard-coded IPv4 address" and (m.group(0) in IP_ALLOW or DOC_IPS.match(m.group(0)) or
                                                          _version_like(line, m.group(0))):
                    continue
                row = {"file": rel, "line": lineno, "pattern": name, "text": line.strip()[:160]}
                if (rel, name) in REVIEWED:
                    reviewed.append({**row, "review": REVIEWED[(rel, name)]})
                else:
                    classes[_category(rel, name)].append(row)
    findings = classes["mandatory_remote_dependency"] + classes["hardcoded_private_server"]
    return {"files_scanned": files, "directories_excluded": pruned, "findings": findings, "classified": classes,
            "reviewed": reviewed, "research_server_required": False if not findings else "REVIEW",
            "local_execution": "Available" if not classes["mandatory_remote_dependency"] else "REVIEW",
            "remote_execution": "Optional",
            "hardcoded_server_dependency": "None" if not classes["hardcoded_private_server"] else "FOUND"}


def _version_like(line: str, value: str) -> bool:
    return bool(re.search(r"(version|==|>=|<=|v)\s*" + re.escape(value), line, re.I))


def detect(output_dir: str | Path | None = None, *, import_torch: bool = True, api_configured: bool = False,
           api_connectivity: str = "Not tested", dataset: dict | None = None, model: dict | None = None) -> dict:
    out_dir = Path(output_dir) if output_dir else default_output_dir()
    ok, why = writable_dir(out_dir)
    disk = shutil.disk_usage(out_dir if out_dir.exists() else Path.home())
    deps = []
    for mod, purpose, need in DEPENDENCIES:
        spec = importlib.util.find_spec(mod)
        deps.append({"module": mod, "purpose": purpose, "required_for": need, "installed": spec is not None})
    core_missing = [d["module"] for d in deps if d["required_for"] == "core" and not d["installed"]]
    gui_ok, gui_why = gui_available()
    acc = accelerator_status(import_torch)
    scan = server_dependency_scan(RELEASE_ROOT)
    report = {
        "app_version": VERSION,
        "os": {"system": platform.system(), "release": platform.release(), "version": platform.version(), "machine": platform.machine(),
               "python": platform.python_version(), "python_implementation": platform.python_implementation(),
               "python_ok": sys.version_info >= (3, 10), "python_in_pinned_range": (3, 10) <= sys.version_info[:2] <= (3, 12)},
        "hardware": {"cpu_cores_logical": os.cpu_count(), "ram_total_bytes": _ram_bytes(), "ram_available_bytes": _available_ram_bytes(),
                     "disk_free_bytes": disk.free, **acc},
        "runtime": {"dependencies": deps, "core_dependencies_missing": core_missing, "gui": {"available": gui_ok, "detail": gui_why},
                    "research_core_present": (RESEARCH_CORE / "src/jev_bah/__init__.py").is_file(),
                    "frozen_records_present": (DATA_DIR / "frozen_records/RECORDS_MANIFEST.json").is_file(),
                    "dataset": dataset or {"status": "NOT_CONFIGURED"}, "dense_model": model or {"status": "NOT_CONFIGURED"},
                    "output_dir_writable": ok, "output_dir_detail": why, "file_permissions": "OK" if ok else why,
                    "local_network": "Not probed"},
        "independence": {"local_execution": ("Available" if not core_missing and sys.version_info >= (3, 10)
                                             and scan["local_execution"] == "Available" else "Unavailable"),
                         "research_server_required": "No" if not scan["findings"] else "REVIEW",
                         "remote_execution": scan["remote_execution"],
                         "hardcoded_server_dependency": scan["hardcoded_server_dependency"],
                         "scan_files": scan["files_scanned"], "scan_findings": len(scan["findings"]),
                         "external_api": "Configured" if api_configured else "Not configured", "external_api_connectivity": api_connectivity},
        "headless": not gui_ok,
    }
    return report


def _python_row(o: dict) -> tuple[str, str, str]:
    if not o["python_ok"]:
        return "fail", "Python", o["python"] + " (3.10-3.12 required)"
    if not o.get("python_in_pinned_range", True):
        return "warn", "Python", o["python"] + " (unsupported; use 3.10-3.12)"
    return "ok", "Python", o["python"]


def summary_lines(report: dict) -> list[tuple[str, str, str]]:
    """Status rows for the CLI and GUI."""
    def gib(x):
        return f"{x / 2**30:.1f} GiB" if isinstance(x, int) else "unknown"
    o, h, r, i = report["os"], report["hardware"], report["runtime"], report["independence"]
    rows = [("ok" if o["python_ok"] else "fail", "Operating System", f"{o['system']} {o['release']} ({o['machine']})"),
            _python_row(o),
            ("info", "CPU", f"{h['cpu_cores_logical']} cores"),
            ("info", "RAM (total / available)", f"{gib(h['ram_total_bytes'])} / {gib(h['ram_available_bytes'])}"),
            ("info", "Disk Free", gib(h["disk_free_bytes"])),
            ("info", "GPU", h["gpu_summary"]),
            ("ok" if not r["core_dependencies_missing"] else "fail", "Dependencies", "installed" if not r["core_dependencies_missing"] else "missing: " + ", ".join(r["core_dependencies_missing"])),
            ("ok" if r["gui"]["available"] else "warn", "GUI", r["gui"]["detail"]),
            ("ok" if r["output_dir_writable"] else "fail", "Output Folder", r["output_dir_detail"]),
            ("ok" if r["frozen_records_present"] else "warn", "Frozen Records", "present" if r["frozen_records_present"] else "missing"),
            ("info", "Dataset", r["dataset"].get("status", "?")), ("info", "Dense Model", r["dense_model"].get("status", "?")),
            ("ok" if i["local_execution"] == "Available" else "fail", "Local Execution", i["local_execution"]),
            ("info", "Remote Execution", i["remote_execution"]),
            ("ok" if i.get("hardcoded_server_dependency") == "None" else "fail", "Hardcoded Server Dependency",
             i.get("hardcoded_server_dependency", "?")),
            ("info", "API Key", i["external_api"]), ("info", "API Connection", i["external_api_connectivity"])]
    for d in r["dependencies"]:
        if d["required_for"] != "core":
            rows.append(("ok" if d["installed"] else "skip", f"  {d['module']}", ("installed" if d["installed"] else "not installed") + f" — {d['required_for']}"))
    return rows

