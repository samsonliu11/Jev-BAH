from __future__ import annotations

import argparse
import getpass
import gzip
import json
import sys
import threading
from pathlib import Path

from . import TITLE, VERSION, PAPER, AUTHOR, AFFILIATION, ORCID, RELEASE_ROOT, FROZEN_ALGORITHM_RELEASE
from .terminal import Console, LivePanel, MODES


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="run.py", description=f"{TITLE} {VERSION}")
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--gui", action="store_true", help="open the GUI (default)")
    mode.add_argument("--cli", action="store_true", help="text menu")
    mode.add_argument("--check-environment", action="store_true", help="environment report")
    mode.add_argument("--offline", action="store_true", help="offline reproduction (no API)")
    mode.add_argument("--fake-demo", action="store_true", help="run with the Fake Provider")
    mode.add_argument("--replay", metavar="EVENTS", help="replay an event log (.jsonl or .jsonl.gz)")
    mode.add_argument("--version", action="store_true", help="print the version")
    p.add_argument("--round", default="FRESH_1000", choices=("CALIBRATION_600", "FINAL_1000", "FRESH_1000"), help="round for --fake-demo")
    p.add_argument("--tasks", type=int, default=None, help="--fake-demo: first N FRESH_1000 tasks")
    p.add_argument("--output", metavar="DIR", help="output directory (default ~/Jev-BAH-Public-Runs)")
    p.add_argument("--formats", default="png,pdf,svg", help="figure formats for --offline")
    p.add_argument("--json", action="store_true", help="--check-environment: JSON output")
    p.add_argument("--no-color", action="store_true", help="disable colour (or NO_COLOR=1)")
    p.add_argument("--color", default="auto", choices=MODES, help="colour mode")
    p.add_argument("--log", metavar="FILE", help="also write plain-text output to FILE")
    p.add_argument("--no-torch-probe", action="store_true", help="--check-environment: skip the torch probe")
    return p


def banner(c: Console) -> None:
    c.heading(f"{TITLE} {VERSION}")
    c.write(c.style.paint(f"{PAPER}", "muted"))
    c.write(c.style.paint(f"{AUTHOR} · {AFFILIATION} · ORCID {ORCID}", "muted"))
    c.write(c.style.paint(f"Frozen algorithms: {FROZEN_ALGORITHM_RELEASE[:60]}…", "muted"))


def check_environment(c: Console, args) -> int:
    from .environment import detect, summary_lines, server_dependency_scan
    report = detect(args.output, import_torch=not args.no_torch_probe)
    scan = server_dependency_scan(RELEASE_ROOT)
    report["server_dependency_scan"] = {"files_scanned": scan["files_scanned"], "findings": len(scan["findings"]),
                                        "directories_excluded": scan["directories_excluded"],
                                        "classified": {k: len(v) for k, v in scan["classified"].items()},
                                        "research_server_required": scan["research_server_required"]}
    if args.json:
        c.write(json.dumps(report, indent=2, default=str))
        return 0
    c.heading("Environment")
    for status, label, value in summary_lines(report):
        c.status(status, label, value)
    c.status("ok" if not scan["findings"] else "warn", "Server Dependency Scan",
             f"{scan['files_scanned']} files, {len(scan['findings'])} findings, "
             f"{len(scan['classified']['optional_remote_execution'])} optional remote references")
    for f in scan["findings"][:10]:
        c.status("warn", "  " + f["file"] + ":" + str(f["line"]), f["pattern"])
    return 0 if report["independence"]["local_execution"] == "Available" else 1


def _missing(c: Console, names) -> bool:
    """Report modules this python lacks; nothing is installed."""
    from .environment import missing_modules, missing_text
    gone = missing_modules(names)
    if gone:
        home = str(Path.home())
        text = missing_text(gone).replace(home, "~") if len(home) > 1 else missing_text(gone)
        c.status("fail", "Missing dependency", ", ".join(gone))
        for line in text.splitlines():
            c.write(line)
    return bool(gone)


def offline(c: Console, args) -> int:
    from .environment import CORE_MODULES
    if _missing(c, CORE_MODULES + ("matplotlib",)):
        return 2
    from .offline import reproduce, headline
    from .figures import generate_offline, export_tables
    from .paths import default_output_dir
    from datetime import datetime, timezone
    c.heading("Offline Reproduction")
    res = reproduce(progress=lambda rid, state: c.status("run" if state == "start" else "ok", rid, "recomputing…" if state == "start" else "done"))
    for rid, r in res["rounds"].items():
        for chk in r["checks"]:
            c.status("ok" if chk["status"] == "PASS" else "fail", f"{rid}", f"{chk['check']}: {chk['status']}")
            for d in chk["differences"][:3]:
                c.write("        " + d)
    out = Path(args.output).expanduser() if args.output else default_output_dir()
    folder = out / ("offline-reproduction-" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ"))
    formats = tuple(x.strip() for x in args.formats.split(",") if x.strip())
    figs = generate_offline(res, folder / "figures", formats)
    tables = export_tables(res, folder)
    h = headline(res)
    c.heading("FRESH_1000 Results")
    for k in ("always_rag_hit_at_1", "always_jev_hit_at_1", "online_agreement_gate_hit_at_1", "oracle_two_action_hit_at_1",
              "phase_a_jev_calls", "phase_a_bypass", "phase_b_completion_calls", "H1_hit_difference_gate_minus_jev", "H1_ci95",
              "H2_decision", "H3_decision_at_392", "usd_always_jev", "usd_online_gate"):
        c.status("info", k, str(h.get(k)))
    c.status("ok" if res["status"] == "REPRODUCED" else "fail", "Result", f"{res['status']} ({res['checks_passed']}/{res['checks_total']} checks)")
    c.status("info", "Output", f"{folder} ({len(figs['files'])} figure files, {len(tables)} tables)")
    return 0 if res["status"] == "REPRODUCED" else 1


def _run_with_monitor(c: Console, cfg, secrets=None) -> dict:
    from .engine import run
    from .monitor import MonitorModel, render_lines
    model = MonitorModel()
    cancel = threading.Event()
    box: dict = {}
    lock = threading.Lock()

    def sink(event):
        with lock:
            model.apply(event)

    def work():
        try:
            box["summary"] = run(cfg, secrets=secrets, sink=sink, cancel=cancel)
        except Exception as exc:  #report to the user
            from .secrets_store import redact
            box["error"] = redact(f"{type(exc).__name__}: {exc}")

    t = threading.Thread(target=work, daemon=True)
    t.start()
    try:
        with LivePanel(c, plain_interval=5.0) as panel:
            while t.is_alive():
                t.join(0.25)
                with lock:
                    panel.frame(render_lines(model, c.style, c.columns()))
            with lock:
                if "summary" in box:
                    model.finish(box["summary"]["receipt"])
                panel.frame(render_lines(model, c.style, c.columns()), force=True)
    except KeyboardInterrupt:
        cancel.set()
        c.status("warn", "Cancelled", "stopping after the current task…")
        t.join()
        if "summary" in box:
            model.finish(box["summary"]["receipt"])
    c.write_clipped(render_lines(model, c.style, c.columns()))
    if "error" in box:
        c.status("fail", "Run blocked", box["error"])
    return box.get("summary", {})


def fake_demo(c: Console, args) -> int:
    from .engine import RunConfig
    cfg = RunConfig(provider_mode="FAKE", round_id=args.round, output_dir=args.output,
                    experiment_mode="CUSTOM" if args.tasks else "PAPER_REPRODUCTION", custom_task_count=args.tasks,
                    custom_label="cli-fake-demo")
    from .environment import run_modules
    if _missing(c, run_modules(cfg.provider_mode, cfg.candidate_source)):
        return 2
    c.heading("Fake Provider (SYNTHETIC)")
    s = _run_with_monitor(c, cfg)
    if not s:
        return 1
    c.status("ok" if s.get("status") == "TESTED_WITH_FAKE_PROVIDER" else "fail", "Status", str(s.get("status")))
    c.status("info", "Run folder", s.get("run_dir", "?"))
    return 0 if s.get("status") == "TESTED_WITH_FAKE_PROVIDER" else 1


def replay(c: Console, args) -> int:
    from .monitor import MonitorModel, render_lines
    path = Path(args.replay)
    opener = gzip.open if path.suffix == ".gz" else open
    model = MonitorModel()
    receipt = None
    with opener(path, "rt") as f:
        events = [json.loads(line) for line in f if line.strip()]
    run_ids = {e.get("run_id") for e in events if e.get("run_id")}
    from .monitor import RunSpec
    started = [e for e in events if e.get("event") == "run_started"]
    if not started and len(run_ids) == 1:
        kind = "ONLINE_GATE_THEN_COMPLETION" if any(e.get("stage") == "A_ONLINE" for e in events) else "PAIRED_H0_H1"
        totals = [e.get("total") for e in events if e.get("event") == "research_progress" and e.get("stage") in (None, "A_ONLINE")]
        rid = next((e.get("round_id") for e in events if e.get("round_id")), "UNKNOWN")
        model.bind(RunSpec(round_id=rid, task_count=max([t for t in totals if t] or [0]), kind=kind, run_id=run_ids.pop(), provider="REPLAY"))
    for e in events:
        model.apply(e)
        if e.get("event") == "run_finished":
            receipt = e.get("result")
    receipt_path = path.with_name(path.name.replace("events", "receipt").replace(".jsonl.gz", ".json").replace(".jsonl", ".json"))
    if receipt is None and receipt_path.is_file():
        receipt = json.loads(receipt_path.read_text())
    if receipt:
        model.finish(receipt)
    model.replay = True
    c.write_clipped(render_lines(model, c.style, c.columns()))
    c.status("info", "Phase totals", json.dumps(model.phase_totals()))
    return 0


def live_guided(c: Console, args) -> int:
    """Guided paid run; requires the typed confirmation phrase."""
    from .engine import RunConfig, plan
    from .budget import BudgetLimits, BUDGET_TERMS
    from .secrets_store import SecretStore
    from .datasets import default_skillret_dir, default_model_dir
    if not sys.stdin.isatty():
        c.status("fail", "Live run", "requires an interactive terminal")
        return 2
    from .environment import run_modules
    if _missing(c, run_modules("LIVE", "SKILLRET_LOCAL")):
        return 2
    c.heading("Live Experiment — paid API requests")
    for label, value in BUDGET_TERMS.items():
        c.status("info", label, value)
    rid = input("Round [FRESH_1000/FINAL_1000/CALIBRATION_600] (FRESH_1000): ").strip() or "FRESH_1000"
    sk = input(f"SkillRet folder ({default_skillret_dir()}): ").strip() or str(default_skillret_dir())
    md = input(f"Dense model folder ({default_model_dir()}): ").strip() or str(default_model_dir())
    try:
        mr = int(input("Maximum requests (required): ").strip())
        mu = input("Maximum USD (required, e.g. 1.376256): ").strip()
    except ValueError:
        c.status("fail", "Limits", "invalid number")
        return 2
    cfg = RunConfig(provider_mode="LIVE", round_id=rid, candidate_source="SKILLRET_LOCAL", skillret_dir=sk, model_dir=md,
                    output_dir=args.output, limits=BudgetLimits(max_requests=mr, max_usd=mu))
    p = plan(cfg)
    for k in ("round_id", "task_count", "worst_case_usd", "historical_mean_estimate_usd", "dispatch_ceiling", "model"):
        c.status("info", k, str(p.get(k)))
    if p.get("problems"):
        for prob in p["problems"]:
            c.status("fail", "Blocked", prob)
        return 2
    store = SecretStore()
    key = getpass.getpass("API key (hidden): ")
    try:
        store.set(key)
    except ValueError as exc:
        c.status("fail", "API key", str(exc))
        return 2
    finally:
        del key
    c.write("To start this paid run, type:  " + p["confirmation_phrase"])
    cfg.confirmation = input("> ").strip()
    if cfg.confirmation != p["confirmation_phrase"]:
        c.status("warn", "Not confirmed", "nothing was sent")
        return 2
    s = _run_with_monitor(c, cfg, secrets=store)
    store.clear()
    return 0 if s.get("status") == "LIVE_COMPLETED" else 1


def menu(c: Console, args) -> int:
    banner(c)
    items = [("1", "Environment", check_environment), ("2", "Offline Reproduction", offline),
             ("3", "Fake Provider", fake_demo), ("4", "Replay FRESH_1000", None),
             ("5", "Live Experiment (paid)", live_guided), ("q", "Quit", None)]
    while True:
        for key, label, _ in items:
            c.write(f"  [{key}] {label}")
        try:
            choice = input("Select: ").strip().lower()
        except EOFError:
            return 0
        if choice == "q":
            return 0
        if choice == "4":
            args.replay = str(RELEASE_ROOT / "tests/fixtures/fresh1000_events_sanitized.jsonl.gz")
            replay(c, args)
            continue
        for key, _, fn in items:
            if key == choice and fn:
                fn(c, args)


def main(argv=None) -> int:
    from .secrets_store import install_global_redaction
    install_global_redaction()
    args = build_parser().parse_args(argv)
    c = Console(sys.stdout, mode=args.color, no_color=args.no_color, log_path=args.log)
    try:
        if args.version:
            c.write(f"{TITLE} {VERSION}")
            return 0
        if args.check_environment:
            return check_environment(c, args)
        if args.offline:
            return offline(c, args)
        if args.fake_demo:
            return fake_demo(c, args)
        if args.replay:
            return replay(c, args)
        if args.cli:
            return menu(c, args)
        from .environment import gui_available
        ok, why = gui_available()
        if args.gui or ok:
            if not ok:
                c.status("fail", "GUI unavailable", why + " — use --cli")
                return 2
            from .gui.app import launch
            return launch(args)
        c.status("warn", "GUI unavailable", why + " — starting the text menu")
        return menu(c, args)
    finally:
        c.close()
