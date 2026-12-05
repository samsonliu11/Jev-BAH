"""Canonical remote job states, permitted transitions and startup milestones (standard library only)."""
from __future__ import annotations

PROCESS_MODES = ("persistent_ssh", "detached", "slurm")
MODE_TEXT = {"persistent_ssh": "Persistent SSH", "detached": "Detached Process", "slurm": "SLURM"}

STATES = ("CREATED", "SUBMITTING", "SUBMITTED", "STARTING", "RUNNING", "STOP_REQUESTED", "STOPPING",
          "COMPLETED", "FAILED", "STOPPED", "DISCONNECTED", "UNKNOWN")
TERMINAL = frozenset({"COMPLETED", "FAILED", "STOPPED"})
ACTIVE = frozenset({"SUBMITTING", "SUBMITTED", "STARTING", "RUNNING", "STOP_REQUESTED", "STOPPING"})
#states whose outcome is open: never resubmitted automatically
UNRESOLVED = frozenset({"DISCONNECTED", "UNKNOWN"})

_ANY_LIVE = {"STOP_REQUESTED", "STOPPING", "COMPLETED", "FAILED", "STOPPED", "DISCONNECTED", "UNKNOWN"}
TRANSITIONS: dict[str, frozenset] = {
    "CREATED": frozenset({"SUBMITTING", "FAILED"}),
    "SUBMITTING": frozenset({"SUBMITTED", "STARTING", "RUNNING", "FAILED", "DISCONNECTED", "UNKNOWN"}),
    "SUBMITTED": frozenset({"STARTING", "RUNNING"} | _ANY_LIVE),
    "STARTING": frozenset({"RUNNING"} | _ANY_LIVE),
    "RUNNING": frozenset(_ANY_LIVE),
    "STOP_REQUESTED": frozenset({"STOPPING", "COMPLETED", "FAILED", "STOPPED", "DISCONNECTED", "UNKNOWN"}),
    "STOPPING": frozenset({"COMPLETED", "FAILED", "STOPPED", "DISCONNECTED", "UNKNOWN"}),
    #a reconnect may find the job still alive or finished
    "DISCONNECTED": frozenset({"SUBMITTED", "STARTING", "RUNNING", "STOP_REQUESTED", "STOPPING", "COMPLETED", "FAILED", "STOPPED",
                               "UNKNOWN"}),
    "UNKNOWN": frozenset({"STARTING", "RUNNING", "STOP_REQUESTED", "STOPPING", "COMPLETED", "FAILED", "STOPPED", "DISCONNECTED"}),
    "COMPLETED": frozenset(),
    "FAILED": frozenset(),
    "STOPPED": frozenset(),
}

#startup milestones in order, written before and during worker start
MILESTONES = ("JOB_CREATED", "SUPERVISOR_STARTED", "WORKER_ENTERED", "ENVIRONMENT_READY", "DEPENDENCIES_LOADED",
              "CONFIG_VALIDATED", "ENGINE_STARTED", "EXPERIMENT_RUNNING")
MILESTONE_TEXT = {"JOB_CREATED": "submission acknowledged", "SUPERVISOR_STARTED": "supervisor started",
                  "WORKER_ENTERED": "worker entered", "ENVIRONMENT_READY": "initialization started",
                  "DEPENDENCIES_LOADED": "dependencies loaded", "CONFIG_VALIDATED": "initialization completed",
                  "ENGINE_STARTED": "engine entered", "EXPERIMENT_RUNNING": "experiment running"}

STATE_TEXT = {"CREATED": "Created", "SUBMITTING": "Submitting", "SUBMITTED": "Submitted (worker not yet started)",
              "STARTING": "Worker initializing", "RUNNING": "Running", "STOP_REQUESTED": "Stop requested",
              "STOPPING": "Stopping", "COMPLETED": "Completed", "FAILED": "Failed", "STOPPED": "Stopped",
              "DISCONNECTED": "Disconnected (outcome not known yet)", "UNKNOWN": "Unknown (no terminal record)"}


def allowed(old: str, new: str) -> bool:
    return old == new or new in TRANSITIONS.get(old, frozenset())


def state_for_milestone(name: str) -> str:
    """Canonical state implied by the latest startup milestone."""
    if name in ("ENGINE_STARTED", "EXPERIMENT_RUNNING"):
        return "RUNNING"
    if name in ("SUPERVISOR_STARTED", "WORKER_ENTERED", "ENVIRONMENT_READY", "DEPENDENCIES_LOADED", "CONFIG_VALIDATED"):
        return "STARTING"
    return "SUBMITTED"


def last_milestone(names) -> str | None:
    seen = [n for n in names if n in MILESTONES]
    return max(seen, key=MILESTONES.index) if seen else None


class JobState:
    """One job's canonical state; illegal transitions are refused and recorded, never applied."""

    def __init__(self, state: str = "CREATED", detail: str = ""):
        self.state = state if state in STATES else "UNKNOWN"
        self.detail = detail
        self.milestone: str | None = None
        self.refused: list[str] = []

    @property
    def terminal(self) -> bool:
        return self.state in TERMINAL

    def advance(self, new: str, detail: str | None = None) -> bool:
        if new not in STATES:
            self.refused.append(f"{self.state}->{new}: unknown state")
            return False
        if not allowed(self.state, new):
            self.refused.append(f"{self.state}->{new}")
            return False
        self.state = new
        if detail is not None:
            self.detail = detail
        return True

    def note_milestone(self, name: str) -> None:
        if name not in MILESTONES:
            return
        if self.milestone is None or MILESTONES.index(name) > MILESTONES.index(self.milestone):
            self.milestone = name
        #milestones only move live states forward; open outcomes wait for the server
        if self.state in ("SUBMITTING", "SUBMITTED", "STARTING"):
            target = state_for_milestone(self.milestone)
            if allowed(self.state, target):
                self.state = target

    def text(self) -> str:
        base = STATE_TEXT[self.state]
        if self.state in ("STARTING", "RUNNING") and self.milestone:
            base += " — " + MILESTONE_TEXT[self.milestone]
        return base + (f": {self.detail}" if self.detail else "")
