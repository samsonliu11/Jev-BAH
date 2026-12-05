from __future__ import annotations

import sys
from pathlib import Path

VERSION = "1.0.0rc5"
TITLE = "Jev-BAH"
PAPER = "Jev-BAH: Budget-Aware Hybrid Retrieval for Cost-Efficient Agent Skill Selection"
AUTHOR = "Samson Liu"
AFFILIATION = "University of Alberta"
ORCID = "0009-0004-8868-022X"
FROZEN_ALGORITHM_RELEASE = "V9.8.2 (source state 5551ee2fd48ec59088cd5014e938916fa7413a2b4b219d363f36ee35bee0bc06)"
PAPER_MODEL = "jev-1.14.0"

RELEASE_ROOT = Path(__file__).resolve().parents[1]
RESEARCH_CORE = RELEASE_ROOT / "research_core"
DATA_DIR = RELEASE_ROOT / "data"


def ensure_core_on_path() -> None:
    """Make the frozen research package importable."""
    src = str(RESEARCH_CORE / "src")
    if src not in sys.path:
        sys.path.insert(0, src)
