import ast
from pathlib import Path


PROJECT = Path(__file__).resolve().parents[1]
BANNED = ("EXPAND" + "_JEV", "BACK" + "TRACK", "TREE" + "_NAVIGATE", "GRAPH" + "_RESCUE",
          "BARS", "RecoveryFrontier", "HierarchySearch", "TreeNavigation", "GraphExpansion", "V7A")
IMPORT_PARTS = ("methods.v7a", "methods.v8", "hierarchical", "graph_expansion", "recovery_search")


def test_no_executable_navigation_tokens():
    offenders = []
    for path in (PROJECT / "src").rglob("*.py"):
        if path.name == "preflight.py":
            continue
        text = path.read_text()
        offenders.extend((str(path.relative_to(PROJECT)), token) for token in BANNED if token in text)
    assert offenders == []


def test_import_graph_has_no_legacy_navigation_packages():
    imports = []
    for path in (PROJECT / "src").rglob("*.py"):
        tree = ast.parse(path.read_text())
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                imports.extend(alias.name for alias in node.names)
            elif isinstance(node, ast.ImportFrom):
                imports.append(node.module or "")
    assert not [(name, part) for name in imports for part in IMPORT_PARTS if part in name]


def test_only_v9_package_exists_in_active_source():
    top = sorted(p.name for p in (PROJECT / "src").iterdir() if p.is_dir())
    assert top == ["jev_bah"]

