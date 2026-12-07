import ast
from pathlib import Path

SRC = Path(__file__).resolve().parents[1] / "src" / "omnishop"


def _imported_modules(path: Path) -> set[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    modules = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                modules.add(alias.name)
        elif isinstance(node, ast.ImportFrom) and node.module:
            modules.add(node.module)
    return modules


def test_runtime_package_has_zero_business_or_eval_imports():
    forbidden = ("omnishop.agent", "omnishop.retrieval", "omnishop.data", "omnishop.eval", "omnishop.eval_kit")
    for path in sorted((SRC / "runtime").glob("*.py")):
        imports = _imported_modules(path)
        violations = [name for name in sorted(imports) if name.startswith(forbidden)]
        assert not violations, f"{path.name} imported forbidden modules: {violations}"


def test_core_agent_runtime_modules_never_import_eval():
    for path in sorted((SRC / "agent").glob("*.py")):
        imports = _imported_modules(path)
        violations = [name for name in sorted(imports) if name.startswith(("omnishop.eval.", "omnishop.eval_kit")) or name == "omnishop.eval"]
        assert not violations, f"agent/{path.name} must not import eval: {violations}"
