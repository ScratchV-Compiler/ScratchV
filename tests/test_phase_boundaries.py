"""Guard the package boundaries between development phases.

- Phase 1 core (``scratchv/`` outside ``llm/`` and ``cup/``) must not import the
  phase-1.5 LLM package or the ScratchV Cup package. The only exception is the
  lazy ``tensor-c`` / weight-bundle hook inside ``scratchv/compiler.py`` and
  ``scratchv/main.py``, which must stay function-local.
- Phase-1.5 (``scratchv/llm/``) may only import shared core modules
  ``scratchv.ir`` and ``scratchv.verification`` plus its own package.
- ScratchV Cup (``scratchv/cup/``) must stay self-contained (stdlib only,
  apart from its own package).
"""

from __future__ import annotations

import ast
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PACKAGE = ROOT / "scratchv"
LAZY_HOOK_FILES = {PACKAGE / "compiler.py", PACKAGE / "main.py"}
LLM_ALLOWED_CORE = ("scratchv.ir", "scratchv.verification")


def _module_name(path: Path) -> str:
    rel = path.relative_to(ROOT).with_suffix("")
    parts = list(rel.parts)
    if parts[-1] == "__init__":
        parts = parts[:-1]
    return ".".join(parts)


def _iter_imports(path: Path):
    """Yield (absolute module name, inside_function) for every import node."""
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    module = _module_name(path)

    def resolve(name: str | None, level: int) -> str:
        if level == 0:
            return name or ""
        base = module.split(".")
        if path.name != "__init__.py":
            base = base[:-1]
        if level > 1:
            base = base[: max(0, len(base) - (level - 1))]
        return ".".join([*base, *([name] if name else [])])

    def walk(node, in_function: bool):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)):
            in_function = True
        if isinstance(node, ast.Import):
            for alias in node.names:
                yield alias.name, in_function
        elif isinstance(node, ast.ImportFrom):
            yield resolve(node.module, node.level), in_function
        for child in ast.iter_child_nodes(node):
            yield from walk(child, in_function)

    yield from walk(tree, False)


def _is_under(path: Path, directory: Path) -> bool:
    return directory in path.parents


def _phase_source_files() -> list[Path]:
    return sorted(
        path
        for path in PACKAGE.rglob("*.py")
        if "__pycache__" not in path.parts
    )


def test_core_does_not_import_later_phases():
    violations = []
    for path in _phase_source_files():
        if _is_under(path, PACKAGE / "llm") or _is_under(path, PACKAGE / "cup"):
            continue
        for name, in_function in _iter_imports(path):
            if not name.startswith(("scratchv.llm", "scratchv.cup")):
                continue
            allowed = path in LAZY_HOOK_FILES and in_function
            if not allowed:
                violations.append(f"{path.relative_to(ROOT)}: {name}")
    assert violations == [], "core must stay independent of later phases:\n" + "\n".join(violations)


def test_llm_package_uses_only_shared_core():
    violations = []
    for path in sorted((PACKAGE / "llm").rglob("*.py")):
        if "__pycache__" in path.parts:
            continue
        for name, _ in _iter_imports(path):
            if not name.startswith("scratchv."):
                continue
            if name == "scratchv.llm" or name.startswith("scratchv.llm."):
                continue
            if any(name == prefix or name.startswith(prefix + ".") for prefix in LLM_ALLOWED_CORE):
                continue
            violations.append(f"{path.relative_to(ROOT)}: {name}")
    assert violations == [], "llm package imports outside its boundary:\n" + "\n".join(violations)


def test_cup_package_is_self_contained():
    violations = []
    for path in sorted((PACKAGE / "cup").rglob("*.py")):
        if "__pycache__" in path.parts:
            continue
        for name, _ in _iter_imports(path):
            if not name.startswith("scratchv."):
                continue
            if name == "scratchv.cup" or name.startswith("scratchv.cup."):
                continue
            violations.append(f"{path.relative_to(ROOT)}: {name}")
    assert violations == [], "cup package imports outside its boundary:\n" + "\n".join(violations)
