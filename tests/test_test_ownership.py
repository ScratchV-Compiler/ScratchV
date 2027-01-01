"""Keep the test ownership manifest in sync with the tests directory."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[1]


def _load_scope():
    spec = importlib.util.spec_from_file_location("ci_scope", ROOT / "scripts/ci_scope.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


SCOPE = _load_scope()
MANIFEST = json.loads((ROOT / "scripts/test_scopes.json").read_text(encoding="utf-8"))
TEST_FILES = sorted(
    str(path.relative_to(ROOT))
    for path in (ROOT / "tests").rglob("test_*.py")
    if "__pycache__" not in path.parts
)


def _matches(rel: str, phase: str) -> bool:
    return any(SCOPE.matches_path(rel, pattern) for pattern in MANIFEST[phase])


def test_manifest_patterns_have_matches():
    for phase, patterns in MANIFEST.items():
        for pattern in patterns:
            assert any(SCOPE.matches_path(rel, pattern) for rel in TEST_FILES), (phase, pattern)


def test_all_llm_deploy_directory_tests_are_in_llm_manifest():
    for rel in TEST_FILES:
        if rel.startswith("tests/llm-deploy/"):
            assert _matches(rel, "llm"), rel


def test_every_test_importing_llm_or_probes_is_classified():
    missing = []
    for rel in TEST_FILES:
        path = ROOT / rel
        if not path.name.startswith("test_"):
            continue
        try:
            text = path.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            continue
        if re.search(r"scratchv\.llm|probes\.w[1-6]", text) and not _matches(rel, "llm"):
            missing.append(rel)
    assert missing == [], "LLM tests must be added to scripts/test_scopes.json: " + ", ".join(missing)
