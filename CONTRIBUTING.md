# Contributing to ScratchV

Thanks for your interest! This is an educational compiler project, and
contributions of all kinds — code, docs, bug reports, teaching materials —
are very welcome.

## Quick Start

```bash
git clone https://github.com/ScratchV-Compiler/ScratchV
cd ScratchV
pip install -e .            # install in editable mode
pip install tinyfive        # optional: assembly verification
pytest tests/ -v            # run all tests
```

## Code Style

- **Python version**: 3.8+ compatible (no `|` union syntax in annotations
  unless guarded by `from __future__ import annotations`; no
  `dataclass(slots=True)`). The LLM deployment fixed environment is
  Ubuntu 24.04 / Python 3.12 (see [Linux reproduction contract](docs/llm-deploy-v1.0/LINUX_REPRODUCTION.md)).
- **Type hints**: annotate all public functions and methods.
- **Docstrings**: Google or NumPy style is fine — keep them short but useful.
- **No `__pycache__`**: they're gitignored; just don't commit them.

## Pull Request Process

1. **Open an issue** first to discuss the change you'd like to make.
2. Make your changes on a feature branch (`git checkout -b feat/my-thing`).
3. Add or update tests in `tests/`.
4. Run `pytest tests/` — all tests must pass.
5. Run `make check` if available (lint + test).
6. Open a PR with a clear title and description.

## Adding a New IR Opcode

1. Add the opcode to `scratchv/ir/types.py` → `OpCode` enum.
2. (Optional) Add a builder method in `scratchv/ir/builder.py`.
3. Add a selection handler in `scratchv/backend/instruction_select.py`.
4. Add an LLVM codegen handler in `scratchv/backend/llvm_codegen.py`.
5. Add a test case in `tests/`.
6. Run `pytest` to verify.

## Adding a New Optimization Pass

1. Create `scratchv/optimizer/my_pass.py`.
2. Subclass `OptimizationPass` and define a stable, lowercase, kebab-case
   `name` such as `"constant-folding"`. The manager uses this identifier in
   ordered reports and failure diagnostics.
3. Implement `optimize(program) → int`. It must return a non-negative count
   of transformations made by that invocation, not a lifetime total.
4. Register its factory in `create_optimization_registry()` in
   `scratchv/pass_manager.py`. Registration makes it available to `--passes`;
   adding it to a preset is a separate, explicit scheduling decision.
   See [Topic 04 design](docs/topics/04%20IR优化器/Topic04-PassManager-设计文档.md) for switches and functional passes.
5. Add test cases (positive: should transform; negative: should not).
6. Run `pytest` to verify.

## Documentation

- User-facing docs go in `docs/`.
- Inline code comments are for *why* not *what*.
- The README is the single source of truth for project-wide docs.
- Qwen3 deployment (W1 and later) is delivered and independently reproduced on
  Linux. Use Ubuntu 24.04, Bash, Python 3.12 and Linux tool paths in public guides,
  PR instructions and CI. See [the Linux reproduction contract](docs/llm-deploy-v1.0/LINUX_REPRODUCTION.md).
  Personal development environments are not acceptance evidence; preserve the
  actual platform and commit identity of historical measurements.

## Code of Conduct

Be respectful, assume good faith, and remember that this is a learning project.
Help others level up.
