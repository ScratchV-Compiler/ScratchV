#!/usr/bin/env python3
"""ScratchV CLI: ONNX model → RISC-V assembly / LLVM IR compiler.

Usage:
    scratchv model.onnx -o output.s              # RISC-V assembly
    scratchv model.onnx --backend llvm -o out.ll # LLVM IR
    scratchv model.onnx --verify                 # verify against ONNX Runtime
    scratchv --dsl source.dsl -o output.s
    scratchv model.onnx --optimize all --beautify --peephole-asm --count-instr
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from scratchv.compiler import CompilerConfig, CompilerDriver, CompileResult

# ═══════════════════════════════════════════════════════════════════════════════
# CLI argument parser
# ═══════════════════════════════════════════════════════════════════════════════


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="ScratchV: ONNX model -> RISC-V assembly / LLVM IR",
    )
    # ── Input / output ──────────────────────────────────────────────────
    parser.add_argument("input", nargs="?", help="Input file (.onnx or .dsl)")
    parser.add_argument("-o", "--output", default=None, help="Output file")
    parser.add_argument("--dsl", help="Use DSL parser instead of ONNX")

    # ── Backend ─────────────────────────────────────────────────────────
    parser.add_argument(
        "--backend",
        choices=["riscv", "llvm", "ir", "tensor-c"],
        default="riscv",
        help="Target backend (default: riscv)",
    )

    # ── Optimizations ───────────────────────────────────────────────────
    parser.add_argument(
        "--opt-level",
        "--optimize",
        dest="optimize_level",
        choices=["none", "basic", "all"],
        default="none",
        help="Optimization level (none, basic, all)",
    )
    parser.add_argument(
        "--tensor-workspace-mib", type=int, default=256,
        help="Maximum static workspace for tensor-c (default: 256 MiB)",
    )

    parser.add_argument("--tensor-constant-storage", choices=("inline", "external"), default="inline")
    parser.add_argument("--tensor-function-name", help="Validated Tensor-C entry point")
    parser.add_argument("--tensor-abi-version", type=int, choices=(1, 2), help="Multiple results require 2")

    # ── Register allocation ─────────────────────────────────────────────
    parser.add_argument(
        "--reg-alloc",
        choices=["naive", "greedy", "linear"],
        default="greedy",
        help="Register allocation strategy (default: greedy)",
    )

    # ── Debug ───────────────────────────────────────────────────────────
    parser.add_argument(
        "--dump-ir",
        action="store_true",
        help="Dump IR before and after optimization",
    )
    parser.add_argument(
        "--emit-register-map",
        metavar="PATH",
        help="Write the virtual-to-physical register mapping as JSON",
    )

    parser.add_argument(
        "--passes",
        type=lambda value: (
            tuple(name.strip() for name in value.split(",")) if value.strip() else ()
        ),
        metavar="NAME,...",
        default=None,
        help="Explicit ordered IR pipeline (overrides --opt-level; empty means none)",
    )
    parser.add_argument(
        "--disable-pass",
        action="append",
        default=[],
        metavar="NAME",
        help="Disable every occurrence of a registered IR pass (repeatable)",
    )

    # ── Verification ────────────────────────────────────────────────────
    parser.add_argument(
        "--verify",
        action="store_true",
        help="Verify output against ONNX Runtime / numpy reference",
    )
    parser.add_argument(
        "--rtol", type=float, default=1e-5, help="Relative tolerance for verification"
    )
    parser.add_argument(
        "--atol", type=float, default=1e-8, help="Absolute tolerance for verification"
    )

    # ── Topic module flags ──────────────────────────────────────────────
    parser.add_argument(
        "--log-level",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        default=None,
        help="Enable structured logging at given level",
    )
    parser.add_argument(
        "--verify-ir",
        action="store_true",
        help="Run IR verifier before and after optimization (Topic 21)",
    )
    parser.add_argument(
        "--beautify",
        action="store_true",
        help="Run assembly beautifier on output (Topic 5)",
    )
    parser.add_argument(
        "--peephole-asm",
        action="store_true",
        help="Run assembly-level peephole optimizer (Topic 13)",
    )
    parser.add_argument(
        "--const-merge",
        action="store_true",
        help="Run constant-load merge pass (Topic 14)",
    )
    parser.add_argument(
        "--schedule",
        action="store_true",
        help="Run instruction scheduler (Topic 18)",
    )
    parser.add_argument("--schedule-strict", action="store_true",
                        help="Fail compilation on scheduler verification errors (requires --schedule)")
    parser.add_argument("--schedule-report", action="store_true",
                        help="Print local scheduling model estimates (requires --schedule)")
    parser.add_argument(
        "--count-instr",
        action="store_true",
        help="Print instruction count statistics (Topic 12)",
    )
    parser.add_argument(
        "--dag-isel",
        action="store_true",
        help="Use DAG-based instruction selection (scratchv_dag)",
    )
    parser.add_argument(
        "--extended-isel",
        action="store_true",
        help="Use the extended instruction selector with fp64/sqrt/min/max/abs support",
    )
    parser.add_argument(
        "--target-isa",
        choices=["rv32im", "rv32imf", "rv32imfd"],
        default="rv32im",
        help="RISC-V ISA for extended selection (default: rv32im)",
    )
    parser.add_argument(
        "--target-abi",
        choices=["ilp32", "ilp32f", "ilp32d"],
        default="ilp32",
        help="RISC-V ABI for extended selection (default: ilp32)",
    )

    # ── Cycle estimation ──────────────────────────────────────────────
    parser.add_argument(
        "--cycle-stats",
        action="store_true",
        help="Run 5-stage pipeline cycle estimator with detailed breakdown",
    )
    parser.add_argument(
        "--no-forwarding",
        action="store_true",
        help="Disable forwarding in cycle estimator (default: forwarding on)",
    )
    parser.add_argument(
        "--branch-predictor",
        choices=["always_taken", "always_not_taken", "btb"],
        default="always_not_taken",
        help="Branch predictor mode for cycle estimator (default: always_not_taken)",
    )

    # ── Meta ────────────────────────────────────────────────────────────
    parser.add_argument(
        "--version",
        action="version",
        version="ScratchV 0.3.0",
    )
    return parser


# ═══════════════════════════════════════════════════════════════════════════════
# Config builder
# ═══════════════════════════════════════════════════════════════════════════════


def args_to_config(args: argparse.Namespace) -> CompilerConfig:
    """Translate parsed CLI arguments to a CompilerConfig."""
    return CompilerConfig(
        backend=args.backend,
        optimize_level=args.optimize_level,
        passes=args.passes,
        disabled_passes=tuple(args.disable_pass),
        reg_alloc=args.reg_alloc,
        dump_ir=args.dump_ir,
        verify=args.verify,
        verify_ir=args.verify_ir,
        max_tensor_workspace_bytes=args.tensor_workspace_mib * 1024 * 1024,
        tensor_constant_storage=args.tensor_constant_storage,
        tensor_function_name=args.tensor_function_name,
        tensor_abi_version=args.tensor_abi_version,
        rtol=args.rtol,
        atol=args.atol,
        use_logger=args.log_level is not None,
        log_level=args.log_level or "INFO",
        use_dag_isel=args.dag_isel,
        use_extended_isel=args.extended_isel,
        target_isa=args.target_isa,
        target_abi=args.target_abi,
        beautify_asm=args.beautify,
        peephole_asm=args.peephole_asm,
        const_merge=args.const_merge,
        schedule=args.schedule,
        schedule_strict=args.schedule_strict,
        schedule_report=args.schedule_report,
        count_instr=args.count_instr,
        cycle_stats=args.cycle_stats,
        enable_forwarding=not args.no_forwarding,
        branch_predictor=args.branch_predictor,
    )


# ═══════════════════════════════════════════════════════════════════════════════
# Verification
# ═══════════════════════════════════════════════════════════════════════════════


def run_verification(args: argparse.Namespace, program) -> None:
    """Run verification if requested."""
    from scratchv.verification.verifier import verify_dsl

    input_path = args.input
    use_dsl = args.dsl is not None or (input_path and input_path.endswith(".dsl"))

    if use_dsl:
        with open(input_path or args.dsl) as f:
            source = f.read()

        import re

        import numpy as np

        input_vars: set[str] = set()
        op_pat = (
            r"\b(add|sub|mul|div|relu|gelu|exp|neg|"
            r"matmul|dot|maxpool|softmax)\(([^)]+)"
        )
        for m in re.finditer(op_pat, source):
            args_text = m.group(2)
            for arg in args_text.split(","):
                arg = arg.strip().split(":")[0].strip()
                if arg and not arg[0].isdigit():
                    input_vars.add(arg)
        skip = (
            "add",
            "sub",
            "mul",
            "div",
            "relu",
            "gelu",
            "exp",
            "neg",
            "matmul",
            "dot",
            "maxpool",
            "softmax",
            "return",
            "for",
            "endfor",
        )
        input_vars = {v for v in input_vars if v.lower() not in skip}

        feed_dict = {v: np.random.randn(4).astype(np.float32) for v in input_vars}
        result = verify_dsl(source, feed_dict, rtol=args.rtol, atol=args.atol)
        status = "✓ PASS" if result["success"] else "✗ FAIL"
        err = result["max_error"]
        msg = f"  Verification: {status}  (max error: {err:.6e})"
        print(msg, file=sys.stderr)
    else:
        from scratchv.verification.verifier import verify_onnx_model

        def compiler_fn(inputs):
            from scratchv.frontend.onnx_parser import ONNXParser

            parser = ONNXParser()
            return parser.parse(args.input)

        verify_onnx_model(
            args.input,
            compiler_output_fn=compiler_fn,
            rtol=args.rtol,
            atol=args.atol,
        )


# ═══════════════════════════════════════════════════════════════════════════════
# Main entry point
# ═══════════════════════════════════════════════════════════════════════════════


def main(argv: list[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    if args.input is None and args.dsl is None:
        parser.print_help()
        return 1

    # Build config and driver
    config = args_to_config(args)
    driver = CompilerDriver(config)
    use_dsl = args.dsl is not None or bool(args.input and args.input.endswith(".dsl"))

    # Compile
    try:
        result: CompileResult = driver.compile(
            input_path=args.input or "",
            output_path=args.output,
            dsl_source=args.dsl if hasattr(args, "dsl") else None,
        )
    except Exception as exc:
        if not use_dsl:
            raise
        print(f"internal compiler error: {exc}", file=sys.stderr)
        return 2

    # Report
    if result.ir_dump:
        print(result.ir_dump, file=sys.stderr)

    # Structured IR diagnostics contain snapshots from the failing/warning
    # stage. Render them once; retain compact errors/warnings for API callers.
    ir_messages = {str(issue) for issue in result.ir_diagnostics}
    if result.ir_diagnostics:
        from scratchv.analysis.ir_diagnostics import render_ir_error
        for issue in result.ir_diagnostics:
            print(render_ir_error(issue, stream=sys.stderr), file=sys.stderr)

    if result.success:
        if driver.tensor_artifact is not None and driver.tensor_artifact.constant_storage == "external":
            from scratchv.llm.runtime.weight_bundle import write_weight_bundle
            bundle_path = Path(result.output_path).with_suffix(".weights")
            try:
                write_weight_bundle(driver.tensor_artifact.external_weights,
                                    driver.tensor_artifact.external_initializers, bundle_path)
                Path(result.output_path + ".json").write_text(json.dumps(result.stats["tensor"], indent=2) + "\n")
            except (OSError, ValueError) as exc:
                print(f"Error: failed to package external weights: {exc}", file=sys.stderr)
                return 1
        if args.emit_register_map:
            register_map_path = Path(args.emit_register_map)
            try:
                register_map_path.parent.mkdir(parents=True, exist_ok=True)
                register_map_path.write_text(
                    json.dumps(
                        {
                            "schema_version": 1,
                            "register_map": result.stats.get("register_map", {}),
                        },
                        indent=2,
                    ),
                    encoding="utf-8",
                )
            except OSError as exc:
                print(f"Error: failed to write register map: {exc}", file=sys.stderr)
                return 1

        print(
            f"OK {args.backend.upper()} output written to {result.output_path}",
            file=sys.stderr,
        )
        for w in result.warnings:
            if w not in ir_messages:
                print(f"  note: {w}", file=sys.stderr)
        if result.stats.get("opt_message"):
            print(f"  optimizer: {result.stats['opt_message']}", file=sys.stderr)
        if result.stats.get("cycle_report"):
            print(result.stats["cycle_report"], file=sys.stderr)
        if result.stats.get("schedule", {}).get("report"):
            print(result.stats["schedule"]["report"], file=sys.stderr)
        if result.stats.get("instruction_count"):
            # Render the instruction breakdown table to stderr
            try:
                from scratchv.backend.inst_counter import InstructionStats, render_text
                st = InstructionStats.from_dict(result.stats["instruction_count"])
                print(render_text(st), file=sys.stderr)
            except Exception as e:  # noqa: BLE001
                print(f"  note: failed to render instruction counts: {e}", file=sys.stderr)

        # Verification
        if args.verify:
            run_verification(args, None)

        return 0
    else:
        if result.diagnostics:
            from scratchv.frontend.dsl_errors import render_error

            for diagnostic in result.diagnostics:
                print(
                    render_error(
                        diagnostic,
                        stream=sys.stderr,
                        use_color=None,
                    ),
                    file=sys.stderr,
                )
            if result.diagnostic_limit_reached:
                print(
                    f"note: error limit ({result.diagnostic_limit}) reached; "
                    "further errors suppressed",
                    file=sys.stderr,
                )
        else:
            for err in result.errors:
                if err not in ir_messages:
                    print(f"Error: {err}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
