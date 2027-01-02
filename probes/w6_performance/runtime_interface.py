#!/usr/bin/env python3
"""Benchmark the decoupled Runtime API on a tiny real QEMU KV session.

This is a benchmark, not a correctness gate: instead of hard thresholds it
records cold/snapshot-hit/suffix timings, cache saved tokens and runtime metrics
on the tiny synthetic KV graph. Real model acceptance remains in the W1-W6
gates.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

import numpy as np

from scratchv.ir.builder import IRBuilder
from scratchv.ir.types import DataType as D, Value
from scratchv.llm.builder.package import build_session_package
from scratchv.llm.codegen.tensor_c_codegen import TensorCCodegen
from scratchv.llm.runtime import PrefixCache, Runtime
from scratchv.llm.runtime.kv_cache import KVCacheLayout
from scratchv.llm.runtime.riscv_tensor import discover_toolchain


def _kv_artifact(mode, layout):
    builder = IRBuilder()
    decode = mode == "decode"
    inputs = [
        Value("input_ids", D.INT64, shape=(1, 1 if decode else 256)),
        Value("attention_mask", shape=(1, 1, 1 if decode else 256, 256)),
        Value("position_ids" if decode else "logit_index", D.INT64,
              shape=(1, 1) if decode else (1,)),
    ]
    if decode:
        inputs += [Value("past." + name, shape=layout.shape) for name in layout.cache_names]
    function = builder.new_function(mode, inputs)
    builder.new_block("entry")
    logits = Value("constant_logits", shape=(1, 1, 8))
    initializers = {"constant_logits": np.arange(8, dtype=np.float32).reshape(1, 1, 8)}
    builder.program.global_values.append(logits)
    outputs = [logits]
    if decode:
        for source in inputs[3:]:
            outputs.append(builder.add(source, builder.make_const(1.0)))
    else:
        for index, name in enumerate(layout.cache_names):
            value = Value(name + ".initial", shape=layout.shape)
            builder.program.global_values.append(value)
            initializers[value.name] = np.full(layout.shape, index + 1, np.float32)
            outputs.append(value)
    function.returns = [Value("logits", shape=(1, 1, 8)),
                        *[Value(name, shape=layout.shape) for name in layout.cache_names]]
    builder.ret_many(outputs)
    return TensorCCodegen(
        builder.program, initializers, constant_storage="external",
        function_name="sv_" + mode + "_v2", kernel_calls=True,
    ).generate()


def _timed_prefill(runtime, cache, tokens, run_dir, timeout):
    started = time.perf_counter()
    session, logits, info = runtime.prefill_session(
        tokens, run_dir, cache=cache, timeout=timeout,
    )
    elapsed = time.perf_counter() - started
    try:
        return elapsed, info, logits
    finally:
        session.close()


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("output/runtime-benchmark"))
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--timeout", type=float, default=120.0)
    args = parser.parse_args(argv)
    if not 1 <= args.repeats <= 5:
        parser.error("--repeats must be in [1,5]")
    if not np.isfinite(args.timeout) or args.timeout <= 0:
        parser.error("--timeout must be positive and finite")
    out = args.output_dir.resolve()
    if out.exists() and any(out.iterdir()):
        parser.error("--output-dir must be absent or empty")
    out.mkdir(parents=True, exist_ok=True)
    tools = discover_toolchain()
    layout = KVCacheLayout(1, 1, 2, 8)
    build_started = time.perf_counter()
    built = build_session_package(
        _kv_artifact("prefill", layout), _kv_artifact("decode", layout),
        layout, out / "package", tools, cores=1, timeout=args.timeout * 2,
    )
    build_s = time.perf_counter() - build_started
    load_started = time.perf_counter()
    runtime = Runtime.load(built.root, backend="qemu", qemu=tools.qemu)
    load_s = time.perf_counter() - load_started
    prompt = [1, 2, 3]
    suffix_prompt = [1, 2, 3, 4, 5]
    cache = PrefixCache()
    cold_runs, hit_runs, suffix_runs = [], [], []
    seed_report = None
    seeded = False
    for index in range(args.repeats):
        elapsed, info, _ = _timed_prefill(
            runtime, None, prompt, out / f"cold-{index}", args.timeout,
        )
        cold_runs.append({"seconds": elapsed, "cache": info})
        if not seeded:
            elapsed, info, _ = _timed_prefill(
                runtime, cache, prompt, out / "seed", args.timeout,
            )
            seed_report = info
            seeded = True
        elapsed, info, _ = _timed_prefill(
            runtime, cache, prompt, out / f"hit-{index}", args.timeout,
        )
        hit_runs.append({"seconds": elapsed, "cache": info})
        elapsed, info, _ = _timed_prefill(
            runtime, cache, suffix_prompt, out / f"suffix-{index}", args.timeout,
        )
        suffix_runs.append({"seconds": elapsed, "cache": info})
    report = {
        "schema": "scratchv.runtime-benchmark.v1",
        "scope": "tiny 1-layer KV session, real QEMU; not full-model acceptance",
        "config": {
            "layout": layout.to_dict(),
            "repeats": args.repeats,
            "timeout": args.timeout,
            "toolchain": {
                "cc": list(tools.cc),
                "qemu": tools.qemu,
            },
        },
        "build_seconds": build_s,
        "load_seconds": load_s,
        "seed": seed_report,
        "cold": cold_runs,
        "hit": hit_runs,
        "suffix": suffix_runs,
        "cache": cache.report(),
        "runtime_report": runtime.report(),
    }
    (out / "report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    lines = [
        "# Runtime interface benchmark", "",
        f"- tiny layout: {layout.to_dict()}",
        f"- build: {build_s:.3f} s",
        f"- load: {load_s:.3f} s",
        f"- cold Prefill median: {sorted(row['seconds'] for row in cold_runs)[len(cold_runs)//2]:.4f} s",
        f"- hit median: {sorted(row['seconds'] for row in hit_runs)[len(hit_runs)//2]:.4f} s",
        f"- suffix median: {sorted(row['seconds'] for row in suffix_runs)[len(suffix_runs)//2]:.4f} s",
        f"- cache: {cache.report()}",
        "", "This is a tiny synthetic graph benchmark; it is not a full-model performance claim.", "",
    ]
    (out / "report.md").write_text("\n".join(lines), encoding="utf-8")
    print(out / "report.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
