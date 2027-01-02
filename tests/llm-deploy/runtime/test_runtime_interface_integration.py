"""Real compiler + QEMU integration for Runtime, prefix snapshots and fallback.

Run with the pinned QEMU/Zig environment:
    python -m pytest --confcutdir=tests/llm-deploy/runtime tests/llm-deploy/runtime -q
"""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pytest

from scratchv.ir.builder import IRBuilder
from scratchv.ir.types import DataType as D, Value
from scratchv.llm.builder.package import build_session_package
from scratchv.llm.codegen.tensor_c_codegen import TensorCCodegen
from scratchv.llm.runtime.contract import load_model_package
from scratchv.llm.runtime.kv_cache import KVCacheLayout
from scratchv.llm.runtime.prefix_cache import PrefixCache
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


def _tools():
    try:
        return discover_toolchain()
    except FileNotFoundError as exc:
        if os.environ.get("SCRATCHV_REQUIRE_RUNTIME_QEMU") == "1":
            raise
        pytest.skip(f"RISC-V runtime tools unavailable: {exc}")


def test_real_qemu_runtime_package_and_prefix_cache(tmp_path):
    from scratchv.llm.runtime import Runtime

    tools = _tools()
    layout = KVCacheLayout(1, 1, 2, 8)
    built = build_session_package(
        _kv_artifact("prefill", layout), _kv_artifact("decode", layout),
        layout, tmp_path / "package", tools, cores=1, timeout=300,
    )
    package = load_model_package(built.root)
    assert package.package_kind == "kv_session"
    runtime = Runtime.load(built.root, backend="qemu", qemu=tools.qemu)
    assert runtime.dispatch_report["selected"]["name"] == "scalar-fp32"
    cache = PrefixCache()

    sessions = []
    try:
        cold, cold_logits, cold_info = runtime.prefill_session(
            [1, 2, 3], tmp_path / "cold", cache=cache, timeout=120,
        )
        sessions.append(cold)
        assert cold_info["status"] == "miss" and cold_info["stored"] is True
        assert cold.report["io_transport"] == "shared-memory"
        expected = np.arange(8, dtype=np.float32).reshape(1, 1, 8)
        np.testing.assert_array_equal(cold_logits, expected)

        hit, hit_logits, hit_info = runtime.prefill_session(
            [1, 2, 3], tmp_path / "hit", cache=cache, timeout=120,
        )
        sessions.append(hit)
        assert hit_info["status"] == "hit"
        assert hit_info["matched_tokens"] == 3
        assert hit_info["prefill_tokens_saved"] == 3
        np.testing.assert_array_equal(hit_logits, cold_logits)

        suffix, suffix_logits, suffix_info = runtime.prefill_session(
            [1, 2, 3, 4, 5], tmp_path / "suffix", cache=cache, timeout=120,
        )
        sessions.append(suffix)
        assert suffix_info["status"] == "hit"
        assert suffix_info["matched_tokens"] == 3
        assert suffix_info["suffix_tokens"] == 2
        assert suffix.valid_length == 5
        assert tuple(suffix_logits.shape) == (1, 1, 8)
        assert suffix.report["requests"][-1]["io_transport"] == "shared-memory"

        reference, _, _ = runtime.prefill_session(
            [1, 2, 3], tmp_path / "reference", cache=None, timeout=120,
        )
        sessions.append(reference)
        reference.decode(4)
        reference.decode(5)
        assert reference.valid_length == 5
        restored_cache = suffix.dump_cache()
        reference_cache = reference.dump_cache()
        for restored, expected_cache in zip(restored_cache, reference_cache):
            np.testing.assert_array_equal(restored, expected_cache)

    finally:
        for session in sessions:
            try:
                session.close()
            except Exception:
                pass
