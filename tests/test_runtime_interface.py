"""Model-package contract, dispatch, backend boundary, and Runtime API tests."""
from __future__ import annotations

import ast
import json
from pathlib import Path
import subprocess

import numpy as np
import pytest

from scratchv.ir.builder import IRBuilder
from scratchv.ir.types import DataType as D, Value
from scratchv.llm.codegen.tensor_c_codegen import TensorCCodegen
from scratchv.llm.builder import external as build_external_module
from scratchv.llm.builder import session as build_session_module
from scratchv.llm.builder.package import build_external_package, build_session_package
from scratchv.llm.runtime.api import Runtime
from scratchv.llm.runtime.backend import (
    BackendUnavailableError, ExecutionBackend, K1Backend, QemuBackend,
    available_backends, create_backend, register_backend,
)
from scratchv.llm.runtime.contract import (
    MANIFEST_SCHEMA_VERSION, RUNTIME_ABI_VERSION, ManifestError, TensorSpec,
    load_model_package, make_session_manifest, validate_manifest, write_manifest,
)
from scratchv.llm.runtime.dispatch import (
    KernelDispatchError, TargetCapabilities, select_variant,
)
from scratchv.llm.runtime.kv_cache import KVCacheLayout
from scratchv.llm.runtime.riscv_tensor import RiscVToolchain
from scratchv.llm.runtime.metrics import RuntimeMetrics
from scratchv.llm.runtime.prefix_cache import (
    PrefixCache, PrefixCacheError, PrefixSnapshot, cache_fingerprint,
)
from scratchv.llm.runtime.riscv_session import QemuSession
from scratchv.llm.runtime.weight_bundle import write_weight_bundle


def _manifest(**changes):
    manifest = {
        "schema_version": MANIFEST_SCHEMA_VERSION,
        "abi_version": RUNTIME_ABI_VERSION,
        "package_kind": "external_forward",
        "model_id": "unit-test",
        "model_hash": "sources",
        "target_isa": "rv64gc",
        "backend_requirements": {"backends": ["qemu"], "cores": 1},
        "entrypoints": {"forward": "scratchv_run"},
        "inputs": [TensorSpec("x", "f32", (1,)).to_dict()],
        "outputs": [TensorSpec("y", "f32", (1,)).to_dict()],
        "weights": {"dir": "weights", "manifest": "weights/manifest.json",
                    "sha256": "a" * 64, "total_bytes": 0, "tensor_count": 0},
        "kv_cache": None,
        "quantization": {"weights": "fp32", "activations": "fp32", "kv": "fp32"},
        "prefill_buckets": [],
        "kernel_variants": [{
            "name": "scalar-fp32", "isa": "rv64gc", "quantization": "fp32",
            "abi_version": RUNTIME_ABI_VERSION, "priority": 0,
            "entrypoints": {"forward": "scratchv_run"},
        }],
        "elf": "model.elf",
        "build_id": "b" * 64,
        "memory_layout": {},
        "execution": {},
    }
    manifest.update(changes)
    return manifest


def _package(tmp_path, manifest=None):
    root = tmp_path / "package"
    (root / "weights").mkdir(parents=True)
    (root / "model.elf").write_bytes(b"placeholder")
    (root / "weights" / "manifest.json").write_text("{}", encoding="utf-8")
    if manifest is None:
        manifest = _manifest()
    write_manifest(root, manifest)
    return root


def test_manifest_roundtrip_and_version_checks(tmp_path):
    root = _package(tmp_path)
    package = load_model_package(root)
    assert package.package_kind == "external_forward"
    assert package.elf_path == root / "model.elf"
    assert package.manifest["kernel_variants"][0]["name"] == "scalar-fp32"

    with pytest.raises(ManifestError, match="schema_version"):
        validate_manifest(_manifest(schema_version=99))
    with pytest.raises(ManifestError, match="abi_version"):
        validate_manifest(_manifest(abi_version=99))
    with pytest.raises(ManifestError, match="stay inside"):
        validate_manifest(_manifest(elf="../outside.elf"))
    with pytest.raises(ManifestError, match="SHA-256"):
        validate_manifest(_manifest(build_id="not-a-hash"))
    with pytest.raises(ManifestError, match="kernel_variants"):
        validate_manifest(_manifest(kernel_variants=[]))


def test_manifest_rejects_duplicate_and_nonfinite_json(tmp_path):
    root = _package(tmp_path)
    path = root / "manifest.json"
    path.write_text('{"schema_version": 1, "schema_version": 1}', encoding="utf-8")
    with pytest.raises(ManifestError, match="Duplicate"):
        load_model_package(path)
    path.write_text('{"x": NaN}', encoding="utf-8")
    with pytest.raises(ManifestError, match="Nonfinite"):
        load_model_package(path)


def test_dispatch_selects_and_falls_back_by_capability():
    manifest = _manifest(kernel_variants=[
        {"name": "scalar-fp32", "isa": "rv64gc", "quantization": "fp32",
         "abi_version": RUNTIME_ABI_VERSION, "priority": 0},
        {"name": "rvv-int8", "isa": "rv64gcv", "quantization": "int8",
         "abi_version": RUNTIME_ABI_VERSION, "priority": 10},
        {"name": "rvv-int8-custom", "isa": "rv64gcv", "quantization": "int8",
         "abi_version": RUNTIME_ABI_VERSION, "priority": 15,
         "required_features": ["dequant-fusion"]},
    ])
    qemu = QemuBackend().capabilities()
    selection = select_variant(manifest, qemu)
    assert selection.variant["name"] == "scalar-fp32"
    assert {row["name"] for row in selection.rejected} == {"rvv-int8", "rvv-int8-custom"}
    advanced = TargetCapabilities(
        backend="qemu", isa=frozenset({"rv64gcv"}), quantization=frozenset({"int8"}),
        abi_versions=frozenset({RUNTIME_ABI_VERSION}),
        features=frozenset({"dequant-fusion"}),
    )
    assert select_variant(manifest, advanced).variant["name"] == "rvv-int8-custom"
    unsupported = TargetCapabilities(
        backend="k1", isa=frozenset({"rv64gc"}), quantization=frozenset({"int8"}),
        abi_versions=frozenset({RUNTIME_ABI_VERSION}),
    )
    with pytest.raises(KernelDispatchError, match="backend"):
        select_variant(manifest, unsupported)
    no_quant = TargetCapabilities(
        backend="qemu", isa=frozenset({"rv64gc", "rv64gcv"}),
        quantization=frozenset({"fp32"}),
        abi_versions=frozenset({RUNTIME_ABI_VERSION}),
    )
    assert select_variant(manifest, no_quant).variant["name"] == "scalar-fp32"


def test_backend_registry_and_reserved_k1():
    assert "qemu" in available_backends() and "k1" in available_backends()
    assert isinstance(create_backend("qemu"), QemuBackend)
    with pytest.raises(BackendUnavailableError):
        K1Backend().open_session(object(), Path("unused"))
    with pytest.raises(ValueError, match="Unsupported"):
        create_backend("missing")
    name = "test-fake"
    try:
        register_backend(name, lambda **options: object())
        assert name in available_backends()
    finally:
        from scratchv.llm.runtime import backend as backend_module
        backend_module._BACKENDS.pop(name, None)


def test_runtime_loads_package_and_dispatches_without_compiler(tmp_path, monkeypatch):
    builder = IRBuilder()
    x = Value("x", shape=(2, 4))
    w = Value("w", shape=(2, 4))
    builder.new_function("main", [x])
    builder.new_block("entry")
    builder.program.global_values.append(w)
    builder.ret(builder.neg(x))
    artifact = TensorCCodegen(
        builder.program, initializers={"w": np.ones((2, 4), np.float32)},
        constant_storage="external",
    ).generate()

    def compile_fixture(command, *, cwd, **kwargs):
        (Path(cwd) / "model.elf").write_text("placeholder", encoding="utf-8")
        return subprocess.CompletedProcess(command, 0, b"", b"")

    monkeypatch.setattr(build_external_module, "_default_run_process", compile_fixture)
    monkeypatch.setattr(build_external_module, "_default_toolchain_versions", lambda *_: {})
    monkeypatch.setattr(
        build_external_module, "validate_external_elf",
        lambda *_: {"sha256": "c" * 64, "bytes": 1, "entry": 0, "segments": []},
    )
    built = build_external_package(
        artifact, tmp_path / "package",
        RiscVToolchain(("unused-cc",), "unused-qemu"),
    )
    executable = built.executable
    manifest_path = built.root / "manifest.json"
    assert manifest_path.is_file()
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest["package_kind"] == "external_forward"
    assert manifest["entrypoints"] == {"forward": artifact.function_name}
    assert manifest["kernel_variants"][0]["name"] == "scalar-fp32"
    assert manifest["weights"]["sha256"] == executable.manifest["sha256"]
    assert manifest["elf"] == "build/model.elf"

    runtime = Runtime.load(built.root, backend="qemu", qemu="mock-qemu")
    assert runtime.package_kind == "external_forward"
    assert runtime.dispatch_report["selected"]["name"] == "scalar-fp32"
    assert runtime.executable.weights[0].numpy_dtype == np.dtype("<f4")
    assert runtime.executable.elf_path == built.root / "build" / "model.elf"

    class FakeBackend(ExecutionBackend):
        name = "fake"

        def capabilities(self):
            return QemuBackend().capabilities()

        def run_forward(self, executable, inputs, run_dir, *, timeout=3600.0,
                        cancelled=None, **options):
            return np.zeros(tuple(executable.output.shape), dtype=np.float32), {
                "passed": True, "fake": True,
            }

        def open_session(self, *args, **kwargs):
            raise AssertionError("unused")

    runtime.backend = FakeBackend()
    output, report = runtime.forward({"x": np.ones((2, 4), np.float32)}, tmp_path / "run")
    assert output.shape == (2, 4) and report["fake"] and report["passed"]
    assert runtime.reports[-1]["operation"] == "forward"
    assert runtime.report()["dispatch"]["selected"]["name"] == "scalar-fp32"
    with pytest.raises(ValueError, match="kv_session"):
        runtime.open_session(tmp_path / "session")


def test_session_manifest_contract():
    cache = KVCacheLayout(1, 1, 2, 8)
    spec = TensorSpec("x", "f32", (1, 1))
    prefill = type("Artifact", (), {
        "function_name": "sv_prefill",
        "inputs": (TensorSpec("input_ids", "i64", (1, 256)),),
        "outputs": (TensorSpec("logits", "f32", (1, 1, 8)),),
    })()
    decode = type("Artifact", (), {
        "function_name": "sv_decode",
        "inputs": (TensorSpec("input_ids", "i64", (1, 1)),),
        "outputs": (TensorSpec("logits", "f32", (1, 1, 8)),),
    })()
    weight_manifest = {"sha256": "d" * 64, "total_bytes": 0, "tensors": []}
    evidence = {"sha256": "e" * 64, "cores": 1, "prefill_length": 256}
    manifest = make_session_manifest(
        prefill, decode, cache, weight_manifest, {"regions": {}}, evidence, 1,
    )
    assert manifest["package_kind"] == "kv_session"
    assert manifest["prefill_buckets"] == [256]
    assert manifest["entrypoints"] == {"prefill": "sv_prefill", "decode": "sv_decode"}
    assert manifest["kv_cache"]["capacity"] == 256
    validate_manifest(manifest)


def test_runtime_package_has_no_compiler_imports():
    root = Path(__file__).resolve().parent.parent
    compiler_prefixes = ("scratchv.llm.codegen", "scratchv.frontend", "scratchv.optimizer",
                         "scratchv.ir", "scratchv.backend")
    violations = []

    def visit(path, node, in_function):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)):
            in_function = True
        names = []
        if isinstance(node, ast.Import):
            names = [alias.name for alias in node.names]
        elif isinstance(node, ast.ImportFrom) and node.level == 0:
            names = [node.module or ""]
        for name in names:
            if any(name == prefix or name.startswith(prefix + ".") for prefix in compiler_prefixes):
                violations.append(f"{path.name}: {name}")
            if name == "scratchv.llm.builder" or name.startswith("scratchv.llm.builder."):
                if not in_function:
                    violations.append(f"{path.name}: module-level build import {name}")
        for child in ast.iter_child_nodes(node):
            visit(path, child, in_function)

    for path in sorted((root / "scratchv" / "llm" / "runtime").glob("*.py")):
        visit(path, ast.parse(path.read_text(encoding="utf-8"), filename=str(path)), False)
    assert violations == []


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


def test_session_package_roundtrip_and_runtime_load(tmp_path, monkeypatch):
    layout = KVCacheLayout(1, 1, 2, 8)
    prefill = _kv_artifact("prefill", layout)
    decode = _kv_artifact("decode", layout)

    def compile_fixture(command, *, cwd, **kwargs):
        (Path(cwd) / "model.elf").write_text("placeholder", encoding="utf-8")
        return subprocess.CompletedProcess(command, 0, b"", b"")

    monkeypatch.setattr(build_session_module, "_default_run_process", compile_fixture)
    monkeypatch.setattr(build_session_module, "_default_toolchain_versions", lambda *_: {})
    monkeypatch.setattr(
        build_session_module, "validate_external_elf",
        lambda *_: {"sha256": "f" * 64, "bytes": 1, "entry": 0, "segments": []},
    )
    built = build_session_package(
        prefill, decode, layout, tmp_path / "session-package",
        RiscVToolchain(("unused-cc",), "mock-qemu"),
    )
    assert built.manifest["package_kind"] == "kv_session"
    assert built.manifest["weights"]["dir"] == "build/weights"
    runtime = Runtime.load(built.root, backend="qemu", qemu="mock-qemu")
    assert runtime.package_kind == "kv_session"
    assert runtime.executable.cache_layout.capacity == 256
    assert runtime.dispatch_report["selected"]["name"] == "scalar-fp32"
    wrapped = Runtime.from_executable(runtime.executable, backend="qemu", qemu="mock-qemu")
    assert wrapped.package_kind == "kv_session"
    assert wrapped.dispatch_report["selected"]["name"] == "scalar-fp32"


@pytest.fixture
def session_runtime(tmp_path, monkeypatch):
    layout = KVCacheLayout(1, 1, 2, 8)
    prefill = _kv_artifact("prefill", layout)
    decode = _kv_artifact("decode", layout)

    def compile_fixture(command, *, cwd, **kwargs):
        (Path(cwd) / "model.elf").write_text("placeholder", encoding="utf-8")
        return subprocess.CompletedProcess(command, 0, b"", b"")

    monkeypatch.setattr(build_session_module, "_default_run_process", compile_fixture)
    monkeypatch.setattr(build_session_module, "_default_toolchain_versions", lambda *_: {})
    monkeypatch.setattr(
        build_session_module, "validate_external_elf",
        lambda *_: {"sha256": "f" * 64, "bytes": 1, "entry": 0, "segments": []},
    )
    built = build_session_package(
        prefill, decode, layout, tmp_path / "session-package",
        RiscVToolchain(("unused-cc",), "mock-qemu"),
    )
    runtime = Runtime.load(built.root, backend="qemu", qemu="mock-qemu")
    backend = FakeKvBackend()
    runtime.backend = backend
    return runtime, backend, built


def test_prefix_snapshot_encoding_and_corruption():
    logits = np.arange(8, dtype=np.float32).reshape(1, 1, 8)
    snapshot = PrefixSnapshot((1, 2, 3), 3, logits, bytes(range(64)), "a" * 64)
    restored = PrefixSnapshot.decode(snapshot.encode())
    assert restored.tokens == (1, 2, 3) and restored.valid_length == 3
    assert restored.fingerprint == "a" * 64
    np.testing.assert_array_equal(restored.logits, logits)
    assert restored.kv_bytes == bytes(range(64))
    corrupted = bytearray(snapshot.encode())
    corrupted[-1] ^= 0x01
    with pytest.raises(PrefixCacheError, match="checksum"):
        PrefixSnapshot.decode(bytes(corrupted))
    with pytest.raises(PrefixCacheError, match="valid_length"):
        PrefixSnapshot((), 0, logits, b"x", "a" * 64)


def test_prefix_cache_identity_lookup_and_eviction():
    logits = np.ones((1, 1, 8), dtype=np.float32)
    cache = PrefixCache(max_entries=2, max_bytes=1024 * 1024)
    fp = "c" * 64
    other = "d" * 64
    entry = cache.put(PrefixSnapshot((1, 2, 3), 3, logits, b"kv-one", fp))
    assert entry.nbytes == 6 + logits.nbytes + 24
    hit = cache.lookup((1, 2, 3, 4, 5), fingerprint=fp, expected_kv_bytes=6)
    assert hit is not None and hit.tokens == (1, 2, 3)
    assert cache.lookup((9,), fingerprint=fp, expected_kv_bytes=6) is None
    assert cache.lookup((1, 2, 3), fingerprint=other, expected_kv_bytes=6) is None
    assert cache.lookup((1, 2, 3), fingerprint=fp, expected_kv_bytes=6) is not None
    cache.put(PrefixSnapshot((4, 5), 2, logits, b"kv-two", fp))
    cache.put(PrefixSnapshot((6, 7), 2, logits, b"kv-tri", fp))
    assert cache.stats["evictions"] == 1
    assert cache.lookup((1, 2, 3), fingerprint=fp) is None
    report = cache.report()
    assert report["entries"] == 2 and report["hits"] == 2
    assert cache.lookup((4, 5), fingerprint=fp, expected_kv_bytes=999) is None
    cache.clear()
    assert cache.report()["entries"] == 0


def test_runtime_prefix_cache_hit_suffix_and_fingerprint(session_runtime, tmp_path):
    runtime, backend, built = session_runtime
    cache = PrefixCache()
    session, cold_logits, cold_report = runtime.prefill_session(
        [1, 2, 3], tmp_path / "cold", cache=cache,
    )
    assert cold_report["status"] == "miss" and cold_report["stored"] is True
    assert cache.report()["entries"] == 1
    session.close()

    hit_session, hit_logits, hit_report = runtime.prefill_session(
        [1, 2, 3], tmp_path / "hit", cache=cache,
    )
    assert hit_report["status"] == "hit"
    assert hit_report["matched_tokens"] == 3
    assert hit_report["prefill_tokens_saved"] == 3
    assert backend.sessions[-1].restore["valid_length"] == 3
    np.testing.assert_array_equal(hit_logits, cold_logits)
    assert backend.sessions[-1].calls == [("start", 3)]
    hit_session.close()

    suffix_session, suffix_logits, suffix_report = runtime.prefill_session(
        [1, 2, 3, 4, 5], tmp_path / "suffix", cache=cache,
    )
    assert suffix_report["status"] == "hit"
    assert suffix_report["matched_tokens"] == 3
    assert suffix_report["suffix_tokens"] == 2
    assert backend.sessions[-1].calls == [("start", 3), ("decode", 4), ("decode", 5)]
    assert tuple(suffix_logits.shape) == (1, 1, 8)
    suffix_session.close()

    fingerprint = cache_fingerprint(runtime.manifest)
    altered = PrefixCache()
    altered.put(PrefixSnapshot((1, 2, 3), 3, cold_logits, b"x" * 8,
                               "0" * 64))
    assert altered.lookup((1, 2, 3), fingerprint=fingerprint) is None
    assert cache.stats["hits"] >= 2 and cache.stats["prefill_tokens_saved"] == 6


def test_runtime_prefix_cache_fallback_after_restore_failure(session_runtime, tmp_path):
    runtime, backend, built = session_runtime
    cache = PrefixCache()
    session, cold_logits, cold_report = runtime.prefill_session(
        [1, 2], tmp_path / "seed", cache=cache,
    )
    session.close()
    backend.fail_restore = True
    fallback_session, logits, report = runtime.prefill_session(
        [1, 2], tmp_path / "restore", cache=cache,
    )
    assert report["status"] == "fallback"
    assert "bad snapshot restore" in report["fallback_reason"]
    assert cache.stats["fallbacks"] == 1
    assert Path(fallback_session.session.run_dir).name.endswith("-fallback")
    assert report["enabled"] is True
    assert tuple(logits.shape) == (1, 1, 8)
    fallback_session.close()


def test_runtime_metrics_can_be_disabled_and_summarize(session_runtime, tmp_path):
    runtime, backend, built = session_runtime
    session, logits, _ = runtime.prefill_session([1, 2, 3], tmp_path / "metrics")
    session.decode(4)
    session.close()
    summary = runtime.report()["metrics"]
    assert summary["enabled"] is True
    assert set(summary["stages"]) == {
        "session.start", "session.prefill", "prefill_session",
        "session.decode", "session.close",
    }
    assert summary["total_wall_s"] == pytest.approx(
        sum(stage["total_wall_s"] for stage in summary["stages"].values())
    )
    assert summary["bytes"]["output_bytes"] >= int(logits.nbytes)
    assert summary["metadata"]["package_kind"] == "kv_session"

    disabled = Runtime.load(built.root, backend="qemu", qemu="mock-qemu", metrics=False)
    disabled.backend = FakeKvBackend()
    session = disabled.open_session(tmp_path / "disabled", timeout=5)
    session.start()
    logits_disabled = session.prefill([1, 2, 3])
    session.close()
    assert disabled.report()["metrics"]["records"] == 0
    assert disabled.report()["metrics"]["stages"] == {}
    assert tuple(logits_disabled.shape) == (1, 1, 8)


def test_qemu_session_restore_validation_and_snapshot_export(tmp_path, monkeypatch):
    layout = KVCacheLayout(1, 1, 2, 8)
    executable = type("Executable", (), {
        "cache_layout": layout,
        "cores": 1,
        "evidence": {"identity": "a" * 64, "prefill_length": 256},
        "layout": {"cache_bases": [0x80000000, 0x80001000]},
    })()
    with pytest.raises(ValueError, match="valid_length"):
        QemuSession(executable, tmp_path / "bad-len", restore={
            "valid_length": 0, "kv_bytes": b"x" * layout.bank_bytes,
        })
    with pytest.raises(ValueError, match="snapshot size"):
        QemuSession(executable, tmp_path / "bad-size", restore={
            "valid_length": 1, "kv_bytes": b"x",
        })
    session = QemuSession(executable, tmp_path / "run", restore={
        "valid_length": 2, "kv_bytes": b"x" * layout.bank_bytes,
    })
    assert session._initial_valid_length == 2
    assert len(session._restore_kv_bytes) == layout.bank_bytes

    session.state = "READY"
    session.valid_length = 3
    session.bank = 0
    session.run_dir.mkdir()
    commands = []
    session.qmp = type("QMP", (), {
        "deadline": None,
        "command": lambda self, name, *args: commands.append(name) or "",
        "close": lambda self: None,
    })()
    monkeypatch.setattr(session, "_dump", lambda address, size, name: b"\0" * size)
    data = session.export_kv_snapshot()
    assert len(data) == layout.bank_bytes
    assert commands == ["stop", "cont"]


class FakeKvSession:
    def __init__(self, executable, run_dir, *, restore=None):
        self.executable = executable
        self.run_dir = Path(run_dir)
        self.restore = restore
        self.fail_start = False
        self.cache_layout = executable.cache_layout
        self.state = "NEW"
        self.valid_length = 0
        self.bank = 0
        self.calls = []
        self.kv = b""
        self.logits = None
        self.report = {"requests": [], "passed": False}
        self.runs = self.report["requests"]

    def start(self):
        if self.state != "NEW":
            raise RuntimeError("session already started")
        self.run_dir.mkdir(parents=True, exist_ok=False)
        if self.fail_start:
            self.state = "FAULT"
            raise RuntimeError("bad snapshot restore")
        if self.restore is not None:
            self.valid_length = self.restore["valid_length"]
            self.kv = bytes(self.restore["kv_bytes"])
        else:
            self.valid_length = 0
            self.kv = bytes(self.cache_layout.bank_bytes)
        self.state = "READY"
        self.calls.append(("start", self.valid_length))
        return self

    def _logits(self, seed):
        array = np.full((1, 1, self.cache_layout.vocab_size), float(seed % 97), np.float32)
        self.logits = array
        return array.copy()

    def prefill(self, prompt_ids):
        if self.state != "READY" or self.valid_length:
            raise RuntimeError("prefill requires a fresh session")
        tokens = tuple(int(token) for token in prompt_ids)
        self.valid_length = len(tokens)
        self.calls.append(("prefill", tokens))
        self.kv = bytes((sum(tokens) + i) % 256 for i in range(self.cache_layout.bank_bytes))
        return self._logits(sum(tokens))

    def decode(self, token_id):
        if self.state != "READY" or not 1 <= self.valid_length < self.cache_layout.capacity:
            raise RuntimeError("decode requires a nonempty cache")
        token = int(token_id)
        self.valid_length += 1
        self.calls.append(("decode", token))
        self.kv = bytes((self.kv[i] + token) % 256 for i in range(len(self.kv)))
        return self._logits(self.valid_length * 100 + token)

    def export_kv_snapshot(self):
        if self.state != "READY" or not self.valid_length:
            raise RuntimeError("cannot snapshot an empty cache")
        return bytes(self.kv)

    def reset(self):
        self.valid_length = 0
        self.kv = bytes(self.cache_layout.bank_bytes)

    def close(self):
        self.state = "CLOSED"

    def __enter__(self):
        return self.start()

    def __exit__(self, kind, exc, traceback):
        self.close()


class FakeKvBackend(ExecutionBackend):
    name = "fake-kv"

    def __init__(self):
        self.sessions = []
        self.fail_restore = False

    def capabilities(self):
        return QemuBackend().capabilities()

    def run_forward(self, *args, **kwargs):
        raise AssertionError("unused")

    def open_session(self, executable, run_dir, *, timeout=3600.0,
                     cancelled=None, deadline=None, restore=None):
        session = FakeKvSession(executable, run_dir, restore=restore)
        if restore is not None and self.fail_restore:
            self.fail_restore = False
            session.fail_start = True
        self.sessions.append(session)
        return session


def test_runtime_forward_adapter_delegates_through_runtime(tmp_path, monkeypatch):
    from scratchv.llm.runtime import qemu_generation
    from scratchv.llm.runtime.api import Runtime
    from scratchv.llm.runtime.llm_inputs import prepare_inputs

    executable = type("Executable", (), {
        "toolchain": RiscVToolchain(("unused",), "mock-qemu"),
        "evidence": {"qemu_workspace_layout": "none"},
        "inputs": (TensorSpec("input_ids", "i64", (1, 256)),
                   TensorSpec("attention_mask", "f32", (1, 1, 256, 256))),
        "output": TensorSpec("logits", "f32", (1, 256, 8)),
    })()
    calls = []

    class FakeRuntime:
        def forward(self, feed, step_dir, *, timeout, cancelled=None, **options):
            calls.append((feed, Path(step_dir), timeout, cancelled))
            return np.zeros((1, 256, 8), np.float32), {"passed": True, "fake": True}

    monkeypatch.setattr(Runtime, "from_executable", lambda *a, **kw: FakeRuntime())
    adapter = qemu_generation.RuntimeForward(executable, tmp_path / "steps", timeout=12)
    prepared = prepare_inputs([1], pad_token_id=0, vocab_size=8)
    output = adapter(prepared)
    assert tuple(output.shape) == (1, 256, 8)
    assert len(calls) == 1 and calls[0][1].name == "step-0000"
    assert adapter.runs[0]["fake"] is True and adapter.runs[0]["step"] == 0
