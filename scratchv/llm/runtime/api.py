"""Model-package runtime API.

Runtime consumes a model package directory (manifest + ELF + weight bundle).
It never parses ONNX, builds C, invokes a compiler, or imports codegen.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import json
from pathlib import Path
import time

import numpy as np

from .backend import (
    ExecutionBackend, QemuBackend, create_backend, resolve_qemu,
)
from .contract import (
    ManifestError, ModelPackage, TensorSpec, load_model_package,
    load_weight_specs,
)
from .dispatch import VariantSelection, select_variant
from .kv_cache import prepare_prefill
from .metrics import RuntimeMetrics
from .prefix_cache import PrefixCache, PrefixSnapshot, cache_fingerprint


def _placeholder_toolchain(qemu: str):
    # Runtime only needs the execution backend path; compiler discovery/build
    # belongs to the build stage and is intentionally absent from this API.
    from .riscv_tensor import RiscVToolchain

    return RiscVToolchain(("",), qemu)


def _load_executable(package: ModelPackage, qemu: str):
    manifest = package.manifest
    weights, weight_manifest = load_weight_specs(package)
    evidence = manifest["execution"]
    layout = manifest["memory_layout"]
    kind = manifest["package_kind"]
    cores = int(evidence.get("cores", manifest["backend_requirements"].get("cores", 1)))
    toolchain = _placeholder_toolchain(qemu)
    if kind == "external_forward":
        from .riscv_external import ExternalExecutable, validate_lm_head_policy

        inputs = tuple(TensorSpec.from_value(row) for row in manifest["inputs"])
        outputs = tuple(TensorSpec.from_value(row) for row in manifest["outputs"])
        if len(outputs) != 1:
            raise ManifestError("external_forward manifest must contain exactly one output")
        validate_lm_head_policy(evidence.get("lm_head_policy", "original"))
        return ExternalExecutable(
            package.elf_path, package.weights_dir, weight_manifest, layout,
            inputs, outputs[0], weights, toolchain, evidence, cores,
        )
    from .kv_cache import KVCacheLayout
    from .riscv_session import SessionExecutable

    cache_layout = KVCacheLayout(**manifest["kv_cache"])
    return SessionExecutable(
        package.elf_path, package.weights_dir, weight_manifest, weights, layout,
        cache_layout, toolchain, evidence, cores,
    )


def _unique_fallback_dir(run_dir: Path) -> Path:
    base = run_dir.with_name(run_dir.name + "-fallback")
    candidate = base
    index = 1
    while candidate.exists():
        candidate = run_dir.with_name(f"{run_dir.name}-fallback-{index}")
        index += 1
    return candidate


def _metrics_metadata(package: ModelPackage, executable, backend_name: str) -> dict:
    manifest = package.manifest
    regions = manifest["memory_layout"].get("regions", {})
    cache = getattr(executable, "cache_layout", None)
    return {
        "package_kind": package.package_kind,
        "backend": backend_name,
        "model_id": manifest["model_id"],
        "build_id": manifest["build_id"],
        "weights_bytes": manifest["weights"]["total_bytes"],
        "workspace_bytes": regions.get("workspace", {}).get("nbytes"),
        "ram_bytes": manifest["memory_layout"].get("ram_bytes"),
        "kv_bank_bytes": getattr(cache, "bank_bytes", None) if cache is not None else None,
        "prefix_cache": manifest.get("kv_cache") is not None,
    }


@dataclass
class Runtime:
    """Loaded model package bound to one execution backend."""

    package: ModelPackage
    executable: object
    backend: ExecutionBackend
    dispatch: VariantSelection
    metrics: RuntimeMetrics = field(default_factory=RuntimeMetrics)
    reports: list[dict] = field(default_factory=list)

    @property
    def manifest(self) -> dict:
        return self.package.manifest

    @property
    def package_kind(self) -> str:
        return self.package.package_kind

    @property
    def dispatch_report(self) -> dict:
        return self.dispatch.to_report()

    @classmethod
    def load(cls, package_path, *, backend: str = "qemu", qemu=None,
             metrics=True, **backend_options) -> "Runtime":
        package = load_model_package(package_path)
        backend_object = create_backend(backend, **backend_options)
        if isinstance(backend_object, QemuBackend):
            qemu_path = resolve_qemu(qemu)
            backend_object.qemu = qemu_path
        else:
            qemu_path = str(qemu or "qemu-system-riscv64")
        dispatch = select_variant(package.manifest, backend_object.capabilities())
        executable = _load_executable(package, qemu_path)
        if isinstance(metrics, RuntimeMetrics):
            metrics_object = metrics
        else:
            metrics_object = RuntimeMetrics(
                enabled=bool(metrics),
                metadata=_metrics_metadata(package, executable, backend_object.name),
            )
        return cls(package, executable, backend_object, dispatch, metrics_object)

    @classmethod
    def from_executable(cls, executable, *, backend: str = "qemu", qemu=None,
                        metrics=True, **backend_options) -> "Runtime":
        """Wrap a legacy executable object in the Runtime API.

        This keeps legacy executable.json/reuse callers on the same backend and
        reporting path while new builds use self-contained model packages.
        """
        kind = "kv_session" if getattr(executable, "cache_layout", None) is not None else "external_forward"
        evidence = dict(getattr(executable, "evidence", {}) or {})
        weight_manifest = dict(getattr(executable, "manifest", {}) or {})
        layout = dict(getattr(executable, "layout", {}) or {})
        build_id = evidence.get("sha256") or evidence.get("identity")
        if not isinstance(build_id, str) or len(build_id) != 64:
            build_id = hashlib.sha256(
                json.dumps({"elf": str(getattr(executable, "elf_path", "")),
                            "weights": weight_manifest.get("sha256", "")}, sort_keys=True).encode()
            ).hexdigest()
        model_hash = evidence.get("identity") or build_id
        cache = getattr(executable, "cache_layout", None)
        cache_dict = cache.to_dict() if cache is not None else None
        prefill_buckets = [int(getattr(executable, "prefill_length", 256))] if cache is not None else []
        entrypoints = ({"prefill": "legacy_prefill", "decode": "legacy_decode"}
                       if kind == "kv_session" else {"forward": "legacy_forward"})
        manifest = {
            "schema_version": 1, "abi_version": 1, "package_kind": kind,
            "model_id": "legacy-executable", "model_hash": model_hash, "build_id": build_id,
            "target_isa": "rv64gc", "backend_requirements": {"backends": ["qemu"]},
            "entrypoints": entrypoints, "inputs": [] if kind == "external_forward" else {"prefill": [], "decode": []},
            "outputs": [] if kind == "external_forward" else {"prefill": [], "decode": []},
            "weights": {"dir": "weights", "manifest": "weights/manifest.json",
                        "sha256": weight_manifest.get("sha256", "0" * 64),
                        "total_bytes": int(weight_manifest.get("total_bytes", 0)), "tensor_count": 0},
            "kv_cache": cache_dict,
            "quantization": {"weights": "fp32", "activations": "fp32", "kv": "fp32"},
            "prefill_buckets": prefill_buckets,
            "kernel_variants": [{
                "name": "scalar-fp32", "isa": "rv64gc", "quantization": "fp32",
                "abi_version": 1, "priority": 0, "entrypoints": entrypoints,
            }],
            "elf": "model.elf", "memory_layout": layout, "execution": evidence,
        }
        package = ModelPackage(Path(getattr(executable, "elf_path", ".")).parent, manifest)
        backend_object = create_backend(backend, **backend_options)
        if isinstance(backend_object, QemuBackend):
            qemu_path = resolve_qemu(qemu or getattr(getattr(executable, "toolchain", None), "qemu", None))
            backend_object.qemu = qemu_path
        dispatch = select_variant(manifest, backend_object.capabilities())
        if isinstance(metrics, RuntimeMetrics):
            metrics_object = metrics
        else:
            metrics_object = RuntimeMetrics(
                enabled=bool(metrics),
                metadata=_metrics_metadata(package, executable, backend_object.name),
            )
        return cls(package, executable, backend_object, dispatch, metrics_object)

    def forward(self, inputs, run_dir, *, timeout: float = 3600.0, cancelled=None, **options):
        if self.package_kind != "external_forward":
            raise ValueError("forward() requires an external_forward model package")
        started = time.perf_counter()
        try:
            output, report = self.backend.run_forward(
                self.executable, inputs, run_dir, timeout=timeout,
                cancelled=cancelled, **options,
            )
        except BaseException as exc:
            wall = time.perf_counter() - started
            self.metrics.record("forward", wall, passed=False, error=type(exc).__name__)
            row = {
                "operation": "forward",
                "passed": False,
                "wall_s": wall,
                "error": f"{type(exc).__name__}: {exc}",
                "dispatch": self.dispatch_report,
            }
            self.reports.append(row)
            raise
        wall = time.perf_counter() - started
        output_bytes = int(output.nbytes)
        self.metrics.record("forward", wall, passed=bool(report.get("passed")),
                            output_bytes=output_bytes,
                            variant=self.dispatch.variant["name"])
        row = {
            "operation": "forward",
            "passed": bool(report.get("passed")),
            "wall_s": wall,
            "dispatch": self.dispatch_report,
            "backend_report": report,
        }
        self.reports.append(row)
        return output, report

    def open_session(self, run_dir, *, timeout: float = 3600.0, cancelled=None,
                     deadline=None, restore=None):
        if self.package_kind != "kv_session":
            raise ValueError("open_session() requires a kv_session model package")
        session = self.backend.open_session(
            self.executable, run_dir, timeout=timeout, cancelled=cancelled,
            deadline=deadline, restore=restore,
        )
        row = {
            "operation": "open_session",
            "run_dir": str(run_dir),
            "dispatch": self.dispatch_report,
            "restore": restore is not None,
        }
        self.reports.append(row)
        return RuntimeSession(self, session)

    def prefill_session(self, prompt_ids, run_dir, *, cache: PrefixCache | None = None,
                        timeout: float = 3600.0, cancelled=None, deadline=None):
        """Open a session with prompt Prefill, optionally using/updating a prefix cache.

        Returns ``(started_session, logits, cache_report)``. A cache hit restores
        the exact cached prefix and applies any prompt suffix with Decode steps;
        invalid or mismatched snapshots fall back to a cold Prefill.
        """
        if self.package_kind != "kv_session":
            raise ValueError("prefill_session() requires a kv_session model package")
        started = time.perf_counter()
        cache_report = {"enabled": cache is not None, "status": "disabled"}
        feed = prepare_prefill(prompt_ids, self.executable.cache_layout,
                               prefill_length=self.executable.prefill_length)
        length = int(feed["logit_index"][0]) + 1
        tokens = tuple(int(token) for token in feed["input_ids"][0, :length].tolist())
        fingerprint = cache_fingerprint(self.manifest)
        if cache is not None:
            entry = cache.lookup(tokens, fingerprint=fingerprint,
                                 expected_kv_bytes=self.executable.cache_layout.bank_bytes)
            if entry is not None:
                session = None
                try:
                    session = self.open_session(
                        run_dir, timeout=timeout, cancelled=cancelled, deadline=deadline,
                        restore={"valid_length": entry.valid_length,
                                 "kv_bytes": entry.kv_bytes},
                    )
                    session.start()
                    logits = entry.logits.copy()
                    for token in tokens[len(entry.tokens):]:
                        logits = session.decode(token)
                    saved = len(entry.tokens)
                    cache.record_saved_tokens(saved)
                    cache_report = {
                        "enabled": True,
                        "status": "hit",
                        "matched_tokens": saved,
                        "prefill_tokens_saved": saved,
                        "suffix_tokens": len(tokens) - saved,
                        "fingerprint": fingerprint,
                    }
                    self.metrics.record(
                        "prefill_session", time.perf_counter() - started,
                        status="hit", tokens=len(tokens), saved_tokens=saved,
                        output_bytes=int(logits.nbytes),
                    )
                    return session, logits, cache_report
                except BaseException as exc:
                    if session is not None:
                        try:
                            session.close()
                        except BaseException:
                            pass
                    cache.record_fallback()
                    reason = f"{type(exc).__name__}: {exc}"
                    cache_report = {
                        "enabled": True,
                        "status": "fallback",
                        "fallback_reason": reason,
                        "fingerprint": fingerprint,
                    }
                    if Path(run_dir).exists():
                        run_dir = _unique_fallback_dir(Path(run_dir))
        session = self.open_session(run_dir, timeout=timeout, cancelled=cancelled,
                                    deadline=deadline)
        try:
            session.start()
            logits = session.prefill(prompt_ids)
        except BaseException:
            try:
                session.close()
            except BaseException:
                pass
            self.metrics.record("prefill_session", time.perf_counter() - started,
                                status="failed", tokens=len(tokens))
            raise
        if cache is not None and cache_report["status"] != "fallback":
            try:
                kv_bytes = session.session.export_kv_snapshot()
                snapshot = PrefixSnapshot(tokens, len(tokens), logits, kv_bytes, fingerprint)
                cache.put(snapshot)
                cache_report.update(status="miss", stored=True, fingerprint=fingerprint)
            except BaseException as exc:
                cache_report.update(status="miss", stored=False,
                                    snapshot_error=f"{type(exc).__name__}: {exc}")
        self.metrics.record(
            "prefill_session", time.perf_counter() - started,
            status=cache_report.get("status", "miss"),
            tokens=len(tokens), saved_tokens=cache_report.get("prefill_tokens_saved", 0),
            output_bytes=int(logits.nbytes),
        )
        return session, logits, cache_report

    def report(self) -> dict:
        return {
            "schema": "scratchv.runtime-report.v1",
            "package_kind": self.package_kind,
            "backend": self.dispatch_report["backend"],
            "dispatch": self.dispatch_report,
            "runs": list(self.reports),
            "metrics": self.metrics.summary(),
        }


class RuntimeSession:
    """Runtime-facing session wrapper for a resident KV guest."""

    def __init__(self, runtime: Runtime, session):
        self.runtime = runtime
        self.session = session
        self._started = False

    @property
    def report(self):
        return self.session.report

    @property
    def runs(self):
        return self.session.runs

    def _call(self, stage, fn, **fields):
        started = time.perf_counter()
        try:
            result = fn()
        except BaseException as exc:
            self.runtime.metrics.record(stage, time.perf_counter() - started,
                                        passed=False, error=type(exc).__name__, **fields)
            raise
        metrics_fields = dict(fields, passed=True)
        if isinstance(result, np.ndarray):
            metrics_fields["output_bytes"] = int(result.nbytes)
        self.runtime.metrics.record(stage, time.perf_counter() - started, **metrics_fields)
        return result

    def start(self):
        if not self._started:
            if hasattr(self.session, "start"):
                self._call("session.start", self.session.start)
            else:
                self._call("session.enter", self.session.__enter__)
            self._started = True
        return self

    def reset(self):
        return self._call("session.reset", self.session.reset)

    def prefill(self, prompt_ids):
        tokens = len(prompt_ids) if hasattr(prompt_ids, "__len__") else None
        return self._call("session.prefill", lambda: self.session.prefill(prompt_ids),
                          tokens=tokens)

    def decode(self, token_id):
        return self._call("session.decode", lambda: self.session.decode(token_id),
                          token=token_id if isinstance(token_id, int) else None)

    def dump_cache(self, layer=None):
        return self._call("session.dump_cache", lambda: self.session.dump_cache(layer),
                          layer=layer)

    def close(self):
        try:
            return self.session.close()
        finally:
            self.runtime.metrics.record("session.close", 0.0)

    def __enter__(self):
        if getattr(self.session, "state", None) != "READY":
            self.start()
        return self

    def __exit__(self, kind, exc, traceback):
        return self.session.__exit__(kind, exc, traceback)

    def __getattr__(self, name):
        return getattr(self.session, name)
