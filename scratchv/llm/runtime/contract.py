"""Runtime-side model package contract.

This module deliberately has no dependency on the compiler, frontend, IR,
optimizer, or Tensor-C codegen. Builders may call the manifest helpers here,
but the runtime only needs the manifest, ELF, and weight bundle.
"""
from __future__ import annotations

from dataclasses import dataclass
import enum
import hashlib
import json
import math
import os
from pathlib import Path
import re
import stat

import numpy as np


MANIFEST_SCHEMA_VERSION = 1
RUNTIME_ABI_VERSION = 1
MAX_MANIFEST_BYTES = 16 * 1024 * 1024
_HEX64 = re.compile(r"[0-9a-f]{64}\Z")
PACKAGE_KINDS = ("external_forward", "kv_session")


class ManifestError(ValueError):
    """A model package manifest violates the runtime contract."""


class RuntimeDataType(enum.Enum):
    FLOAT32 = "f32"
    INT32 = "i32"
    FLOAT64 = "f64"
    INT64 = "i64"


_DTYPE_INFO = {
    RuntimeDataType.FLOAT32: np.dtype("<f4"),
    RuntimeDataType.INT32: np.dtype("<i4"),
    RuntimeDataType.FLOAT64: np.dtype("<f8"),
    RuntimeDataType.INT64: np.dtype("<i8"),
}


def _coerce_dtype(value) -> RuntimeDataType:
    if isinstance(value, RuntimeDataType):
        return value
    raw = getattr(value, "value", value)
    if not isinstance(raw, str):
        raise ManifestError(f"Unsupported tensor dtype: {value!r}")
    try:
        return RuntimeDataType(raw)
    except ValueError as exc:
        raise ManifestError(f"Unsupported tensor dtype: {value!r}") from exc


def _validate_name(value, label: str) -> str:
    if not isinstance(value, str) or not value or len(value) > 65536 or "\0" in value:
        raise ManifestError(f"{label} must be a nonempty string without NUL")
    return value


def _validate_shape(value, label: str) -> tuple[int, ...]:
    if not isinstance(value, (list, tuple)) or len(value) > 16:
        raise ManifestError(f"{label} must be a sequence of at most 16 dimensions")
    dimensions = []
    for dim in value:
        if type(dim) is not int or dim < 0 or dim > (1 << 31) - 1:
            raise ManifestError(f"{label} dimensions must be nonnegative integers")
        dimensions.append(dim)
    if math.prod(dimensions) > (1 << 31) - 1:
        raise ManifestError(f"{label} exceeds the static tensor element limit")
    return tuple(dimensions)


@dataclass(frozen=True)
class TensorSpec:
    """Compiler-independent tensor descriptor used by the runtime.

    It intentionally mirrors the small interface consumed by weight bundles and
    QEMU runners: name, dtype, shape, numpy_dtype and nbytes.
    """

    name: str
    dtype: RuntimeDataType | str
    shape: tuple[int, ...]

    def __post_init__(self):
        object.__setattr__(self, "name", _validate_name(self.name, "Tensor name"))
        object.__setattr__(self, "dtype", _coerce_dtype(self.dtype))
        object.__setattr__(self, "shape", _validate_shape(self.shape, f"Shape of {self.name!r}"))

    @property
    def numpy_dtype(self):
        return _DTYPE_INFO[self.dtype]

    @property
    def size(self) -> int:
        return math.prod(self.shape)

    @property
    def nbytes(self) -> int:
        return self.size * self.numpy_dtype.itemsize

    def to_dict(self) -> dict:
        return {"name": self.name, "dtype": self.dtype.value, "shape": list(self.shape)}

    @classmethod
    def from_value(cls, value) -> "TensorSpec":
        if isinstance(value, cls):
            return value
        if isinstance(value, dict):
            if set(value) != {"name", "dtype", "shape"}:
                raise ManifestError("Tensor descriptor must contain name, dtype and shape")
            return cls(value["name"], value["dtype"], value["shape"])
        try:
            return cls(value.name, getattr(value.dtype, "value", value.dtype),
                       tuple(value.shape))
        except AttributeError as exc:
            raise ManifestError("Invalid tensor descriptor") from exc


def describe_tensor(spec) -> dict:
    return TensorSpec.from_value(spec).to_dict()


def _sha256_json(value) -> str:
    payload = json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _sources_digest(evidence: dict) -> str:
    sources = evidence.get("sources")
    if isinstance(sources, dict) and sources:
        return _sha256_json(sources)
    return evidence.get("sha256") or evidence.get("identity") or ""


def _build_id(evidence: dict, layout: dict) -> str:
    value = evidence.get("sha256") or evidence.get("identity")
    if isinstance(value, str) and _HEX64.fullmatch(value):
        return value
    return _sha256_json({"evidence": evidence, "layout": layout})


def _weights_block(weight_manifest: dict, directory: str = "weights") -> dict:
    return {
        "dir": directory,
        "manifest": f"{directory}/manifest.json",
        "sha256": weight_manifest["sha256"],
        "total_bytes": weight_manifest["total_bytes"],
        "tensor_count": len(weight_manifest["tensors"]),
    }


def _default_variants(entrypoints: dict) -> list[dict]:
    return [{
        "name": "scalar-fp32",
        "isa": "rv64gc",
        "quantization": "fp32",
        "abi_version": RUNTIME_ABI_VERSION,
        "priority": 0,
        "entrypoints": dict(entrypoints),
    }]


def make_external_manifest(artifact, weight_manifest: dict, layout: dict, evidence: dict,
                           cores: int, *, elf: str = "model.elf",
                           weights_dir: str = "weights",
                           model_id: str = "scratchv-tensor-c") -> dict:
    """Create the runtime manifest for an external-weight forward artifact."""
    entrypoints = {"forward": artifact.function_name}
    inputs = [describe_tensor(spec) for spec in artifact.inputs]
    outputs = [describe_tensor(artifact.output)]
    manifest = {
        "schema_version": MANIFEST_SCHEMA_VERSION,
        "abi_version": RUNTIME_ABI_VERSION,
        "package_kind": "external_forward",
        "model_id": model_id,
        "model_hash": _sources_digest(evidence),
        "target_isa": "rv64gc",
        "backend_requirements": {
            "backends": ["qemu"],
            "machine": "virt",
            "cores": int(cores),
        },
        "entrypoints": entrypoints,
        "inputs": inputs,
        "outputs": outputs,
        "weights": _weights_block(weight_manifest, weights_dir),
        "kv_cache": None,
        "quantization": {"weights": "fp32", "activations": "fp32", "kv": "fp32"},
        "prefill_buckets": [],
        "kernel_variants": _default_variants(entrypoints),
        "elf": elf,
        "build_id": _build_id(evidence, layout),
        "memory_layout": layout,
        "execution": evidence,
    }
    validate_manifest(manifest)
    return manifest


def make_session_manifest(prefill, decode, cache_layout, weight_manifest: dict,
                          layout: dict, evidence: dict, cores: int, *,
                          elf: str = "model.elf", weights_dir: str = "weights",
                          model_id: str = "scratchv-tensor-c") -> dict:
    """Create the runtime manifest for a resident Prefill/Decode KV artifact."""
    entrypoints = {"prefill": prefill.function_name, "decode": decode.function_name}
    manifest = {
        "schema_version": MANIFEST_SCHEMA_VERSION,
        "abi_version": RUNTIME_ABI_VERSION,
        "package_kind": "kv_session",
        "model_id": model_id,
        "model_hash": _sources_digest(evidence),
        "target_isa": "rv64gc",
        "backend_requirements": {
            "backends": ["qemu"],
            "machine": "virt",
            "cores": int(cores),
        },
        "entrypoints": entrypoints,
        "inputs": {
            "prefill": [describe_tensor(spec) for spec in prefill.inputs],
            "decode": [describe_tensor(spec) for spec in decode.inputs],
        },
        "outputs": {
            "prefill": [describe_tensor(spec) for spec in prefill.outputs],
            "decode": [describe_tensor(spec) for spec in decode.outputs],
        },
        "weights": _weights_block(weight_manifest, weights_dir),
        "kv_cache": cache_layout.to_dict(),
        "quantization": {"weights": "fp32", "activations": "fp32", "kv": "fp32"},
        "prefill_buckets": [int(evidence.get("prefill_length", 256))],
        "kernel_variants": _default_variants(entrypoints),
        "elf": elf,
        "build_id": _build_id(evidence, layout),
        "memory_layout": layout,
        "execution": evidence,
    }
    validate_manifest(manifest)
    return manifest


def _require_mapping(value, label: str) -> dict:
    if not isinstance(value, dict):
        raise ManifestError(f"{label} must be a JSON object")
    return value


def _require_list(value, label: str) -> list:
    if not isinstance(value, list):
        raise ManifestError(f"{label} must be a JSON array")
    return value


def _require_relative_path(value, label: str) -> str:
    if not isinstance(value, str) or not value or "\0" in value:
        raise ManifestError(f"{label} must be a relative path string")
    path = Path(value)
    if path.is_absolute() or ".." in path.parts:
        raise ManifestError(f"{label} must stay inside the model package")
    return value


def _require_hex64(value, label: str) -> str:
    if not isinstance(value, str) or not _HEX64.fullmatch(value):
        raise ManifestError(f"{label} must be a 64-character lowercase SHA-256 hex string")
    return value


def validate_manifest(manifest: dict) -> dict:
    """Validate a package manifest and return it unchanged."""
    manifest = _require_mapping(manifest, "manifest")
    if manifest.get("schema_version") != MANIFEST_SCHEMA_VERSION:
        raise ManifestError("Unsupported manifest schema_version")
    if manifest.get("abi_version") != RUNTIME_ABI_VERSION:
        raise ManifestError("Unsupported runtime abi_version")
    kind = manifest.get("package_kind")
    if kind not in PACKAGE_KINDS:
        raise ManifestError(f"Unsupported package_kind: {kind!r}")
    _validate_name(manifest.get("model_id"), "model_id")
    if not isinstance(manifest.get("model_hash"), str):
        raise ManifestError("model_hash must be a string")
    _validate_name(manifest.get("target_isa"), "target_isa")
    requirements = _require_mapping(manifest.get("backend_requirements"), "backend_requirements")
    backends = _require_list(requirements.get("backends"), "backend_requirements.backends")
    if not backends or any(not isinstance(name, str) or not name for name in backends):
        raise ManifestError("backend_requirements.backends must list backend names")
    entrypoints = _require_mapping(manifest.get("entrypoints"), "entrypoints")
    expected_entries = {"forward"} if kind == "external_forward" else {"prefill", "decode"}
    if set(entrypoints) != expected_entries:
        raise ManifestError(f"entrypoints must be exactly {sorted(expected_entries)}")
    for name, entry in entrypoints.items():
        _validate_name(entry, f"entrypoints.{name}")
    if kind == "external_forward":
        inputs = _require_list(manifest.get("inputs"), "inputs")
        outputs = _require_list(manifest.get("outputs"), "outputs")
        for index, row in enumerate(inputs):
            TensorSpec.from_value(row)
        for index, row in enumerate(outputs):
            TensorSpec.from_value(row)
        if "kv_cache" not in manifest or manifest["kv_cache"] is not None:
            raise ManifestError("external_forward requires kv_cache=null")
    else:
        inputs = _require_mapping(manifest.get("inputs"), "inputs")
        outputs = _require_mapping(manifest.get("outputs"), "outputs")
        if set(inputs) != {"prefill", "decode"} or set(outputs) != {"prefill", "decode"}:
            raise ManifestError("kv_session inputs/outputs must contain prefill and decode")
        for side in ("prefill", "decode"):
            for row in _require_list(inputs[side], f"inputs.{side}"):
                TensorSpec.from_value(row)
            for row in _require_list(outputs[side], f"outputs.{side}"):
                TensorSpec.from_value(row)
        kv = _require_mapping(manifest.get("kv_cache"), "kv_cache")
        for key in ("layers", "kv_heads", "head_dim", "vocab_size", "capacity"):
            if not isinstance(kv.get(key), int) or isinstance(kv.get(key), bool) or kv[key] <= 0:
                raise ManifestError(f"kv_cache.{key} must be a positive integer")
    weights = _require_mapping(manifest.get("weights"), "weights")
    _require_relative_path(weights.get("dir"), "weights.dir")
    _require_relative_path(weights.get("manifest"), "weights.manifest")
    _require_hex64(weights.get("sha256"), "weights.sha256")
    total_bytes = weights.get("total_bytes")
    if type(total_bytes) is not int or total_bytes < 0:
        raise ManifestError("weights.total_bytes must be a nonnegative integer")
    quantization = _require_mapping(manifest.get("quantization"), "quantization")
    if set(quantization) != {"weights", "activations", "kv"}:
        raise ManifestError("quantization must contain weights, activations and kv")
    if any(not isinstance(value, str) or not value for value in quantization.values()):
        raise ManifestError("quantization values must be nonempty strings")
    buckets = _require_list(manifest.get("prefill_buckets"), "prefill_buckets")
    if any(type(value) is not int or value <= 0 for value in buckets):
        raise ManifestError("prefill_buckets must contain positive integers")
    if kind == "kv_session" and not buckets:
        raise ManifestError("kv_session requires at least one prefill bucket")
    variants = _require_list(manifest.get("kernel_variants"), "kernel_variants")
    if not variants:
        raise ManifestError("kernel_variants must not be empty")
    for variant in variants:
        variant = _require_mapping(variant, "kernel_variants entry")
        _validate_name(variant.get("name"), "kernel_variants[].name")
        _validate_name(variant.get("isa"), "kernel_variants[].isa")
        _validate_name(variant.get("quantization"), "kernel_variants[].quantization")
        if variant.get("abi_version") != RUNTIME_ABI_VERSION:
            raise ManifestError("kernel variant abi_version mismatch")
        priority = variant.get("priority", 0)
        if type(priority) is not int:
            raise ManifestError("kernel variant priority must be an integer")
    _require_relative_path(manifest.get("elf"), "elf")
    _require_hex64(manifest.get("build_id"), "build_id")
    _require_mapping(manifest.get("memory_layout"), "memory_layout")
    _require_mapping(manifest.get("execution"), "execution")
    return manifest


def write_manifest(directory: Path, manifest: dict) -> Path:
    """Validate and publish a package manifest atomically in one directory."""
    validate_manifest(manifest)
    directory = Path(directory).resolve()
    if not directory.is_dir():
        raise ManifestError(f"Package directory does not exist: {directory}")
    payload = (json.dumps(manifest, indent=2, ensure_ascii=True) + "\n").encode("utf-8")
    if len(payload) > MAX_MANIFEST_BYTES:
        raise ManifestError("Manifest exceeds size limit")
    target = directory / "manifest.json"
    pending = directory / "manifest.pending.json"
    with pending.open("wb") as stream:
        stream.write(payload)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(pending, target)
    return target


def _unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ManifestError(f"Duplicate manifest key: {key!r}")
        result[key] = value
    return result


def _reject_constant(value):
    raise ManifestError(f"Nonfinite manifest value: {value}")


@dataclass(frozen=True)
class ModelPackage:
    root: Path
    manifest: dict

    @property
    def package_kind(self) -> str:
        return self.manifest["package_kind"]

    @property
    def elf_path(self) -> Path:
        return self.root / self.manifest["elf"]

    @property
    def weights_dir(self) -> Path:
        return self.root / self.manifest["weights"]["dir"]

    @property
    def weights_manifest_path(self) -> Path:
        return self.root / self.manifest["weights"]["manifest"]


def load_model_package(path) -> ModelPackage:
    """Load and validate a model package directory or its manifest.json."""
    path = Path(path)
    if path.is_dir():
        root = path.resolve()
        manifest_path = root / "manifest.json"
    else:
        manifest_path = path.resolve()
        root = manifest_path.parent
    _stat = manifest_path.stat()
    if not stat.S_ISREG(_stat.st_mode):
        raise ManifestError("Manifest must be a regular file")
    if _stat.st_size > MAX_MANIFEST_BYTES:
        raise ManifestError("Manifest exceeds size limit")
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"),
                              object_pairs_hook=_unique_object,
                              parse_constant=_reject_constant)
    except ManifestError:
        raise
    except (OSError, UnicodeError, ValueError, RecursionError) as exc:
        raise ManifestError(f"Cannot read manifest: {exc}") from exc
    validate_manifest(manifest)
    package = ModelPackage(root, manifest)
    for label, target in (("elf", package.elf_path),
                          ("weights.dir", package.weights_dir),
                          ("weights.manifest", package.weights_manifest_path)):
        try:
            target.relative_to(root)
        except ValueError as exc:
            raise ManifestError(f"{label} escapes the package root") from exc
        if not target.exists():
            raise ManifestError(f"Model package is missing {target.relative_to(root)}")
    return package


def load_weight_specs(package: ModelPackage) -> tuple:
    """Return compiler-independent weight descriptors from the package bundle."""
    from .weight_bundle import validate_weight_bundle
    manifest = validate_weight_bundle(package.weights_dir)
    if manifest["sha256"] != package.manifest["weights"]["sha256"]:
        raise ManifestError("Weight bundle hash differs from the model manifest")
    if manifest["total_bytes"] != package.manifest["weights"]["total_bytes"]:
        raise ManifestError("Weight bundle size differs from the model manifest")
    return tuple(TensorSpec(tensor["name"], tensor["dtype"], tuple(tensor["shape"]))
                 for tensor in manifest["tensors"]), manifest
