"""Startup-time kernel variant dispatch from the model package contract."""
from __future__ import annotations

from dataclasses import dataclass


class KernelDispatchError(ValueError):
    """No declared kernel variant can run on the selected backend."""


@dataclass(frozen=True)
class TargetCapabilities:
    backend: str
    isa: frozenset[str]
    quantization: frozenset[str]
    abi_versions: frozenset[int]
    features: frozenset[str] = frozenset()

    @classmethod
    def from_mapping(cls, capabilities: dict) -> "TargetCapabilities":
        if not isinstance(capabilities, dict):
            raise ValueError("Backend capabilities must be a mapping")
        backend = capabilities.get("backend")
        if not isinstance(backend, str) or not backend:
            raise ValueError("Backend capabilities require a backend name")

        def values(name, *, convert=str):
            raw = capabilities.get(name, ())
            if isinstance(raw, (str, int)):
                raw = (raw,)
            return frozenset(convert(item) for item in raw)

        return cls(
            backend=backend,
            isa=values("isa"),
            quantization=values("quantization"),
            abi_versions=values("abi_versions", convert=int),
            features=values("features"),
        )


@dataclass(frozen=True)
class VariantSelection:
    variant: dict
    rejected: tuple[dict, ...]
    capabilities: TargetCapabilities

    def to_report(self) -> dict:
        return {
            "selected": dict(self.variant),
            "rejected": [dict(row) for row in self.rejected],
            "backend": self.capabilities.backend,
            "isa": sorted(self.capabilities.isa),
            "quantization": sorted(self.capabilities.quantization),
            "abi_versions": sorted(self.capabilities.abi_versions),
            "features": sorted(self.capabilities.features),
        }


def _variant_requirements(variant: dict) -> tuple[str, str, int, frozenset[str]]:
    name = variant.get("name")
    isa = variant.get("isa")
    quantization = variant.get("quantization")
    abi_version = variant.get("abi_version")
    priority = variant.get("priority", 0)
    features = variant.get("required_features", ())
    if not isinstance(name, str) or not name:
        raise KernelDispatchError("Kernel variant requires a nonempty name")
    if not isinstance(isa, str) or not isa:
        raise KernelDispatchError(f"Kernel variant {name!r} requires an isa")
    if not isinstance(quantization, str) or not quantization:
        raise KernelDispatchError(f"Kernel variant {name!r} requires a quantization")
    if type(abi_version) is not int:
        raise KernelDispatchError(f"Kernel variant {name!r} requires an integer abi_version")
    if type(priority) is not int:
        raise KernelDispatchError(f"Kernel variant {name!r} priority must be an integer")
    if isinstance(features, str):
        features = (features,)
    if not isinstance(features, (list, tuple)) or any(not isinstance(item, str) for item in features):
        raise KernelDispatchError(f"Kernel variant {name!r} required_features must be strings")
    return isa, quantization, abi_version, frozenset(features)


def select_variant(manifest: dict, capabilities: dict | TargetCapabilities) -> VariantSelection:
    """Choose one declared variant for a backend; never check inside Decode steps."""
    if isinstance(capabilities, dict):
        selected_capabilities = TargetCapabilities.from_mapping(capabilities)
    elif isinstance(capabilities, TargetCapabilities):
        selected_capabilities = capabilities
    else:
        raise TypeError("capabilities must be a mapping or TargetCapabilities")
    requirements = manifest.get("backend_requirements", {})
    allowed_backends = requirements.get("backends", ())
    if allowed_backends and selected_capabilities.backend not in allowed_backends:
        raise KernelDispatchError(
            f"Model package requires backend {sorted(allowed_backends)!r}, "
            f"got {selected_capabilities.backend!r}"
        )
    variants = manifest.get("kernel_variants", ())
    if not isinstance(variants, (list, tuple)) or not variants:
        raise KernelDispatchError("Manifest has no kernel_variants")
    candidates, rejected = [], []
    for variant in variants:
        try:
            isa, quantization, abi_version, features = _variant_requirements(variant)
        except KernelDispatchError as exc:
            rejected.append({"name": variant.get("name", "<invalid>"), "reason": str(exc)})
            continue
        name = variant["name"]
        if isa not in selected_capabilities.isa:
            rejected.append({"name": name, "reason": f"isa {isa!r} unavailable"})
        elif quantization not in selected_capabilities.quantization:
            rejected.append({"name": name, "reason": f"quantization {quantization!r} unavailable"})
        elif abi_version not in selected_capabilities.abi_versions:
            rejected.append({"name": name, "reason": f"abi_version {abi_version} unavailable"})
        elif not features <= selected_capabilities.features:
            missing = sorted(features - selected_capabilities.features)
            rejected.append({"name": name, "reason": f"missing features {missing!r}"})
        else:
            candidates.append(variant)
    if not candidates:
        reasons = "; ".join(f"{row['name']}: {row['reason']}" for row in rejected)
        raise KernelDispatchError(f"No compatible kernel variant: {reasons or 'none declared'}")
    candidates.sort(key=lambda variant: (-variant.get("priority", 0), variant["name"]))
    return VariantSelection(candidates[0], tuple(rejected), selected_capabilities)
