"""Execution support for compiled ScratchV programs.

Runtime consumes model packages (manifest + ELF + weight bundle) and does not
import the compiler, frontend, IR, optimizer, or codegen.
"""

from .api import Runtime, RuntimeSession
from .backend import (
    BackendError, BackendUnavailableError, ExecutionBackend, K1Backend,
    QemuBackend, available_backends, create_backend, register_backend,
)
from .contract import (
    ModelPackage, TensorSpec, load_model_package, validate_manifest,
)
from .dispatch import KernelDispatchError, TargetCapabilities, select_variant
from .metrics import RuntimeMetrics
from .prefix_cache import (
    PrefixCache, PrefixCacheEntry, PrefixCacheError, PrefixSnapshot,
    cache_fingerprint, load_snapshot, save_snapshot,
)

__all__ = [
    "BackendError", "BackendUnavailableError", "ExecutionBackend", "K1Backend",
    "KernelDispatchError", "ModelPackage", "PrefixCache", "PrefixCacheEntry",
    "PrefixCacheError", "PrefixSnapshot", "QemuBackend", "Runtime",
    "RuntimeMetrics", "RuntimeSession", "TargetCapabilities", "TensorSpec",
    "available_backends", "cache_fingerprint", "create_backend",
    "load_model_package", "load_snapshot", "register_backend", "save_snapshot",
    "select_variant", "validate_manifest",
]
