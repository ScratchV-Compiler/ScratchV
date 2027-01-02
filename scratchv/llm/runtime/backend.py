"""Execution backend boundary for runtime model packages.

QEMU is the only implemented backend in phase 2 preparation. Additional
backends (for example K1) can be registered without changing Runtime API.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable, Mapping
import os
from pathlib import Path
import shutil
import sys

from .dispatch import TargetCapabilities


class BackendError(RuntimeError):
    """Base class for execution backend failures."""


class BackendUnavailableError(BackendError):
    """The requested backend is registered/known but not available here."""


class ExecutionBackend(ABC):
    name: str = "abstract"

    @abstractmethod
    def capabilities(self) -> TargetCapabilities:
        raise NotImplementedError

    @abstractmethod
    def run_forward(self, executable, inputs: Mapping, run_dir, *, timeout: float = 3600.0,
                    cancelled=None, **options):
        raise NotImplementedError

    @abstractmethod
    def open_session(self, executable, run_dir, *, timeout: float = 3600.0,
                     cancelled=None, deadline=None, restore=None):
        raise NotImplementedError


def resolve_qemu(qemu=None) -> str:
    """Resolve only the execution backend executable, never a compiler."""
    if qemu:
        return str(Path(qemu).expanduser())
    for key in ("SCRATCHV_QEMU", "SCRATCHV_QEMU_RISCV64"):
        value = os.environ.get(key)
        if value:
            return str(Path(value).expanduser())
    resolved = shutil.which("qemu-system-riscv64")
    if not resolved:
        raise FileNotFoundError("qemu-system-riscv64 is required for the QEMU backend")
    return resolved


class QemuBackend(ExecutionBackend):
    """QEMU system-mode backend wrapping the existing validated runner.

    The backend owns execution only. Building ELF files, parsing models, and
    compiler/toolchain discovery are outside this class.
    """

    name = "qemu"

    def __init__(self, qemu=None, shared_io="auto"):
        self.qemu = str(qemu) if qemu is not None else None
        self.shared_io = shared_io

    def capabilities(self) -> TargetCapabilities:
        return TargetCapabilities(
            backend=self.name,
            isa=frozenset({"rv64gc"}),
            quantization=frozenset({"fp32"}),
            abi_versions=frozenset({1}),
            features=frozenset({
                "bare-metal-virt",
                "external-weights",
                "kv-session",
                "multiple-cores",
            }),
        )

    def run_forward(self, executable, inputs, run_dir, *, timeout=3600.0,
                    cancelled=None, **options):
        from .riscv_external import run_external

        if self.qemu is not None and executable.toolchain.qemu != self.qemu:
            from dataclasses import replace
            executable = replace(
                executable,
                toolchain=replace(executable.toolchain, qemu=self.qemu),
            )
        return run_external(executable, inputs, run_dir, timeout=timeout,
                            cancelled=cancelled, **options)

    def open_session(self, executable, run_dir, *, timeout=3600.0,
                     cancelled=None, deadline=None, restore=None):
        from .riscv_session import QemuSession

        if self.qemu is not None and executable.toolchain.qemu != self.qemu:
            from dataclasses import replace
            executable = replace(
                executable,
                toolchain=replace(executable.toolchain, qemu=self.qemu),
            )
        if self.shared_io == "auto":
            shared = sys.platform.startswith("linux") and hasattr(os, "memfd_create")
        else:
            shared = bool(self.shared_io)
        return QemuSession(executable, run_dir, timeout=timeout, cancelled=cancelled,
                           deadline=deadline, restore=restore, shared_io=shared)


class K1Backend(ExecutionBackend):
    """Reserved K1 backend slot; implementation waits for confirmed board interface."""

    name = "k1"

    def __init__(self, **options):
        self.options = dict(options)

    def capabilities(self) -> TargetCapabilities:
        raise BackendUnavailableError(
            "K1 backend is a reserved interface; board execution form is not configured"
        )

    def run_forward(self, executable, inputs, run_dir, *, timeout=3600.0,
                    cancelled=None, **options):
        raise BackendUnavailableError(
            "K1 backend is not implemented yet; use backend='qemu' for functional validation"
        )

    def open_session(self, executable, run_dir, *, timeout=3600.0,
                     cancelled=None, deadline=None, restore=None):
        raise BackendUnavailableError(
            "K1 backend is not implemented yet; use backend='qemu' for functional validation"
        )


BackendFactory = Callable[..., ExecutionBackend]
_BACKENDS: dict[str, BackendFactory] = {
    "qemu": QemuBackend,
    "k1": K1Backend,
}


def register_backend(name: str, factory: BackendFactory) -> None:
    if not isinstance(name, str) or not name:
        raise ValueError("Backend name must be nonempty")
    if not callable(factory):
        raise TypeError("Backend factory must be callable")
    _BACKENDS[name] = factory


def available_backends() -> tuple[str, ...]:
    return tuple(sorted(_BACKENDS))


def create_backend(name: str = "qemu", **options) -> ExecutionBackend:
    if not isinstance(name, str) or not name:
        raise ValueError("Backend name must be nonempty")
    try:
        factory = _BACKENDS[name]
    except KeyError as exc:
        raise ValueError(f"Unsupported execution backend: {name!r}") from exc
    return factory(**options)
