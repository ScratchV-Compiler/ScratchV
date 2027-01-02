"""Build self-contained runtime model packages.

A package directory contains manifest.json, build/model.elf and weights/.
The runtime consumes only this directory.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from ..runtime.contract import (
    make_external_manifest, make_session_manifest, write_manifest,
)
from ..runtime.riscv_harts import UNSET
from ..runtime.weight_bundle import write_weight_bundle
from .external import build_external
from .session import build_session


@dataclass(frozen=True)
class BuiltModelPackage:
    root: Path
    manifest: dict
    executable: object


def build_external_package(artifact, package_dir, toolchain, *, timeout=600.0,
                           cores=UNSET, harts=UNSET) -> BuiltModelPackage:
    """Build a self-contained external-forward model package."""
    root = Path(package_dir).resolve()
    if root.exists():
        if not root.is_dir() or any(root.iterdir()):
            raise FileExistsError(f"Model package directory is not empty: {root}")
    else:
        root.mkdir(parents=True)
    write_weight_bundle(artifact.external_weights, artifact.external_initializers, root / "weights")
    executable = build_external(
        artifact, root / "weights", root / "build", toolchain,
        timeout=timeout, cores=cores, harts=harts,
    )
    manifest = make_external_manifest(
        artifact, executable.manifest, executable.layout, executable.evidence,
        executable.cores, elf="build/model.elf", weights_dir="weights",
    )
    write_manifest(root, manifest)
    return BuiltModelPackage(root, manifest, executable)


def build_session_package(prefill, decode, cache_layout, package_dir, toolchain, *,
                          cores=1, timeout=600) -> BuiltModelPackage:
    """Build a self-contained KV-session model package."""
    root = Path(package_dir).resolve()
    if root.exists():
        if not root.is_dir() or any(root.iterdir()):
            raise FileExistsError(f"Model package directory is not empty: {root}")
    else:
        root.mkdir(parents=True)
    executable = build_session(
        prefill, decode, cache_layout, root / "build", toolchain,
        cores=cores, timeout=timeout,
    )
    manifest = make_session_manifest(
        prefill, decode, cache_layout, executable.manifest, executable.layout,
        executable.evidence, executable.cores, elf="build/model.elf",
        weights_dir="build/weights",
    )
    write_manifest(root, manifest)
    return BuiltModelPackage(root, manifest, executable)
