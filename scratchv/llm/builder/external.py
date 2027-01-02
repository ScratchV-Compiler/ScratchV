"""Build external-weight RV64 forward artifacts and runtime model packages.

This module is part of the build stage. The runtime package only consumes the
resulting ELF, weight bundle, and manifest; it does not compile or parse models.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import time

from ..runtime.riscv_external import (
    ExternalExecutable, sha256_file, validate_external_elf, validate_lm_head_policy,
)
from ..runtime.riscv_harts import (
    STARTUP_ASSEMBLY as MULTICORE_STARTUP, CORE_DEFINITIONS, WORKER_SOURCE, UNSET,
    resolve_cores, select_cores,
)
from ..runtime.riscv_tensor import (
    LINKER_SCRIPT, STARTUP_ASSEMBLY, _run_process as _default_run_process,
    _save_process_logs, input_layout, toolchain_versions as _default_toolchain_versions,
)
from ..runtime.weight_bundle import MIB, plan_guest_memory, validate_weight_bundle


def guest_harness(artifact, manifest, layout):
    offsets, _ = input_layout(artifact.inputs)
    function = artifact.function_name
    if not function.isascii() or not function.isidentifier():
        raise ValueError("Invalid C entry point")
    inputs = ",".join(f"(const void *)0x{layout['input_base'] + n:x}UL" for n in offsets) or "0"
    weights = ",".join(f"(const void *)0x{layout['weights_base'] + t['offset']:x}UL"
                       for t in manifest["tensors"]) or "0"
    return CORE_DEFINITIONS + r'''
typedef unsigned long usize;
typedef unsigned char u8;
typedef unsigned int u32;
typedef unsigned long long u64;
void *memcpy(void *dst, const void *src, usize n) {
    u8 *d=dst; const u8 *s=src; for (usize i=0;i<n;++i) d[i]=s[i]; return dst;
}
void *memset(void *dst, int v, usize n) {
    u8 *d=dst; for (usize i=0;i<n;++i) d[i]=(u8)v; return dst;
}
static void uart_byte(u8 byte) {
    volatile u8 *u=(volatile u8 *)0x10000000UL;
    while (!(u[5]&0x20)) {} u[0]=byte;
}
static void frame(u32 status, u64 size) {
    __asm__ volatile("fence rw,rw" ::: "memory");
    const char *magic="SVEXT001";
    for (int i=0;i<8;++i) uart_byte((u8)magic[i]);
    for (int i=0;i<4;++i) uart_byte((u8)(status>>(8*i)));
    for (int i=0;i<8;++i) uart_byte((u8)(size>>(8*i)));
    __asm__ volatile("fence rw,rw" ::: "memory");
#if SCRATCHV_CORES > 1
    __asm__ volatile("csrw mie, zero" ::: "memory");
#endif
    for (;;) __asm__ volatile("wfi");
}
''' + WORKER_SOURCE + f'''
extern int {function}(const void *const *, const void *const *, void *, usize, void *);
void sv_main(void) {{
    const void *inputs[]={{ {inputs} }};
    const void *weights[]={{ {weights} }};
    int status={function}(inputs,weights,(void *)0x{layout['workspace_base']:x}UL,
        {artifact.workspace_bytes}UL,(void *)0x{layout['output_base']:x}UL);
    sv_check_workers();
    frame((u32)status,{artifact.output.nbytes}ULL);
}}
'''


def build_external(artifact, bundle_dir, build_dir, toolchain, *, timeout=600.0,
                   cores=UNSET, harts=UNSET, _run_process=None,
                   _toolchain_versions=None, _guest_harness=None,
                   _validate_elf=None):
    cores = resolve_cores(select_cores(cores, harts=harts, allow_auto=True))
    if artifact.constant_storage != "external":
        raise ValueError("External runtime requires external code generation")
    lm_head_policy = validate_lm_head_policy(getattr(artifact, "lm_head_policy", "original"))
    mean_policy = getattr(artifact, "mean_policy", "sequential")
    if not isinstance(mean_policy, str) or mean_policy not in ("sequential", "two-four-lane-last-axis"):
        raise ValueError("Unsupported external Mean policy")
    nonlinear_policy = getattr(artifact, "nonlinear_policy", "libm")
    if not isinstance(nonlinear_policy, str) or nonlinear_policy not in ("libm", "fp32-reference"):
        raise ValueError("Unsupported external nonlinear policy")
    manifest = validate_weight_bundle(bundle_dir, artifact.external_weights)
    _, input_bytes = input_layout(artifact.inputs)
    layout = plan_guest_memory(workspace_bytes=artifact.workspace_bytes,
                               weight_bytes=manifest["total_bytes"], input_bytes=input_bytes,
                               output_bytes=artifact.output.nbytes, cores=cores)
    build_dir = Path(build_dir).resolve()
    build_dir.mkdir(parents=True, exist_ok=False)
    linker = LINKER_SCRIPT.replace("0x1c000000", hex(layout["code_capacity"]))
    # Keep the small, frequently called expf on one 4096-byte guest page:
    # crossing a page splits QEMU TCG blocks and adds dispatch on the hot path.
    # A separate output section is omitted when expf is unused; do not KEEP it.
    linker = linker.replace(
        ".text : { KEEP(*(.text.start)) *(.text .text.*) } > RAM",
        ".text.start : { KEEP(*(.text.start)) } > RAM\n"
        "    .text.expf : ALIGN(4096) { *(.text.expf) } > RAM\n"
        "    .text : { *(.text .text.*) } > RAM",
    )
    if cores != 1:
        linker = linker.replace("0x100000", hex(cores * MIB)).replace(
            "1 MiB guest stack", f"{cores} MiB guest stacks")
    harness = (_guest_harness or guest_harness)(artifact, manifest, layout)
    sources = {"model.c": artifact.source, "guest.c": harness,
               "start.S": STARTUP_ASSEMBLY if cores == 1 else MULTICORE_STARTUP, "link.ld": linker}
    for name, source in sources.items():
        (build_dir / name).write_text(source, encoding="utf-8")
    target = (["-target", "riscv64-linux-musl", "-static"] if toolchain.is_zig else
              ["--target=riscv64-unknown-elf", "-fuse-ld=lld", "-nostdlib"])
    arch = (["-mcpu=generic_rv64+m+a+f+d+c+zicsr+zifencei"] if toolchain.is_zig else ["-march=rv64gc"])
    command = [*toolchain.cc, *target, "-O2", "-std=c11", *arch, "-mabi=lp64d", "-mcmodel=medany",
               "-msmall-data-limit=0", "-mno-relax", "-ffreestanding", "-fno-builtin",
               "-fno-stack-protector", "-fno-pie", "-fPIC" if toolchain.is_zig else "-fno-pic",
               "-fno-fast-math", "-ffp-contract=off", "-fno-strict-aliasing",
               "-ffunction-sections", "-fdata-sections", *artifact.compile_flags,
               f"-DSCRATCHV_CORES={cores}", f"-DSCRATCHV_HARTS={cores}",
               "model.c", "guest.c", "start.S", "-Wl,-T,link.ld", "-Wl,-e,sv_boot",
               "-Wl,--gc-sections", "-Wl,--build-id=none", *(["-lm"] if toolchain.is_zig else []),
               "-o", "model.elf"]
    env = dict(os.environ)
    temporary = build_dir / "tmp"
    temporary.mkdir()
    env.update(TMP=str(temporary), TEMP=str(temporary), TMPDIR=str(temporary))
    if toolchain.is_zig:
        shared_cache = Path(__file__).resolve().parents[3] / "output" / ".riscv-zig-cache"
        env["ZIG_GLOBAL_CACHE_DIR"] = str(
            Path(os.environ.get("SCRATCHV_ZIG_CACHE", os.environ.get("ZIG_GLOBAL_CACHE_DIR", shared_cache))).resolve()
        )
        env["ZIG_LOCAL_CACHE_DIR"] = str(build_dir / ".zig-cache")
    run_process = _run_process or _default_run_process
    versions_fn = _toolchain_versions or _default_toolchain_versions
    validate_elf = _validate_elf or validate_external_elf
    start = time.perf_counter()
    try:
        result = run_process(command, cwd=build_dir, timeout=timeout, env=env)
    except subprocess.TimeoutExpired as exc:
        _save_process_logs(build_dir, "compiler", exc.stdout, exc.stderr)
        raise TimeoutError(f"External RV64 build exceeded {timeout}s") from exc
    _save_process_logs(build_dir, "compiler", result.stdout, result.stderr)
    if result.returncode:
        raise RuntimeError(result.stderr.decode(errors="replace")[-12000:])
    evidence = validate_elf(build_dir / "model.elf", layout)
    evidence.update(compile_seconds=time.perf_counter() - start, command=command, cores=cores, harts=cores,
                    mean_policy=mean_policy, nonlinear_policy=nonlinear_policy,
                    lm_head_policy=lm_head_policy, matmul_tile=artifact.matmul_tile,
                    matmul_rhs_layout=artifact.matmul_rhs_layout,
                    matmul_rhs_panels=list(artifact.matmul_rhs_panels),
                    qemu_workspace_layout=artifact.qemu_workspace_layout,
                    qemu_workspace_buffers=[{"offset": offset, "nbytes": size}
                                            for offset, size in artifact.qemu_workspace_buffers],
                    versions=versions_fn(toolchain),
                    sources={name: sha256_file(build_dir / name) for name in sources})
    (build_dir / "layout.json").write_text(json.dumps(layout, indent=2) + "\n", encoding="utf-8")
    (build_dir / "build.json").write_text(json.dumps(evidence, indent=2) + "\n", encoding="utf-8")
    return ExternalExecutable(build_dir / "model.elf", Path(bundle_dir).resolve(), manifest, layout,
                              tuple(artifact.inputs), artifact.output, tuple(artifact.external_weights),
                              toolchain, evidence, cores)
