"""Build resident Prefill/Decode KV session artifacts and model packages."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import subprocess
import time

import numpy as np

from ..runtime.kv_cache import KVCacheLayout
from ..runtime.riscv_external import sha256_file, validate_external_elf
from ..runtime.riscv_harts import (
    CORE_DEFINITIONS, STARTUP_ASSEMBLY, WORKER_SOURCE, validate_cores,
)
from ..runtime.riscv_session import (
    SessionExecutable, _default_cache_path, _offsets, _prefill_length,
)
from ..runtime.riscv_tensor import (
    LINKER_SCRIPT, STARTUP_ASSEMBLY as SINGLE_STARTUP, _run_process as _default_run_process,
    _save_process_logs, toolchain_versions as _default_toolchain_versions,
)
from ..runtime.weight_bundle import (
    MIB, plan_session_memory, write_shared_weight_bundle,
)


def guest_source(prefill, decode, manifest, mappings, layout, cache, identity):
    prefill_length = cache.validate_graphs(prefill, decode)
    po, _ = _offsets(prefill.inputs)
    do, _ = _offsets(decode.inputs[:3])
    def weights(indices):
        return ','.join(f'(const void *)0x{layout["weights_base"]+manifest["tensors"][i]["offset"]:x}UL'
                        for i in indices) or '0'
    pptrs = ','.join(f'(const void *)0x{layout["prefill_input_base"]+offset:x}UL' for offset in po)
    dptrs = ','.join(f'(const void *)0x{layout["decode_input_base"]+offset:x}UL' for offset in do)
    tensor_bytes = int(np.prod(cache.shape))*4
    # WORKER_SOURCE's trap path uses frame(status, size), which always faults.
    source = CORE_DEFINITIONS + r'''
#include <stdint.h>
#include <stddef.h>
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
static u64 session_id, request_id;
static u32 valid_length, bank;
static u8 header[56], payload[2048];
static void uart_byte(u8 v) {
    volatile u8 *u=(volatile u8 *)0x10000000UL;
    while (!(u[5]&0x20)) {} u[0]=v;
}
static u8 uart_read(void) {
    volatile u8 *u=(volatile u8 *)0x10000000UL;
    while (!(u[5]&1)) {} return u[0];
}
static u32 get32(const u8 *s) {
    u32 v=0; for (u32 i=0;i<4;++i) v|=(u32)s[i]<<(8*i); return v;
}
static u64 get64(const u8 *s) {
    u64 v=0; for (u32 i=0;i<8;++i) v|=(u64)s[i]<<(8*i); return v;
}
static void put32(u8 *s,u32 v) { for(u32 i=0;i<4;++i)s[i]=(u8)(v>>(8*i)); }
static void put64(u8 *s,u64 v) { for(u32 i=0;i<8;++i)s[i]=(u8)(v>>(8*i)); }
static u32 hash(u32 v,const u8 *s,u32 n) {
    for(u32 i=0;i<n;++i)v=(v^s[i])*16777619U; return v;
}
static void send_frame(u32 kind,u32 status,const u8 *data,u32 bytes,u32 logits) {
    u8 h[56]; memset(h,0,56); memcpy(h,"SVKV0001",8);
    put32(h+8,1);put32(h+12,kind);put32(h+16,bytes);put32(h+20,status);
    put64(h+24,session_id);put64(h+32,request_id);
    put32(h+40,valid_length);put32(h+44,logits);put32(h+52,256);
    put32(h+48,hash(hash(2166136261U,h,56),data,bytes));
    __asm__ volatile("fence rw,rw" ::: "memory");
    for(u32 i=0;i<56;++i)uart_byte(h[i]);
    for(u32 i=0;i<bytes;++i)uart_byte(data[i]);
}
static void frame(u32 status,u64 unused) {
    (void)unused;send_frame(13,status,0,0,0);
    for(;;)__asm__ volatile("wfi");
}
''' + WORKER_SOURCE + f'''
extern int {prefill.function_name}(const void *const *,const void *const *,void *,usize,void *const *);
extern int {decode.function_name}(const void *const *,const void *const *,void *,usize,void *const *);
static const u8 build_id[]="{identity}";
void sv_main(void) {{
    session_id=*(const u64 *)0x{layout['prefill_input_base']:x}UL;
    valid_length=*(const u32 *)(0x{layout['prefill_input_base']+8:x}UL);
    bank=*(const u32 *)(0x{layout['prefill_input_base']+12:x}UL);
    if(valid_length>256 || bank>1) frame(110,0);
    const void *pinputs[]={{ {pptrs} }};
    const void *dinputs[{len(decode.inputs)}]={{ {dptrs} }};
    const void *pweights[]={{ {weights(mappings[0])} }};
    const void *dweights[]={{ {weights(mappings[1])} }};
    void *outputs[{len(cache.output_names)}];
    u8 *banks[2]={{(u8 *)0x{layout['cache_bases'][0]:x}UL,(u8 *)0x{layout['cache_bases'][1]:x}UL}};
    send_frame(10,0,build_id,64,0);
    for(;;) {{
        for(u32 i=0;i<56;++i)header[i]=uart_read();
        u32 bytes=get32(header+16),kind=get32(header+12),digest=get32(header+48);
        if(bytes>2048)frame(100,0);
        for(u32 i=0;i<bytes;++i)payload[i]=uart_read();
        put32(header+48,0);
        if(memcmp_placeholder) {{}}
        for(u32 i=0;i<8;++i)if(header[i]!=(u8)"SVKV0001"[i])frame(101,0);
        if(get32(header+8)!=1 || get32(header+20) || get32(header+44) ||
           get32(header+52)!=256 || get64(header+24)!=session_id ||
           get64(header+32)!=request_id+1 || get32(header+40)!=valid_length ||
           hash(hash(2166136261U,header,56),payload,bytes)!=digest)frame(102,0);
        request_id=get64(header+32);
        if(kind==4) {{
            if(bytes)frame(103,0);
            send_frame(11,0,0,0,0);for(;;)__asm__ volatile("wfi");
        }}
        if(kind==1) {{
            if(bytes)frame(104,0);
            memset(banks[0],0,{layout['cache_bank_bytes']}UL);
            memset(banks[1],0,{layout['cache_bank_bytes']}UL);
            valid_length=0;bank=0;send_frame(11,0,0,0,0);continue;
        }}
        u32 next_length,target;
        if(kind==2) {{
            if(valid_length || !bytes || bytes%8 || bytes>{prefill_length*8})frame(105,0);
            next_length=bytes/8;target=0;
        }} else if(kind==3) {{
            if(!valid_length || valid_length>=256 || bytes!=8)frame(106,0);
            next_length=valid_length+1;target=1-bank;
        }} else {{frame(107,0);continue;}}
        for(u32 i=0;i<bytes/8;++i)if(get64(payload+8*i)>={cache.vocab_size}ULL)frame(108,0);
        outputs[0]=(void *)0x{layout['logits_base']:x}UL;
        for(u32 i=0;i<{len(cache.cache_names)};++i) {{
            outputs[i+1]=banks[target]+i*{tensor_bytes}UL;
            dinputs[i+3]=banks[bank]+i*{tensor_bytes}UL;
        }}
        int status;
        if(kind==2) {{
            int64_t *ids=(int64_t *)pinputs[0];
            float *mask=(float *)pinputs[1];
            for(u32 i=0;i<{prefill_length};++i)ids[i]=i<next_length ? (int64_t)get64(payload+8*i) : {cache.pad_token_id};
            for(u32 q=0;q<{prefill_length};++q)for(u32 k=0;k<{prefill_length};++k)
                mask[q*{prefill_length}+k]=(k<=q && k<next_length) ? 0.0f : -0x1.fffffep127f;
            *(int64_t *)pinputs[2]=next_length-1;
            status={prefill.function_name}(pinputs,pweights,(void *)0x{layout['workspace_base']:x}UL,
                                           {layout['regions']['workspace']['nbytes']}UL,outputs);
        }} else {{
            *(int64_t *)dinputs[0]=(int64_t)get64(payload);
            *(int64_t *)dinputs[2]=valid_length;
            for(u32 k=0;k<256;++k)((float *)dinputs[1])[k]=k<=valid_length ? 0.0f : -0x1.fffffep127f;
            status={decode.function_name}(dinputs,dweights,(void *)0x{layout['workspace_base']:x}UL,
                                         {layout['regions']['workspace']['nbytes']}UL,outputs);
        }}
        sv_check_workers();
        if(status)frame((u32)status,0);
        /* Check every result before publishing bank/length, including padding. */
        for(u32 i=0;i<{len(cache.output_names)};++i) {{
            u32 count=i ? {tensor_bytes//4}U : {cache.vocab_size}U;
            const u32 *bits=(const u32 *)outputs[i];
            for(u32 j=0;j<count;++j)if((bits[j]&0x7f800000U)==0x7f800000U)frame(109,0);
        }}
        if(kind==2)for(u32 i=1;i<{len(cache.output_names)};++i)
            for(u32 h=0;h<{cache.kv_heads};++h)
                memset((float *)outputs[i]+(h*256+next_length)*{cache.head_dim},0,
                       (256-next_length)*{cache.head_dim*4}UL);
        bank=target;valid_length=next_length;
        send_frame(12,0,0,0,{cache.vocab_size*4});
    }}
}}
'''
    return source.replace('        if(memcmp_placeholder) {}\n', '')


def build_session(prefill, decode, cache_layout, build_dir, toolchain, *, cores=1,
                  timeout=600, _run_process=None, _toolchain_versions=None,
                  _guest_source=None, _validate_elf=None):
    """Link separately compiled Prefill/Decode into one code-only ELF and bundle."""
    cores = validate_cores(cores)
    prefill_length = cache_layout.validate_graphs(prefill, decode)
    if prefill.function_name == decode.function_name:
        raise ValueError('Prefill and Decode entry points must differ')
    build_dir = Path(build_dir).resolve()
    build_dir.mkdir(parents=True, exist_ok=False)
    manifest, weights, mappings = write_shared_weight_bundle((prefill, decode), build_dir/'weights')
    _, pi = _offsets(prefill.inputs)
    _, di = _offsets(decode.inputs[:3])
    layout = plan_session_memory(cache_layout.bank_bytes, prefill_input_bytes=pi,
        decode_input_bytes=di, prefill_workspace_bytes=prefill.workspace_bytes,
        decode_workspace_bytes=decode.workspace_bytes, logits_bytes=prefill.outputs[0].nbytes,
        weight_bytes=manifest['total_bytes'], cores=cores)
    identity = hashlib.sha256((prefill.source+decode.source+json.dumps(manifest,sort_keys=True)
                              +json.dumps(cache_layout.to_dict(),sort_keys=True)+str(cores)).encode()).hexdigest()
    linker = LINKER_SCRIPT.replace('0x1c000000', hex(layout['code_capacity']))
    if cores != 1:
        linker = linker.replace('0x100000', hex(cores*MIB))
    guest = (_guest_source or guest_source)(prefill, decode, manifest, mappings, layout, cache_layout, identity)
    sources = {'prefill.c': prefill.source, 'decode.c': decode.source,
               'guest.c': guest,
               'start.S': SINGLE_STARTUP if cores == 1 else STARTUP_ASSEMBLY, 'link.ld': linker}
    for name, source in sources.items():
        (build_dir/name).write_text(source)
    target = ['-target','riscv64-linux-musl','-static'] if toolchain.is_zig else ['--target=riscv64-unknown-elf','-fuse-ld=lld','-nostdlib']
    arch = ['-mcpu=generic_rv64+m+a+f+d+c+zicsr+zifencei'] if toolchain.is_zig else ['-march=rv64gc']
    command = [*toolchain.cc,*target,'-O2','-std=c11',*arch,'-mabi=lp64d','-mcmodel=medany',
               '-msmall-data-limit=0','-mno-relax','-ffreestanding','-fno-builtin','-fno-stack-protector',
               '-fno-pie','-fPIC' if toolchain.is_zig else '-fno-pic',
               '-fno-fast-math','-ffp-contract=off','-fno-strict-aliasing','-ffunction-sections','-fdata-sections',
               f'-DSCRATCHV_CORES={cores}',f'-DSCRATCHV_HARTS={cores}',
               'prefill.c','decode.c','guest.c','start.S','-Wl,-T,link.ld','-Wl,-e,sv_boot',
               '-Wl,--gc-sections','-Wl,--build-id=none',*(['-lm'] if toolchain.is_zig else []),'-o','model.elf']
    env = dict(os.environ)
    temporary = build_dir/'tmp'
    temporary.mkdir()
    env.update(TMP=str(temporary),TEMP=str(temporary),TMPDIR=str(temporary))
    if toolchain.is_zig:
        env['ZIG_GLOBAL_CACHE_DIR'] = str(Path(os.environ.get('SCRATCHV_ZIG_CACHE',
            _default_cache_path())).resolve())
        env['ZIG_LOCAL_CACHE_DIR'] = str(build_dir/'.zig-cache')
    run_process = _run_process or _default_run_process
    versions_fn = _toolchain_versions or _default_toolchain_versions
    validate_elf = _validate_elf or validate_external_elf
    start = time.perf_counter()
    try:
        result = run_process(command,cwd=build_dir,env=env,timeout=timeout)
    except subprocess.TimeoutExpired as exc:
        _save_process_logs(build_dir,'compiler',exc.stdout,exc.stderr)
        raise TimeoutError(f'KV RV64 build exceeded {timeout}s') from exc
    _save_process_logs(build_dir,'compiler',result.stdout,result.stderr)
    if result.returncode:
        raise RuntimeError(result.stderr.decode(errors='replace')[-12000:])
    evidence = validate_elf(build_dir/'model.elf',layout)
    evidence.update(identity=identity,cores=cores,prefill_input_bytes=pi,decode_input_bytes=di,compile_seconds=time.perf_counter()-start,
        cache_layout=cache_layout.to_dict(),prefill_length=prefill_length,weight_mappings=mappings,command=command,
        prefill_workspace_bytes=prefill.workspace_bytes,decode_workspace_bytes=decode.workspace_bytes,
        versions=versions_fn(toolchain),
        sources={name:sha256_file(build_dir/name) for name in sources})
    (build_dir/'build.json').write_text(json.dumps(evidence,indent=2)+'\n')
    (build_dir/'layout.json').write_text(json.dumps(layout,indent=2)+'\n')
    return SessionExecutable(build_dir/'model.elf',build_dir/'weights',manifest,weights,layout,
                             cache_layout,toolchain,evidence,cores)
