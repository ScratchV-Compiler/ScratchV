"""Resident bare-metal KV session. All model arithmetic executes in RV64/QEMU."""
from __future__ import annotations
from dataclasses import dataclass
import hashlib
import json
import math
import mmap
import os
from pathlib import Path
import secrets
import signal
import socket
import struct
import subprocess
import threading
import time

import numpy as np
from . import kv_protocol as protocol
from .kv_cache import KVCacheLayout, cached_logits, prepare_prefill
from .llm_inputs import _integer
from .riscv_external import (QMP, _check_cancelled, _QemuMemoryMonitor,
                             sha256_file, validate_external_elf)
from .riscv_tensor import (LINKER_SCRIPT, RiscVToolchain, _creation_flags, _run_process,
                           _save_process_logs, _stop_process_tree, _terminate_invocation,
                           _windows_job, toolchain_versions, STARTUP_ASSEMBLY as SINGLE_STARTUP)
from .riscv_harts import CORE_DEFINITIONS, STARTUP_ASSEMBLY, WORKER_SOURCE, validate_cores
from .weight_bundle import (MIB, plan_session_memory, validate_weight_bundle,
                            write_shared_weight_bundle)
from .weight_transport import stage_transport, remove_transport


def _offsets(specs):
    offsets, cursor = [], 0
    for spec in specs:
        cursor = (cursor+63)//64*64
        offsets.append(cursor)
        cursor += spec.nbytes
    return tuple(offsets), cursor


def _prefill_length(executable):
    """Old metadata omitted this field and always used 256 input positions."""
    return _integer(executable.evidence.get('prefill_length', 256), 'prefill_length',
                    minimum=1, maximum=executable.cache_layout.capacity)


@dataclass(frozen=True)
class SessionExecutable:
    elf_path: Path
    bundle_dir: Path
    manifest: dict
    weights: tuple
    layout: dict
    cache_layout: KVCacheLayout
    toolchain: RiscVToolchain
    evidence: dict
    cores: int

    @property
    def prefill_length(self):
        return _prefill_length(self)


def _guest_source(prefill, decode, manifest, mappings, layout, cache, identity):
    from scratchv.llm.builder.session import guest_source as _build_guest_source
    return _build_guest_source(prefill, decode, manifest, mappings, layout, cache, identity)


def build_session(prefill, decode, cache_layout, build_dir, toolchain, *, cores=1, timeout=600):
    """Compatibility wrapper; build-stage implementation lives in llm.builder.session."""
    from scratchv.llm.builder.session import build_session as _build_session
    executable = _build_session(
        prefill, decode, cache_layout, build_dir, toolchain, cores=cores, timeout=timeout,
        _run_process=_run_process, _toolchain_versions=toolchain_versions,
        _guest_source=_guest_source, _validate_elf=validate_external_elf,
    )
    try:
        from .contract import make_session_manifest, write_manifest
        write_manifest(executable.elf_path.parent,
                       make_session_manifest(prefill, decode, cache_layout, executable.manifest,
                                             executable.layout, executable.evidence, executable.cores))
    except BaseException:
        pass
    return executable


def _default_cache_path():
    return str(Path(__file__).resolve().parents[3]/'output'/'.riscv-zig-cache')


class QemuSession:
    """A serial, fail-closed resident guest with transactional double-bank KV.

    Each response is matched to its nonce, build, request and committed length.
    Timeout, EOF, cancellation, guest error or output-read failure permanently
    faults the session; no command is automatically replayed.
    """
    def __init__(self, executable, run_dir, *, timeout=3600.0, cancelled=None, deadline=None,
                 restore=None, shared_io=False):
        for name, value in (('timeout',timeout),('deadline',deadline)):
            if value is None and name=='deadline':
                continue
            if isinstance(value, (bool,np.bool_)) or not isinstance(value,(int,float)) or not math.isfinite(value):
                raise ValueError(f'{name} must be finite')
            if name=='timeout' and value<=0:
                raise ValueError('timeout must be positive')
        if cancelled is not None and not callable(cancelled):
            raise TypeError('cancelled must be callable')
        self.executable, self.timeout, self.cancelled, self.deadline = executable,float(timeout),cancelled,deadline
        if shared_io and not (os.name == "posix" and hasattr(os, "memfd_create")):
            raise ValueError("shared-memory I/O requires Linux memfd support")
        self.shared_io = bool(shared_io)
        self._ram_fd = None
        self._ram_map = None
        self.prefill_length = _prefill_length(executable)
        self._initial_valid_length = 0
        self._restore_kv_bytes = None
        if restore is not None:
            if not isinstance(restore, dict) or set(restore) != {'valid_length', 'kv_bytes'}:
                raise ValueError('restore must contain valid_length and kv_bytes')
            valid_length = restore['valid_length']
            kv_bytes = restore['kv_bytes']
            cache = getattr(executable, 'cache_layout', None)
            if cache is None:
                raise ValueError('restore requires a KV cache layout')
            if type(valid_length) is not int or not 1 <= valid_length <= cache.capacity:
                raise ValueError('restore valid_length is outside the KV capacity')
            if not isinstance(kv_bytes, (bytes, bytearray)) or len(kv_bytes) != cache.bank_bytes:
                raise ValueError('restore KV snapshot size differs from the cache bank')
            self._initial_valid_length = valid_length
            self._restore_kv_bytes = bytes(kv_bytes)
        self.run_dir = Path(run_dir).resolve()
        self.state = 'NEW'
        self.valid_length = self.bank = self.request_id = 0
        self.session_id = secrets.randbits(64) or 1
        self.process = self.qmp = self.job = self.monitor = self.serial = self.listener = None
        self.stdout = self.stderr = self._previous_term = None
        self.decoder = protocol.FrameDecoder()
        self._lock = threading.Lock()
        self._disposed = False
        self.report = {'schema':'scratchv.kv-session.v1','passed':False,'state':self.state,
                       'cores':executable.cores,'identity':executable.evidence['identity'],
                       'cache_layout':executable.cache_layout.to_dict(),
                       'prefill_length':self.prefill_length,
                       'memory':executable.layout,'requests':[],'weight_transport':{},
                       'io_transport':'shared-memory' if self.shared_io else 'qmp'}
        self.runs = self.report['requests']

    def _remaining(self):
        _check_cancelled(self.cancelled)
        remaining = self._operation_deadline-time.monotonic()
        if self.deadline is not None:
            remaining = min(remaining,self.deadline-time.monotonic())
        if remaining<=0:
            raise TimeoutError('KV session deadline exceeded')
        return min(remaining,0.05)

    def _read_frame(self):
        while True:
            wait = self._remaining()
            if self.process.poll() is not None:
                raise RuntimeError(f'QEMU exited before response ({self.process.returncode})')
            self.serial.settimeout(wait)
            try:
                data = self.serial.recv(4096)
            except socket.timeout:
                continue
            if not data:
                self.decoder.eof()
            frames = self.decoder.feed(data)
            if frames:
                if len(frames)!=1 or self.decoder.buffer:
                    raise ValueError('Unsolicited/duplicate KV response')
                return frames[0]

    def start(self):
        if self.state!='NEW':
            raise RuntimeError(f'Cannot start session in {self.state}')
        self.run_dir.mkdir(parents=True,exist_ok=False)
        start = time.perf_counter()
        self._operation_deadline = time.monotonic()+self.timeout
        try:
            self._remaining()
            exe = self.executable
            _validate_session_metadata(exe)
            if exe.cores!=validate_cores(exe.evidence['cores']) or exe.layout['regions']['stack']['nbytes']!=exe.cores*MIB:
                raise ValueError('Session build core count/stack mismatch')
            if validate_external_elf(exe.elf_path,exe.layout)['sha256']!=exe.evidence['sha256']:
                raise ValueError('Session ELF changed after build')
            if validate_weight_bundle(exe.bundle_dir,exe.weights)!=exe.manifest:
                raise ValueError('Session weight bundle changed after build')
            self.listener = socket.socket()
            self.listener.bind(('127.0.0.1',0))
            self.listener.listen(1)
            serial_port = self.listener.getsockname()[1]
            with socket.socket() as reservation:
                reservation.bind(('127.0.0.1',0))
                qmp_port = reservation.getsockname()[1]
            (self.run_dir/'boot.bin').write_bytes(struct.pack('<QII',self.session_id,self._initial_valid_length,0))
            layout = exe.layout
            restore_preloaded = False
            if self.shared_io:
                self._ram_fd = os.memfd_create('scratchv-kv-ram', os.MFD_CLOEXEC)
                os.ftruncate(self._ram_fd, layout['ram_bytes'])
                self._ram_map = mmap.mmap(self._ram_fd, layout['ram_bytes'], access=mmap.ACCESS_WRITE)
                if self._restore_kv_bytes is not None:
                    offset = layout['cache_bases'][0] - layout['ram_base']
                    self._ram_map[offset:offset + len(self._restore_kv_bytes)] = self._restore_kv_bytes
                    restore_preloaded = True
            elif self._restore_kv_bytes is not None:
                (self.run_dir/'restore-kv.bin').write_bytes(self._restore_kv_bytes)
            machine = 'virt,memory-backend=svram' if self.shared_io else 'virt'
            command = [exe.toolchain.qemu,'-machine',machine,'-cpu','rv64','-accel',
                'tcg' if exe.cores==1 else 'tcg,thread=multi','-smp',str(exe.cores),'-m',str(layout['memory_mib']),
                '-bios','none','-display','none','-monitor','none','-no-reboot',
                '-serial',f'tcp:127.0.0.1:{serial_port},nodelay=on',
                '-qmp',f'tcp:127.0.0.1:{qmp_port},server=on,wait=off,nodelay=on',
                '-kernel',str(exe.elf_path),'-device',
                f'loader,file=boot.bin,addr=0x{layout["prefill_input_base"]:x},force-raw=on']
            if self.shared_io:
                command += ['-object',
                    f'memory-backend-file,id=svram,size={layout["ram_bytes"]},'
                    f'mem-path=/proc/self/fd/{self._ram_fd},readonly=off,rom=off,share=on']
            if self._restore_kv_bytes is not None and not restore_preloaded:
                command += ['-device',
                    f'loader,file=restore-kv.bin,addr=0x{layout["cache_bases"][0]:x},force-raw=on']
            stage_start = time.perf_counter()
            stage_transport(exe.bundle_dir/'weights.bin',exe.manifest,self.run_dir/'weight-transport',
                            self.report['weight_transport'])
            self.report['weight_staging_s'] = time.perf_counter()-stage_start
            for row in self.report['weight_transport']['files']:
                path = str(self.run_dir/'weight-transport'/row['file']).replace(',',',,')
                command += ['-device',f'loader,file={path},addr=0x{layout["weights_base"]+row["offset"]:x},force-raw=on']
            self._remaining()
            if os.name!='nt' and threading.current_thread() is threading.main_thread():
                self._previous_term = signal.getsignal(signal.SIGTERM)
                signal.signal(signal.SIGTERM,_terminate_invocation)
            self.stdout = (self.run_dir/'qemu.stdout').open('wb')
            self.stderr = (self.run_dir/'qemu.stderr').open('wb')
            options = {'creationflags':_creation_flags()}
            if os.name!='nt':
                options['start_new_session'] = True
            if self.shared_io:
                options['pass_fds'] = (self._ram_fd,)
            self.process = subprocess.Popen(command,cwd=self.run_dir,stdout=self.stdout,stderr=self.stderr,**options)
            self.job = _windows_job(self.process)
            self.report.update(command=command,qemu_pid=self.process.pid)
            self.monitor = _QemuMemoryMonitor(self.process)
            self.monitor.start()
            while self.serial is None:
                self.listener.settimeout(self._remaining())
                if self.process.poll() is not None:
                    raise RuntimeError('QEMU exited before UART connection')
                try:
                    self.serial,_ = self.listener.accept()
                except socket.timeout:
                    continue
            self.serial.setsockopt(socket.IPPROTO_TCP,socket.TCP_NODELAY,1)
            ready = self._read_frame()
            if (ready.kind!=protocol.READY or ready.session!=self.session_id or ready.request!=0
                    or ready.status or ready.valid_length!=self._initial_valid_length
                    or ready.logits_bytes
                    or ready.payload.decode('ascii')!=exe.evidence['identity']):
                raise ValueError('Invalid READY/build/session identity')
            self.valid_length = self._initial_valid_length
            self.bank = 0
            self._restore_kv_bytes = None
            self.qmp = QMP(qmp_port,self._operation_deadline,cancelled=self._cancelled)
            self.state = 'READY'
            self.report['startup_s'] = time.perf_counter()-start
            return self
        except BaseException as exc:
            self._fault(exc)
            raise

    def _cancelled(self):
        if self.deadline is not None and time.monotonic()>=self.deadline:
            raise TimeoutError('Generation deadline exceeded')
        return self.cancelled is not None and self.cancelled()

    def _fault(self, exc):
        self.state = 'FAULT'
        self.report['error'] = f'{type(exc).__name__}: {exc}'
        self._dispose()

    def _read_shared(self, address, size):
        if self._ram_map is None:
            raise RuntimeError('Shared RAM transport is not initialized')
        offset = address - self.executable.layout['ram_base']
        if offset < 0 or offset + size > len(self._ram_map):
            raise ValueError('Shared RAM read is outside guest RAM')
        return bytes(self._ram_map[offset:offset + size])

    def _dump(self, address, size, name):
        if self._ram_map is not None:
            return self._read_shared(address, size)
        path = self.run_dir/name
        reply = self.qmp.command('human-monitor-command',{'command-line':f'pmemsave 0x{address:x} {size} {name}'})
        if reply.strip():
            raise RuntimeError(f'QMP memory dump failed: {reply}')
        data = path.read_bytes()
        if len(data)!=size:
            raise ValueError('QMP output byte count mismatch')
        return data

    def _request(self, kind, payload=b'', *, length=None):
        if not self._lock.acquire(blocking=False):
            raise RuntimeError('Overlapping KV session requests are unsupported')
        if self.state != 'READY':
            self._lock.release()
            raise RuntimeError(f'Session is not usable ({self.state})')
        row = {'kind':kind,'request':self.request_id+1,'committed_before':self.valid_length,'passed':False}
        start = time.perf_counter()
        try:
            self._operation_deadline = time.monotonic()+self.timeout
            self._remaining()
            self.state = 'EXECUTING'
            self.request_id += 1
            packet = protocol.Frame(kind,self.session_id,self.request_id,self.valid_length,payload=payload).encode()
            self.serial.settimeout(min(30.0,max(self._remaining(),0.001)))
            self.serial.sendall(packet)
            response = self._read_frame()
            row['forward_s'] = time.perf_counter()-start
            expected_kind = protocol.DONE if kind in (protocol.PREFILL,protocol.DECODE) else protocol.ACK
            expected_length = self.valid_length if length is None else length
            size = self.executable.cache_layout.vocab_size*4 if expected_kind==protocol.DONE else 0
            if (response.kind!=expected_kind or response.status or response.payload
                    or response.session!=self.session_id or response.request!=self.request_id
                    or response.valid_length!=expected_length or response.logits_bytes!=size):
                raise ValueError(f'Invalid KV response: kind={response.kind} status={response.status}, '
                                 f'request={response.request}, length={response.valid_length}')
            self.state = 'RESULT_READY'
            self.qmp.deadline = self._operation_deadline
            output = None
            if size:
                transfer = time.perf_counter()
                if self._ram_map is None:
                    self.qmp.command('stop')
                data = self._dump(self.executable.layout['logits_base'],size,f'logits-{self.request_id:04d}.bin')
                output = np.frombuffer(data,dtype='<f4').reshape(1,1,-1).copy()
                cached_logits(output,self.executable.cache_layout.vocab_size)
                if self._ram_map is None:
                    self.qmp.command('cont')
                row['output_transfer_s'] = time.perf_counter()-transfer
                row['io_transport'] = 'shared-memory' if self._ram_map is not None else 'qmp'
            self._remaining()
            self.valid_length = expected_length
            if kind in (protocol.RESET,protocol.PREFILL):
                self.bank = 0
            elif kind==protocol.DECODE:
                self.bank = 1-self.bank
            self.state = 'READY'
            row.update(passed=True,committed_after=self.valid_length)
            return output
        except BaseException as exc:
            row['error'] = f'{type(exc).__name__}: {exc}'
            self._fault(exc)
            raise
        finally:
            row['total_s'] = time.perf_counter()-start
            self.runs.append(row)
            if self._disposed and self.run_dir.is_dir():
                try:
                    (self.run_dir/'session.json').write_text(json.dumps(self.report,indent=2)+'\n')
                except OSError:
                    pass
            self._lock.release()

    def reset(self):
        return self._request(protocol.RESET,length=0)

    def prefill(self, prompt_ids):
        feed = prepare_prefill(prompt_ids,self.executable.cache_layout,
                               prefill_length=self.prefill_length)
        if self.valid_length:
            raise ValueError('Prefill requires RESET')
        length = int(feed['logit_index'][0])+1
        return self._request(protocol.PREFILL,feed['input_ids'][0,:length].astype('<i8').tobytes(),length=length)

    def decode(self, token_id):
        token = _integer(token_id,'token_id',maximum=self.executable.cache_layout.vocab_size-1)
        if not 1<=self.valid_length<self.executable.cache_layout.capacity:
            raise ValueError('Decode requires a nonempty cache below capacity')
        return self._request(protocol.DECODE,struct.pack('<q',token),length=self.valid_length+1)

    def dump_cache(self, layer=None):
        """Explicit debug-only KV transfer; ordinary generation reads logits only."""
        cache = self.executable.cache_layout
        if layer is not None:
            layer = _integer(layer, 'layer', maximum=cache.layers-1)
        if not self._lock.acquire(blocking=False):
            raise RuntimeError('Overlapping KV session requests are unsupported')
        try:
            if self.state!='READY':
                raise RuntimeError('Cannot inspect a failed/closed session')
            indices = range(2*cache.layers) if layer is None else range(2*layer, 2*layer+2)
            self._operation_deadline = time.monotonic()+self.timeout
            self._remaining()
            self.qmp.deadline = self._operation_deadline
            if self._ram_map is None:
                self.qmp.command('stop')
            results = []
            size = cache.bank_bytes//(2*cache.layers)
            for i in indices:
                data = self._dump(self.executable.layout['cache_bases'][self.bank]+i*size,size,
                                  f'cache-{self.request_id:04d}-{i:02d}.bin')
                a = np.frombuffer(data,dtype='<f4').reshape(cache.shape).copy()
                if not np.isfinite(a).all():
                    raise ValueError('Nonfinite debug cache')
                results.append(a)
            if self._ram_map is None:
                self.qmp.command('cont')
            return tuple(results)
        except BaseException as exc:
            self._fault(exc)
            raise
        finally:
            self._lock.release()

    def export_kv_snapshot(self):
        """Capture the active KV bank and return its raw little-endian bytes."""
        cache = self.executable.cache_layout
        if not self._lock.acquire(blocking=False):
            raise RuntimeError('Overlapping KV session requests are unsupported')
        try:
            if self.state!='READY':
                raise RuntimeError('Cannot snapshot a failed/closed session')
            if not 1<=self.valid_length<=cache.capacity:
                raise ValueError('KV snapshot requires a nonempty valid cache')
            self._operation_deadline = time.monotonic()+self.timeout
            self._remaining()
            self.qmp.deadline = self._operation_deadline
            if self._ram_map is None:
                self.qmp.command('stop')
            data = self._dump(self.executable.layout['cache_bases'][self.bank], cache.bank_bytes,
                              f'kv-snapshot-{self.request_id:04d}.bin')
            array = np.frombuffer(data, dtype='<f4')
            if not np.isfinite(array).all():
                raise ValueError('Nonfinite KV snapshot')
            if self._ram_map is None:
                self.qmp.command('cont')
            return data
        except BaseException as exc:
            self._fault(exc)
            raise
        finally:
            self._lock.release()

    def _dispose(self):
        if self._disposed:
            return
        self._disposed = True
        errors = []
        def cleanup(label, fn):
            try:
                fn()
            except BaseException as exc:
                errors.append(f'{label}: {type(exc).__name__}: {exc}')
        if self.qmp is not None:
            cleanup('QMP close',self.qmp.close)
        if self.serial is not None:
            cleanup('UART close',self.serial.close)
        if self.listener is not None:
            cleanup('listener close',self.listener.close)
        if self.process is not None:
            cleanup('process group termination',lambda:_stop_process_tree(self.process,self.job))
            cleanup('process reap',lambda:self.process.wait(timeout=10))
        if self._ram_map is not None:
            cleanup('shared RAM unmap',self._ram_map.close)
            self._ram_map = None
        if self._ram_fd is not None:
            cleanup('shared RAM fd close',lambda:os.close(self._ram_fd))
            self._ram_fd = None
        if self.monitor is not None:
            cleanup('RSS monitor',self.monitor.close)
            self.report.update(self.monitor.report())
        if self.job is not None:
            cleanup('Windows job',lambda:self.job[0].CloseHandle(self.job[1]))
        for handle in (self.stdout,self.stderr):
            if handle is not None:
                cleanup('log handle',handle.close)
        if self._previous_term is not None:
            cleanup('SIGTERM restore',lambda:signal.signal(signal.SIGTERM,self._previous_term))
        exit_code = self.process.returncode if self.process is not None else None
        self.report.update(state=self.state,valid_length=self.valid_length,exit_code=exit_code,
                           qemu_reaped=exit_code is not None,
                           passed=self.state=='CLOSED' and exit_code==0 and not errors)
        if self.report['passed'] and 'files' in self.report['weight_transport']:
            cleanup('weight transport',lambda:remove_transport(self.run_dir/'weight-transport',self.report['weight_transport']))
        if errors:
            self.report.update(passed=False,cleanup_errors=errors)
        if self.run_dir.is_dir():
            cleanup('session report',lambda:(self.run_dir/'session.json').write_text(json.dumps(self.report,indent=2)+'\n'))
        if errors and self.state!='FAULT':
            raise RuntimeError('; '.join(errors))

    def close(self):
        if self._disposed:
            return
        try:
            if self.state=='READY':
                self._request(protocol.CLOSE)
                self.qmp.cancelled = None
                self.qmp.deadline = time.monotonic()+5
                self.report['qmp_quit_reply_received'] = self.qmp.command('quit') is not None
                self.process.wait(timeout=5)
                if self.process.returncode != 0:
                    raise RuntimeError(f'QEMU shutdown failed ({self.process.returncode})')
            self.state = 'CLOSED'
        except BaseException as exc:
            self._fault(exc)
            raise
        finally:
            self._dispose()

    def __enter__(self):
        return self.start()

    def __exit__(self, kind, exc, traceback):
        if exc is not None:
            self._fault(exc)
        else:
            self.close()


def save_session_executable(executable, directory):
    """Persist metadata; hashes bind the later loader to build-time ELF/weights."""
    record = {'schema':'scratchv.kv-executable.v1','elf_path':str(executable.elf_path),
        'bundle_dir':str(executable.bundle_dir),'manifest':executable.manifest,
        'weights':[{'name':s.name,'dtype':s.dtype.value,'shape':list(s.shape)} for s in executable.weights],
        'layout':executable.layout,'cache_layout':executable.cache_layout.to_dict(),
        'cc':list(executable.toolchain.cc),'qemu':executable.toolchain.qemu,
        'evidence':executable.evidence,'cores':executable.cores}
    path = Path(directory)/'executable.json'
    path.write_text(json.dumps(record,indent=2)+'\n')
    return sha256_file(path)


def load_session_executable(path):
    from .contract import TensorSpec
    record = json.loads(Path(path).read_text())
    if record['schema']!='scratchv.kv-executable.v1':
        raise ValueError('Unsupported KV executable schema')
    weights = tuple(TensorSpec(s['name'],s['dtype'],tuple(s['shape'])) for s in record['weights'])
    executable = SessionExecutable(Path(record['elf_path']),Path(record['bundle_dir']),record['manifest'],
        weights,record['layout'],KVCacheLayout(**record['cache_layout']),
        RiscVToolchain(tuple(record['cc']),record['qemu']),record['evidence'],validate_cores(record['cores']))
    _validate_session_metadata(executable)
    return executable


def _validate_session_metadata(executable):
    evidence = executable.evidence
    cache = executable.cache_layout
    prefill_length = executable.prefill_length
    # Three input buffers start on 64-byte boundaries: INT64 IDs, FP32 mask,
    # and one INT64 logit index. This also checks legacy records (length 256).
    mask_offset = (prefill_length*8+63)//64*64
    index_offset = (mask_offset+prefill_length*prefill_length*4+63)//64*64
    if evidence['prefill_input_bytes'] != index_offset+8:
        raise ValueError('Prefill input bytes differ from the compiled sequence length')
    expected = plan_session_memory(cache.bank_bytes,
        prefill_input_bytes=evidence['prefill_input_bytes'],decode_input_bytes=evidence['decode_input_bytes'],
        prefill_workspace_bytes=evidence['prefill_workspace_bytes'],
        decode_workspace_bytes=evidence['decode_workspace_bytes'],logits_bytes=cache.vocab_size*4,
        weight_bytes=executable.manifest['total_bytes'],cores=executable.cores)
    if expected!=executable.layout or cache.to_dict()!=evidence['cache_layout']:
        raise ValueError('Session layout differs from its build metadata')
