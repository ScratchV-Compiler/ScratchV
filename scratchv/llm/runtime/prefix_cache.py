"""Prefix KV cache snapshots and identity validation.

The FP32/KV256 prototype stores the active KV bank and the logits at a prompt
boundary. KV8/capacity-512 layouts plug in through the documented identity
fields without changing the cache API.
"""
from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
import hashlib
import json
import struct

import numpy as np


SNAPSHOT_MAGIC = b"SVKVSNAP"
SNAPSHOT_VERSION = 1
MAX_SNAPSHOT_BYTES = 512 * 1024 * 1024


class PrefixCacheError(ValueError):
    """Invalid or corrupt prefix snapshot."""


def cache_fingerprint(manifest: dict) -> str:
    """Bind cached KV to the model, ABI, layout, quantization and buckets."""
    identity = {
        "schema_version": manifest.get("schema_version"),
        "abi_version": manifest.get("abi_version"),
        "model_id": manifest.get("model_id"),
        "model_hash": manifest.get("model_hash"),
        "build_id": manifest.get("build_id"),
        "target_isa": manifest.get("target_isa"),
        "kv_cache": manifest.get("kv_cache"),
        "quantization": manifest.get("quantization"),
        "prefill_buckets": manifest.get("prefill_buckets"),
    }
    payload = json.dumps(identity, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class PrefixSnapshot:
    tokens: tuple[int, ...]
    valid_length: int
    logits: np.ndarray
    kv_bytes: bytes
    fingerprint: str

    def __post_init__(self):
        tokens = tuple(int(token) for token in self.tokens)
        object.__setattr__(self, "tokens", tokens)
        if type(self.valid_length) is not int or self.valid_length <= 0:
            raise PrefixCacheError("Snapshot valid_length must be a positive integer")
        if len(tokens) != self.valid_length:
            raise PrefixCacheError("Snapshot token count differs from valid_length")
        if any(token < 0 for token in tokens):
            raise PrefixCacheError("Snapshot tokens must be nonnegative")
        if not isinstance(self.logits, np.ndarray) or self.logits.dtype != np.dtype("<f4"):
            raise PrefixCacheError("Snapshot logits must be little-endian float32 ndarray")
        if not self.logits.size or not np.isfinite(self.logits).all():
            raise PrefixCacheError("Snapshot logits must be finite and nonempty")
        if not isinstance(self.kv_bytes, (bytes, bytearray)) or not self.kv_bytes:
            raise PrefixCacheError("Snapshot KV payload must be nonempty bytes")
        object.__setattr__(self, "kv_bytes", bytes(self.kv_bytes))
        if not isinstance(self.fingerprint, str) or len(self.fingerprint) != 64:
            raise PrefixCacheError("Snapshot fingerprint must be a SHA-256 hex string")

    @property
    def nbytes(self) -> int:
        return len(self.kv_bytes) + int(self.logits.nbytes) + 8 * len(self.tokens)

    def encode(self) -> bytes:
        logits = np.ascontiguousarray(self.logits, dtype="<f4")
        metadata = json.dumps({
            "version": SNAPSHOT_VERSION,
            "tokens": list(self.tokens),
            "valid_length": self.valid_length,
            "logits_shape": list(logits.shape),
            "logits_dtype": "f32",
            "kv_bytes": len(self.kv_bytes),
            "fingerprint": self.fingerprint,
        }, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
        if len(metadata) > 1024 * 1024 or len(self.kv_bytes) > MAX_SNAPSHOT_BYTES:
            raise PrefixCacheError("Snapshot exceeds size limits")
        payload = (SNAPSHOT_MAGIC + struct.pack("<I", len(metadata)) + metadata
                   + logits.tobytes(order="C") + self.kv_bytes)
        return payload + hashlib.sha256(payload).digest()

    @classmethod
    def decode(cls, data: bytes) -> "PrefixSnapshot":
        data = bytes(data)
        if len(data) < len(SNAPSHOT_MAGIC) + 4 + 32:
            raise PrefixCacheError("Snapshot is truncated")
        payload, digest = data[:-32], data[-32:]
        if hashlib.sha256(payload).digest() != digest:
            raise PrefixCacheError("Snapshot checksum mismatch")
        if not payload.startswith(SNAPSHOT_MAGIC):
            raise PrefixCacheError("Invalid snapshot magic")
        offset = len(SNAPSHOT_MAGIC)
        (meta_len,) = struct.unpack_from("<I", payload, offset)
        offset += 4
        if meta_len > 1024 * 1024 or offset + meta_len > len(payload):
            raise PrefixCacheError("Invalid snapshot metadata length")
        try:
            meta = json.loads(payload[offset:offset + meta_len].decode("utf-8"))
        except (UnicodeError, ValueError) as exc:
            raise PrefixCacheError(f"Invalid snapshot metadata: {exc}") from exc
        offset += meta_len
        if not isinstance(meta, dict) or meta.get("version") != SNAPSHOT_VERSION:
            raise PrefixCacheError("Unsupported snapshot version")
        if meta.get("logits_dtype") != "f32" or not isinstance(meta.get("logits_shape"), list):
            raise PrefixCacheError("Invalid snapshot logits descriptor")
        try:
            shape = tuple(int(dim) for dim in meta["logits_shape"])
            if any(dim < 0 for dim in shape):
                raise ValueError("negative dimension")
            count = int(np.prod(shape, dtype=np.int64))
            logits_bytes = count * 4
            kv_len = int(meta["kv_bytes"])
            tokens = tuple(int(token) for token in meta["tokens"])
            valid_length = int(meta["valid_length"])
        except (TypeError, ValueError, KeyError) as exc:
            raise PrefixCacheError(f"Invalid snapshot metadata values: {exc}") from exc
        if kv_len <= 0 or kv_len > MAX_SNAPSHOT_BYTES or offset + logits_bytes + kv_len != len(payload):
            raise PrefixCacheError("Snapshot payload length mismatch")
        logits = np.frombuffer(payload, dtype="<f4", count=count, offset=offset).reshape(shape).copy()
        offset += logits_bytes
        kv_bytes = payload[offset:offset + kv_len]
        return cls(tokens, valid_length, logits, kv_bytes, meta.get("fingerprint", ""))


@dataclass(frozen=True)
class PrefixCacheEntry:
    tokens: tuple[int, ...]
    valid_length: int
    logits: np.ndarray
    kv_bytes: bytes
    fingerprint: str
    encoded: bytes

    @property
    def nbytes(self) -> int:
        return len(self.kv_bytes) + int(self.logits.nbytes) + 8 * len(self.tokens)


class PrefixCache:
    """Bounded in-memory prefix cache with identity checks and LRU eviction."""

    def __init__(self, *, max_entries: int = 4, max_bytes: int = 256 * 1024 * 1024):
        if type(max_entries) is not int or max_entries <= 0:
            raise ValueError("max_entries must be a positive integer")
        if type(max_bytes) is not int or max_bytes <= 0:
            raise ValueError("max_bytes must be a positive integer")
        self.max_entries = max_entries
        self.max_bytes = max_bytes
        self._entries: OrderedDict[tuple[int, ...], PrefixCacheEntry] = OrderedDict()
        self.stats = {
            "lookups": 0, "hits": 0, "misses": 0, "fallbacks": 0,
            "puts": 0, "evictions": 0, "prefill_tokens_saved": 0,
        }

    def _evict(self):
        while self._entries and (len(self._entries) > self.max_entries
                                 or sum(entry.nbytes for entry in self._entries.values()) > self.max_bytes):
            self._entries.popitem(last=False)
            self.stats["evictions"] += 1

    def lookup(self, tokens, *, fingerprint: str, expected_kv_bytes: int | None = None):
        tokens = tuple(int(token) for token in tokens)
        self.stats["lookups"] += 1
        best = None
        for cached_tokens, entry in list(self._entries.items()):
            if entry.fingerprint != fingerprint:
                continue
            if len(cached_tokens) > len(tokens) or tokens[:len(cached_tokens)] != cached_tokens:
                continue
            if expected_kv_bytes is not None and len(entry.kv_bytes) != expected_kv_bytes:
                del self._entries[cached_tokens]
                continue
            if best is None or len(cached_tokens) > len(best.tokens):
                best = entry
        if best is None:
            self.stats["misses"] += 1
            return None
        self._entries.move_to_end(best.tokens)
        self.stats["hits"] += 1
        return best

    def put(self, snapshot: PrefixSnapshot) -> PrefixCacheEntry:
        encoded = snapshot.encode()
        entry = PrefixCacheEntry(snapshot.tokens, snapshot.valid_length,
                                 snapshot.logits.copy(), snapshot.kv_bytes,
                                 snapshot.fingerprint, encoded)
        if entry.nbytes > self.max_bytes:
            raise PrefixCacheError("Snapshot exceeds cache byte budget")
        self._entries[entry.tokens] = entry
        self._entries.move_to_end(entry.tokens)
        self.stats["puts"] += 1
        self._evict()
        return entry

    def record_saved_tokens(self, count: int):
        self.stats["prefill_tokens_saved"] += int(count)

    def record_fallback(self):
        self.stats["fallbacks"] += 1

    def invalidate(self, tokens=None):
        if tokens is None:
            self._entries.clear()
            return
        self._entries.pop(tuple(int(token) for token in tokens), None)

    def clear(self):
        self.invalidate()

    def report(self) -> dict:
        return {
            **self.stats,
            "entries": len(self._entries),
            "bytes": sum(entry.nbytes for entry in self._entries.values()),
            "max_entries": self.max_entries,
            "max_bytes": self.max_bytes,
        }


def save_snapshot(path, snapshot: PrefixSnapshot) -> None:
    from pathlib import Path
    Path(path).write_bytes(snapshot.encode())


def load_snapshot(path) -> PrefixSnapshot:
    from pathlib import Path
    return PrefixSnapshot.decode(Path(path).read_bytes())
