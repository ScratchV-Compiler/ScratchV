"""Structured runtime metrics with an explicit disable switch."""
from __future__ import annotations

import math
import time


SCHEMA = "scratchv.runtime-metrics.v1"


class RuntimeMetrics:
    def __init__(self, *, enabled: bool = True, metadata: dict | None = None):
        if not isinstance(enabled, bool):
            raise TypeError("enabled must be bool")
        self.enabled = enabled
        self.metadata = dict(metadata or {})
        self._records: list[dict] = []

    def record(self, stage: str, wall_s: float, **fields) -> None:
        if not self.enabled:
            return
        if not isinstance(stage, str) or not stage:
            raise ValueError("stage must be a nonempty string")
        try:
            value = float(wall_s)
        except (TypeError, ValueError) as exc:
            raise TypeError("wall_s must be a real number") from exc
        if not math.isfinite(value) or value < 0:
            raise ValueError("wall_s must be finite and nonnegative")
        row = {"stage": stage, "wall_s": value}
        for key, field in fields.items():
            if key in ("stage", "wall_s"):
                raise ValueError(f"reserved metrics key: {key}")
            if isinstance(field, (str, int, float, bool)) or field is None:
                if isinstance(field, float) and not math.isfinite(field):
                    raise ValueError(f"metric {key} must be finite")
                row[key] = field
            else:
                row[key] = str(field)
        row["_recorded_at"] = time.monotonic()
        self._records.append(row)

    @property
    def records(self) -> tuple[dict, ...]:
        return tuple(dict(row) for row in self._records)

    def summary(self) -> dict:
        stages: dict[str, dict] = {}
        byte_totals: dict[str, int] = {}
        total = 0.0
        for row in self._records:
            stage = row["stage"]
            entry = stages.setdefault(stage, {"count": 0, "total_wall_s": 0.0,
                                              "max_wall_s": 0.0})
            entry["count"] += 1
            entry["total_wall_s"] += row["wall_s"]
            entry["max_wall_s"] = max(entry["max_wall_s"], row["wall_s"])
            total += row["wall_s"]
            for key, value in row.items():
                if key.endswith("_bytes") and isinstance(value, int) and not isinstance(value, bool):
                    byte_totals[key] = byte_totals.get(key, 0) + value
        return {
            "schema": SCHEMA,
            "enabled": self.enabled,
            "metadata": dict(self.metadata),
            "stages": stages,
            "bytes": byte_totals,
            "total_wall_s": total,
            "records": len(self._records) if self.enabled else 0,
        }
