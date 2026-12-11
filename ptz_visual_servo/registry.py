"""Spatial-fingerprint registry for matching inspection points without upstream point IDs.

When the inspection scheduler only sends `(pan_cmd, tilt_cmd, zoom_cmd)` after navigation,
this registry uniquely identifies the inspection point via its 6D spatial fingerprint:
    (nav_target_x, nav_target_y, nav_target_yaw_deg, pan_cmd, tilt_cmd, zoom_cmd)

- If matched: returns the point's saved multi-zoom template directory and true taught
  6DoF SLAM pose (capturing any local floor slope) for SLAM feedforward + RGB visual servo.
- If unmatched: callers smoothly fall back to template-free SLAM 6DoF feedforward using
  `ctrl_info.targetPose` vs live `pos_info.currentPose`.
"""

from __future__ import annotations

import json
import math
import os
import tempfile
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from .geometry import pan_diff_deg, wrap_deg_180


_registry_lock = threading.RLock()


@dataclass(frozen=True)
class PointFingerprint:
    nav_x: float
    nav_y: float
    nav_yaw_deg: float
    pan_cmd: float
    tilt_cmd: float
    zoom_cmd: float
    frame_id: str = ""

    def to_dict(self) -> dict:
        data = {
            "nav_x": round(self.nav_x, 4),
            "nav_y": round(self.nav_y, 4),
            "nav_yaw_deg": round(self.nav_yaw_deg, 3),
            "pan_cmd": round(self.pan_cmd, 2),
            "tilt_cmd": round(self.tilt_cmd, 2),
            "zoom_cmd": round(self.zoom_cmd, 2),
        }
        if self.frame_id:
            data["frame_id"] = self.frame_id
        return data

    @classmethod
    def from_dict(cls, d: dict) -> "PointFingerprint":
        return cls(
            nav_x=float(d["nav_x"]),
            nav_y=float(d["nav_y"]),
            nav_yaw_deg=float(d["nav_yaw_deg"]),
            pan_cmd=float(d["pan_cmd"]),
            tilt_cmd=float(d["tilt_cmd"]),
            zoom_cmd=float(d["zoom_cmd"]),
            frame_id=str(d.get("frame_id") or ""),
        )


@dataclass(frozen=True)
class MatchTolerances:
    nav_pos_m: float = 0.35
    nav_yaw_deg: float = 15.0
    pan_deg: float = 2.0
    tilt_deg: float = 2.0
    zoom: float = 1.0

    @classmethod
    def strict_patrol(cls) -> "MatchTolerances":
        return cls(nav_pos_m=0.35, nav_yaw_deg=15.0, pan_deg=0.5, tilt_deg=0.5, zoom=0.25)


@dataclass(frozen=True)
class RegistryEntry:
    point_id: str
    spec_dir: str
    fingerprint: PointFingerprint
    note: str = ""

    def to_dict(self) -> dict:
        return {
            "point_id": self.point_id,
            "spec_dir": self.spec_dir,
            "fingerprint": self.fingerprint.to_dict(),
            "note": self.note,
        }

    @classmethod
    def from_dict(cls, d: dict) -> "RegistryEntry":
        return cls(
            point_id=str(d["point_id"]),
            spec_dir=str(d["spec_dir"]),
            fingerprint=PointFingerprint.from_dict(d["fingerprint"]),
            note=str(d.get("note", "")),
        )


class PointFingerprintRegistry:
    """JSON-backed nearest-neighbor lookup table keyed by (nav target pose + PTZ command)."""

    def __init__(self, index_path: Path) -> None:
        self.index_path = Path(index_path)
        self.entries: List[RegistryEntry] = []
        if self.index_path.exists():
            self.load()

    def load(self) -> None:
        data = json.loads(self.index_path.read_text(encoding="utf-8"))
        self.entries = [RegistryEntry.from_dict(item) for item in data.get("entries", [])]

    def save(self) -> None:
        with _registry_lock:
            self.index_path.parent.mkdir(parents=True, exist_ok=True)
            payload = {"version": 1, "entries": [e.to_dict() for e in self.entries]}
            temp_path = None
            try:
                with tempfile.NamedTemporaryFile(
                    mode="w", encoding="utf-8", dir=self.index_path.parent,
                    prefix=f".{self.index_path.name}.", suffix=".tmp", delete=False,
                ) as stream:
                    temp_path = Path(stream.name)
                    json.dump(payload, stream, indent=2, ensure_ascii=False)
                    stream.flush()
                    os.fsync(stream.fileno())
                os.replace(temp_path, self.index_path)
            finally:
                if temp_path is not None:
                    temp_path.unlink(missing_ok=True)

    def register(self, entry: RegistryEntry, overwrite: bool = True) -> None:
        # Serialize read/modify/publish across hook instances in this process.
        with _registry_lock:
            if self.index_path.exists():
                self.load()
            previous = self.entries[:]
            try:
                if overwrite:
                    self.entries = [e for e in self.entries if e.point_id != entry.point_id]
                self.entries.append(entry)
                self.save()
            except Exception:
                self.entries = previous
                raise

    def lookup(
        self,
        query: PointFingerprint,
        tol: MatchTolerances = MatchTolerances(),
    ) -> Optional[Tuple[RegistryEntry, Dict[str, float]]]:
        """Find the closest entry within tolerances, or None if this is an unknown point."""
        best: Optional[Tuple[float, RegistryEntry, Dict[str, float]]] = None

        for entry in self.entries:
            fp = entry.fingerprint
            if fp.frame_id and query.frame_id and query.frame_id != fp.frame_id:
                continue
            d_pos = math.hypot(query.nav_x - fp.nav_x, query.nav_y - fp.nav_y)
            d_yaw = abs(wrap_deg_180(query.nav_yaw_deg - fp.nav_yaw_deg))
            d_pan = abs(pan_diff_deg(query.pan_cmd, fp.pan_cmd))
            d_tilt = abs(query.tilt_cmd - fp.tilt_cmd)
            d_zoom = abs(query.zoom_cmd - fp.zoom_cmd)

            if (
                d_pos > tol.nav_pos_m
                or d_yaw > tol.nav_yaw_deg
                or d_pan > tol.pan_deg
                or d_tilt > tol.tilt_deg
                or d_zoom > tol.zoom
            ):
                continue

            # Normalized dimensionless distance score
            score = (
                (d_pos / max(tol.nav_pos_m, 1e-6)) ** 2
                + (d_yaw / max(tol.nav_yaw_deg, 1e-6)) ** 2
                + (d_pan / max(tol.pan_deg, 1e-6)) ** 2
                + (d_tilt / max(tol.tilt_deg, 1e-6)) ** 2
                + (d_zoom / max(tol.zoom, 1e-6)) ** 2
            )
            metrics = {
                "d_pos_m": round(d_pos, 4),
                "d_yaw_deg": round(d_yaw, 3),
                "d_pan_deg": round(d_pan, 3),
                "d_tilt_deg": round(d_tilt, 3),
                "d_zoom": round(d_zoom, 3),
                "score": round(score, 4),
            }
            if best is None or score < best[0]:
                best = (score, entry, metrics)

        if best is None:
            return None
        return best[1], best[2]
