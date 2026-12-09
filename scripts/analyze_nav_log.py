#!/usr/bin/env python3
"""Read-only analyzer for Unitree B2 navigation logs (unitree-nav.log)."""

from __future__ import annotations

import argparse
import ast
import json
import math
import re
from pathlib import Path

from ptz_visual_servo.geometry import quat_to_rpy_deg, wrap_deg_180

INPUT_RE = re.compile(
    r"^(?P<ts>\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}).*task_id=(?P<tid>\S+)\s+task_type=3\s+"
    r"task_name=MoveToCoordsTask\s+input=(?P<inp>\{.*\})\s*$"
)
END_RE = re.compile(
    r"^(?P<ts>\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}).*navigation end \[(?P<reason>[^\]]+)\]: "
    r"slam_pose x=(?P<x>[-\d.]+|None) y=(?P<y>[-\d.]+|None) z=(?P<z>[-\d.]+|None) "
    r"yaw_rad=(?P<yr>[-\d.]+|None) yaw_deg=(?P<yd>[-\d.]+|None) "
    r"quat=\((?P<qx>[-\d.]+|None),(?P<qy>[-\d.]+|None),(?P<qz>[-\d.]+|None),(?P<qw>[-\d.]+|None)\) "
    r"target=\((?P<tx>[-\d.]+|None),(?P<ty>[-\d.]+|None)\) dist=(?P<dist>[-\d.]+|None)"
)


def pct(sorted_arr, q):
    if not sorted_arr:
        return None
    idx = min(len(sorted_arr) - 1, int(len(sorted_arr) * q))
    return sorted_arr[idx]


def analyze(log_path: Path, since: str = "2026-12-01") -> dict:
    raw = log_path.read_bytes().replace(b"\x00", b"").decode("utf-8", errors="ignore")
    last_inp = None
    all_rec = []

    for ln in raw.splitlines():
        m_in = INPUT_RE.match(ln)
        if m_in:
            try:
                last_inp = ast.literal_eval(m_in.group("inp"))
            except Exception:
                pass
            continue
        m_end = END_RE.match(ln)
        if not m_end or m_end.group("reason") != "arrived":
            continue
        ts = m_end.group("ts")
        if since and ts < since:
            continue
        try:
            x, y, z = float(m_end.group("x")), float(m_end.group("y")), float(m_end.group("z"))
            qx, qy, qz, qw = (
                float(m_end.group("qx")),
                float(m_end.group("qy")),
                float(m_end.group("qz")),
                float(m_end.group("qw")),
            )
            roll, pitch, yaw = quat_to_rpy_deg(qx, qy, qz, qw)
            tx, ty = float(m_end.group("tx")), float(m_end.group("ty"))
            dist = float(m_end.group("dist"))
            tyaw = None
            tz = None
            if (
                last_inp
                and abs(float(last_inp.get("x", -999)) - tx) < 0.05
                and abs(float(last_inp.get("y", -999)) - ty) < 0.05
            ):
                if last_inp.get("yaw") is not None:
                    tyaw = math.degrees(float(last_inp["yaw"]))
                elif all(k in last_inp for k in ("q_x", "q_y", "q_z", "q_w")):
                    _, _, tyaw = quat_to_rpy_deg(
                        float(last_inp["q_x"]),
                        float(last_inp["q_y"]),
                        float(last_inp["q_z"]),
                        float(last_inp["q_w"]),
                    )
                if last_inp.get("z") is not None:
                    tz = float(last_inp["z"])
            yaw_err = wrap_deg_180(yaw - tyaw) if tyaw is not None else None
            dz = (z - tz) if tz is not None else None
            all_rec.append(
                {
                    "ts": ts,
                    "dist_m": dist,
                    "yaw_err_deg": yaw_err,
                    "roll_deg": roll,
                    "pitch_deg": pitch,
                    "dz_m": dz,
                }
            )
        except Exception:
            continue

    def summarize(subset):
        dists = sorted(r["dist_m"] for r in subset)
        yerrs = sorted(abs(r["yaw_err_deg"]) for r in subset if r["yaw_err_deg"] is not None)
        rolls = sorted(abs(r["roll_deg"]) for r in subset)
        pitches = sorted(abs(r["pitch_deg"]) for r in subset)
        dzs = sorted(abs(r["dz_m"]) for r in subset if r["dz_m"] is not None)
        return {
            "count": len(subset),
            "pos_err_cm": {
                "median": round(pct(dists, 0.5) * 100, 1) if dists else None,
                "p90": round(pct(dists, 0.9) * 100, 1) if dists else None,
                "p95": round(pct(dists, 0.95) * 100, 1) if dists else None,
                "max": round(dists[-1] * 100, 1) if dists else None,
            },
            "abs_yaw_err_deg": {
                "median": round(pct(yerrs, 0.5), 2) if yerrs else None,
                "p90": round(pct(yerrs, 0.9), 2) if yerrs else None,
                "p95": round(pct(yerrs, 0.95), 2) if yerrs else None,
                "max": round(yerrs[-1], 2) if yerrs else None,
            },
            "abs_roll_deg": {
                "median": round(pct(rolls, 0.5), 2) if rolls else None,
                "p90": round(pct(rolls, 0.9), 2) if rolls else None,
                "max": round(rolls[-1], 2) if rolls else None,
            },
            "abs_pitch_deg": {
                "median": round(pct(pitches, 0.5), 2) if pitches else None,
                "p90": round(pct(pitches, 0.9), 2) if pitches else None,
                "max": round(pitches[-1], 2) if pitches else None,
            },
            "abs_dz_cm": {
                "median": round(pct(dzs, 0.5) * 100, 1) if dzs else None,
                "p90": round(pct(dzs, 0.9) * 100, 1) if dzs else None,
                "max": round(dzs[-1] * 100, 1) if dzs else None,
            },
        }

    normal = [r for r in all_rec if r["dist_m"] < 0.5]
    return {
        "log_path": str(log_path),
        "since": since,
        "all_arrived": summarize(all_rec),
        "normal_arrived_lt_0_5m": summarize(normal),
        "outliers_ge_0_5m_count": len(all_rec) - len(normal),
        "recent_10": all_rec[-10:],
    }


def main():
    ap = argparse.ArgumentParser(description="Analyze Unitree B2 navigation arrival accuracy.")
    ap.add_argument("--log", default="/home/unitree/jushi/skill-Ability-v2.0.0/log/unitree-nav.log")
    ap.add_argument("--since", default="2026-12-01")
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    report = analyze(Path(args.log), since=args.since)
    text = json.dumps(report, indent=2, ensure_ascii=False)
    print(text)
    if args.out:
        out_p = Path(args.out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(text, encoding="utf-8")


if __name__ == "__main__":
    main()
