#!/usr/bin/env python3
"""Summarize legacy and v2 patrol JSONL, without ROS or vision dependencies."""

from __future__ import annotations

import argparse
import json
import math
import statistics
from collections import Counter
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def pct(values, q):
    """Median and nearest-rank percentiles (None for an empty population)."""
    if not values:
        return None
    if q == 0.5:
        return statistics.median(values)
    ordered = sorted(values)
    return ordered[max(0, min(len(ordered) - 1, math.ceil(len(ordered) * q) - 1))]


def _number(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def initial_err_px(row):
    """Prefer a before comparison, then the first measurement at the final zoom."""
    before = row.get("before_err_px")
    if _number(before):
        return before
    trace = row.get("trace")
    if not isinstance(trace, list) or not trace:
        return None
    final_zoom = trace[-1].get("z") if isinstance(trace[-1], dict) else None
    first = None
    for entry in trace:
        if not isinstance(entry, dict) or not _number(entry.get("px")):
            continue
        if final_zoom is not None and entry.get("z") == final_zoom:
            return entry["px"]
        if first is None:
            first = entry["px"]
    return first


def _nav_counts(rows):
    # Legacy logs without a navigation flag contribute to neither count.
    return {
        "valid_nav_count": sum(r.get("nav_target_valid") is True for r in rows),
        "invalid_nav_count": sum(r.get("nav_target_valid") is False for r in rows),
    }


def infer_outcome(row):
    outcome = row.get("outcome")
    if isinstance(outcome, dict):
        outcome = outcome.get("status")
    if outcome:
        return outcome
    if row.get("guardrail_triggered"):
        return "guardrail_reverted"
    if row.get("regression_reverted"):
        return "regression_reverted"
    if row.get("route") != "registry_hit_visual_servo":
        return row.get("route", "unknown")
    err = row.get("after_err_px")
    if not _number(err):
        return "target_not_found"
    return "aligned" if err <= row.get("tolerance_px", 35.0) else "out_of_tolerance"


def summarize(rows):
    visual = [r for r in rows if r.get("route") == "registry_hit_visual_servo"]
    errors = [(initial_err_px(r), r.get("after_err_px")) for r in visual]
    initial = [start for start, _ in errors if start is not None]
    paired = [(start, end) for start, end in errors if start is not None and _number(end)]
    before = [r["before_err_px"] for r in visual if _number(r.get("before_err_px"))]
    after = [end for _, end in errors if _number(end)]
    elapsed = [r["elapsed_sec"] for r in rows if _number(r.get("elapsed_sec"))]
    collisions = [r for r in rows if _number(r.get("fp_score")) and r["fp_score"] >= 0.5]
    timestamps = sorted(r["timestamp"] for r in rows if r.get("timestamp"))
    return {
        "total_intercepted_moves": len(rows),
        **_nav_counts(rows),
        "time_range": [timestamps[0], timestamps[-1]] if timestamps else [],
        "routes": dict(Counter(r.get("route", "unknown") for r in rows)),
        "outcomes": dict(Counter(infer_outcome(r) for r in rows)),
        "visual_servo_stats": {
            "count": len(visual),
            **_nav_counts(visual),
            "paired_count": len(paired),
            "unpaired_missing_count": len(visual) - len(paired),
            "improved_count": sum(end < start for start, end in paired),
            "tied_count": sum(end == start for start, end in paired),
            "regressed_count": sum(end > start for start, end in paired),
            "match_failed_count": sum(not _number(r.get("after_err_px")) or r.get("final_match_ok") is False for r in visual),
            "zero_iter_starved_count": sum(r.get("trace") == [] for r in visual),
            "guardrail_triggered": sum(bool(r.get("guardrail_triggered")) for r in visual),
            "regression_reverted": sum(bool(r.get("regression_reverted")) for r in visual),
            "before_err_px_median": pct(before, 0.5), "before_err_px_p90": pct(before, 0.9),
            "initial_err_px_median": pct(initial, 0.5), "initial_err_px_p90": pct(initial, 0.9),
            "after_err_px_median": pct(after, 0.5), "after_err_px_p90": pct(after, 0.9),
            "paired_initial_err_px_median": pct([start for start, _ in paired], 0.5),
            "paired_after_err_px_median": pct([end for _, end in paired], 0.5),
        },
        "suspected_fp_collisions": {
            "count": len(collisions),
            "examples": [{k: r.get(k) for k in ("timestamp", "point_id", "cmd_pan", "cmd_tilt", "cmd_zoom", "fp_score")}
                         for r in sorted(collisions, key=lambda r: r["fp_score"], reverse=True)[:10]],
        },
        "elapsed_sec": {"median": pct(elapsed, 0.5), "p90": pct(elapsed, 0.9), "max": max(elapsed) if elapsed else None},
    }


def markdown(report):
    def cell(value):
        if value is None:
            return "—"
        return str(value).replace("|", "\\|").replace("\n", " ")

    lines = ["| Metric | Value |", "| --- | --- |",
             f"| Total intercepted moves | {report['total_intercepted_moves']} |",
             f"| All moves with valid navigation | {report['valid_nav_count']} |",
             f"| All moves with invalid navigation | {report['invalid_nav_count']} |",
             f"| Time range | {' → '.join(report['time_range']) or '—'} |"]
    for group in ("routes", "outcomes", "visual_servo_stats", "elapsed_sec"):
        for key, value in report[group].items():
            lines.append(f"| {group}.{key} | {cell(value)} |")
    lines.append(f"| Suspected fingerprint collisions | {report['suspected_fp_collisions']['count']} |")
    return "\n".join(lines)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jsonl", type=Path, default=PROJECT_ROOT / "captures/live_runs/summary.jsonl")
    parser.add_argument("--markdown", action="store_true", help="Print a Markdown table after the JSON")
    args = parser.parse_args(argv)
    rows = []
    try:
        with args.jsonl.open(encoding="utf-8-sig") as stream:
            for line_no, line in enumerate(stream, 1):
                if not line.strip():
                    continue
                try:
                    row = json.loads(line)
                    if not isinstance(row, dict):
                        raise ValueError("expected an object")
                except ValueError as exc:
                    parser.error(f"{args.jsonl}:{line_no}: {exc}")
                rows.append(row)
    except OSError as exc:
        parser.error(str(exc))
    report = summarize(rows)
    print(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False))
    if args.markdown:
        print("\n" + markdown(report))


if __name__ == "__main__":
    main()
