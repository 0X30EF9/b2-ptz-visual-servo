"""Legacy/new log accounting and command-line output contracts."""

import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path

from scripts.summarize_live_runs import main, markdown, pct, summarize


class TestLiveRunSummary(unittest.TestCase):
    def test_mixed_legacy_new_schema_and_all_counters(self):
        hit = "registry_hit_visual_servo"
        rows = [
            {"timestamp": "2026-12-10 10:00:00", "route": "slam_ff_autolearn", "elapsed_sec": 4},
            {"timestamp": "2026-12-10 11:00:00", "route": hit, "before_err_px": 260,
             "after_err_px": 332, "trace": [], "fp_score": 1.565, "elapsed_sec": 19.56},
            {"route": hit, "before_err_px": 182, "after_err_px": 194, "trace": [{"ok": True}]},
            {"route": hit, "before_err_px": 600, "after_err_px": 20, "trace": [{"ok": True}], "elapsed_sec": 8},
            {"route": hit, "after_err_px": None, "trace": [{"ok": False}]},
            {"route": hit, "after_err_px": 40, "guardrail_triggered": True, "fp_score": 0.5},
            {"route": hit, "before_err_px": None, "after_err_px": 260, "regression_reverted": True,
             "outcome": "regression_reverted", "schema_version": 2},
            {"route": "slam_ff_only", "outcome": "slam_ff_only"},
        ]
        report = summarize(list(reversed(rows)))
        self.assertEqual(report["total_intercepted_moves"], 8)
        self.assertEqual(report["time_range"], ["2026-12-10 10:00:00", "2026-12-10 11:00:00"])
        stats = report["visual_servo_stats"]
        self.assertEqual(stats["count"], 6)
        self.assertEqual(stats["improved_count"], 1)
        self.assertEqual(stats["regressed_count"], 2)
        self.assertEqual(stats["match_failed_count"], 1)
        self.assertEqual(stats["zero_iter_starved_count"], 1)
        self.assertEqual(stats["guardrail_triggered"], 1)
        self.assertEqual(stats["regression_reverted"], 1)
        self.assertEqual(stats["before_err_px_median"], 260)
        self.assertEqual(stats["after_err_px_p90"], 332)
        self.assertEqual(report["suspected_fp_collisions"]["count"], 2)
        self.assertEqual(report["elapsed_sec"], {"median": 8, "p90": 19.56, "max": 19.56})
        self.assertEqual(report["outcomes"], {"slam_ff_only": 1, "regression_reverted": 1,
            "guardrail_reverted": 1, "target_not_found": 1, "aligned": 1, "out_of_tolerance": 2,
            "slam_ff_autolearn": 1})
        self.assertIn("zero_iter_starved_count | 1", markdown(report))
        json.dumps(report, allow_nan=False)

    def test_empty_null_nonfinite_and_quantiles(self):
        report = summarize([])
        self.assertEqual(report["time_range"], [])
        self.assertIsNone(report["elapsed_sec"]["median"])
        self.assertEqual(report["suspected_fp_collisions"], {"count": 0, "examples": []})
        self.assertIsNone(pct([], 0.9))
        self.assertEqual(pct([1, 2, 3, 4], 0.5), 2.5)
        report = summarize([{"route": "registry_hit_visual_servo", "after_err_px": float("nan"), "elapsed_sec": float("inf")}])
        json.dumps(report, allow_nan=False)

    def test_cli_default_json_and_optional_markdown(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "summary.jsonl"
            path.write_text('\ufeff{"route":"slam_ff_only"}\n\n', encoding="utf-8")
            output = io.StringIO()
            with contextlib.redirect_stdout(output):
                main(["--jsonl", str(path)])
            self.assertEqual(json.loads(output.getvalue())["total_intercepted_moves"], 1)
            output = io.StringIO()
            with contextlib.redirect_stdout(output):
                main(["--jsonl", str(path), "--markdown"])
            self.assertIn("| Total intercepted moves | 1 |", output.getvalue())

    def test_malformed_log_reports_exact_line_and_missing_file_is_an_error(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "summary.jsonl"
            path.write_text('{}\nno json\n', encoding="utf-8")
            output = io.StringIO()
            with contextlib.redirect_stderr(output), self.assertRaises(SystemExit):
                main(["--jsonl", str(path)])
            self.assertIn(":2:", output.getvalue())
            with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                main(["--jsonl", str(path.with_name("missing.jsonl"))])


if __name__ == "__main__":
    unittest.main()
