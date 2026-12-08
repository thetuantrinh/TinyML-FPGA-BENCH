"""Tests for benchmark registry, submission schema validation, and leaderboard consistency."""
from __future__ import annotations

import copy
import json
import unittest
from pathlib import Path

from benchmarks.leaderboard import LEADERBOARD_CSV, LEADERBOARD_MD, build_leaderboard_markdown
from benchmarks.validate import (
    REGISTRY_PATH,
    SCHEMA_PATH,
    SUBMISSIONS_DIR,
    load_registry,
    validate_directory,
    validate_submission_data,
)


class TestBenchmarkSuiteAndValidation(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.registry = load_registry(REGISTRY_PATH)

    def test_registry_and_schema_are_valid_json(self) -> None:
        schema = json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))
        self.assertEqual(schema["title"], "TinyML-FPGA-BENCH Submission")
        task_ids = [t["id"] for t in self.registry["tasks"]]
        self.assertEqual(len(task_ids), len(set(task_ids)), "Duplicate task IDs in registry")
        plat_ids = [p["id"] for p in self.registry["platforms"]]
        self.assertEqual(len(plat_ids), len(set(plat_ids)), "Duplicate platform IDs in registry")
        for task in self.registry["tasks"]:
            self.assertIn(task["track"], self.registry["tracks"])

    def test_all_committed_submissions_are_valid(self) -> None:
        valid, errors = validate_directory(SUBMISSIONS_DIR)
        self.assertEqual(errors, {}, f"Invalid submissions found: {errors}")
        self.assertGreaterEqual(len(valid), 5)

    def test_leaderboard_is_up_to_date(self) -> None:
        valid, errors = validate_directory(SUBMISSIONS_DIR)
        self.assertEqual(errors, {})
        expected_md = build_leaderboard_markdown(valid, self.registry)
        self.assertTrue(LEADERBOARD_MD.is_file(), "results/LEADERBOARD.md missing")
        self.assertTrue(LEADERBOARD_CSV.is_file(), "results/leaderboard.csv missing")
        self.assertEqual(
            LEADERBOARD_MD.read_text(encoding="utf-8"),
            expected_md,
            "results/LEADERBOARD.md is stale; run `python -m benchmarks leaderboard`",
        )

    def test_validator_rejects_invalid_submissions(self) -> None:
        sample = json.loads((SUBMISSIONS_DIR / "v0.1.0" / "kws_ghdl_vhdl.json").read_text(encoding="utf-8"))
        self.assertEqual(validate_submission_data(sample, self.registry), [])

        # 1. Closed division missing hardware resources
        bad_closed = copy.deepcopy(sample)
        bad_closed["division"] = "closed"
        errs = validate_submission_data(bad_closed, self.registry)
        self.assertTrue(any("metrics.resources" in e for e in errs), errs)

        # 2. Closed division with bit_exact=False
        bad_bx = copy.deepcopy(sample)
        bad_bx["division"] = "closed"
        bad_bx["verification"]["bit_exact"] = False
        bad_bx["metrics"]["resources"] = {
            "luts_or_les": 1000,
            "registers": 500,
            "bram_bits": 10000,
            "bram_blocks": 2,
            "dsp_blocks": 4,
            "fmax_mhz": 60.0,
        }
        errs = validate_submission_data(bad_bx, self.registry)
        self.assertTrue(any("bit_exact=true" in e for e in errs), errs)

        # 3. Closed division with mismatched SHA-256
        bad_sha = copy.deepcopy(bad_bx)
        bad_sha["verification"]["bit_exact"] = True
        bad_sha["model"]["sha256"] = "0" * 64
        errs = validate_submission_data(bad_sha, self.registry)
        self.assertTrue(any("model_sha256" in e for e in errs), errs)

        # 4. Inconsistent latency_ms vs latency_cycles / clock_mhz
        bad_lat = copy.deepcopy(sample)
        bad_lat["metrics"]["latency_ms"] = 1.0
        errs = validate_submission_data(bad_lat, self.registry)
        self.assertTrue(any("inconsistent" in e for e in errs), errs)

        # 5. Unknown task_id
        bad_task = copy.deepcopy(sample)
        bad_task["task_id"] = "nonexistent-task"
        errs = validate_submission_data(bad_task, self.registry)
        self.assertTrue(any("unknown task_id" in e for e in errs), errs)


if __name__ == "__main__":
    unittest.main()
