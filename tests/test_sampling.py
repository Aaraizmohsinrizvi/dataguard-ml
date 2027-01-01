"""Regression tests for opt-in CSV reservoir sampling."""
import json
import random
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from dataguard import analyze, compare, read_csv


class SamplingTests(unittest.TestCase):
    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()
        self.addCleanup(self.folder.cleanup)
        self.csv = Path(self.folder.name) / "data.csv"
        self.csv.write_text("id,label\n" + "".join(f"{i},group{i % 3}\n" for i in range(50)),
                            encoding="utf-8")

    def run_cli(self, *args):
        return subprocess.run([sys.executable, "-m", "dataguard", *map(str, args)],
                              capture_output=True, text=True)

    def test_seeded_reservoir_is_bounded_reproducible_and_in_file_order(self):
        fields, rows = read_csv(self.csv, sample_size=7, sample_seed=123)
        ids = [int(row["id"]) for row in rows]
        self.assertEqual(fields, ["id", "label"])
        self.assertEqual(len(ids), 7)
        self.assertEqual(ids, sorted(set(ids)))
        self.assertTrue(all(0 <= i < 50 for i in ids))
        self.assertTrue(any(i >= 7 for i in ids))
        self.assertEqual((fields, rows), read_csv(self.csv, sample_size=7, sample_seed=123))
        self.assertNotEqual(rows, read_csv(self.csv, sample_size=7, sample_seed=124)[1])
        self.assertEqual(rows, [row for row in read_csv(self.csv)[1] if int(row["id"]) in ids])

    def test_sampling_matches_known_reservoir_selection(self):
        # Independent index-only implementation of Algorithm R.
        rng = random.Random(42)
        selected = list(range(5))
        for index in range(5, 50):
            replacement = rng.randrange(index + 1)
            if replacement < 5:
                selected[replacement] = index
        _, rows = read_csv(self.csv, sample_size=5, sample_seed=42)
        self.assertEqual([int(row["id"]) for row in rows], sorted(selected))

    def test_sampling_does_not_change_global_random_state(self):
        before = random.getstate()
        read_csv(self.csv, sample_size=3)
        self.assertEqual(random.getstate(), before)

    def test_full_small_and_header_only_files_preserve_rows(self):
        full = read_csv(self.csv)
        for size in (50, 100):
            self.assertEqual(read_csv(self.csv, sample_size=size), full)
        self.csv.write_text("id,label\n", encoding="utf-8")
        self.assertEqual(read_csv(self.csv, sample_size=5), (["id", "label"], []))

    def test_blank_lines_and_multiline_fields_are_data_records(self):
        self.csv.write_text('id,label\n1,"first\nsecond"\n\n2,third\n', encoding="utf-8")
        self.assertEqual(read_csv(self.csv, sample_size=2), read_csv(self.csv))
        _, rows = read_csv(self.csv, sample_size=1)
        self.assertEqual(len(rows), 1)
        self.assertIn(rows[0], read_csv(self.csv)[1])

    def test_invalid_sampling_configuration(self):
        for size in (0, -1, 2.5, True, "2"):
            with self.subTest(size=size), self.assertRaisesRegex(ValueError, "positive integer"):
                read_csv(self.csv, sample_size=size)
        for seed in (2.5, True, None, "2"):
            with self.subTest(seed=seed), self.assertRaisesRegex(ValueError, "seed must be an integer"):
                read_csv(self.csv, sample_size=2, sample_seed=seed)

    def test_all_rows_are_parsed_and_validated_beyond_the_sample_limit(self):
        cases = [
            ("3,ok,extra\n", {}, "inconsistent field count"),
            ('3,"unterminated\n', {}, "invalid CSV"),
            ("bad,ok\n", {"numeric_columns": ["id"]}, "finite numeric values"),
            ("3,NA\n", {"nonmissing_columns": ["label"]}, "requires a nonmissing value"),
            ("3,ok\n", {"numeric_ranges": {"id": (0, 2)}}, "above maximum"),
            ("3,bad\n", {"allowed_values": {"label": ["ok"]}}, "disallowed value"),
        ]
        for tail, options, message in cases:
            with self.subTest(message=message):
                self.csv.write_text("id,label\n1,ok\n2,ok\n" + tail, encoding="utf-8")
                with self.assertRaisesRegex(ValueError, message):
                    read_csv(self.csv, sample_size=1, **options)

    def test_cli_quality_reports_only_sample_metrics_and_settings(self):
        args = ("quality", self.csv, "--sample-size", "7", "--sample-seed", "-12")
        result = self.run_cli(*args)
        self.assertEqual(result.returncode, 0, result.stderr)
        report = json.loads(result.stdout)
        self.assertEqual(report.pop("sampling"), {"method": "reservoir", "max_rows": 7, "seed": -12})
        self.assertEqual(report, analyze(*read_csv(self.csv, sample_size=7, sample_seed=-12)))
        self.assertEqual(result.stdout, self.run_cli(*args).stdout)
        unsampled = self.run_cli("quality", self.csv)
        self.assertEqual(unsampled.returncode, 0, unsampled.stderr)
        self.assertEqual(json.loads(unsampled.stdout), analyze(*read_csv(self.csv)))

    def test_cli_drift_caps_both_inputs_and_supports_schema(self):
        current = Path(self.folder.name) / "current.csv"
        current.write_text("id,label\n-999,group0\n11,group1\n", encoding="utf-8")
        schema = Path(self.folder.name) / "schema.json"
        schema.write_text(json.dumps({"extra_missing_tokens": ["-999"],
                                      "numeric_columns": ["id"],
                                      "allowed_values": {"label": ["group0", "group1", "group2"]}}),
                          encoding="utf-8")
        result = self.run_cli("drift", self.csv, current, "--schema", schema, "--sample-size", 3)
        self.assertEqual(result.returncode, 0, result.stderr)
        report = json.loads(result.stdout)
        self.assertEqual(report.pop("sampling"), {"method": "reservoir", "max_rows": 3, "seed": 0})
        ref = read_csv(self.csv, sample_size=3)
        cur = read_csv(current, sample_size=3)
        self.assertEqual(report, compare(*ref, *cur, extra_missing_tokens=["-999"]))
        self.assertEqual(report["reference_row_count"], 3)
        self.assertEqual(report["current_row_count"], 2)

    def test_cli_rejects_bad_options_and_schema_errors_outside_sample(self):
        for options, message in [
            (["--sample-size", "0"], "positive integer"),
            (["--sample-size", "-1"], "positive integer"),
            (["--sample-size", "abc"], "invalid int value"),
            (["--sample-seed", "1"], "requires --sample-size"),
        ]:
            with self.subTest(options=options):
                result = self.run_cli("quality", self.csv, *options)
                self.assertEqual(result.returncode, 2)
                self.assertIn(message, result.stderr)
                self.assertEqual(result.stdout, "")
        schema = Path(self.folder.name) / "schema.json"
        schema.write_text('{"numeric_ranges": {"id": [0, 1]}}', encoding="utf-8")
        result = self.run_cli("quality", self.csv, "--sample-size", 1, "--schema", schema)
        self.assertEqual(result.returncode, 2)
        self.assertIn("above maximum", result.stderr)
        self.assertEqual(result.stdout, "")


if __name__ == "__main__":
    unittest.main()
