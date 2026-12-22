import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from dataguard import analyze, compare, read_csv


def rows(*values):
    return [{"feature": value} for value in values]


class QualityTests(unittest.TestCase):
    def test_quality_and_duplicates(self):
        report = analyze(["feature"], rows("1", "2", "", "2"))
        self.assertEqual(report["duplicate_row_count"], 1)
        self.assertEqual(report["columns"]["feature"]["missing_count"], 1)
        self.assertEqual(report["columns"]["feature"]["median"], 2)

    def test_numeric_median_extreme_finite_values(self):
        cases = [
            (["1.7e308", "1.7e308"], 1.7e308),
            (["-1.7e308", "-1.7e308"], -1.7e308),
            (["1.5e308", "1.7e308"], 1.6e308),
            (["-1.7e308", "1.7e308"], 0.0),
            (["5e-324", "5e-324"], 5e-324),
            (["1", "3", "2"], 2.0),
        ]
        for values, expected in cases:
            with self.subTest(values=values):
                result = analyze(["feature"], rows(*values))
                self.assertEqual(result["columns"]["feature"]["median"], expected)
                json.dumps(result, allow_nan=False)

    def test_quality_cli_handles_large_finite_median(self):
        with tempfile.TemporaryDirectory() as folder:
            p = Path(folder) / "large.csv"
            p.write_text("feature\n1.7e308\n1.7e308\n")
            completed = subprocess.run(
                [sys.executable, "-m", "dataguard", "quality", str(p)],
                capture_output=True, text=True, check=True,
            )
            result = json.loads(completed.stdout)
            self.assertEqual(result["columns"]["feature"]["median"], 1.7e308)

    def test_empty(self):
        self.assertEqual(analyze(["feature"], [])["columns"]["feature"]["type"], "unknown")

    def test_infinite_not_numeric(self):
        self.assertEqual(analyze(["feature"], rows("inf"))["columns"]["feature"]["type"], "categorical")

    def test_bad_csv(self):
        with tempfile.TemporaryDirectory() as folder:
            p = Path(folder) / "bad.csv"
            p.write_text("a,b\n1\n")
            with self.assertRaises(ValueError):
                read_csv(p)

    def test_malformed_quoted_csv(self):
        cases = [
            'name,note\nAda,"unterminated\nBob,ok\n',
            'name,note\nAda,"quoted"unexpected\n',
            '"unterminated header\n',
        ]
        with tempfile.TemporaryDirectory() as folder:
            p = Path(folder) / "malformed.csv"
            for content in cases:
                with self.subTest(content=content):
                    p.write_text(content, encoding="utf-8")
                    with self.assertRaisesRegex(ValueError, "invalid CSV"):
                        read_csv(p)

    def test_valid_quoted_csv(self):
        with tempfile.TemporaryDirectory() as folder:
            p = Path(folder) / "quoted.csv"
            p.write_text('name,note\nAda,"comma, newline\nand ""quote"""\nBob,ok\n',
                         encoding="utf-8")
            fields, result = read_csv(p)
            self.assertEqual(fields, ["name", "note"])
            self.assertEqual(result, [
                {"name": "Ada", "note": 'comma, newline\nand "quote"'},
                {"name": "Bob", "note": "ok"},
            ])

    def test_malformed_csv_cli_returns_clear_error(self):
        with tempfile.TemporaryDirectory() as folder:
            p = Path(folder) / "malformed.csv"
            p.write_text('name,note\nAda,"unterminated\nBob,ok\n', encoding="utf-8")
            completed = subprocess.run(
                [sys.executable, "-m", "dataguard", "quality", str(p)],
                capture_output=True, text=True,
            )
            self.assertEqual(completed.returncode, 2)
            self.assertEqual(completed.stdout, "")
            self.assertIn(str(p), completed.stderr)
            self.assertIn("invalid CSV", completed.stderr)
            self.assertNotIn("Traceback", completed.stderr)

    def test_duplicate_headers(self):
        with tempfile.TemporaryDirectory() as folder:
            p = Path(folder) / "bad.csv"
            p.write_text("a,a\n1,2\n")
            with self.assertRaises(ValueError):
                read_csv(p)


class DriftTests(unittest.TestCase):
    def comp(self, left, right):
        return compare(["feature"], rows(*left), ["feature"], rows(*right))["features"]["feature"]

    def test_identical_numeric(self):
        self.assertAlmostEqual(self.comp(["1", "2", "3"], ["1", "2", "3"])["js_divergence"], 0)

    def test_constant_reference_shift(self):
        item = self.comp(["4", "4", "4"], ["5", "5"])
        self.assertAlmostEqual(item["js_divergence"], 1)
        self.assertTrue(item["distribution_drift"])

    def test_categorical_shift(self):
        self.assertAlmostEqual(self.comp(["a", "a"], ["b", "b"])["js_divergence"], 1)

    def test_no_current_data(self):
        self.assertIsNone(self.comp(["1", "2"], ["", "NA"])["js_divergence"])

    def test_invalid_numeric(self):
        result = self.comp(["1", "2"], ["1", "oops", ""])
        self.assertEqual(result["invalid_numeric_count"], 1)
        self.assertAlmostEqual(result["missing_rate_change"], 1/3)

    def test_schema_change(self):
        result = compare(["a"], [{"a": "x"}], ["b"], [{"b": "x"}])
        self.assertEqual(result["missing_columns"], ["a"])
        self.assertEqual(result["new_columns"], ["b"])

    def test_invalid_parameters(self):
        with self.assertRaises(ValueError):
            compare([], [], [], [], bins=1)
        with self.assertRaises(ValueError):
            compare([], [], [], [], threshold=float("nan"))


if __name__ == "__main__":
    unittest.main()
