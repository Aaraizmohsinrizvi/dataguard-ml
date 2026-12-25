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

    def test_required_columns_accept_extra_columns_and_any_header_order(self):
        with tempfile.TemporaryDirectory() as folder:
            p = Path(folder) / "data.csv"
            p.write_text("region,extra,age\nnorth,x,22\n", encoding="utf-8")
            ordinary = read_csv(p)
            self.assertEqual(read_csv(p, required_columns=["age", "region"]), ordinary)
            self.assertEqual(read_csv(p, required_columns="age"), ordinary)
            self.assertEqual(read_csv(p, required_columns=(name for name in ["age"])), ordinary)

    def test_required_columns_report_all_missing_names_exactly_once(self):
        with tempfile.TemporaryDirectory() as folder:
            p = Path(folder) / "data.csv"
            p.write_text("age,region\n22,north\n", encoding="utf-8")
            with self.assertRaises(ValueError) as error:
                read_csv(p, required_columns=["age", "AGE", "visits", "AGE"])
            self.assertEqual(str(error.exception),
                             f"{p}: missing required columns: 'AGE', 'visits'")

    def test_quality_cli_required_columns(self):
        with tempfile.TemporaryDirectory() as folder:
            p = Path(folder) / "data.csv"
            p.write_text("age,region\n22,north\n", encoding="utf-8")
            command = [sys.executable, "-m", "dataguard", "quality", str(p)]
            ordinary = subprocess.run(command, capture_output=True, text=True, check=True)
            valid = subprocess.run(command + ["--require-column", "age", "--require-column", "region"],
                                   capture_output=True, text=True, check=True)
            self.assertEqual(json.loads(valid.stdout), json.loads(ordinary.stdout))
            invalid = subprocess.run(command + ["--require-column", "visits"],
                                     capture_output=True, text=True)
            self.assertEqual(invalid.returncode, 2)
            self.assertEqual(invalid.stdout, "")
            self.assertIn(f"{p}: missing required columns: 'visits'", invalid.stderr)
            self.assertNotIn("Traceback", invalid.stderr)

    def test_drift_cli_required_columns_in_both_files(self):
        with tempfile.TemporaryDirectory() as folder:
            reference = Path(folder) / "reference.csv"
            current = Path(folder) / "current.csv"
            reference.write_text("age,region\n22,north\n", encoding="utf-8")
            current.write_text("age,visits\n24,1\n", encoding="utf-8")
            command = [sys.executable, "-m", "dataguard", "drift", str(reference), str(current)]
            ordinary = subprocess.run(command, capture_output=True, text=True, check=True)
            valid = subprocess.run(command + ["--require-column", "age"],
                                   capture_output=True, text=True, check=True)
            self.assertEqual(json.loads(valid.stdout), json.loads(ordinary.stdout))
            self.assertEqual(json.loads(valid.stdout)["missing_columns"], ["region"])
            self.assertEqual(json.loads(valid.stdout)["new_columns"], ["visits"])
            for name, failing_path in [("visits", reference), ("region", current)]:
                with self.subTest(name=name):
                    invalid = subprocess.run(command + ["--require-column", name],
                                             capture_output=True, text=True)
                    self.assertEqual(invalid.returncode, 2)
                    self.assertEqual(invalid.stdout, "")
                    self.assertIn(f"{failing_path}: missing required columns: '{name}'",
                                  invalid.stderr)
                    self.assertNotIn("Traceback", invalid.stderr)

    def test_numeric_columns_accept_finite_numbers_and_missing_values(self):
        with tempfile.TemporaryDirectory() as folder:
            p = Path(folder) / "data.csv"
            p.write_text("age,amount,label\n 22 ,-1.5e2,north\nNaN,,south\n"
                         " N/A ,none,east\n0,1.7e308,west\n", encoding="utf-8")
            ordinary = read_csv(p)
            self.assertEqual(read_csv(p, numeric_columns=["age", "amount"]), ordinary)
            self.assertEqual(read_csv(p, numeric_columns="age"), ordinary)
            self.assertEqual(read_csv(p, numeric_columns=(n for n in ["amount", "age"])),
                             ordinary)

    def test_numeric_columns_require_headers_and_combine_with_required_columns(self):
        with tempfile.TemporaryDirectory() as folder:
            p = Path(folder) / "data.csv"
            p.write_text("age,label\n22,north\n", encoding="utf-8")
            with self.assertRaises(ValueError) as error:
                read_csv(p, required_columns=["region", "amount"],
                         numeric_columns=["age", "amount", "visits"])
            self.assertEqual(str(error.exception),
                             f"{p}: missing required columns: 'region', 'amount', 'visits'")

    def test_numeric_columns_reject_nonfinite_and_text_values(self):
        with tempfile.TemporaryDirectory() as folder:
            p = Path(folder) / "data.csv"
            for value in ("not-a-number", "inf", "-Infinity", "1e9999"):
                with self.subTest(value=value):
                    p.write_text(f"age,label\n22,north\n{value},south\n", encoding="utf-8")
                    self.assertEqual(len(read_csv(p)[1]), 2)
                    with self.assertRaises(ValueError) as error:
                        read_csv(p, numeric_columns="age")
                    self.assertEqual(str(error.exception),
                                     f"{p}: column 'age' requires finite numeric values "
                                     "or recognized missing values at line 3")

    def test_numeric_column_validation_quality_cli(self):
        with tempfile.TemporaryDirectory() as folder:
            p = Path(folder) / "data.csv"
            p.write_text("age,amount,label\n22,12.5,north\nNA,0,south\n", encoding="utf-8")
            command = [sys.executable, "-m", "dataguard", "quality", str(p)]
            ordinary = subprocess.run(command, capture_output=True, text=True, check=True)
            valid = subprocess.run(command + ["--require-numeric-column", "age",
                                              "--require-numeric-column", "amount"],
                                   capture_output=True, text=True, check=True)
            self.assertEqual(json.loads(valid.stdout), json.loads(ordinary.stdout))
            invalid = subprocess.run(command + ["--require-numeric-column", "label"],
                                     capture_output=True, text=True)
            self.assertEqual(invalid.returncode, 2)
            self.assertEqual(invalid.stdout, "")
            self.assertIn("column 'label' requires finite numeric values", invalid.stderr)
            self.assertNotIn("Traceback", invalid.stderr)

    def test_numeric_column_validation_drift_cli(self):
        with tempfile.TemporaryDirectory() as folder:
            reference = Path(folder) / "reference.csv"
            current = Path(folder) / "current.csv"
            command = [sys.executable, "-m", "dataguard", "drift", str(reference), str(current)]
            flag = ["--require-numeric-column", "age"]
            for bad_path in (reference, current):
                with self.subTest(bad_path=bad_path):
                    reference.write_text("age,label\n22,north\n", encoding="utf-8")
                    current.write_text("age,label\n25,south\n", encoding="utf-8")
                    good = subprocess.run(command + flag, capture_output=True, text=True, check=True)
                    ordinary = subprocess.run(command, capture_output=True, text=True, check=True)
                    self.assertEqual(json.loads(good.stdout), json.loads(ordinary.stdout))
                    bad_path.write_text("age,label\nwrong,south\n", encoding="utf-8")
                    failed = subprocess.run(command + flag, capture_output=True, text=True)
                    self.assertEqual(failed.returncode, 2)
                    self.assertEqual(failed.stdout, "")
                    self.assertIn(f"{bad_path}: column 'age' requires finite numeric values",
                                  failed.stderr)

    def test_extra_missing_tokens_extend_defaults_without_mutating_rows_or_state(self):
        data = rows(" -999 ", "Unknown", "NA", "22", "22")
        baseline = analyze(["feature"], data)
        result = analyze(["feature"], data, extra_missing_tokens=["-999", " UNKNOWN "])
        column = result["columns"]["feature"]
        self.assertEqual(column["missing_count"], 3)
        self.assertEqual(column["missing_rate"], 0.6)
        self.assertEqual(column["unique_count"], 1)
        self.assertEqual(column["type"], "numeric")
        self.assertEqual(column["median"], 22)
        self.assertEqual(result["duplicate_row_count"], baseline["duplicate_row_count"])
        self.assertEqual(data, rows(" -999 ", "Unknown", "NA", "22", "22"))
        self.assertEqual(analyze(["feature"], data), baseline)
        self.assertEqual(baseline["columns"]["feature"]["missing_count"], 1)

    def test_extra_missing_tokens_accept_single_string_and_iterable(self):
        data = rows("unknown", "NA", "")
        for extra in (" UNKNOWN ", (x for x in ["unknown"])):
            with self.subTest(extra=extra):
                item = analyze(["feature"], data, extra_missing_tokens=extra)["columns"]["feature"]
                self.assertEqual(item["missing_count"], 3)
                self.assertEqual(item["type"], "unknown")

    def test_extra_missing_tokens_used_in_numeric_validation_without_conversion(self):
        with tempfile.TemporaryDirectory() as folder:
            p = Path(folder) / "data.csv"
            p.write_text("age,label\n unrecorded ,north\nNA,south\n22,west\n",
                         encoding="utf-8")
            ordinary = read_csv(p)
            with self.assertRaises(ValueError):
                read_csv(p, numeric_columns="age")
            self.assertEqual(read_csv(p, numeric_columns="age",
                                      extra_missing_tokens="UNRECORDED"), ordinary)
            self.assertEqual(ordinary[1][0]["age"], " unrecorded ")
            with self.assertRaises(ValueError):
                read_csv(p, numeric_columns="age", extra_missing_tokens=["other"])

    def test_extra_missing_tokens_quality_cli_and_numeric_validation(self):
        with tempfile.TemporaryDirectory() as folder:
            p = Path(folder) / "data.csv"
            p.write_text("age,label\n-999,Unknown\n22,north\nNA,south\n",
                         encoding="utf-8")
            command = [sys.executable, "-m", "dataguard", "quality", str(p),
                       "--require-numeric-column", "age"]
            original = subprocess.run(command, capture_output=True, text=True, check=True)
            result = subprocess.run(
                command + ["--missing-token=-999", "--missing-token", "UNKNOWN"],
                capture_output=True, text=True, check=True)
            previous = json.loads(original.stdout)["columns"]
            current = json.loads(result.stdout)["columns"]
            self.assertEqual(previous["age"]["missing_count"], 1)
            self.assertEqual(current["age"]["missing_count"], 2)
            self.assertEqual(current["age"]["min"], 22)
            self.assertEqual(current["label"]["missing_count"], 1)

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

    def test_extra_missing_tokens_drift_uses_same_normalized_set_in_both_datasets(self):
        ref = rows("1", "2", " -999 ", "NA")
        cur = rows("1", "2", "Unknown", " -999 ")
        report = compare(["feature"], ref, ["feature"], cur,
                         extra_missing_tokens=(x for x in ["-999", " UNKNOWN "]))
        feature = report["features"]["feature"]
        self.assertEqual(feature["reference_type"], "numeric")
        self.assertEqual(feature["js_divergence"], 0.0)
        self.assertEqual(feature["invalid_numeric_count"], 0)
        self.assertEqual(feature["reference_missing_rate"], 0.5)
        self.assertEqual(feature["current_missing_rate"], 0.5)

    def test_extra_missing_tokens_drift_cli_and_numeric_validation(self):
        with tempfile.TemporaryDirectory() as folder:
            reference = Path(folder) / "reference.csv"
            current = Path(folder) / "current.csv"
            reference.write_text("age\n22\nUNKNOWN\n", encoding="utf-8")
            current.write_text("age\n22\n unknown \n", encoding="utf-8")
            command = [sys.executable, "-m", "dataguard", "drift", str(reference),
                       str(current), "--require-numeric-column", "age"]
            rejected = subprocess.run(command, capture_output=True, text=True)
            self.assertEqual(rejected.returncode, 2)
            result = subprocess.run(command + ["--missing-token", "unknown"],
                                    capture_output=True, text=True, check=True)
            item = json.loads(result.stdout)["features"]["age"]
            self.assertEqual(item["js_divergence"], 0)
            self.assertEqual(item["reference_missing_rate"], 0.5)
            self.assertEqual(item["current_missing_rate"], 0.5)
            self.assertEqual(item["invalid_numeric_count"], 0)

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
