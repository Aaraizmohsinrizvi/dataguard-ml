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

    def test_nonmissing_columns_are_opt_in_and_preserve_raw_cells(self):
        with tempfile.TemporaryDirectory() as folder:
            p = Path(folder) / "data.csv"
            p.write_text("age,region,note\n 0 ,north,NA\n25,south,\n", encoding="utf-8")
            ordinary = read_csv(p)
            for names in ("age", ["age", "region", "age"],
                          (name for name in ["age", "region"])):
                self.assertEqual(read_csv(p, nonmissing_columns=names), ordinary)
            self.assertEqual(ordinary[1][0]["age"], " 0 ")
            self.assertEqual(ordinary[1][0]["note"], "NA")

    def test_nonmissing_columns_reject_default_and_custom_missing_tokens(self):
        with tempfile.TemporaryDirectory() as folder:
            p = Path(folder) / "data.csv"
            for value in ("", "  ", " NA ", "n/a", "NULL", "none", "NaN", " Unknown "):
                with self.subTest(value=value):
                    p.write_text(f'age,note\n"{value}","two\nlines"\n', encoding="utf-8")
                    self.assertEqual(len(read_csv(p)[1]), 1)
                    with self.assertRaises(ValueError) as error:
                        read_csv(p, nonmissing_columns="age", extra_missing_tokens="unknown")
                    self.assertEqual(str(error.exception),
                                     f"{p}: column 'age' requires a nonmissing value at line 3")
            # A sentinel is only considered missing when explicitly configured.
            p.write_text("age\n-999\n", encoding="utf-8")
            self.assertEqual(read_csv(p, nonmissing_columns="age"), read_csv(p))
            with self.assertRaisesRegex(ValueError, "requires a nonmissing value"):
                read_csv(p, nonmissing_columns="age", extra_missing_tokens="-999")

    def test_nonmissing_columns_require_headers_even_without_data_rows(self):
        with tempfile.TemporaryDirectory() as folder:
            p = Path(folder) / "data.csv"
            p.write_text("age,region\n", encoding="utf-8")
            self.assertEqual(read_csv(p, nonmissing_columns="age"), (["age", "region"], []))
            with self.assertRaises(ValueError) as error:
                read_csv(p, required_columns="id", numeric_columns="Age",
                         numeric_ranges={"amount": (0, None)},
                         nonmissing_columns=["Age", "amount", "other", "other"])
            self.assertEqual(str(error.exception),
                             f"{p}: missing required columns: 'id', 'Age', 'amount', 'other'")

    def test_nonmissing_columns_compose_with_numeric_validation(self):
        with tempfile.TemporaryDirectory() as folder:
            p = Path(folder) / "data.csv"
            for value, message in [
                ("NA", "requires a nonmissing value"),
                ("wrong", "requires finite numeric values"),
                ("-1", "below minimum"),
            ]:
                with self.subTest(value=value):
                    p.write_text(f"age,region\n{value},north\n", encoding="utf-8")
                    with self.assertRaisesRegex(ValueError, message):
                        read_csv(p, nonmissing_columns="age", numeric_columns="age",
                                 numeric_ranges={"age": (0, 120)})
            p.write_text("age,region\n0,north\n", encoding="utf-8")
            self.assertEqual(read_csv(p, nonmissing_columns="age", numeric_columns="age",
                                      numeric_ranges={"age": (0, 120)}), read_csv(p))

    def test_nonmissing_columns_quality_cli(self):
        with tempfile.TemporaryDirectory() as folder:
            p = Path(folder) / "data.csv"
            p.write_text("age,region,note\n22,north,UNKNOWN\n23,south,\n", encoding="utf-8")
            command = [sys.executable, "-m", "dataguard", "quality", str(p),
                       "--missing-token", "unknown"]
            ordinary = subprocess.run(command, capture_output=True, text=True, check=True)
            valid = subprocess.run(command + ["--nonmissing-column", "age",
                                              "--nonmissing-column", "region"],
                                   capture_output=True, text=True, check=True)
            self.assertEqual(valid.stdout, ordinary.stdout)
            invalid = subprocess.run(command + ["--nonmissing-column", "note"],
                                     capture_output=True, text=True)
            self.assertEqual(invalid.returncode, 2)
            self.assertEqual(invalid.stdout, "")
            self.assertIn(f"{p}: column 'note' requires a nonmissing value at line 2",
                          invalid.stderr)
            self.assertNotIn("UNKNOWN", invalid.stderr)
            self.assertNotIn("Traceback", invalid.stderr)

    def test_nonmissing_columns_drift_cli_validates_both_inputs(self):
        with tempfile.TemporaryDirectory() as folder:
            reference = Path(folder) / "reference.csv"
            current = Path(folder) / "current.csv"
            command = [sys.executable, "-m", "dataguard", "drift", str(reference), str(current)]
            args = ["--nonmissing-column", "age"]
            for bad_path in (reference, current):
                with self.subTest(bad_path=bad_path):
                    reference.write_text("age,region\n22,north\n", encoding="utf-8")
                    current.write_text("age,region\n24,south\n", encoding="utf-8")
                    ordinary = subprocess.run(command, capture_output=True, text=True, check=True)
                    valid = subprocess.run(command + args, capture_output=True, text=True, check=True)
                    self.assertEqual(valid.stdout, ordinary.stdout)
                    for content, message in [
                        ("age,region\n,south\n",
                         "column 'age' requires a nonmissing value at line 2"),
                        ("region\nsouth\n", "missing required columns: 'age'"),
                    ]:
                        bad_path.write_text(content, encoding="utf-8")
                        invalid = subprocess.run(command + args, capture_output=True, text=True)
                        self.assertEqual(invalid.returncode, 2)
                        self.assertEqual(invalid.stdout, "")
                        self.assertIn(f"{bad_path}: {message}", invalid.stderr)
                        self.assertNotIn("Traceback", invalid.stderr)

    def test_allowed_values_accept_exact_trimmed_labels_and_preserve_raw_cells(self):
        with tempfile.TemporaryDirectory() as folder:
            p = Path(folder) / "data.csv"
            p.write_text('region,code,note\n north ,001,"a,b"\nsouth,1,"a,b"\n',
                         encoding="utf-8")
            ordinary = read_csv(p)
            allowed = {"region": ["north", " south "], "code": ["001", "1"],
                       "note": "a,b"}
            self.assertEqual(read_csv(p, allowed_values=allowed), ordinary)
            self.assertEqual(allowed["region"], ["north", " south "])
            self.assertEqual(ordinary[1][0]["region"], " north ")
            self.assertEqual(read_csv(p, allowed_values={"region": (v for v in ["north", "south"])}),
                             ordinary)

    def test_allowed_values_reject_unlisted_labels_without_exposing_cells(self):
        with tempfile.TemporaryDirectory() as folder:
            p = Path(folder) / "data.csv"
            for value, labels in [("NORTH", ["north"]), ("001", ["1"]), ("private-label", ["ok"])]:
                with self.subTest(value=value):
                    p.write_text(f'code,note\n{value},"two\nlines"\n', encoding="utf-8")
                    self.assertEqual(len(read_csv(p)[1]), 1)
                    with self.assertRaises(ValueError) as error:
                        read_csv(p, allowed_values={"code": labels})
                    self.assertEqual(str(error.exception),
                                     f"{p}: column 'code' contains a disallowed value at line 3")
                    self.assertNotIn(value, str(error.exception))

    def test_allowed_values_missing_tokens_and_nonmissing_constraint(self):
        with tempfile.TemporaryDirectory() as folder:
            p = Path(folder) / "data.csv"
            p.write_text('region\nnorth\nNA\n"  "\nUNKNOWN\n', encoding="utf-8")
            ordinary = read_csv(p)
            self.assertEqual(read_csv(p, allowed_values={"region": "north"},
                                      extra_missing_tokens="unknown"), ordinary)
            with self.assertRaisesRegex(ValueError, "disallowed value at line 5"):
                read_csv(p, allowed_values={"region": "north"})
            with self.assertRaisesRegex(ValueError, "requires a nonmissing value at line 3"):
                read_csv(p, allowed_values={"region": "north"},
                         extra_missing_tokens="unknown", nonmissing_columns="region")

    def test_allowed_values_reject_invalid_configuration_and_headers(self):
        with tempfile.TemporaryDirectory() as folder:
            p = Path(folder) / "data.csv"
            p.write_text("region\n", encoding="utf-8")
            self.assertEqual(read_csv(p, allowed_values={"region": "north"}), (["region"], []))
            for labels, message in [
                ([], "at least one allowed value"),
                (["north", 1], "must be strings"),
                (None, "must be strings"),
                (["NA"], "cannot include missing tokens"),
                ([" unknown "], "cannot include missing tokens"),
            ]:
                with self.subTest(labels=labels):
                    with self.assertRaisesRegex(ValueError, message):
                        read_csv(p, allowed_values={"region": labels}, extra_missing_tokens="unknown")
            with self.assertRaisesRegex(ValueError, "missing required columns: 'Region'"):
                read_csv(p, allowed_values={"Region": "north"})

    def test_allowed_values_compose_with_numeric_and_range_validation(self):
        with tempfile.TemporaryDirectory() as folder:
            p = Path(folder) / "data.csv"
            for value, message in [("bad", "requires finite numeric values"),
                                   ("-1", "below minimum"),
                                   ("2", "contains a disallowed value")]:
                with self.subTest(value=value):
                    p.write_text(f"code\n{value}\n", encoding="utf-8")
                    with self.assertRaisesRegex(ValueError, message):
                        read_csv(p, allowed_values={"code": ["1", "3"]},
                                 numeric_ranges={"code": (0, 3)})
            p.write_text("code\n1\n3\n", encoding="utf-8")
            self.assertEqual(read_csv(p, allowed_values={"code": ["1", "3"]},
                                      numeric_ranges={"code": (0, 3)}), read_csv(p))

    def test_allowed_values_quality_cli(self):
        with tempfile.TemporaryDirectory() as folder:
            p = Path(folder) / "data.csv"
            p.write_text('region,code=id\n"north,east",001\nsouth,1\n', encoding="utf-8")
            command = [sys.executable, "-m", "dataguard", "quality", str(p)]
            ordinary = subprocess.run(command, capture_output=True, text=True, check=True)
            valid = subprocess.run(command + ["--allow-value", "region", "north,east",
                                              "--allow-value", "region", "south",
                                              "--allow-value", "code=id", "001",
                                              "--allow-value", "code=id", "1"],
                                   capture_output=True, text=True, check=True)
            self.assertEqual(valid.stdout, ordinary.stdout)
            for args, message in [
                (["--allow-value", "region", "south"], "contains a disallowed value at line 2"),
                (["--allow-value", "region", "NA"], "cannot include missing tokens"),
                (["--allow-value", "region"], "expected 2 arguments"),
            ]:
                with self.subTest(args=args):
                    failed = subprocess.run(command + args, capture_output=True, text=True)
                    self.assertEqual(failed.returncode, 2)
                    self.assertEqual(failed.stdout, "")
                    self.assertIn(message, failed.stderr)
                    self.assertNotIn("Traceback", failed.stderr)

    def test_allowed_values_drift_cli_validates_both_inputs(self):
        with tempfile.TemporaryDirectory() as folder:
            reference = Path(folder) / "reference.csv"
            current = Path(folder) / "current.csv"
            command = [sys.executable, "-m", "dataguard", "drift", str(reference), str(current)]
            args = ["--allow-value", "region", "north", "--allow-value", "region", "south"]
            for bad_path in (reference, current):
                with self.subTest(bad_path=bad_path):
                    reference.write_text("region\nnorth\n", encoding="utf-8")
                    current.write_text("region\nsouth\n", encoding="utf-8")
                    ordinary = subprocess.run(command, capture_output=True, text=True, check=True)
                    valid = subprocess.run(command + args, capture_output=True, text=True, check=True)
                    self.assertEqual(valid.stdout, ordinary.stdout)
                    for content, message in [
                        ("region\nwest\n", "column 'region' contains a disallowed value at line 2"),
                        ("other\nsouth\n", "missing required columns: 'region'"),
                    ]:
                        bad_path.write_text(content, encoding="utf-8")
                        failed = subprocess.run(command + args, capture_output=True, text=True)
                        self.assertEqual(failed.returncode, 2)
                        self.assertEqual(failed.stdout, "")
                        self.assertIn(f"{bad_path}: {message}", failed.stderr)
                        self.assertNotIn("Traceback", failed.stderr)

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

    def test_numeric_ranges_inclusive_and_missing_values(self):
        with tempfile.TemporaryDirectory() as folder:
            p = Path(folder) / "data.csv"
            p.write_text("age,amount,score\n 0 ,-2.5,10\n120,3,7\nNA,-999,\n",
                         encoding="utf-8")
            ranges = {"age": (0, 120), "amount": (-2.5, None), "score": (None, 10)}
            ordinary = read_csv(p)
            self.assertEqual(read_csv(p, numeric_ranges=ranges, numeric_columns="age",
                                      extra_missing_tokens="-999"), ordinary)
            self.assertEqual(ranges, {"age": (0, 120), "amount": (-2.5, None),
                                      "score": (None, 10)})
            self.assertEqual(read_csv(p, numeric_ranges={"age": (0, 120)})[1][0]["age"], " 0 ")
            p.write_text("age\n5\n", encoding="utf-8")
            self.assertEqual(read_csv(p, numeric_ranges={"age": (5, 5)}), read_csv(p))

    def test_numeric_ranges_reject_out_of_range_values_without_exposing_cells(self):
        with tempfile.TemporaryDirectory() as folder:
            p = Path(folder) / "data.csv"
            for value, bounds, message in [
                ("-0.12345", (0, 120), "below minimum 0.0"),
                ("123.456", (0, 120), "above maximum 120.0"),
                ("-2", (-1, None), "below minimum -1.0"),
                ("12.345", (None, 10), "above maximum 10.0"),
            ]:
                with self.subTest(value=value, bounds=bounds):
                    # A quoted multiline cell verifies the physical line diagnostic.
                    p.write_text(f'age,note\n{value},"two\nlines"\n', encoding="utf-8")
                    self.assertEqual(len(read_csv(p)[1]), 1)
                    with self.assertRaises(ValueError) as error:
                        read_csv(p, numeric_ranges={"age": bounds})
                    self.assertEqual(str(error.exception),
                                     f"{p}: column 'age' is {message} at line 3")
                    self.assertNotIn(value, str(error.exception))

    def test_numeric_ranges_require_finite_numbers_and_headers(self):
        with tempfile.TemporaryDirectory() as folder:
            p = Path(folder) / "data.csv"
            for value in ("oops", "inf", "1e9999"):
                with self.subTest(value=value):
                    p.write_text(f"age\n{value}\n", encoding="utf-8")
                    with self.assertRaisesRegex(ValueError, "requires finite numeric values"):
                        read_csv(p, numeric_ranges={"age": (0, None)})
            p.write_text("age\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "missing required columns: 'Age'"):
                read_csv(p, numeric_ranges={"Age": (0, None)})

    def test_numeric_ranges_reject_invalid_configuration_on_empty_data(self):
        with tempfile.TemporaryDirectory() as folder:
            p = Path(folder) / "data.csv"
            p.write_text("age\n", encoding="utf-8")
            for bounds, message in [
                ((None, None), "at least one bound"),
                ((10, 0), "minimum exceeds maximum"),
                ((float("nan"), 10), "bounds must be finite"),
                ((0, float("inf")), "bounds must be finite"),
                ((0, "bad"), "expected two finite bounds"),
                ((0,), "expected two finite bounds"),
            ]:
                with self.subTest(bounds=bounds):
                    with self.assertRaisesRegex(ValueError, message):
                        read_csv(p, numeric_ranges={"age": bounds})

    def test_numeric_ranges_quality_cli(self):
        with tempfile.TemporaryDirectory() as folder:
            p = Path(folder) / "data.csv"
            p.write_text("age,amount,code=id\n22,-0.5,1\n120,0,2\n-999,NA,3\n",
                         encoding="utf-8")
            cmd = [sys.executable, "-m", "dataguard", "quality", str(p),
                   "--missing-token=-999"]
            ordinary = subprocess.run(cmd, capture_output=True, text=True, check=True)
            valid = subprocess.run(cmd + ["--numeric-range", "age=0:120",
                                           "--numeric-range", "amount=-1e2:",
                                           "--numeric-range", "code=id=:3"],
                                   capture_output=True, text=True, check=True)
            self.assertEqual(valid.stdout, ordinary.stdout)
            invalid = subprocess.run(cmd + ["--numeric-range", "age=0:100"],
                                     capture_output=True, text=True)
            self.assertEqual(invalid.returncode, 2)
            self.assertEqual(invalid.stdout, "")
            self.assertIn(f"{p}: column 'age' is above maximum 100.0 at line 3",
                          invalid.stderr)
            self.assertNotIn("Traceback", invalid.stderr)

    def test_numeric_ranges_cli_rejects_malformed_and_duplicate_specs(self):
        with tempfile.TemporaryDirectory() as folder:
            p = Path(folder) / "data.csv"
            p.write_text("age\n", encoding="utf-8")
            cmd = [sys.executable, "-m", "dataguard", "quality", str(p)]
            for flags, message in [
                (["age"], "expected NAME=MIN:MAX"),
                (["age=0:1:2"], "expected NAME=MIN:MAX"),
                (["age=:"], "at least one bound"),
                (["age=bad:1"], "bounds must be numbers"),
                (["age=0:inf"], "bounds must be finite"),
                (["age=10:0"], "minimum exceeds maximum"),
                (["age=0:10", "age=0:20"], "duplicate numeric range"),
            ]:
                with self.subTest(flags=flags):
                    args = [arg for spec in flags for arg in ("--numeric-range", spec)]
                    failed = subprocess.run(cmd + args, capture_output=True, text=True)
                    self.assertEqual(failed.returncode, 2)
                    self.assertEqual(failed.stdout, "")
                    self.assertIn(message, failed.stderr)
                    self.assertNotIn("Traceback", failed.stderr)

    def test_numeric_ranges_drift_cli_validates_both_inputs(self):
        with tempfile.TemporaryDirectory() as folder:
            reference = Path(folder) / "reference.csv"
            current = Path(folder) / "current.csv"
            cmd = [sys.executable, "-m", "dataguard", "drift", str(reference), str(current)]
            args = ["--numeric-range", "age=0:120"]
            for bad_path in (reference, current):
                with self.subTest(bad_path=bad_path):
                    reference.write_text("age\n20\n", encoding="utf-8")
                    current.write_text("age\n25\n", encoding="utf-8")
                    ordinary = subprocess.run(cmd, capture_output=True, text=True, check=True)
                    valid = subprocess.run(cmd + args, capture_output=True, text=True, check=True)
                    self.assertEqual(valid.stdout, ordinary.stdout)
                    bad_path.write_text("age\n-10\n", encoding="utf-8")
                    failed = subprocess.run(cmd + args, capture_output=True, text=True)
                    self.assertEqual(failed.returncode, 2)
                    self.assertEqual(failed.stdout, "")
                    self.assertIn(f"{bad_path}: column 'age' is below minimum", failed.stderr)
                    self.assertNotIn("Traceback", failed.stderr)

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

    def test_categorical_override_preserves_numeric_looking_labels(self):
        data = rows("001", "1", "002", "NA", "-999")
        baseline = analyze(["feature"], data, extra_missing_tokens="-999")
        self.assertEqual(baseline["columns"]["feature"]["type"], "numeric")
        for names in ("feature", (name for name in ["feature"])):
            with self.subTest(names=names):
                result = analyze(["feature"], data, extra_missing_tokens="-999",
                                 categorical_columns=names)
                self.assertEqual(result["columns"]["feature"], {
                    "type": "categorical", "missing_count": 2,
                    "missing_rate": 0.4, "unique_count": 3,
                })
                self.assertEqual(result["duplicate_row_count"], baseline["duplicate_row_count"])
        self.assertEqual(data, rows("001", "1", "002", "NA", "-999"))
        self.assertEqual(analyze(["feature"], data, extra_missing_tokens="-999"), baseline)

    def test_categorical_override_with_all_missing_values(self):
        for data in ([], rows("", "NA")):
            item = analyze(["feature"], data, categorical_columns="feature")["columns"]["feature"]
            self.assertEqual(item["type"], "categorical")
            self.assertEqual(item["unique_count"], 0)
            self.assertEqual(item["missing_count"], len(data))
            self.assertNotIn("median", item)

    def test_categorical_override_rejects_unknown_names(self):
        with self.assertRaisesRegex(ValueError, "unknown categorical columns: 'Feature', 'other'$"):
            analyze(["feature"], rows("1"), categorical_columns=["Feature", "other", "Feature"])

    def test_categorical_override_quality_cli(self):
        with tempfile.TemporaryDirectory() as folder:
            p = Path(folder) / "data.csv"
            p.write_text("code,group,age\n001,01,22\n1,02,23\n", encoding="utf-8")
            command = [sys.executable, "-m", "dataguard", "quality", str(p)]
            result = subprocess.run(
                command + ["--categorical-column", "code", "--categorical-column", "group",
                           "--require-numeric-column", "code"],
                capture_output=True, text=True, check=True)
            columns = json.loads(result.stdout)["columns"]
            self.assertEqual(columns["code"]["type"], "categorical")
            self.assertEqual(columns["code"]["unique_count"], 2)
            self.assertEqual(columns["group"]["type"], "categorical")
            self.assertEqual(columns["age"]["type"], "numeric")
            invalid = subprocess.run(command + ["--categorical-column", "Code"],
                                     capture_output=True, text=True)
            self.assertEqual(invalid.returncode, 2)
            self.assertEqual(invalid.stdout, "")
            self.assertIn("unknown categorical columns: 'Code'", invalid.stderr)
            self.assertNotIn("Traceback", invalid.stderr)

    def test_numeric_override_summarizes_finite_values_and_reports_invalid(self):
        data = rows("1", "3", "oops", "inf", "1e9999", "NA", "-999")
        baseline = analyze(["feature"], data, extra_missing_tokens="-999")
        self.assertEqual(baseline["columns"]["feature"]["type"], "categorical")
        for names in ("feature", (n for n in ["feature"])):
            result = analyze(["feature"], data, extra_missing_tokens="-999",
                             numeric_columns=names)
            self.assertEqual(result["columns"]["feature"], {
                "type": "numeric", "missing_count": 2, "missing_rate": 2/7,
                "unique_count": 5, "min": 1.0, "median": 2.0, "max": 3.0,
                "invalid_numeric_count": 3, "invalid_numeric_rate": 3/7,
            })
            self.assertEqual(result["duplicate_row_count"], baseline["duplicate_row_count"])
            json.dumps(result, allow_nan=False)
        self.assertEqual(data, rows("1", "3", "oops", "inf", "1e9999", "NA", "-999"))
        self.assertEqual(analyze(["feature"], data, extra_missing_tokens="-999"), baseline)

    def test_numeric_override_without_finite_values(self):
        for data, invalid in (([], 0), (rows("NA", ""), 0), (rows("inf", "oops", ""), 2)):
            with self.subTest(data=data):
                item = analyze(["feature"], data, numeric_columns="feature")["columns"]["feature"]
                self.assertEqual(item["type"], "numeric")
                self.assertEqual(item["invalid_numeric_count"], invalid)
                self.assertEqual(item["invalid_numeric_rate"], invalid/len(data) if data else 0)
                self.assertTrue({"min", "median", "max"}.isdisjoint(item))
                self.assertEqual(item["missing_count"], len(data) - invalid)

    def test_numeric_override_validation(self):
        with self.assertRaisesRegex(ValueError, "unknown numeric columns: 'Feature', 'other'$"):
            analyze(["feature"], rows("1"), numeric_columns=["Feature", "other", "Feature"])
        with self.assertRaisesRegex(ValueError, "cannot be both categorical and numeric: 'feature'$"):
            analyze(["feature"], rows("1"), numeric_columns="feature",
                    categorical_columns="feature")

    def test_numeric_override_quality_cli_combines_flags(self):
        with tempfile.TemporaryDirectory() as folder:
            p = Path(folder) / "data.csv"
            p.write_text("age,amount,code,visits\n22,1,001,3\nwrong,2,1,4\nNA,inf,002,5\n",
                         encoding="utf-8")
            cmd = [sys.executable, "-m", "dataguard", "quality", str(p)]
            result = subprocess.run(cmd + ["--numeric-column", "age", "--numeric-column", "amount",
                                           "--categorical-column", "code"],
                                    capture_output=True, text=True, check=True)
            columns = json.loads(result.stdout)["columns"]
            self.assertEqual(columns["age"]["type"], "numeric")
            self.assertEqual(columns["age"]["median"], 22)
            self.assertEqual(columns["age"]["invalid_numeric_count"], 1)
            self.assertEqual(columns["amount"]["invalid_numeric_count"], 1)
            self.assertEqual(columns["code"]["type"], "categorical")
            self.assertEqual(columns["visits"]["type"], "numeric")
            self.assertNotIn("invalid_numeric_count", columns["visits"])
            for flags, message in [
                (["--numeric-column", "Age"], "unknown numeric columns: 'Age'"),
                (["--numeric-column", "age", "--categorical-column", "age"], "cannot be both"),
                (["--numeric-column", "age", "--require-numeric-column", "age"],
                 "requires finite numeric values"),
            ]:
                with self.subTest(flags=flags):
                    failed = subprocess.run(cmd + flags, capture_output=True, text=True)
                    self.assertEqual(failed.returncode, 2)
                    self.assertEqual(failed.stdout, "")
                    self.assertIn(message, failed.stderr)
                    self.assertNotIn("Traceback", failed.stderr)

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

    def test_categorical_override_changes_numeric_label_drift(self):
        ref = rows("01", "02", "-999")
        cur = rows("1", "2", "NA")
        args = (["feature"], ref, ["feature"], cur)
        old = compare(*args, extra_missing_tokens="-999")["features"]["feature"]
        self.assertEqual(old["reference_type"], "numeric")
        self.assertEqual(old["js_divergence"], 0)
        new = compare(*args, extra_missing_tokens="-999",
                      categorical_columns=(n for n in ["feature"]))["features"]["feature"]
        self.assertEqual(new["reference_type"], "categorical")
        self.assertEqual(new["js_divergence"], 1)
        self.assertTrue(new["distribution_drift"])
        self.assertEqual(new["invalid_numeric_count"], 0)
        self.assertAlmostEqual(new["reference_missing_rate"], 1/3)
        self.assertAlmostEqual(new["current_missing_rate"], 1/3)

    def test_categorical_override_missing_current_header_and_unknown_reference(self):
        result = compare(["feature"], rows("1"), ["new"], [{"new": "2"}],
                         categorical_columns="feature")
        self.assertEqual(result["missing_columns"], ["feature"])
        self.assertEqual(result["new_columns"], ["new"])
        self.assertEqual(result["features"], {})
        with self.assertRaisesRegex(ValueError, "unknown categorical columns: 'new'"):
            compare(["feature"], rows("1"), ["new"], [{"new": "2"}],
                    categorical_columns="new")

    def test_categorical_override_empty_distribution(self):
        for left, right in [(rows("NA"), rows("1")), (rows("1"), rows(""))]:
            item = compare(["feature"], left, ["feature"], right,
                           categorical_columns="feature")["features"]["feature"]
            self.assertEqual(item["reference_type"], "categorical")
            self.assertIsNone(item["js_divergence"])
            self.assertIsNone(item["distribution_drift"])
            self.assertEqual(item["invalid_numeric_count"], 0)

    def test_categorical_override_drift_cli(self):
        with tempfile.TemporaryDirectory() as folder:
            reference = Path(folder) / "reference.csv"
            current = Path(folder) / "current.csv"
            reference.write_text("code,other\n01,1\n02,2\n", encoding="utf-8")
            current.write_text("code,other\n1,1\n2,2\n", encoding="utf-8")
            command = [sys.executable, "-m", "dataguard", "drift", str(reference), str(current)]
            result = subprocess.run(command + ["--categorical-column", "code"],
                                    capture_output=True, text=True, check=True)
            features = json.loads(result.stdout)["features"]
            self.assertEqual(features["code"]["reference_type"], "categorical")
            self.assertEqual(features["code"]["js_divergence"], 1)
            self.assertEqual(features["other"]["reference_type"], "numeric")
            self.assertEqual(features["other"]["js_divergence"], 0)
            invalid = subprocess.run(command + ["--categorical-column", "Code"],
                                     capture_output=True, text=True)
            self.assertEqual(invalid.returncode, 2)
            self.assertEqual(invalid.stdout, "")
            self.assertIn("unknown categorical columns: 'Code'", invalid.stderr)

    def test_numeric_override_drift_uses_finite_values_in_both_samples(self):
        ref = rows("4", "4", "bad", "inf", "-999")
        cur = rows("5", "5", "wrong", "NA", "-999")
        args = (["feature"], ref, ["feature"], cur)
        ordinary = compare(*args, extra_missing_tokens="-999")["features"]["feature"]
        self.assertEqual(ordinary["reference_type"], "categorical")
        result = compare(*args, extra_missing_tokens="-999",
                         numeric_columns=(n for n in ["feature"]))["features"]["feature"]
        self.assertEqual(result["reference_type"], "numeric")
        self.assertEqual(result["js_divergence"], 1)
        self.assertTrue(result["distribution_drift"])
        self.assertEqual(result["reference_invalid_numeric_count"], 2)
        self.assertEqual(result["reference_invalid_numeric_rate"], 0.4)
        self.assertEqual(result["invalid_numeric_count"], 1)
        self.assertEqual(result["invalid_numeric_rate"], 0.2)
        self.assertEqual(result["reference_missing_rate"], 0.2)
        self.assertEqual(result["current_missing_rate"], 0.4)
        self.assertEqual(result["missing_rate_change"], 0.2)

    def test_numeric_override_no_finite_reference_or_current(self):
        for ref, cur, ref_invalid, cur_invalid in [
            (rows("NA"), rows("1"), 0, 0),
            (rows("bad"), rows("1"), 1, 0),
            (rows("1"), rows("bad"), 0, 1),
            ([], [], 0, 0),
        ]:
            with self.subTest(ref=ref, cur=cur):
                item = compare(["feature"], ref, ["feature"], cur,
                               numeric_columns="feature")["features"]["feature"]
                self.assertEqual(item["reference_type"], "numeric")
                self.assertIsNone(item["js_divergence"])
                self.assertIsNone(item["distribution_drift"])
                self.assertEqual(item["reference_invalid_numeric_count"], ref_invalid)
                self.assertEqual(item["invalid_numeric_count"], cur_invalid)
                json.dumps(item, allow_nan=False)

    def test_numeric_override_schema_change_and_validation(self):
        result = compare(["feature"], rows("1"), ["new"], [{"new": "2"}],
                         numeric_columns="feature")
        self.assertEqual(result["missing_columns"], ["feature"])
        self.assertEqual(result["new_columns"], ["new"])
        self.assertEqual(result["features"], {})
        with self.assertRaisesRegex(ValueError, "unknown numeric columns: 'new'"):
            compare(["feature"], rows("1"), ["new"], [{"new": "2"}],
                    numeric_columns="new")
        with self.assertRaisesRegex(ValueError, "cannot be both categorical and numeric"):
            compare(["feature"], rows("1"), ["feature"], rows("2"),
                    categorical_columns="feature", numeric_columns="feature")

    def test_numeric_override_drift_cli(self):
        with tempfile.TemporaryDirectory() as folder:
            reference = Path(folder) / "reference.csv"
            current = Path(folder) / "current.csv"
            reference.write_text("age,code\n4,001\nbad,002\n", encoding="utf-8")
            current.write_text("age,code\n4,1\nwrong,2\n", encoding="utf-8")
            cmd = [sys.executable, "-m", "dataguard", "drift", str(reference), str(current)]
            result = subprocess.run(cmd + ["--numeric-column", "age", "--categorical-column", "code"],
                                    capture_output=True, text=True, check=True)
            features = json.loads(result.stdout)["features"]
            self.assertEqual(features["age"]["reference_type"], "numeric")
            self.assertEqual(features["age"]["reference_invalid_numeric_count"], 1)
            self.assertEqual(features["age"]["invalid_numeric_count"], 1)
            self.assertEqual(features["age"]["js_divergence"], 0)
            self.assertEqual(features["code"]["reference_type"], "categorical")
            self.assertEqual(features["code"]["js_divergence"], 1)
            self.assertNotIn("reference_invalid_numeric_count", features["code"])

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
