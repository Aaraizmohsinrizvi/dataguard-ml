import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from dataguard.schema import load_schema


class SchemaTests(unittest.TestCase):
    def run_cli(self, *args):
        return subprocess.run([sys.executable, "-m", "dataguard", *map(str, args)],
                              capture_output=True, text=True)

    def test_schema_matches_individual_flags_for_quality_and_drift(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            reference, current = root / "reference.csv", root / "current.csv"
            reference.write_text("age,visits,region\n22,1,north\n-999,2,south\n", encoding="utf-8")
            current.write_text("age,visits,region\nUNKNOWN,3,west\n30,4,north\n", encoding="utf-8")
            schema = root / "schema.json"
            schema.write_text(json.dumps({
                "required_columns": ["region"],
                "numeric_columns": ["age"],
                "nonmissing_columns": ["region", "visits"],
                "numeric_ranges": {"age": [0, 120], "visits": [0, None]},
                "allowed_values": {"region": ["north", "south", "west"]},
                "extra_missing_tokens": ["-999", "unknown"],
            }), encoding="utf-8")
            flags = [
                "--require-column", "region", "--require-numeric-column", "age",
                "--nonmissing-column", "region", "--nonmissing-column", "visits",
                "--numeric-range", "age=0:120", "--numeric-range", "visits=0:",
                "--allow-value", "region", "north", "--allow-value", "region", "south",
                "--allow-value", "region", "west", "--missing-token=-999",
                "--missing-token", "unknown",
            ]
            for command in [("quality", reference), ("drift", reference, current)]:
                with self.subTest(command=command):
                    manual = self.run_cli(*command, *flags, "--numeric-column", "age")
                    configured = self.run_cli(*command, "--schema", schema, "--numeric-column", "age")
                    self.assertEqual(manual.returncode, 0, manual.stderr)
                    self.assertEqual(configured.returncode, 0, configured.stderr)
                    self.assertEqual(configured.stdout, manual.stdout)
                    report = json.loads(configured.stdout)
                    if command[0] == "quality":
                        self.assertEqual(report["columns"]["age"]["missing_count"], 1)
                    else:
                        self.assertEqual(report["features"]["age"]["reference_missing_rate"], 0.5)
                        self.assertEqual(report["features"]["age"]["current_missing_rate"], 0.5)

    def test_schema_checks_both_inputs_and_all_rules(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            reference, current = root / "reference.csv", root / "current.csv"
            schema = root / "schema.json"
            schema.write_text(json.dumps({
                "required_columns": ["id"],
                "numeric_columns": ["age"],
                "nonmissing_columns": ["region"],
                "numeric_ranges": {"amount": [0, 100]},
                "allowed_values": {"region": ["north"]},
            }), encoding="utf-8")
            for bad_path in (reference, current):
                for bad, message in [
                    ("age,amount,region\n22,0,north\n", "missing required columns: 'id'"),
                    ("id,age,amount,region\n1,wrong,0,north\n", "requires finite numeric values"),
                    ("id,age,amount,region\n1,22,0,NA\n", "requires a nonmissing value"),
                    ("id,age,amount,region\n1,22,101,north\n", "above maximum"),
                    ("id,age,amount,region\n1,22,0,private-label\n", "contains a disallowed value"),
                ]:
                    with self.subTest(bad_path=bad_path, message=message):
                        for path in (reference, current):
                            path.write_text("id,age,amount,region\n1,22,0,north\n", encoding="utf-8")
                        bad_path.write_text(bad, encoding="utf-8")
                        result = self.run_cli("drift", reference, current, "--schema", schema)
                        self.assertEqual(result.returncode, 2)
                        self.assertEqual(result.stdout, "")
                        self.assertIn(str(bad_path), result.stderr)
                        self.assertIn(message, result.stderr)
                        self.assertNotIn("private-label", result.stderr)
                        self.assertNotIn("Traceback", result.stderr)

    def test_schema_rejects_malformed_and_ambiguous_configurations(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "schema.json"
            for content, message in [
                ('[1]', "must be a JSON object"),
                ('{"required_columns": ["x"]', "invalid schema"),
                ('{"required_columns": [], "required_columns": ["x"]}', "duplicate schema key"),
                ('{"numeric_ranges": {"x": [0, 1], "x": [1, 2]}}', "duplicate schema key"),
                ('{"numeric_ranges": {"x": [0, NaN]}}', "finite JSON numbers"),
                ('{"requred_columns": ["x"]}', "unknown schema key"),
                ('{"required_columns": "x"}', "array of strings"),
                ('{"numeric_columns": [true]}', "array of strings"),
                ('{"extra_missing_tokens": null}', "array of strings"),
                ('{"allowed_values": {"x": "a"}}', "arrays of strings"),
                ('{"numeric_ranges": {"x": [true, 2]}}', "pairs of numbers or null"),
                ('{"numeric_ranges": {"x": [0, "2"]}}', "pairs of numbers or null"),
                ('{"numeric_ranges": {"x": [0]}}', "pairs of numbers or null"),
            ]:
                with self.subTest(content=content):
                    path.write_text(content, encoding="utf-8")
                    with self.assertRaisesRegex(ValueError, message) as error:
                        load_schema(path)
                    self.assertIn(str(path), str(error.exception))

    def test_schema_rejects_invalid_rule_values_in_reader(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            data, schema = root / "data.csv", root / "schema.json"
            data.write_text("x\n", encoding="utf-8")
            for rules, message in [
                ({"numeric_ranges": {"x": [10, 0]}}, "minimum exceeds maximum"),
                ({"numeric_ranges": {"x": [None, None]}}, "at least one bound"),
                ({"allowed_values": {"x": []}}, "at least one allowed value"),
                ({"allowed_values": {"x": ["na"]}}, "cannot include missing tokens"),
            ]:
                with self.subTest(rules=rules):
                    schema.write_text(json.dumps(rules), encoding="utf-8")
                    result = self.run_cli("quality", data, "--schema", schema)
                    self.assertEqual(result.returncode, 2)
                    self.assertEqual(result.stdout, "")
                    self.assertIn(message, result.stderr)
                    self.assertNotIn("Traceback", result.stderr)

    def test_schema_conflicting_flags_fail_instead_of_overriding_rules(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            data, schema = root / "data.csv", root / "schema.json"
            data.write_text("x\n1\n", encoding="utf-8")
            schema.write_text('{"required_columns": ["x"]}', encoding="utf-8")
            for flags in [
                ["--require-column", "x"], ["--require-numeric-column", "x"],
                ["--nonmissing-column", "x"], ["--numeric-range", "x=0:1"],
                ["--allow-value", "x", "1"], ["--missing-token", "1"],
            ]:
                with self.subTest(flags=flags):
                    result = self.run_cli("quality", data, "--schema", schema, *flags)
                    self.assertEqual(result.returncode, 2)
                    self.assertEqual(result.stdout, "")
                    self.assertIn("--schema cannot be combined", result.stderr)
                    self.assertNotIn("Traceback", result.stderr)

    def test_schema_file_errors_and_empty_schema(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            data, schema = root / "data.csv", root / "schema.json"
            data.write_text("x\n1\n", encoding="utf-8")
            missing = self.run_cli("quality", data, "--schema", schema)
            self.assertEqual(missing.returncode, 2)
            self.assertIn(str(schema), missing.stderr)
            schema.write_text("{", encoding="utf-8")
            malformed = self.run_cli("quality", data, "--schema", schema)
            self.assertEqual(malformed.returncode, 2)
            self.assertEqual(malformed.stdout, "")
            self.assertIn("invalid schema", malformed.stderr)
            self.assertNotIn("Traceback", malformed.stderr)
            schema.write_text("{}", encoding="utf-8-sig")
            self.assertEqual(load_schema(schema), {})
            ordinary = self.run_cli("quality", data)
            configured = self.run_cli("quality", data, "--schema", schema)
            self.assertEqual(configured.returncode, 0, configured.stderr)
            self.assertEqual(configured.stdout, ordinary.stdout)


if __name__ == "__main__":
    unittest.main()
