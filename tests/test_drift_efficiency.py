"""Regression checks for drift comparisons without unused quality summaries."""
import unittest
from unittest.mock import patch

from dataguard import analyze, compare
from dataguard import core


class DriftEfficiencyTests(unittest.TestCase):
    def test_comparison_does_not_compute_full_quality_summaries(self):
        # Numeric, forced categorical, mixed-type, all-missing and unshared
        # columns exercise the report paths without invoking full quality.
        rf = ["amount", "code", "mixed", "unknown", "old"]
        cf = ["amount", "code", "mixed", "unknown", "new"]
        reference = [
            dict(zip(rf, row)) for row in [
                ("4", "001", "1", "NA", "100"),
                ("4", "001", "bad", "", "200"),
                ("bad", "NA", "2", "-999", "300"),
                ("NA", "002", "NA", "null", "400"),
            ]
        ]
        current = [
            dict(zip(cf, row)) for row in [
                ("5", "1", "1", "10", "200"),
                ("5", "1", "bad", "20", "300"),
                ("oops", "NA", "2", "30", "400"),
                ("-999", "2", "NA", "40", "500"),
            ]
        ]
        options = dict(extra_missing_tokens="-999", numeric_columns="amount",
                       categorical_columns="code")
        with patch.object(core, "_analyze", side_effect=AssertionError("unused quality summary")):
            report = compare(iter(rf), iter(reference), iter(cf), iter(current), **options)
        self.assertEqual(report["reference_row_count"], 4)
        self.assertEqual(report["current_row_count"], 4)
        self.assertEqual(report["missing_columns"], ["old"])
        self.assertEqual(report["new_columns"], ["new"])
        features = report["features"]
        self.assertEqual(list(features), ["amount", "code", "mixed", "unknown"])
        self.assertEqual(features["amount"], {
            "reference_type": "numeric",
            "js_divergence": 1.0,
            "distribution_drift": True,
            "reference_missing_rate": 0.25,
            "current_missing_rate": 0.25,
            "missing_rate_change": 0.0,
            "invalid_numeric_count": 1,
            "invalid_numeric_rate": 0.25,
            "reference_invalid_numeric_count": 1,
            "reference_invalid_numeric_rate": 0.25,
        })
        self.assertEqual(features["code"]["reference_type"], "categorical")
        self.assertAlmostEqual(features["code"]["js_divergence"], 1.0)
        self.assertEqual(features["mixed"]["reference_type"], "categorical")
        self.assertEqual(features["mixed"]["js_divergence"], 0.0)
        self.assertEqual(features["unknown"]["reference_type"], "unknown")
        self.assertIsNone(features["unknown"]["js_divergence"])
        self.assertEqual(features["unknown"]["reference_missing_rate"], 1.0)
        self.assertEqual(features["unknown"]["current_missing_rate"], 0.0)
        for field in ("code", "mixed", "unknown"):
            self.assertNotIn("reference_invalid_numeric_count", features[field])

    def test_numeric_parsing_is_only_for_relevant_values_and_not_repeated(self):
        reference = [{"number": "101", "category": "301", "old": "501"}]
        current = [{"number": "202", "category": "402", "new": "602"}]
        # An explicitly categorical feature and nonshared headers don't
        # require numeric parsing. Numeric reference and current values are
        # parsed once each for inference and distribution comparison.
        with patch.object(core, "_number", wraps=core._number) as parse:
            compare(list(reference[0]), reference, list(current[0]), current,
                    categorical_columns="category")
        self.assertEqual([call.args[0] for call in parse.call_args_list], ["101", "202"])

    def test_shared_classification_retains_quality_and_drift_type_semantics(self):
        fields = ["inferred", "mixed", "missing", "forced_numeric", "forced_category"]
        rows = [
            dict(zip(fields, ("1", "2", "", "bad", "01"))),
            dict(zip(fields, ("3", "word", "NA", "4", "1"))),
            dict(zip(fields, ("NA", "NA", "-999", "5", "NA"))),
        ]
        options = dict(extra_missing_tokens="-999", numeric_columns="forced_numeric",
                       categorical_columns="forced_category")
        quality = analyze(fields, rows, **options)["columns"]
        drift = compare(fields, rows, fields, rows, **options)["features"]
        expected = {
            "inferred": "numeric", "mixed": "categorical", "missing": "unknown",
            "forced_numeric": "numeric", "forced_category": "categorical",
        }
        for field, kind in expected.items():
            with self.subTest(field=field):
                self.assertEqual(quality[field]["type"], kind)
                self.assertEqual(drift[field]["reference_type"], kind)
                self.assertEqual(quality[field]["missing_rate"], drift[field]["reference_missing_rate"])
                self.assertEqual(drift[field]["js_divergence"], None if kind == "unknown" else 0.0)
        self.assertEqual(quality["inferred"]["median"], 2.0)
        self.assertEqual(quality["forced_numeric"]["median"], 4.5)
        self.assertEqual(quality["forced_numeric"]["invalid_numeric_count"], 1)
        self.assertEqual(drift["forced_numeric"]["reference_invalid_numeric_count"], 1)


if __name__ == "__main__":
    unittest.main()
