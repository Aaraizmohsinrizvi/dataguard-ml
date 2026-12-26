# DataGuard ML

A lightweight, dependency-free Python command-line toolkit for auditing CSV data quality and measuring feature distribution drift. Built for students and practitioners who want a transparent, reproducible first check before running a model on new data.

## Features

- Row/column counts, duplicate rows, missingness and unique value counts
- Numeric summaries (minimum, median, maximum) and simple column type inference
- Reference-to-current distribution comparisons using Jensen–Shannon divergence
- Reports missing/new columns and invalid numeric entries
- Optional required-column and finite numeric-value validation for input CSVs
- Configurable additional missing-value tokens
- Optional categorical overrides for numeric-looking labels
- Machine-readable JSON output; runs locally without uploading datasets

## Quick start

Requires Python 3.10 or later; no additional packages required. From the repository directory:

```bash
python -m dataguard quality examples/reference.csv
python -m dataguard drift examples/reference.csv examples/current.csv
python -m dataguard drift examples/reference.csv examples/current.csv --threshold 0.15 --output report.json
```

The example datasets are synthetic. Replace them with your own CSV files (one header row, UTF-8 encoding). CSV parsing rejects inconsistent field counts and malformed quoting detected by the strict parser (such as unterminated quoted fields), rather than generating a misleading report. Properly quoted commas, escaped quotes and multiline fields remain supported.

### Require specific columns (optional)

Use the repeatable `--require-column NAME` flag to reject datasets that are missing essential columns:

```bash
python -m dataguard quality examples/reference.csv --require-column age --require-column region
python -m dataguard drift examples/reference.csv examples/current.csv --require-column age
```

For drift, each required column must exist in both CSV files. Names match the header exactly (case-sensitive), and additional columns are allowed. A missing required column produces a clear error and exit status 2. Without the flag, the existing behavior and JSON reports are unchanged. This check validates column presence, not the values or data types within those columns.

### Require numeric columns (optional)

When a field must be numeric, use the repeatable `--require-numeric-column NAME` flag:

```bash
python -m dataguard quality examples/reference.csv --require-numeric-column age
python -m dataguard drift examples/reference.csv examples/current.csv --require-numeric-column age --require-numeric-column visits
```

Every named numeric column must exist in each input CSV. All nonmissing cells must parse as finite numbers; ordinary missing tokens (including blank cells, NA and NaN) remain permitted. Text, infinity and numeric overflow are rejected with exit status 2 and a file, column and line diagnostic. The checks are opt-in and do not convert cell values or change report structure. They do not enforce nonmissing values, integer-only data or numeric ranges.

### Recognize additional missing-value tokens (optional)

Some datasets use custom sentinels such as `-999` or `UNKNOWN` to represent missing data. The repeatable `--missing-token TOKEN` option adds these to the standard missing-value set:

```bash
python -m dataguard quality examples/reference.csv --missing-token=-999 --missing-token UNKNOWN
python -m dataguard drift examples/reference.csv examples/current.csv --require-numeric-column age --missing-token=-999
```

Extra tokens are matched after trimming whitespace and ignoring case. They apply to every column in both input datasets, including numeric validation and drift. Only supply tokens that truly represent missing data in your dataset: a legitimate `-999` reading, for example, would otherwise be excluded. These flags do not replace the default tokens, change raw CSV values or change how duplicate rows are counted. The synthetic examples above do not contain the custom sentinels, so their reports will be unchanged.

### Treat numeric-looking labels as categorical (optional)

Codes such as postal codes or encoded categories can look numeric without representing a measurement. Use the repeatable `--categorical-column NAME` flag to compare their labels instead of numeric bins. For illustration, treat the existing example's `visits` values as labels (normally they would be counts):

```bash
python -m dataguard quality examples/reference.csv --categorical-column visits
python -m dataguard drift examples/reference.csv examples/current.csv --categorical-column visits
```

Names must match headers exactly and are case-sensitive. For drift, they must exist in the reference; a column missing from the current input is still reported as a schema change. Unknown names produce exit status 2. Named columns are reported as categorical even when all their values are missing, with no numeric summary and a null drift score if either sample has no usable values. Labels retain their spelling (for example, `001` and `1` are distinct), after the usual whitespace trimming and missing-value exclusion. Numeric validation, if requested separately, checks cell values but does not choose the analysis type. Unspecified columns still use inference.

## Python API

```python
from dataguard import analyze, compare, read_csv

extra = ["-999", "UNKNOWN"]
reference = read_csv("examples/reference.csv", extra_missing_tokens=extra)
current = read_csv("examples/current.csv", required_columns=["region"],
                   numeric_columns=["age"], extra_missing_tokens=extra)

print(analyze(*reference, extra_missing_tokens=extra))
print(compare(*reference, *current, extra_missing_tokens=extra,
              categorical_columns=["visits"]))
```

## Interpretation

Features inferred as numeric (unless overridden as categorical) from the reference dataset use reference-based approximate quantile bins; categorical features use the union of observed category labels. Both are compared using Jensen–Shannon divergence (base 2), which has a range of 0–1. A score of zero means identical binned distributions; higher scores indicate a greater discrepancy. A user-configurable threshold (default 0.1) flags scores above it. This is a descriptive heuristic, not a statistical significance test or a universal recommendation.

Missing values (empty strings, NA, N/A, null, none, nan, and any extra configured tokens, ignoring case) are excluded from distributions and tracked separately. Reference-numeric columns report invalid current values separately. When either sample has no usable values, the drift result is null. Schema changes are reported explicitly.

## Limitations

This initial release loads CSV files into memory. Inferred types may be unsuitable for numeric IDs or mixed-type columns; categorical overrides are supported, but forcing numeric analysis is not yet supported. Categorical high-cardinality data may produce noisy scores. Binning can hide fine-grained numeric shifts, and sample size is not modeled. It does not measure model accuracy or detect concept drift. Outputs should be interpreted alongside domain knowledge and sample sizes.

## Testing

```bash
python -m unittest discover -s tests -v
```

## Contributions

Bug reports, reproducible examples and pull requests are welcome. Read [CONTRIBUTING.md](CONTRIBUTING.md) for suggested contribution steps.

This is an early-stage open-source project. See [LICENSE](LICENSE) for licensing.

The initial implementation was developed with ChatGPT assistance. Feedback, issue reports, and real-world testing are welcome.
