# DataGuard ML

A lightweight, dependency-free Python command-line toolkit for auditing CSV data quality and measuring feature distribution drift. Built for students and practitioners who want a transparent, reproducible first check before running a model on new data.

## Features

- Row/column counts, duplicate rows, missingness and unique value counts
- Numeric summaries (minimum, median, maximum) and simple column type inference
- Reference-to-current distribution comparisons using Jensen–Shannon divergence
- Reports missing/new columns and invalid numeric entries
- Machine-readable JSON output; runs locally without uploading datasets

## Quick start

Requires Python 3.10 or later; no additional packages required. From the repository directory:

```bash
python -m dataguard quality examples/reference.csv
python -m dataguard drift examples/reference.csv examples/current.csv
python -m dataguard drift examples/reference.csv examples/current.csv --threshold 0.15 --output report.json
```

The example datasets are synthetic. Replace them with your own CSV files (one header row, UTF-8 encoding). CSV parsing rejects inconsistent field counts and malformed quoting detected by the strict parser (such as unterminated quoted fields), rather than generating a misleading report. Properly quoted commas, escaped quotes and multiline fields remain supported.

## Python API

```python
from dataguard import analyze, compare, read_csv

reference = read_csv("examples/reference.csv")
current = read_csv("examples/current.csv")

print(analyze(*reference))
print(compare(*reference, *current))
```

## Interpretation

Features inferred as numeric from the reference dataset use reference-based approximate quantile bins; categorical features use the union of observed category labels. Both are compared using Jensen–Shannon divergence (base 2), which has a range of 0–1. A score of zero means identical binned distributions; higher scores indicate a greater discrepancy. A user-configurable threshold (default 0.1) flags scores above it. This is a descriptive heuristic, not a statistical significance test or a universal recommendation.

Missing values (empty strings, NA, N/A, null, none, nan, ignoring case) are excluded from distributions and tracked separately. Reference-numeric columns report invalid current values separately. When either sample has no usable values, the drift result is null. Schema changes are reported explicitly.

## Limitations

This initial release loads CSV files into memory. Inferred types may be unsuitable for numeric IDs or mixed-type columns. Categorical high-cardinality data may produce noisy scores. Binning can hide fine-grained numeric shifts, and sample size is not modeled. It does not measure model accuracy or detect concept drift. Outputs should be interpreted alongside domain knowledge and sample sizes.

## Testing

```bash
python -m unittest discover -s tests -v
```

## Contributions

Bug reports, reproducible examples and pull requests are welcome. Read [CONTRIBUTING.md](CONTRIBUTING.md) for suggested contribution steps.

This is an early-stage open-source project. See [LICENSE](LICENSE) for licensing.

The initial implementation was developed with ChatGPT assistance. Feedback, issue reports, and real-world testing are welcome.
