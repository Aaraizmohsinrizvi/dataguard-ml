# DataGuard ML

A lightweight, dependency-free Python command-line toolkit for auditing CSV data quality and measuring feature distribution drift. Built for students and practitioners who want a transparent, reproducible first check before running a model on new data.

## Features

- Row/column counts, duplicate rows, missingness and unique value counts
- Numeric summaries (minimum, median, maximum) and simple column type inference
- Reference-to-current distribution comparisons using Jensen–Shannon divergence
- Reports missing/new columns and invalid numeric entries
- Optional CSV schema checks: required columns, nonmissing values, finite numeric values, inclusive numeric ranges and allowed labels, with reusable JSON configurations
- Configurable additional missing-value tokens
- Optional numeric and categorical type overrides for mixed data and numeric-looking labels
- Optional reproducible row sampling for larger CSV files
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

### Require nonmissing values (optional)

When a field must be present in every data row, use the repeatable `--nonmissing-column NAME` flag:

```bash
python -m dataguard quality examples/reference.csv --nonmissing-column age
python -m dataguard drift examples/reference.csv examples/current.csv --nonmissing-column region --nonmissing-column visits
```

Unlike `--require-column`, this checks both the exact, case-sensitive header and every parsed data row. Empty or whitespace-only cells, standard missing tokens and additional tokens specified with `--missing-token` are rejected in the named columns. For drift, both inputs must satisfy the check. Violations exit with status 2; a missing-cell diagnostic includes the file, column and line, not the cell contents.

This is an opt-in completeness check for individual cells, not a row-count or data-type constraint; a header-only CSV with the required columns is still accepted, and blank lines are skipped by the CSV reader. Combine it with numeric and range validation when a field must be both present and valid. Other columns remain unaffected, and successful checks do not modify raw values or reports.

### Require numeric columns (optional)

When a field must be numeric, use the repeatable `--require-numeric-column NAME` flag:

```bash
python -m dataguard quality examples/reference.csv --require-numeric-column age
python -m dataguard drift examples/reference.csv examples/current.csv --require-numeric-column age --require-numeric-column visits
```

Every named numeric column must exist in each input CSV. All nonmissing cells must parse as finite numbers; ordinary missing tokens (including blank cells, NA and NaN) remain permitted. Text, infinity and numeric overflow are rejected with exit status 2 and a file, column and line diagnostic. The checks are opt-in and do not convert cell values or change report structure. They do not enforce integer-only data. Nonmissing values and numeric ranges can be required separately.

### Require numeric ranges (optional)

Use the repeatable `--numeric-range NAME=MIN:MAX` flag when a column must stay within a known domain. For example, to require ages from 0 to 120 and nonnegative visit counts:

```bash
python -m dataguard quality examples/reference.csv --numeric-range age=0:120
python -m dataguard drift examples/reference.csv examples/current.csv --numeric-range age=0:120 --numeric-range visits=0:
```

Bounds are inclusive and use finite floating-point numbers. Omit either bound for a one-sided range (for example, `visits=0:` or `visits=:100`), but not both. A range automatically requires the column and finite numeric nonmissing values; for drift, both inputs are checked. Custom and standard missing tokens skip the range check unless the column is also required to be nonmissing; this is not an integer-only constraint. Unknown headers, invalid ranges, duplicate specifications and out-of-range values are errors with exit status 2. Cell errors identify the file, column and line without displaying the offending value. A successful validation does not modify cells or reports, and does not override the analysis type.

### Restrict columns to allowed labels (optional)

When a field must contain one of a known set of labels, use the repeatable `--allow-value NAME VALUE` flag. Repeat the flag for each allowed value in each column:

```bash
python -m dataguard quality examples/reference.csv --allow-value region north --allow-value region south
python -m dataguard drift examples/reference.csv examples/current.csv --allow-value region north --allow-value region south --allow-value region west
```

Names match exact headers; allowed values match case-sensitive strings after trimming leading and trailing whitespace (for example, `001` is distinct from `1`). Quote labels with spaces in the shell. For labels that look like command-line options, use the Python API or a JSON schema file. This check requires each named header, and both inputs must pass in drift mode. Unknown labels cause exit status 2 with the file, column and line, without printing the offending cell.

Recognized standard or custom missing tokens bypass the check unless the column is also required to be nonmissing. Do not list missing tokens as allowed labels: those configurations are rejected. The constraint does not change the inferred feature type, raw cells or report structure. Combine it with `--categorical-column` if labels that look numeric must be analyzed categorically.

### Recognize additional missing-value tokens (optional)

Some datasets use custom sentinels such as `-999` or `UNKNOWN` to represent missing data. The repeatable `--missing-token TOKEN` option adds these to the standard missing-value set:

```bash
python -m dataguard quality examples/reference.csv --missing-token=-999 --missing-token UNKNOWN
python -m dataguard drift examples/reference.csv examples/current.csv --require-numeric-column age --missing-token=-999
```

Extra tokens are matched after trimming whitespace and ignoring case. They apply to every column in both input datasets, including numeric, nonmissing and allowed-label validation, and drift. Only supply tokens that truly represent missing data in your dataset: a legitimate `-999` reading, for example, would otherwise be excluded. These flags do not replace the default tokens, change raw CSV values or change how duplicate rows are counted. The synthetic examples above do not contain the custom sentinels, so their reports will be unchanged.

### Reuse validation rules with a JSON file (optional)

Save repeated validation settings in a UTF-8 JSON object and pass it to either command using `--schema`. The repository includes [examples/schema.json](examples/schema.json):

```bash
python -m dataguard quality examples/reference.csv --schema examples/schema.json
python -m dataguard drift examples/reference.csv examples/current.csv --schema examples/schema.json --threshold 0.15
```

The example requires complete region and visit values, finite ages between 0 and 120 when present, nonnegative visits, and known region labels. All keys are optional; an omitted key adds no constraint. The supported keys match the Python reader's validation arguments:

| Key | JSON value |
| --- | --- |
| `required_columns` | Array of exact header names |
| `numeric_columns` | Array of headers requiring finite numeric nonmissing values |
| `nonmissing_columns` | Array of headers requiring nonmissing cells |
| `extra_missing_tokens` | Array of additional missing-token strings |
| `numeric_ranges` | Object mapping headers to inclusive `[min, max]` pairs (one may be `null`) |
| `allowed_values` | Object mapping headers to nonempty arrays of allowed label strings |

This is a DataGuard-specific configuration format, not the general JSON Schema standard. Both datasets must satisfy the same rules in drift mode. Custom missing tokens also apply to report analysis. Do not combine `--schema` with individual validation flags or `--missing-token`: conflicting settings are rejected instead of silently overriding rules. Analysis and output flags such as `--numeric-column`, `--categorical-column`, `--threshold`, and `--output` are still allowed. Malformed files, unknown or duplicate keys, invalid rule values, and data violations produce exit status 2. Successful validation leaves raw values and report structure unchanged.

### Treat numeric-looking labels as categorical (optional)

Codes such as postal codes or encoded categories can look numeric without representing a measurement. Use the repeatable `--categorical-column NAME` flag to compare their labels instead of numeric bins. For illustration, treat the existing example's `visits` values as labels (normally they would be counts):

```bash
python -m dataguard quality examples/reference.csv --categorical-column visits
python -m dataguard drift examples/reference.csv examples/current.csv --categorical-column visits
```

Names must match headers exactly and are case-sensitive. For drift, they must exist in the reference; a column missing from the current input is still reported as a schema change. Unknown names produce exit status 2. Named columns are reported as categorical even when all their values are missing, with no numeric summary and a null drift score if either sample has no usable values. Labels retain their spelling (for example, `001` and `1` are distinct), after the usual whitespace trimming and missing-value exclusion. Numeric validation, if requested separately, checks cell values but does not choose the analysis type. Unspecified columns still use inference.

### Analyze mixed-type measurements as numeric (optional)

When a measurement column contains some invalid text or nonfinite numbers, ordinary inference may classify it as categorical. The repeatable `--numeric-column NAME` option explicitly selects numeric analysis while reporting invalid cells instead of rejecting the file:

```bash
python -m dataguard quality examples/reference.csv --numeric-column age
python -m dataguard drift examples/reference.csv examples/current.csv --numeric-column age --categorical-column region
```

- Quality: minimum, median and maximum use finite numeric values only. Explicit numeric columns also report `invalid_numeric_count` and `invalid_numeric_rate`. If no finite values remain, the type is still numeric, but the three summary fields are omitted.
- Drift: reference bins and both distributions use only finite numeric values. The existing `invalid_numeric_count` and `invalid_numeric_rate` refer to the current dataset; explicitly numeric features additionally report `reference_invalid_numeric_count` and `reference_invalid_numeric_rate`. If either sample has no finite values, the drift score and flag are null.
- Invalid values are nonmissing cells that do not parse as finite numbers. Rates use the total row count, or zero for an empty dataset. Missingness, unique-value counts and duplicate-row counts keep their existing meanings. Inspect invalid and missing rates alongside drift scores.

As with categorical overrides, names match exact headers (reference headers for drift), missing current columns are reported as schema changes, and unknown names are errors. A column cannot be both explicitly numeric and categorical. Without an override, inference and report structure remain unchanged. Unlike `--numeric-column`, `--require-numeric-column` enforces strict CSV validation and rejects invalid cells.

### Sample larger CSV files (optional)

By default, DataGuard analyzes every row. To limit retained data rows, use a positive integer `--sample-size N`:

```bash
python -m dataguard quality examples/reference.csv --sample-size 4 --sample-seed 123
python -m dataguard drift examples/reference.csv examples/current.csv --sample-size 4 --sample-seed 123 --schema examples/schema.json
```

Reservoir sampling reads the entire CSV, retains at most `N` rows per input, and selects uniformly without replacement. Files with at most `N` data rows are retained in full, including header-only files (zero rows). All CSV parsing and requested schema checks still apply to every row, even rows not selected. This bounds retained rows, not total process memory or reading time.

The optional integer `--sample-seed` defaults to 0; it requires `--sample-size`. Use the same seed, input and Python version to reproduce results. In drift mode the same seed is used separately for both files (equal-length files select the same row positions). Selected rows are returned in original file order.

Sampled CLI reports add a `sampling` object with `method`, `max_rows` and `seed`. Row counts, duplicates, unique counts, missingness, inferred types, numeric summaries and drift scores describe only the retained sample, not the full dataset. Rare labels or anomalies may be missed; sampling can change inferred types, bins and drift flags. Use full-data analysis when exact results are required. Without sampling, the original reports are unchanged.

## Python API

```python
from dataguard import analyze, compare, read_csv

extra = ["-999", "UNKNOWN"]
reference = read_csv("examples/reference.csv", extra_missing_tokens=extra)
current = read_csv("examples/current.csv", required_columns=["region"],
                   numeric_columns=["age"], extra_missing_tokens=extra,
                   numeric_ranges={"age": (0, 120), "visits": (0, None)},
                   nonmissing_columns=["region", "visits"],
                   allowed_values={"region": ["north", "south", "west"]})

print(analyze(*reference, extra_missing_tokens=extra, numeric_columns=["age"]))
print(compare(*reference, *current, extra_missing_tokens=extra,
              categorical_columns=["visits"], numeric_columns=["age"]))
```

The `read_csv` range mapping uses exact header names and `(minimum, maximum)` pairs with `None` for one unbounded side. The `nonmissing_columns` argument accepts a single exact name or an iterable of names. The `allowed_values` mapping takes exact column names and a string or iterable of strings for each; empty sets and missing-token labels are invalid. Failed validation raises `ValueError`.

For bounded-memory CSV sampling through the API:

```python
from dataguard import analyze, read_csv

fields, rows = read_csv("examples/reference.csv", sample_size=4, sample_seed=123)
print(analyze(fields, rows))
```

The Python reader returns the original `(fields, rows)` structure with at most the specified number of rows. The caller must track the sampling settings; `analyze` and `compare` only see the rows they receive and do not add CLI sampling metadata.

## Interpretation

Features inferred or explicitly declared as numeric in the reference dataset use reference-based approximate quantile bins; categorical features use the union of observed category labels. Both are compared using Jensen–Shannon divergence (base 2), which has a range of 0–1. A score of zero means identical binned distributions; higher scores indicate a greater discrepancy. A user-configurable threshold (default 0.1) flags scores above it. This is a descriptive heuristic, not a statistical significance test or a universal recommendation.

Drift analysis calculates only the statistics needed to compare shared columns; it does not compute full quality summaries for each input. Run the separate `quality` command for duplicate counts, unique counts and numeric summaries such as medians.

Missing values (empty strings, NA, N/A, null, none, nan, and any extra configured tokens, ignoring case) are excluded from distributions and tracked separately. Reference-numeric columns report invalid current values separately; explicit numeric overrides also report invalid reference values. When either sample has no usable values, the drift result is null. Schema changes are reported explicitly.

## Limitations

By default this release loads CSV files into memory; optional reservoir sampling limits retained rows but does not compute exact streaming statistics. Inferred types may be unsuitable for numeric IDs or mixed-type columns; explicit overrides are available, but users must select types appropriate to their data. Categorical high-cardinality data may produce noisy scores. Binning can hide fine-grained numeric shifts, and sample size is not modeled. It does not measure model accuracy or detect concept drift. Outputs should be interpreted alongside domain knowledge and sample sizes.

## Testing

```bash
python -m unittest discover -s tests -v
```

## Contributions

Bug reports, reproducible examples and pull requests are welcome. Read [CONTRIBUTING.md](CONTRIBUTING.md) for suggested contribution steps.

This is an early-stage open-source project. See [LICENSE](LICENSE) for licensing.

The initial implementation was developed with ChatGPT assistance. Feedback, issue reports, and real-world testing are welcome.
