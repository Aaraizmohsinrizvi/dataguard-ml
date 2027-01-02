"""Data quality summaries and distribution comparison for CSV datasets."""
from __future__ import annotations

import csv
import math
import random
from bisect import bisect_right
from collections import Counter
from pathlib import Path
from typing import Iterable, Mapping

Row = Mapping[str, str | None]
MISSING = {"", "na", "n/a", "null", "none", "nan"}


def _missing_tokens(extra: Iterable[str]) -> set[str]:
    """Build a per-call missing-token set, preserving the standard tokens."""
    extras = (extra,) if isinstance(extra, str) else extra
    return MISSING | {token.strip().casefold() for token in extras}


def _numeric_ranges(
    ranges: Mapping[str, tuple[float | None, float | None]] | None,
) -> dict[str, tuple[float | None, float | None]]:
    """Normalize inclusive bounds and reject invalid range configurations."""
    result = {}
    if ranges is None:
        return result
    for name, pair in ranges.items():
        try:
            if isinstance(pair, (str, bytes)):
                raise ValueError
            lower, upper = pair
            lower = float(lower) if lower is not None else None
            upper = float(upper) if upper is not None else None
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError(f"invalid numeric range for column {name!r}: "
                             "expected two finite bounds or None") from exc
        if lower is None and upper is None:
            raise ValueError(f"invalid numeric range for column {name!r}: at least one bound is required")
        if any(bound is not None and not math.isfinite(bound) for bound in (lower, upper)):
            raise ValueError(f"invalid numeric range for column {name!r}: bounds must be finite")
        if lower is not None and upper is not None and lower > upper:
            raise ValueError(f"invalid numeric range for column {name!r}: minimum exceeds maximum")
        result[name] = (lower, upper)
    return result


def _allowed_values(
    allowed: Mapping[str, Iterable[str]] | None, missing_tokens: set[str],
) -> dict[str, set[str]]:
    """Build per-column sets of trimmed, case-sensitive nonmissing labels."""
    result = {}
    if allowed is None:
        return result
    for name, labels in allowed.items():
        labels = (labels,) if isinstance(labels, str) else labels
        try:
            iterator = iter(labels)
        except TypeError as exc:
            raise ValueError(f"allowed values for column {name!r} must be strings") from exc
        values = set()
        for label in iterator:
            if not isinstance(label, str):
                raise ValueError(f"allowed values for column {name!r} must be strings")
            if _missing(label, missing_tokens):
                raise ValueError(f"allowed values for column {name!r} cannot include missing tokens")
            values.add(label.strip())
        if not values:
            raise ValueError(f"at least one allowed value is required for column {name!r}")
        result[name] = values
    return result


def read_csv(
    path: str | Path, *,
    required_columns: Iterable[str] = (),
    numeric_columns: Iterable[str] = (),
    extra_missing_tokens: Iterable[str] = (),
    numeric_ranges: Mapping[str, tuple[float | None, float | None]] | None = None,
    nonmissing_columns: Iterable[str] = (),
    allowed_values: Mapping[str, Iterable[str]] | None = None,
    sample_size: int | None = None,
    sample_seed: int = 0,
) -> tuple[list[str], list[dict]]:
    """Read a well-formed UTF-8 CSV with optional column validation.

    Column-name arguments accept a string or iterable of exact,
    case-sensitive names; extra columns are allowed. Each numeric column must
    exist and contain only finite numbers or recognized missing values.
    Numeric ranges implicitly require finite numeric columns and enforce
    inclusive (minimum, maximum) bounds; either bound may be None, but not both.
    Recognized missing values bypass numeric checks unless the column is also
    in nonmissing_columns, which requires a present, nonmissing cell in every
    parsed data row. Allowed values require exact headers and membership of
    nonmissing cells in a per-column set of trimmed, case-sensitive strings.
    Extra missing tokens extend the standard set for all validation; raw CSV
    cell values are returned unchanged.
    When sample_size is a positive integer, retain at most that many data rows
    using uniform reservoir sampling without replacement, in file order.
    Every row is still parsed and validated; sample_seed makes selection
    reproducible and is ignored when no sampling is requested.
    """
    if sample_size is not None and (type(sample_size) is not int or sample_size <= 0):
        raise ValueError("sample_size must be a positive integer")
    if type(sample_seed) is not int:
        raise ValueError("sample_seed must be an integer")
    rng = random.Random(sample_seed) if sample_size is not None else None
    missing_tokens = _missing_tokens(extra_missing_tokens)
    ranges = _numeric_ranges(numeric_ranges)
    allowed = _allowed_values(allowed_values, missing_tokens)
    with open(path, encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream, strict=True)
        try:
            fields = reader.fieldnames or []
            if not fields or any(not name.strip() for name in fields):
                raise ValueError(f"{path}: missing or empty column header")
            if len(set(fields)) != len(fields):
                raise ValueError(f"{path}: duplicate column headers")
            required = ((required_columns,) if isinstance(required_columns, str)
                        else required_columns)
            numeric = ((numeric_columns,) if isinstance(numeric_columns, str)
                       else numeric_columns)
            numeric = tuple(dict.fromkeys((*numeric, *ranges)))
            nonmissing = ((nonmissing_columns,) if isinstance(nonmissing_columns, str)
                          else nonmissing_columns)
            nonmissing = tuple(dict.fromkeys(nonmissing))
            available = set(fields)
            missing = [name for name in dict.fromkeys((*required, *numeric, *nonmissing, *allowed))
                       if name not in available]
            if missing:
                names = ", ".join(repr(name) for name in missing)
                raise ValueError(f"{path}: missing required columns: {names}")
            rows = []
            positions = []
            for count, row in enumerate(reader, 1):
                if None in row or any(value is None for value in row.values()):
                    raise ValueError(f"{path}: inconsistent field count at line {reader.line_num}")
                for name in nonmissing:
                    if _missing(row[name], missing_tokens):
                        raise ValueError(f"{path}: column {name!r} requires a nonmissing value "
                                         f"at line {reader.line_num}")
                for name in numeric:
                    value = row[name]
                    if _missing(value, missing_tokens):
                        continue
                    number = _number(value.strip())
                    if number is None:
                        # Identify the field without exposing invalid cell contents.
                        raise ValueError(
                            f"{path}: column {name!r} requires finite numeric values "
                            f"or recognized missing values at line {reader.line_num}")
                    lower, upper = ranges.get(name, (None, None))
                    if lower is not None and number < lower:
                        raise ValueError(f"{path}: column {name!r} is below minimum {lower} "
                                         f"at line {reader.line_num}")
                    if upper is not None and number > upper:
                        raise ValueError(f"{path}: column {name!r} is above maximum {upper} "
                                         f"at line {reader.line_num}")
                for name, labels in allowed.items():
                    value = row[name]
                    if not _missing(value, missing_tokens) and value.strip() not in labels:
                        raise ValueError(f"{path}: column {name!r} contains a disallowed value "
                                         f"at line {reader.line_num}")
                if sample_size is None:
                    rows.append(row)
                elif count <= sample_size:
                    rows.append(row)
                    positions.append(count)
                else:
                    # Each of the count observed rows has equal selection probability.
                    index = rng.randrange(count)
                    if index < sample_size:
                        rows[index] = row
                        positions[index] = count
            if sample_size is not None:
                rows = [row for _, row in sorted(zip(positions, rows), key=lambda item: item[0])]
            return fields, rows
        except csv.Error as exc:
            # Do not silently combine records on an invalid quoted field or
            # expose a parser traceback through the CLI.
            raise ValueError(f"{path}: invalid CSV: {exc}") from exc


def _missing(value: str | None, missing_tokens: set[str]) -> bool:
    return value is None or value.strip().casefold() in missing_tokens


def _number(value: str) -> float | None:
    try:
        n = float(value)
        return n if math.isfinite(n) else None
    except (ValueError, OverflowError):
        return None


def _nonmissing(rows: list[Row], field: str, missing_tokens: set[str]) -> list[str]:
    return [v.strip() for row in rows if not _missing(v := row.get(field), missing_tokens)]


def _classify(
    values: list[str], *, categorical: bool, numeric: bool,
) -> tuple[str, list[float | None]]:
    """Resolve the column type and reuse parsed numbers for numeric columns."""
    if categorical:
        return "categorical", []
    numbers = [_number(value) for value in values]
    if numeric or (numbers and all(number is not None for number in numbers)):
        return "numeric", numbers
    return ("categorical" if values else "unknown"), []


def _ratio(n: int, total: int) -> float:
    return n / total if total else 0.0


def _finite_median(values: list[float]) -> float:
    """Return a median without overflowing when two large finite values are averaged."""
    ordered = sorted(values)
    middle = len(ordered) // 2
    if len(ordered) % 2:
        return ordered[middle]
    left, right = ordered[middle - 1], ordered[middle]
    total = left + right
    # Fall back to half-values only on overflow. Using this formula for every
    # pair could incorrectly round very small (subnormal) inputs to zero.
    return total / 2 if math.isfinite(total) else left / 2 + right / 2


def _column_overrides(fields: list[str], columns: Iterable[str], kind: str) -> set[str]:
    """Validate explicit type overrides against the relevant headers."""
    names = tuple(dict.fromkeys((columns,) if isinstance(columns, str) else columns))
    available = set(fields)
    unknown = [name for name in names if name not in available]
    if unknown:
        raise ValueError(f"unknown {kind} columns: " + ", ".join(repr(n) for n in unknown))
    return set(names)


def _type_overrides(fields: list[str], categorical_columns: Iterable[str],
                    numeric_columns: Iterable[str]) -> tuple[set[str], set[str]]:
    categorical = _column_overrides(fields, categorical_columns, "categorical")
    numeric = _column_overrides(fields, numeric_columns, "numeric")
    overlap = categorical & numeric
    if overlap:
        names = ", ".join(repr(n) for n in sorted(overlap))
        raise ValueError(f"columns cannot be both categorical and numeric: {names}")
    return categorical, numeric


def analyze(fields: Iterable[str], rows: Iterable[Row], *,
            extra_missing_tokens: Iterable[str] = (),
            categorical_columns: Iterable[str] = (),
            numeric_columns: Iterable[str] = ()) -> dict:
    """Summarize missingness, duplicate rows, uniqueness and inferred types.

    Extra missing tokens extend the standard set (case-insensitive, trimmed).
    Duplicate rows continue to be counted using raw cell values.
    Both type overrides accept a string or iterable of exact header names.
    Named columns retain their declared type even when entirely missing.
    Explicit numeric columns summarize finite values only and report invalid
    nonmissing values separately; unlike read_csv validation, they do not
    reject invalid cells.
    """
    fields = list(fields)
    categorical, numeric = _type_overrides(fields, categorical_columns, numeric_columns)
    return _analyze(fields, list(rows), _missing_tokens(extra_missing_tokens),
                    categorical, numeric)


def _analyze(fields: list[str], rows: list[Row], missing_tokens: set[str],
             categorical_columns: set[str], numeric_columns: set[str]) -> dict:
    columns = {}
    for field in fields:
        vals = _nonmissing(rows, field, missing_tokens)
        forced_numeric = field in numeric_columns
        dtype, nums = _classify(vals, categorical=field in categorical_columns,
                                numeric=forced_numeric)
        item = {
            "type": dtype,
            "missing_count": len(rows) - len(vals),
            "missing_rate": _ratio(len(rows) - len(vals), len(rows)),
            "unique_count": len(set(vals)),
        }
        if dtype == "numeric":
            valid = [n for n in nums if n is not None]
            if valid:
                item.update(min=min(valid), median=_finite_median(valid), max=max(valid))
            if forced_numeric:
                invalid = len(vals) - len(valid)
                item.update(invalid_numeric_count=invalid,
                            invalid_numeric_rate=_ratio(invalid, len(rows)))
        columns[field] = item
    signatures = {tuple(row.get(field) for field in fields) for row in rows}
    return {
        "row_count": len(rows),
        "column_count": len(fields),
        "duplicate_row_count": len(rows) - len(signatures),
        "columns": columns,
    }


def _js(left: list[int], right: list[int]) -> float | None:
    """Jensen-Shannon divergence in bits; bound [0, 1], None for empty sample."""
    lsum, rsum = sum(left), sum(right)
    if not lsum or not rsum:
        return None
    score = 0.0
    for a, b in zip(left, right):
        p, q = a / lsum, b / rsum
        m = (p + q) / 2
        if p:
            score += 0.5 * p * math.log2(p / m)
        if q:
            score += 0.5 * q * math.log2(q / m)
    return min(1.0, max(0.0, score))


def _numeric_bins(values: list[float], count: int) -> list[float]:
    """Unique reference quantiles, plus a constant-reference split if needed."""
    vals = sorted(values)
    if not vals:
        return []
    if vals[0] == vals[-1]:
        # Distinguish values below, equal to, and above a constant reference.
        x = vals[0]
        upper = math.nextafter(x, math.inf)
        return [x, upper] if math.isfinite(upper) else [x]
    edges = {vals[0], vals[-1]}
    for i in range(1, count):
        # bisect_right uses half-open bins; keep observed reference values.
        edges.add(vals[(len(vals) - 1) * i // count])
    return sorted(edges)


def _numeric_hist(values: list[float], edges: list[float]) -> list[int]:
    counts = [0] * (len(edges) + 1)
    for value in values:
        counts[bisect_right(edges, value)] += 1
    return counts


def compare(reference_fields: Iterable[str], reference_rows: Iterable[Row],
            current_fields: Iterable[str], current_rows: Iterable[Row],
            *, bins: int = 10, threshold: float = 0.1,
            extra_missing_tokens: Iterable[str] = (),
            categorical_columns: Iterable[str] = (),
            numeric_columns: Iterable[str] = ()) -> dict:
    """Compare shared features with Jensen-Shannon divergence.

    Numeric distributions use reference-derived bins; categorical distributions
    use the union of observed categories. Missing values are separately tracked.
    A reference-numeric field with current non-numeric entries reports an
    invalid fraction and ignores those entries in the distribution comparison.
    Extra missing tokens extend the standard set for both datasets.
    Type overrides name exact reference headers; absent current columns are
    still reported as missing columns rather than rejected.
    Explicit numeric overrides exclude and count invalid nonmissing values in
    both samples, including the reference, which may contain mixed types.
    The score is a descriptive heuristic, not a significance test.
    """
    if not 2 <= bins <= 100:
        raise ValueError("bins must be in [2, 100]")
    if not math.isfinite(threshold) or not 0 <= threshold <= 1:
        raise ValueError("threshold must be in [0, 1]")
    rf, cf = list(reference_fields), list(current_fields)
    rr, cr = list(reference_rows), list(current_rows)
    missing_tokens = _missing_tokens(extra_missing_tokens)
    categorical, numeric = _type_overrides(rf, categorical_columns, numeric_columns)
    # Drift needs shared-column distributions, not the full quality reports
    # (which calculate distinct rows, unique values, medians, etc.).
    scores = {}
    for field in rf:
        if field not in cf:
            continue
        left = _nonmissing(rr, field, missing_tokens)
        right = _nonmissing(cr, field, missing_tokens)
        dtype, numbers = _classify(left, categorical=field in categorical,
                                   numeric=field in numeric)
        invalid = ref_invalid = 0
        if dtype == "numeric":
            valid_reference = [v for v in numbers if v is not None]
            valid_current = [n for v in right if (n := _number(v)) is not None]
            ref_invalid = len(left) - len(valid_reference)
            invalid = len(right) - len(valid_current)
            edges = _numeric_bins(valid_reference, bins)
            score = _js(_numeric_hist(valid_reference, edges),
                        _numeric_hist(valid_current, edges))
        elif dtype == "categorical":
            a, b = Counter(left), Counter(right)
            labels = sorted(a.keys() | b.keys())
            score = _js([a[k] for k in labels], [b[k] for k in labels])
        else:
            score = None
        ref_missing = _ratio(len(rr) - len(left), len(rr))
        cur_missing = _ratio(len(cr) - len(right), len(cr))
        scores[field] = {
            "reference_type": dtype,
            "js_divergence": score,
            "distribution_drift": score > threshold if score is not None else None,
            "reference_missing_rate": ref_missing,
            "current_missing_rate": cur_missing,
            "missing_rate_change": cur_missing - ref_missing,
            "invalid_numeric_count": invalid,
            "invalid_numeric_rate": _ratio(invalid, len(cr)),
        }
        if field in numeric:
            scores[field].update(
                reference_invalid_numeric_count=ref_invalid,
                reference_invalid_numeric_rate=_ratio(ref_invalid, len(rr)),
            )
    return {
        "method": "jensen_shannon_divergence_bits",
        "threshold": threshold,
        "reference_row_count": len(rr),
        "current_row_count": len(cr),
        "missing_columns": [name for name in rf if name not in cf],
        "new_columns": [name for name in cf if name not in rf],
        "features": scores,
    }
