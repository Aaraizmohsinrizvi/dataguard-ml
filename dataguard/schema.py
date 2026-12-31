"""Load reusable JSON configurations for the existing CSV validation rules."""
import json
from pathlib import Path


def _unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate schema key: {key!r}")
        result[key] = value
    return result


def _reject_constant(_):
    raise ValueError("schema must use finite JSON numbers")


def _string_list(value):
    return isinstance(value, list) and all(isinstance(item, str) for item in value)


def load_schema(path: str | Path) -> dict:
    """Load and check a JSON object of read_csv keyword arguments.

    The reader remains responsible for validating bound values, missing tokens,
    allowed labels and headers. Unknown keys and ambiguous duplicate keys fail.
    """
    try:
        schema = json.loads(Path(path).read_text(encoding="utf-8-sig"),
                            object_pairs_hook=_unique_object,
                            parse_constant=_reject_constant)
        if not isinstance(schema, dict):
            raise ValueError("schema must be a JSON object")
        for key, value in schema.items():
            if key in ("required_columns", "numeric_columns", "nonmissing_columns",
                       "extra_missing_tokens"):
                if not _string_list(value):
                    raise ValueError(f"{key} must be an array of strings")
            elif key == "allowed_values":
                if not isinstance(value, dict) or not all(_string_list(v) for v in value.values()):
                    raise ValueError("allowed_values must map column names to arrays of strings")
            elif key == "numeric_ranges":
                if not isinstance(value, dict) or not all(
                    isinstance(pair, list) and len(pair) == 2
                    and all(bound is None or type(bound) in (int, float) for bound in pair)
                    for pair in value.values()
                ):
                    raise ValueError("numeric_ranges must map column names to [min, max] pairs of numbers or null")
            else:
                raise ValueError(f"unknown schema key: {key!r}")
    except (ValueError, RecursionError) as exc:
        # Keep configuration failures separate from CSV row diagnostics.
        raise ValueError(f"{path}: invalid schema: {exc}") from exc
    return schema
