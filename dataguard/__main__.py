"""Command line entry point."""
import argparse
import json
from pathlib import Path

from .core import analyze, compare, read_csv
from .schema import load_schema


def _parse_numeric_ranges(specs: list[str]) -> dict[str, tuple[float | None, float | None]]:
    """Parse repeatable NAME=MIN:MAX options, allowing one omitted bound."""
    ranges = {}
    for spec in specs:
        name, equals, bounds = spec.rpartition("=")
        lower, colon, upper = bounds.partition(":")
        if not equals or not name or not colon or ":" in upper:
            raise ValueError("invalid --numeric-range: expected NAME=MIN:MAX")
        if name in ranges:
            raise ValueError(f"duplicate numeric range for column {name!r}")
        try:
            ranges[name] = (float(lower) if lower else None, float(upper) if upper else None)
        except ValueError as exc:
            raise ValueError(f"invalid numeric range for column {name!r}: bounds must be numbers") from exc
    return ranges


def main() -> int:
    parser = argparse.ArgumentParser(
        prog="dataguard", description="Audit CSV quality or compare dataset drift.")
    commands = parser.add_subparsers(dest="command", required=True)
    quality = commands.add_parser("quality", help="Quality summary for one CSV")
    quality.add_argument("csv")
    drift = commands.add_parser("drift", help="Compare reference and current CSVs")
    drift.add_argument("reference")
    drift.add_argument("current")
    drift.add_argument("--bins", type=int, default=10)
    drift.add_argument("--threshold", type=float, default=0.1)
    for cmd in (quality, drift):
        cmd.add_argument("--output", type=Path, help="Write JSON to a file")
        cmd.add_argument("--sample-size", type=int, metavar="N",
                         help="Analyze at most N randomly sampled rows per CSV (all rows still validated)")
        cmd.add_argument("--sample-seed", type=int, default=None, metavar="SEED",
                         help="Random seed for sampling (default: 0; requires --sample-size)")
        cmd.add_argument("--schema", type=Path,
                         help="Load validation rules from JSON instead of individual validation flags")
        cmd.add_argument("--require-column", action="append", default=[], metavar="NAME",
                         help="Require a named header in every input CSV (repeatable)")
        cmd.add_argument("--require-numeric-column", action="append", default=[], metavar="NAME",
                         help="Require a column with finite numbers or missing values (repeatable)")
        cmd.add_argument("--nonmissing-column", action="append", default=[], metavar="NAME",
                         help="Require a nonmissing value in each row of a named column (repeatable)")
        cmd.add_argument("--numeric-range", action="append", default=[], metavar="NAME=MIN:MAX",
                         help="Require inclusive numeric bounds (repeatable; omit one bound if unbounded)")
        cmd.add_argument("--allow-value", action="append", nargs=2, default=[],
                         metavar=("NAME", "VALUE"),
                         help="Allow a value for a named column (repeat for every allowed value)")
        cmd.add_argument("--missing-token", action="append", default=[], metavar="TOKEN",
                         help="Recognize an extra missing-value token in all columns (repeatable)")
        cmd.add_argument("--categorical-column", action="append", default=[], metavar="NAME",
                         help="Treat a named column as categorical (repeatable; reference header for drift)")
        cmd.add_argument("--numeric-column", action="append", default=[], metavar="NAME",
                         help="Analyze a named column as numeric, reporting invalid values (repeatable)")
    args = parser.parse_args()
    try:
        allowed = {}
        for name, value in args.allow_value:
            allowed.setdefault(name, []).append(value)
        validation = {"required_columns": args.require_column,
                      "numeric_columns": args.require_numeric_column,
                      "nonmissing_columns": args.nonmissing_column,
                      "numeric_ranges": _parse_numeric_ranges(args.numeric_range),
                      "allowed_values": allowed,
                      "extra_missing_tokens": args.missing_token}
        if args.schema is not None:
            if any(validation.values()):
                raise ValueError("--schema cannot be combined with individual validation or missing-token flags")
            validation = load_schema(args.schema)
        missing_tokens = validation.get("extra_missing_tokens", [])
        if args.sample_seed is not None and args.sample_size is None:
            raise ValueError("--sample-seed requires --sample-size")
        sampling = {"sample_size": args.sample_size,
                    "sample_seed": args.sample_seed if args.sample_seed is not None else 0}
        read_options = {**validation, **sampling}
        if args.command == "quality":
            result = analyze(*read_csv(args.csv, **read_options),
                             extra_missing_tokens=missing_tokens,
                             categorical_columns=args.categorical_column,
                             numeric_columns=args.numeric_column)
        else:
            reference = read_csv(args.reference, **read_options)
            current = read_csv(args.current, **read_options)
            result = compare(*reference, *current,
                             bins=args.bins, threshold=args.threshold,
                             extra_missing_tokens=missing_tokens,
                             categorical_columns=args.categorical_column,
                             numeric_columns=args.numeric_column)
        if args.sample_size is not None:
            result["sampling"] = {"method": "reservoir", "max_rows": args.sample_size,
                                  "seed": sampling["sample_seed"]}
        report = json.dumps(result, indent=2, allow_nan=False) + "\n"
        if args.output:
            args.output.write_text(report, encoding="utf-8")
        else:
            print(report, end="")
    except (ValueError, OSError) as exc:
        parser.exit(2, f"dataguard: {exc}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
