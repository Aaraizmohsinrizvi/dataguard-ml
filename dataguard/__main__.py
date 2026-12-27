"""Command line entry point."""
import argparse
import json
from pathlib import Path

from .core import analyze, compare, read_csv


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
        cmd.add_argument("--require-column", action="append", default=[], metavar="NAME",
                         help="Require a named header in every input CSV (repeatable)")
        cmd.add_argument("--require-numeric-column", action="append", default=[], metavar="NAME",
                         help="Require a column with finite numbers or missing values (repeatable)")
        cmd.add_argument("--missing-token", action="append", default=[], metavar="TOKEN",
                         help="Recognize an extra missing-value token in all columns (repeatable)")
        cmd.add_argument("--categorical-column", action="append", default=[], metavar="NAME",
                         help="Treat a named column as categorical (repeatable; reference header for drift)")
        cmd.add_argument("--numeric-column", action="append", default=[], metavar="NAME",
                         help="Analyze a named column as numeric, reporting invalid values (repeatable)")
    args = parser.parse_args()
    try:
        validation = {"required_columns": args.require_column,
                      "numeric_columns": args.require_numeric_column,
                      "extra_missing_tokens": args.missing_token}
        if args.command == "quality":
            result = analyze(*read_csv(args.csv, **validation),
                             extra_missing_tokens=args.missing_token,
                             categorical_columns=args.categorical_column,
                             numeric_columns=args.numeric_column)
        else:
            reference = read_csv(args.reference, **validation)
            current = read_csv(args.current, **validation)
            result = compare(*reference, *current,
                             bins=args.bins, threshold=args.threshold,
                             extra_missing_tokens=args.missing_token,
                             categorical_columns=args.categorical_column,
                             numeric_columns=args.numeric_column)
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
