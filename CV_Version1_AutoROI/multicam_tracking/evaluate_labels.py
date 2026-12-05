"""Evaluate complete world-space labels supplied by a user; never invent real labels."""

import argparse
import json
from pathlib import Path

from .data import read_csv
from .evaluation import accuracy


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tracks", type=Path, required=True)
    parser.add_argument("--truth", type=Path, required=True)
    parser.add_argument("--assignments", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        parser.error("Choose a new evaluation output")
    rows = read_csv(args.tracks)
    for row in rows:
        for key in ("frame", "global_id"):
            row[key] = int(row[key])
        for key in ("x_m", "y_m"):
            row[key] = float(row[key])
    result = accuracy(
        rows, read_csv(args.truth), read_csv(args.assignments) if args.assignments else []
    )
    args.out.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
