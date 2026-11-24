"""Summarize a private pilot adjudication sheet, one row per scored recording."""

import argparse
import csv
import sys
from collections import Counter
from pathlib import Path
from typing import TextIO

from vitrapulse.labels import LABEL_ORDER

COLUMNS = ("recording_id", *LABEL_ORDER)


def summarize(source: TextIO, output: TextIO) -> None:
    rows = csv.DictReader(source)
    if tuple(rows.fieldnames or ()) != COLUMNS:
        raise ValueError("Expected header " + ",".join(COLUMNS))
    seen = set()
    totals = {label: Counter() for label in LABEL_ORDER}
    for row in rows:
        record = row["recording_id"].strip()
        if not record or record in seen:
            raise ValueError(
                f"Missing or duplicate recording ID on line {rows.line_num}"
            )
        seen.add(record)
        if None in row or None in row.values():
            raise ValueError(f"Wrong number of columns on line {rows.line_num}")
        for label in LABEL_ORDER:
            decision = row[label].strip()
            if decision not in {"", "accept", "change"}:
                raise ValueError(f"Unknown {label} decision on line {rows.line_num}")
            totals[label][decision] += 1

    writer = csv.writer(output)
    writer.writerow(
        ("target", "changed", "adjudicated", "unadjudicated", "override_fraction")
    )
    for label, counts in totals.items():
        changed = counts["change"]
        reviewed = counts["accept"] + changed
        writer.writerow(
            (
                label,
                changed,
                reviewed,
                counts[""],
                changed / reviewed if reviewed else "",
            )
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sheet", type=Path)
    args = parser.parse_args()
    with args.sheet.open(newline="", encoding="utf-8-sig") as source:
        try:
            summarize(source, sys.stdout)
        except ValueError as error:
            parser.error(str(error))


if __name__ == "__main__":
    main()
