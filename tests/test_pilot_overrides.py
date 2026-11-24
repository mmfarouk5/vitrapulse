import csv
from io import StringIO
from pathlib import Path

import pytest

from vitrapulse.pilot_overrides import summarize

HEADER = (Path(__file__).parents[1] / "docs/pilot-adjudication.csv").read_text()


def test_override_denominator_and_missing_reviews():
    output = StringIO()
    summarize(StringIO(HEADER + "a,accept,change,,,,,\nb,change,,,,,,\n"), output)
    rows = list(csv.DictReader(StringIO(output.getvalue())))
    assert len(rows) == 7
    assert [tuple(row.values()) for row in rows[:3]] == [
        ("NORM", "1", "2", "0", "0.5"),
        ("MI", "1", "1", "1", "1.0"),
        ("ISCHEMIA", "0", "0", "2", ""),
    ]
    assert "recording_id" not in output.getvalue()


@pytest.mark.parametrize(
    "entry", ["a,,,,,,,\na,,,,,,,", ",,,,,,,", "a,accept", "a,yes,,,,,,", "a,,,,,,,,"]
)
def test_invalid_sheet_has_no_partial_report(entry):
    output = StringIO()
    with pytest.raises(ValueError):
        summarize(StringIO(HEADER + entry), output)
    assert output.getvalue() == ""
