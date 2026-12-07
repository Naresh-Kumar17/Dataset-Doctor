"""Generative coverage for the CSV contract when development dependencies are installed."""
import csv
from io import StringIO

import pytest

pytest.importorskip("hypothesis")
from hypothesis import given, settings, strategies as st

from doctor.loader import MalformedCSVError, load_csv


@settings(max_examples=60, deadline=None, derandomize=True)
@given(st.sampled_from([",", ";", "\t"]),
       st.lists(st.text(alphabet='abcé,";\t\n ', max_size=30), min_size=1, max_size=10))
def test_valid_logical_records_round_trip(delimiter, values):
    stream = StringIO(newline="")
    writer = csv.writer(stream, delimiter=delimiter)
    writer.writerow(["value", "index"])
    writer.writerows(zip(values, range(len(values))))
    actual, _ = load_csv(stream.getvalue().encode())
    assert actual["value"].tolist() == values
    assert actual["index"].tolist() == list(range(len(values)))


@settings(max_examples=30, deadline=None, derandomize=True)
@given(st.sampled_from([",", ";", "\t"]), st.sampled_from([1, 3, 4]))
def test_invalid_width_is_rejected(delimiter, width):
    raw = f"a{delimiter}b\n" + delimiter.join(["data"] * width) + "\n"
    with pytest.raises(MalformedCSVError, match="expected 2 fields"):
        load_csv(raw.encode())
