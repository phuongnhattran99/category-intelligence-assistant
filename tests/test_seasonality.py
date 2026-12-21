"""Tests for the Census seasonal index."""

from __future__ import annotations

import math
from pathlib import Path

import pytest

from ingest.seasonality import (
    centred_moving_average,
    q4_share,
    read_index,
    read_series,
    seasonal_index,
)

REAL_FILE = Path(__file__).resolve().parents[1] / "data/raw/census/MRTSSM442USN.csv"
EXPECTED = (0.902, 0.895, 1.027, 0.962, 1.011, 0.982, 0.997, 1.037, 0.995, 0.996, 1.086, 1.109)


def synthetic_series(shape, years=(2014, 2028), growth=0.0):
    """A series with a known seasonal shape and a steady trend, years half-open."""
    series = {}
    for i, year in enumerate(range(*years)):
        for m in range(12):
            series[(year, m + 1)] = 100.0 * (1 + growth) ** (i + m / 12) * shape[m]
    return series


def test_a_known_shape_comes_back_even_under_a_trend():
    shape = [0.9, 0.9, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.1, 1.1]
    index = seasonal_index(synthetic_series(shape, growth=0.05))
    assert math.isclose(sum(index), 12)
    # A steady 5% trend shifts a ratio by well under one percent.
    assert all(abs(a - b) < 0.01 for a, b in zip(index, shape, strict=True))


def test_the_moving_average_needs_six_months_on_each_side():
    series = synthetic_series([1.0] * 12, years=(2024, 2026))
    assert math.isclose(centred_moving_average(series, 2024, 7), 100.0)
    with pytest.raises(ValueError, match="no value for 2023-12"):
        centred_moving_average(series, 2024, 6)


def test_a_csv_without_the_series_column_is_refused():
    with pytest.raises(ValueError, match="MRTSSM442USN"):
        read_series(["observation_date,OTHER\n", "2024-01-01,1\n"])


@pytest.mark.skipif(not REAL_FILE.exists(), reason="the Census CSV is not committed")
def test_the_real_series_gives_the_index_measured_on_14_11():
    index = read_index(REAL_FILE)
    assert [round(v, 3) for v in index] == list(EXPECTED)
    assert round(q4_share(index), 3) == 0.266
