"""Monthly seasonal index from the Census furniture-store sales series.

The series is MRTSSM442USN (U.S. retail sales, furniture and home furnishings
stores, monthly, not seasonally adjusted), downloaded from FRED as CSV with
the header "observation_date,MRTSSM442USN". It is public government data.

Method (week2-plan §4.2, window chosen 14/11):

1. Divide each month by its centred 2x12 moving average, so the year's trend
   does not leak into the seasonal shape.
2. Average that ratio per calendar month over 2016-2025, leaving out 2020.
   2020 is the only year whose shape departs from the rest (0.150 against
   0.01-0.04 for the others). Months of 2026 are used only to centre the
   average for late 2025.
3. Scale the twelve values so they sum to 12.

Expected result, measured on the real file on 14/11 (416 months, 1/1992-8/2026):
0.902 0.895 1.027 0.962 1.011 0.982 0.997 1.037 0.995 0.996 1.086 1.109,
a Q4 share of 26.6% against Wayfair's ~26.5%.

The series counts store sales only (NAICS 442), so it most likely excludes
Wayfair itself. It gives the shape of the year, not Wayfair's own months.
"""

from __future__ import annotations

import csv
from collections.abc import Iterable
from pathlib import Path

SERIES = "MRTSSM442USN"
YEARS = tuple(y for y in range(2016, 2026) if y != 2020)


def read_series(lines: Iterable[str]) -> dict[tuple[int, int], float]:
    reader = csv.DictReader(lines)
    if reader.fieldnames is None or SERIES not in reader.fieldnames:
        raise ValueError(f"expected a FRED CSV with a {SERIES} column; got {reader.fieldnames}")
    series: dict[tuple[int, int], float] = {}
    for row in reader:
        year, month, _ = row["observation_date"].split("-")
        series[(int(year), int(month))] = float(row[SERIES])
    return series


def _shift(year: int, month: int, by: int) -> tuple[int, int]:
    index = year * 12 + (month - 1) + by
    return index // 12, index % 12 + 1


def centred_moving_average(series: dict[tuple[int, int], float], year: int, month: int) -> float:
    """2x12 centred average: half weight on the months six before and six after."""
    total = 0.0
    for offset in range(-6, 7):
        key = _shift(year, month, offset)
        if key not in series:
            raise ValueError(f"series has no value for {key[0]}-{key[1]:02d}")
        weight = 0.5 if abs(offset) == 6 else 1.0
        total += weight * series[key]
    return total / 12


def seasonal_index(
    series: dict[tuple[int, int], float], years: Iterable[int] = YEARS
) -> tuple[float, ...]:
    """Twelve monthly factors, January first, summing to 12."""
    years = tuple(years)
    raw = []
    for month in range(1, 13):
        ratios = [series[(y, month)] / centred_moving_average(series, y, month) for y in years]
        raw.append(sum(ratios) / len(ratios))
    scale = 12 / sum(raw)
    return tuple(r * scale for r in raw)


def q4_share(index: tuple[float, ...]) -> float:
    return sum(index[9:12]) / 12


def read_index(path: Path) -> tuple[float, ...]:
    with path.open(newline="", encoding="utf-8") as f:
        return seasonal_index(read_series(f))
