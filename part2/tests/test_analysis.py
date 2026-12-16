"""Tests for analysis.py, on small hand-made KPI tables with hand-calculated answers.
Reads: nothing. Writes: nothing. Run: python -m pytest tests -v (from the project folder).
"""
import math  # isnan
import os    # paths
import sys   # import path

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))   # so the project modules can be imported

import pandas as pd
import pytest

from analysis import (combine, paired_differences, replications_needed,
                      stability_drift, summarise, welch_moving_average)
from config import CONFIDENCE

NAN = float("nan")   # a missing value


def kpi_table(policy, seeds, values, level="type", group=1, kpi="mean_access_days"):
    """Long KPI table with one indicator: one row per (seed, value) pair."""
    rows = []
    for seed, value in zip(seeds, values):
        rows.append({"policy": policy, "seed": seed, "level": level,
                     "group": group, "kpi": kpi, "value": value})
    return pd.DataFrame(rows)


def test_summarise_basic():
    """Mean, sd and t-interval of 1..5 match the hand calculation."""
    s = summarise(kpi_table("old", range(5), [1, 2, 3, 4, 5]), CONFIDENCE)  # one indicator, five replications
    assert len(s) == 1                                   # one row: one policy, one indicator
    row = s.iloc[0]
    assert row["n"] == 5
    assert row["mean"] == pytest.approx(3.0)
    assert row["sd"] == pytest.approx(1.5811, abs=1e-4)                        # sqrt(2.5)
    assert row["half_width"] == pytest.approx(2.7764 * 1.5811 / 5 ** 0.5, abs=1e-3)  # t * sd / sqrt(n)
    assert row["half_width"] == pytest.approx(1.9632, abs=1e-4)
    assert row["ci_low"] == pytest.approx(3 - 1.9632, abs=1e-4)               # mean - half-width
    assert row["ci_high"] == pytest.approx(3 + 1.9632, abs=1e-4)              # mean + half-width


def test_summarise_nan_and_single_value():
    """NaN values are not counted; a single value gives no confidence interval."""
    s = summarise(kpi_table("old", [0, 1, 2], [1, 2, NAN]), CONFIDENCE)
    assert s.iloc[0]["n"] == 2                          # NaN not counted
    assert s.iloc[0]["mean"] == pytest.approx(1.5)      # (1 + 2) / 2
    s1 = summarise(kpi_table("old", [0], [4.0]), CONFIDENCE)        # just one replication
    assert s1.iloc[0]["n"] == 1
    assert math.isnan(s1.iloc[0]["half_width"])          # no CI from one value
    assert math.isnan(s1.iloc[0]["ci_low"])
    assert math.isnan(s1.iloc[0]["ci_high"])


def test_summarise_separates_policies_and_groups():
    """Each (policy, level, group, kpi) is summarised separately."""
    k = combine([kpi_table("old", [0, 1], [1, 3]), kpi_table("new", [0, 1], [5, 7]),
                 kpi_table("old", [0, 1], [10, 20], level="all", group="all")])  # three indicators in one table
    s = summarise(k, CONFIDENCE)
    assert len(s) == 3                                   # one row per indicator
    old_type1 = s[(s["policy"] == "old") & (s["group"] == 1)].iloc[0]
    assert old_type1["mean"] == pytest.approx(2.0)       # (1 + 3) / 2
    assert s[s["policy"] == "new"].iloc[0]["mean"] == pytest.approx(6.0)  # (5 + 7) / 2


def test_paired_differences_basic_and_shuffled():
    """Differences are paired on seed, not on row order."""
    k = combine([kpi_table("old", [0, 1, 2], [1, 2, 3]), kpi_table("new", [0, 1, 2], [2, 4, 6])])
    d = paired_differences(k, "old", "new", CONFIDENCE)
    row = d.iloc[0]
    assert row["n"] == 3                                 # three pairs
    assert row["mean_diff"] == pytest.approx(2.0)        # diffs 1, 2, 3
    assert row["sd"] == pytest.approx(1.0)
    assert row["half_width"] == pytest.approx(2.4841, abs=1e-4)    # t(2) = 4.3027, times 1 / sqrt(3)
    assert row["ci_low"] == pytest.approx(2 - 2.4841, abs=1e-4)  # CI [-0.48, 4.48] contains 0 ...
    assert not row["significant"]                         # ... so not significant with only 3 seeds

    shuffled = k.sample(frac=1, random_state=3).reset_index(drop=True)  # same rows, different order
    d2 = paired_differences(shuffled, "old", "new", CONFIDENCE)
    assert d2.iloc[0]["mean_diff"] == pytest.approx(2.0)
    assert d2.iloc[0]["sd"] == pytest.approx(1.0)        # would differ if paired by position
    assert d2.iloc[0]["half_width"] == pytest.approx(2.4841, abs=1e-4)


def test_paired_differences_significant():
    """Differences with a small spread give a CI that excludes 0."""
    k = combine([kpi_table("old", [0, 1, 2], [1, 2, 3]), kpi_table("new", [0, 1, 2], [2.9, 4.0, 5.1])])
    d = paired_differences(k, "old", "new", CONFIDENCE)                            # diffs 1.9, 2.0, 2.1: small spread
    assert d.iloc[0]["mean_diff"] == pytest.approx(2.0)
    assert d.iloc[0]["ci_low"] > 0                       # CI is about [1.75, 2.25]
    assert d.iloc[0]["significant"]


def test_paired_differences_mismatched_seeds():
    """Different seeds for the two policies cannot be paired."""
    k = combine([kpi_table("old", [0, 1, 2], [1, 2, 3]), kpi_table("new", [0, 1, 3], [2, 4, 6])])  # seed 2 vs 3
    with pytest.raises(ValueError):
        paired_differences(k, "old", "new", CONFIDENCE)


def test_paired_differences_not_significant():
    """Differences -1, 0, 1 average to 0 and are not significant."""
    k = combine([kpi_table("old", [0, 1, 2], [5, 5, 5]), kpi_table("new", [0, 1, 2], [4, 5, 6])])
    d = paired_differences(k, "old", "new", CONFIDENCE)                            # diffs -1, 0, 1
    assert d.iloc[0]["mean_diff"] == pytest.approx(0.0)
    assert not d.iloc[0]["significant"]


def test_replications_needed():
    """n * (half-width / target)^2, rounded up, never fewer than n."""
    assert replications_needed(0.04, 10, 0.02) == 40     # half-width must halve: 4x replications
    assert replications_needed(0.01, 10, 0.02) == 10     # already precise enough: keep n
    assert replications_needed(0.03, 10, 0.02) == 23     # 22.5 rounds up


def test_welch_moving_average():
    """Constant series stay constant; 1..10 with w = 2 gives 1..8."""
    assert welch_moving_average([4.0] * 12, 3) == pytest.approx([4.0] * 9)   # constant stays constant
    out = welch_moving_average(list(range(1, 11)), 2)
    assert len(out) == 8                                 # m - w = 10 - 2
    assert out == pytest.approx([1, 2, 3, 4, 5, 6, 7, 8])  # a straight line stays a straight line
    with pytest.raises(ValueError):
        welch_moving_average([1, 2, 3], 3)               # window too large


def test_stability_drift():
    """Drift = mean access in the second half minus the first half; the warm-up is ignored."""
    # warm-up 10, horizon 30: first half = call days 10..19, second half = 20..29
    rows = []
    for day in range(0, 30):                             # days 0..9 are warm-up and must be ignored
        if day < 10:
            access1 = 99                                 # warm-up values would spoil the result if used
        elif day < 20:
            access1 = 1                                  # type 1: 1 day in the first half ...
        else:
            access1 = 2                                  # ... and 2 days in the second half
        rows.append({"ptype": 1, "call_day": day, "access_days": access1})
        rows.append({"ptype": 2, "call_day": day, "access_days": 3})   # type 2: constant
    drift = stability_drift(pd.DataFrame(rows), warmup_days=10, horizon_days=30)
    assert drift[1] == pytest.approx(1.0)                # 2 - 1
    assert drift[2] == pytest.approx(0.0)                # 3 - 3


def test_stability_drift_missing_type_raises():
    """A type without patients in a half makes the drift undefined: an error, not a silent NaN."""
    patients = pd.DataFrame({"ptype": [1, 1], "call_day": [12, 25], "access_days": [1, 1]})  # only type 1
    with pytest.raises(ValueError):
        stability_drift(patients, warmup_days=10, horizon_days=30)


def test_welch_rejects_nan():
    """A NaN in the series would spoil every window it is in, so it is refused."""
    with pytest.raises(ValueError):
        welch_moving_average([1.0, NAN, 3.0, 4.0], 1)
