"""Tests for kpis.compute_kpis, mostly on small hand-made tables.
Reads: the Part I files (integration test only, via config.py). Writes: nothing.
Run: python -m pytest tests -v (from the project folder).
"""
import os   # paths
import sys  # import path

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))   # so the project modules can be imported

import numpy as np
import pandas as pd
import pytest

import inputs
from config import PARAMS_CSV, SAMPLES_CSV
from kpis import compute_kpis
from simulate import simulate

NAN = float("nan")   # a missing waiting time (patient not scanned within the horizon)


def make_patients(n, **cols):
    """Hand-made patient table (n rows) with simulate's columns; keyword arguments replace a column.

    Defaults: type 1 on machine 1, called on day 10, scanned on day 11, no waiting.
    """
    df = pd.DataFrame({
        "patient_id": range(n),
        "policy": "old",
        "seed": 7,
        "ptype": [1] * n,
        "call_day": [10] * n,
        "call_time": [9.0] * n,
        "machine": [1] * n,
        "day": [11] * n,
        "slot_start": [8.0 + 0.5 * i for i in range(n)],   # distinct slots: 8.0, 8.5, 9.0, ...
        "duration": [0.5] * n,
        "access_days": [1] * n,
        "start": [8.0] * n,
        "end": [8.5] * n,
        "waiting": [0.0] * n,
    })
    for name in cols:
        df[name] = cols[name]
    return df


def make_days(n, **cols):
    """Hand-made day table (n rows) with simulate's columns; keyword arguments replace a column.

    Defaults: machine 1, days 11, 12, ..., no overtime, utilisation 0.8.
    """
    df = pd.DataFrame({
        "machine": [1] * n,
        "day": list(range(11, 11 + n)),
        "overtime": [0.0] * n,
        "idle": [0.0] * n,
        "utilisation": [0.8] * n,
        "n_patients": [10] * n,
        "policy": "old",
        "seed": 7,
    })
    for name in cols:
        df[name] = cols[name]
    return df


def get(kpis, level, group, kpi):
    """The value of one indicator in the long KPI table (which must contain it exactly once)."""
    row = kpis[(kpis["level"] == level) & (kpis["group"] == group) & (kpis["kpi"] == kpi)]
    assert len(row) == 1
    return row["value"].iloc[0]


def test_warmup_filter():
    """Patients who called during the warm-up, and machine-days of the warm-up, are left out."""
    patients = make_patients(5, call_day=[3, 4, 5, 6, 7], access_days=[9, 9, 1, 1, 1])
    days = make_days(5, day=[4, 5, 6, 7, 8])
    k = compute_kpis(patients, days, warmup_days=5)
    assert get(k, "all", "all", "n_patients") == 3         # call days 5, 6, 7 are kept (>= 5)
    assert get(k, "all", "all", "mean_access_days") == pytest.approx(1.0)   # the two 9s were warm-up
    assert get(k, "all", "all", "n_machine_days") == 3     # days 6, 7, 8 are kept (> 5)


def test_access_indicators():
    """Mean and 90th percentile of the access time."""
    k = compute_kpis(make_patients(10, access_days=[1, 1, 1, 1, 1, 1, 1, 1, 2, 3]), make_days(1), 0)
    assert get(k, "all", "all", "mean_access_days") == pytest.approx(1.3)   # 13 / 10
    assert get(k, "all", "all", "p90_access_days") == 2   # the 9th of 10 sorted values, an actual value


def test_share_access_gt_1day():
    """Share not booked on the next working day; NaN for an empty group."""
    k = compute_kpis(make_patients(4, access_days=[1, 1, 1, 2]), make_days(1), 0)
    assert get(k, "all", "all", "share_access_gt_1day") == pytest.approx(0.25)   # 1 of 4
    assert np.isnan(get(k, "type", 2, "share_access_gt_1day"))                  # there are no type 2 patients


def test_waiting_ignores_nan():
    """Mean waiting uses scanned patients only; access time uses everyone."""
    k = compute_kpis(make_patients(3, waiting=[0.1, 0.3, NAN], access_days=[1, 2, 3]), make_days(1), 0)
    assert get(k, "all", "all", "mean_waiting_hours") == pytest.approx(0.2)   # (0.1 + 0.3) / 2
    assert get(k, "all", "all", "mean_access_days") == pytest.approx(2.0)     # (1 + 2 + 3) / 3


def test_overtime_threshold_is_strict():
    """Exactly 30 minutes of overtime does not count; more does."""
    k = compute_kpis(make_patients(1), make_days(4, overtime=[0.0, 0.6, 0.5, 1.0]), 0)
    assert get(k, "all", "all", "p_overtime_gt_30min") == pytest.approx(0.5)   # 0.6 and 1.0 count, 0.5 not


def test_levels_and_subsets():
    """The right level/group combinations exist and each is computed on the right subset."""
    patients = make_patients(4, ptype=[1, 1, 2, 2], machine=[1, 2, 2, 2],
                             access_days=[1, 3, 5, 7], waiting=[0.1, 0.2, 0.3, 0.4])
    days = make_days(4, machine=[1, 1, 2, 2], day=[11, 12, 11, 12], utilisation=[0.5, 0.7, 0.9, 1.1])
    k = compute_kpis(patients, days, 0)

    patient_kpis = ["mean_access_days", "p90_access_days", "share_access_gt_1day",
                    "mean_waiting_hours", "n_patients"]
    pk = k[k["kpi"].isin(patient_kpis)]
    assert set(zip(pk["level"], pk["group"])) == {("all", "all"), ("type", 1), ("type", 2),
                                                  ("machine", 1), ("machine", 2)}
    dk = k[~k["kpi"].isin(patient_kpis)]
    assert set(zip(dk["level"], dk["group"])) == {("all", "all"), ("machine", 1), ("machine", 2)}

    assert get(k, "type", 1, "mean_access_days") == pytest.approx(2.0)      # patients 0 and 1: (1 + 3) / 2
    assert get(k, "type", 2, "mean_access_days") == pytest.approx(6.0)      # patients 2 and 3: (5 + 7) / 2
    assert get(k, "machine", 1, "mean_access_days") == pytest.approx(1.0)   # only patient 0
    assert get(k, "machine", 2, "mean_access_days") == pytest.approx(5.0)   # patients 1, 2, 3
    assert get(k, "machine", 2, "n_patients") == 3
    assert get(k, "type", 2, "mean_waiting_hours") == pytest.approx(0.35)   # (0.3 + 0.4) / 2
    assert get(k, "machine", 1, "mean_utilisation") == pytest.approx(0.6)   # (0.5 + 0.7) / 2
    assert get(k, "machine", 2, "mean_utilisation") == pytest.approx(1.0)   # (0.9 + 1.1) / 2
    assert get(k, "all", "all", "mean_utilisation") == pytest.approx(0.8)   # all four machine-days
    assert get(k, "machine", 2, "n_machine_days") == 2


def test_output_format():
    """Exactly the agreed columns, with the policy and seed taken from the input."""
    patients = make_patients(2, policy="new", seed=42)
    days = make_days(2, policy="new", seed=42)
    k = compute_kpis(patients, days, 0)
    assert list(k.columns) == ["policy", "seed", "level", "group", "kpi", "value"]
    assert (k["policy"] == "new").all()
    assert (k["seed"] == 42).all()


def test_empty_group_gives_nan():
    """A group without patients or machine-days gives NaN (and a count of 0) instead of crashing."""
    k = compute_kpis(make_patients(3), make_days(2), 0)    # only type 1 patients, only machine 1 days
    assert np.isnan(get(k, "type", 2, "mean_access_days"))
    assert np.isnan(get(k, "type", 2, "p90_access_days"))
    assert np.isnan(get(k, "type", 2, "mean_waiting_hours"))
    assert get(k, "type", 2, "n_patients") == 0
    assert np.isnan(get(k, "machine", 2, "p_overtime_gt_30min"))
    assert get(k, "type", 1, "n_patients") == 3             # the non-empty groups still work


def test_invalid_input():
    """A negative warm-up, or one that removes every machine-day, raises ValueError."""
    with pytest.raises(ValueError):
        compute_kpis(make_patients(2), make_days(2), -1)
    with pytest.raises(ValueError):
        compute_kpis(make_patients(2), make_days(2), 12)    # the days are 11 and 12: both removed


@pytest.mark.parametrize("policy", ["old", "new"])   # run once per policy
def test_integration_with_simulate(policy):
    """compute_kpis works on real simulate output and gives plausible values."""
    p, samples = inputs.load(PARAMS_CSV, SAMPLES_CSV)
    patients, days = simulate(policy, inputs.central(p), samples, {1: 0.5, 2: 0.75},
                              horizon_days=50, seed=0)
    k = compute_kpis(patients, days, 5)
    assert (k[k["kpi"] == "mean_access_days"]["value"] >= 1).all()   # never on the day of the call
    over = k[k["kpi"] == "p_overtime_gt_30min"]["value"]
    assert ((over >= 0) & (over <= 1)).all()                         # a share
    assert (k[k["kpi"] == "mean_utilisation"]["value"] > 0).all()
    assert get(k, "all", "all", "n_machine_days") == 2 * (50 - 5)    # 2 machines x 45 days after the warm-up
