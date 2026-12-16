"""Tests for simulate.py (and inputs.load), using the Part I input files.
Reads: the Part I files (config.py). Writes: temporary files only (pytest's tmp_path).
Run: python -m pytest tests -v (from the project folder).
"""
import os   # paths
import sys  # import path

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))   # so the project modules can be imported

import pandas as pd
import pytest

import inputs
from config import PARAMS_CSV, SAMPLES_CSV
from simulate import generate_calls, simulate

H = 50                            # a short horizon keeps the tests fast
SLOTS = {1: 0.5, 2: 0.75}         # slot lengths in hours (any valid values will do)
CALL_COLS = ["patient_id", "ptype", "call_day", "call_time", "duration"]   # must not depend on the policy


@pytest.fixture(scope="module")   # computed once, shared by the tests in this file
def data():
    """The point estimates and type 2 samples."""
    p, samples = inputs.load(PARAMS_CSV, SAMPLES_CSV)
    return inputs.central(p), samples


@pytest.fixture(scope="module")
def old_run(data):
    """One old-policy replication: (patients, days)."""
    params, samples = data
    return simulate("old", params, samples, SLOTS, horizon_days=H, seed=3)


@pytest.fixture(scope="module")
def new_run(data):
    """One new-policy replication with the same seed as old_run."""
    params, samples = data
    return simulate("new", params, samples, SLOTS, horizon_days=H, seed=3)


def test_reproducible(data):
    """The same seed gives the same calls; another seed gives other calls."""
    params, samples = data
    a = generate_calls(params, samples, H, seed=7)
    b = generate_calls(params, samples, H, seed=7)
    c = generate_calls(params, samples, H, seed=8)
    pd.testing.assert_frame_equal(a, b)
    assert not a.equals(c)


def test_calls_within_horizon(data):
    """All calls fall on days 0..H-1 within working hours, in time order, numbered 0, 1, 2, ..."""
    params, samples = data
    calls = generate_calls(params, samples, H, seed=1)
    assert calls["call_day"].between(0, H - 1).all()
    assert ((calls["call_time"] >= 8) & (calls["call_time"] < 17)).all()
    assert calls["t"].is_monotonic_increasing
    assert list(calls["patient_id"]) == list(range(len(calls)))


def test_plausible_volumes(data):
    """The number of calls per type is within 5% of what the inputs imply."""
    params, samples = data
    calls = generate_calls(params, samples, 250, seed=1)   # 250 days: enough calls for a stable count
    n1 = (calls["ptype"] == 1).sum()
    n2 = (calls["ptype"] == 2).sum()
    expected1 = params["lam1"] * 9 * 250          # rate per hour x working hours
    expected2 = 9 * 250 / params["mean_ia2"]      # working hours / mean time between calls
    assert abs(n1 - expected1) <= 0.05 * expected1
    assert abs(n2 - expected2) <= 0.05 * expected2


def test_streams_independent(data):
    """Changing lam1 leaves the type 2 calls and the type 1 durations untouched (separate random streams)."""
    params, samples = data
    base = generate_calls(params, samples, H, seed=5)
    more = dict(params)
    more["lam1"] = params["lam1"] * 1.2           # 20% more type 1 calls, same seed
    bumped = generate_calls(more, samples, H, seed=5)

    t2_base = base[base["ptype"] == 2][["t", "duration"]].reset_index(drop=True)
    t2_bump = bumped[bumped["ptype"] == 2][["t", "duration"]].reset_index(drop=True)
    pd.testing.assert_frame_equal(t2_base, t2_bump)

    d1_base = base[base["ptype"] == 1]["duration"].to_numpy()
    d1_bump = bumped[bumped["ptype"] == 1]["duration"].to_numpy()
    n = min(len(d1_base), len(d1_bump))
    assert len(d1_bump) > len(d1_base)                  # sanity check: the change had an effect
    assert (d1_base[:n] == d1_bump[:n]).all()           # the first n durations are the same draws


def test_common_random_numbers(old_run, new_run):
    """Both policies see exactly the same patients (calls and durations)."""
    old_p, _ = old_run
    new_p, _ = new_run
    a = old_p[CALL_COLS].sort_values("patient_id").reset_index(drop=True)
    b = new_p[CALL_COLS].sort_values("patient_id").reset_index(drop=True)
    pd.testing.assert_frame_equal(a, b)


def test_old_policy_own_machine(old_run):
    """Under the old policy every patient is on their own machine (type = machine)."""
    patients, _ = old_run
    assert (patients["machine"] == patients["ptype"]).all()


def test_day_table_shape(old_run, new_run):
    """The day table has exactly one row per machine-day: machines 1, 2 and days 1..H."""
    for _, days in (old_run, new_run):
        assert len(days) == 2 * H
        assert set(days["machine"]) == {1, 2}
        assert set(days["day"]) == set(range(1, H + 1))
        assert not days.duplicated(["machine", "day"]).any()


def test_executed_vs_not_executed(old_run, new_run):
    """Patients scanned within the horizon have start/end/waiting; patients booked later have NaN."""
    for patients, _ in (old_run, new_run):
        cols = ["start", "end", "waiting"]
        inside = patients[patients["day"] <= H]
        outside = patients[patients["day"] > H]
        assert inside[cols].notna().all().all()
        assert outside[cols].isna().all().all()


def test_day_table_consistent_with_patients(old_run, new_run):
    """Utilisation and n_patients in the day table match the patient table."""
    for patients, days in (old_run, new_run):
        executed = patients[patients["day"] <= H]
        per_day = executed.groupby(["machine", "day"]).agg(
            scan=("duration", "sum"), count=("duration", "size")).reset_index()
        # days without patients are missing from per_day: they count as 0 scan time and 0 patients
        merged = days.merge(per_day, on=["machine", "day"], how="left").fillna({"scan": 0.0, "count": 0})
        assert merged["utilisation"].to_numpy() == pytest.approx((merged["scan"] / 9).to_numpy())
        assert (merged["n_patients"] == merged["count"]).all()


def test_access_at_least_one_day(old_run, new_run):
    """Nobody is booked on the day they call."""
    for patients, _ in (old_run, new_run):
        assert (patients["access_days"] >= 1).all()


def test_load_rejects_missing_replicate_0(tmp_path):
    """Without replicate 0 there are no point estimates: loading must fail."""
    p = pd.read_csv(PARAMS_CSV)
    p[p["replicate"] != 0].to_csv(tmp_path / "params.csv", index=False)
    with pytest.raises(AssertionError):
        inputs.load(tmp_path / "params.csv", SAMPLES_CSV)


def test_load_rejects_missing_column(tmp_path):
    """A Part I file without one of the five inputs must be refused."""
    p = pd.read_csv(PARAMS_CSV)
    p.drop(columns=["sd1"]).to_csv(tmp_path / "params.csv", index=False)
    with pytest.raises(AssertionError):
        inputs.load(tmp_path / "params.csv", SAMPLES_CSV)
