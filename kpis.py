"""Performance indicators of ONE replication.

Takes the raw output of simulate.simulate (patients, days), removes the warm-up
and computes the indicators in "long" format: policy, seed, level, group, kpi, value.
Patient indicators: for all patients, per patient type and per machine.
Day indicators: for all machine-days and per machine.
Combining replications happens in analysis.py.
Reads: nothing. Writes: nothing. Run: not run directly; used by the study scripts.
"""
import numpy as np   # percentile and NaN
import pandas as pd  # filtering the tables and building the output

from config import MACHINES, PATIENT_TYPES

OVERTIME_LIMIT_HOURS = 0.5   # a machine-day "has overtime" only if strictly more than 30 minutes (design decision)
PERCENTILE = 90              # the access-time percentile that is reported (design decision)
OUTPUT_COLUMNS = ["policy", "seed", "level", "group", "kpi", "value"]


def patient_kpis(group):
    """Patient indicators of one group of patients: {kpi name: value}. An empty group gives NaN."""
    n = len(group)
    if n == 0:
        return {
            "mean_access_days": np.nan,
            "p90_access_days": np.nan,
            "share_access_gt_1day": np.nan,
            "mean_waiting_hours": np.nan,
            "n_patients": 0,
        }
    access_days = group["access_days"].to_numpy()   # all patients, scanned within the horizon or not
    # "inverted_cdf" gives a value that really occurs: "90% get an appointment within X working days"
    p90_days = np.percentile(access_days, PERCENTILE, method="inverted_cdf")
    share_late = (access_days > 1).mean()            # not booked on the next working day
    mean_waiting_hours = group["waiting"].mean()     # NaN (not yet scanned) is skipped
    return {
        "mean_access_days": float(access_days.mean()),
        "p90_access_days": float(p90_days),
        "share_access_gt_1day": float(share_late),
        "mean_waiting_hours": float(mean_waiting_hours),
        "n_patients": n,
    }


def day_kpis(group):
    """Day indicators of one group of machine-days: {kpi name: value}. An empty group gives NaN."""
    n = len(group)
    if n == 0:
        return {
            "p_overtime_gt_30min": np.nan,
            "mean_utilisation": np.nan,
            "n_machine_days": 0,
        }
    has_overtime = group["overtime"] > OVERTIME_LIMIT_HOURS
    return {
        "p_overtime_gt_30min": float(has_overtime.mean()),
        "mean_utilisation": float(group["utilisation"].mean()),
        "n_machine_days": n,
    }


def add_rows(rows, policy, seed, level, group, values):
    """Append one output row per indicator in values."""
    for kpi in values:
        rows.append({"policy": policy, "seed": seed, "level": level,
                     "group": group, "kpi": kpi, "value": values[kpi]})


def compute_kpis(patients_df, days_df, warmup_days):
    """Remove the warm-up and compute all indicators of one replication.

    Inputs: the two tables of simulate.simulate and warmup_days (working days).
    Patients are kept if call_day >= warmup_days (they called after the warm-up);
    machine-days are kept if day > warmup_days.
    Output: DataFrame with columns policy, seed, level, group, kpi, value.
    """
    if warmup_days < 0:
        raise ValueError(f"warmup_days must be >= 0, got {warmup_days}")

    policies = set(patients_df["policy"]) | set(days_df["policy"])
    seeds = set(patients_df["seed"]) | set(days_df["seed"])
    assert len(policies) == 1, f"expected one policy, found {policies}"
    assert len(seeds) == 1, f"expected one seed, found {seeds}"
    policy = policies.pop()
    seed = seeds.pop()

    patients = patients_df[patients_df["call_day"] >= warmup_days]
    days = days_df[days_df["day"] > warmup_days]
    if len(days) == 0:
        raise ValueError(f"no machine-days remain after a warm-up of {warmup_days} days")

    rows = []
    add_rows(rows, policy, seed, "all", "all", patient_kpis(patients))
    for ptype in PATIENT_TYPES:
        add_rows(rows, policy, seed, "type", ptype, patient_kpis(patients[patients["ptype"] == ptype]))
    for machine in MACHINES:              # the machine the patient was booked on
        add_rows(rows, policy, seed, "machine", machine, patient_kpis(patients[patients["machine"] == machine]))

    add_rows(rows, policy, seed, "all", "all", day_kpis(days))
    for machine in MACHINES:
        add_rows(rows, policy, seed, "machine", machine, day_kpis(days[days["machine"] == machine]))

    return pd.DataFrame(rows, columns=OUTPUT_COLUMNS)
