"""Combining replications of the MRI simulation.

Works on long KPI tables (output of kpis.compute_kpis, one per replication):
- combine:              stack the tables of all replications
- summarise:            mean and t-confidence interval per policy and indicator
- paired_differences:   other - base per seed (common random numbers), with a CI
- replications_needed:  how many replications give a target half-width
- stability_drift:      does access time keep growing within one replication?
- welch_moving_average: Welch's moving average, for choosing the warm-up
Reads: nothing. Writes: nothing. Run: not run directly; used by the study scripts.
"""
import math  # sqrt, ceil, isnan

import numpy as np       # standard deviation, NaN
import pandas as pd      # grouping the long tables
from scipy import stats  # t-distribution quantile

from config import PATIENT_TYPES

# replications_needed rounds this many decimals away before rounding up, so float noise such as
# 40.0000000001 does not turn into 41 replications
ROUNDING_DECIMALS = 9


def combine(kpi_tables):
    """Stack a list of long KPI tables into one DataFrame."""
    return pd.concat(kpi_tables, ignore_index=True)


def ci_stats(values, confidence):
    """n, mean, sd and t-confidence interval of a list of values; NaN values are skipped.

    With fewer than 2 values there is no spread, so sd, half_width and the CI are NaN.
    """
    clean = []
    for v in values:
        if not math.isnan(v):
            clean.append(float(v))
    n = len(clean)

    if n == 0:
        mean = np.nan
    else:
        mean = sum(clean) / n

    if n < 2:
        sd = np.nan
        half_width = np.nan
    else:
        sd = float(np.std(clean, ddof=1))              # sample standard deviation
        t = stats.t.ppf((1 + confidence) / 2, n - 1)   # e.g. the 97.5% quantile for a 95% interval
        half_width = t * sd / math.sqrt(n)

    return {"n": n, "mean": mean, "sd": sd, "half_width": half_width,
            "ci_low": mean - half_width, "ci_high": mean + half_width}


def summarise(kpis, confidence):
    """Mean and confidence interval over the replications, per (policy, level, group, kpi)."""
    rows = []
    keys = ["policy", "level", "group", "kpi"]
    # sort=False: the group column mixes "all" with 1 and 2, which cannot be sorted together
    for key, part in kpis.groupby(keys, sort=False):
        row = {}
        for i in range(len(keys)):
            row[keys[i]] = key[i]
        row.update(ci_stats(part["value"], confidence))
        rows.append(row)
    return pd.DataFrame(rows)


def paired_differences(kpis, base, other, confidence):
    """Mean and CI of value(other) - value(base), paired on seed, per (level, group, kpi).

    With common random numbers both policies see the same patients for a seed, so the
    per-seed difference varies much less than the two means do separately.
    The CI is significant if it does not contain 0.
    """
    base_rows = kpis[kpis["policy"] == base]
    other_rows = kpis[kpis["policy"] == other]
    base_seeds = set(base_rows["seed"])
    other_seeds = set(other_rows["seed"])
    if base_seeds != other_seeds:          # pairing is impossible: something went wrong upstream
        raise ValueError(f"seeds differ: {base} has {sorted(base_seeds)}, {other} has {sorted(other_seeds)}")

    rows = []
    for key, part in base_rows.groupby(["level", "group", "kpi"], sort=False):
        level, group, kpi = key
        match = other_rows[(other_rows["level"] == level) & (other_rows["group"] == group)
                           & (other_rows["kpi"] == kpi)]
        base_by_seed = part.set_index("seed")["value"]
        other_by_seed = match.set_index("seed")["value"]
        diffs = other_by_seed - base_by_seed   # pandas matches on the seed labels, not on row order

        s = ci_stats(diffs, confidence)
        significant = s["ci_low"] > 0 or s["ci_high"] < 0   # False when the CI is NaN
        rows.append({"level": level, "group": group, "kpi": kpi, "n": s["n"],
                     "mean_diff": s["mean"], "sd": s["sd"], "half_width": s["half_width"],
                     "ci_low": s["ci_low"], "ci_high": s["ci_high"], "significant": bool(significant)})
    return pd.DataFrame(rows)


def replications_needed(half_width, n, target):
    """Replications for the target half-width: ceil(n * (half_width / target)^2), never fewer than n.

    The half-width shrinks like 1 / sqrt(n), so halving it needs four times as many replications.
    """
    estimate = n * (half_width / target) ** 2
    estimate = round(estimate, ROUNDING_DECIMALS)
    needed = math.ceil(estimate)
    if needed < n:
        needed = n
    return needed


def stability_drift(patients_df, warmup_days, horizon_days):
    """Drift of the mean access time within one replication: {patient type: drift in working days}.

    The measured call days warmup_days .. horizon_days-1 are split into two equal halves
    (an odd middle day is left out). Drift = mean access_days of the second half minus the
    first half. About 0 means stable; clearly positive means a growing waiting list.
    Raises ValueError if a type has no patients in one of the halves.
    """
    half = (horizon_days - warmup_days) // 2
    if half < 1:
        raise ValueError(f"measured period too short: warmup {warmup_days}, horizon {horizon_days}")
    middle = warmup_days + half            # first call day of the second half
    end = middle + half                    # one past the last call day of the second half

    calls = patients_df["call_day"]
    first = patients_df[(calls >= warmup_days) & (calls < middle)]
    second = patients_df[(calls >= middle) & (calls < end)]

    drift = {}
    for ptype in PATIENT_TYPES:
        a = first[first["ptype"] == ptype]["access_days"]
        b = second[second["ptype"] == ptype]["access_days"]
        if len(a) == 0 or len(b) == 0:
            raise ValueError(f"no type {ptype} patients in one half of the measured period: drift undefined")
        drift[ptype] = float(b.mean() - a.mean())
    return drift


def welch_moving_average(series, w):
    """Welch's moving average with window w (textbook definition, 1-based index i).

    For i = 1..m-w:  i <= w: mean of Y_1 .. Y_(2i-1);  i > w: mean of Y_(i-w) .. Y_(i+w).
    Output: list of length m - w. Raises ValueError for a bad window or a NaN in the series.
    """
    y = list(series)
    m = len(y)
    if w < 1 or m - w < 1:
        raise ValueError(f"need 1 <= w < m, got w = {w}, m = {m}")
    for value in y:
        if math.isnan(value):              # a NaN would silently spoil every window it is in
            raise ValueError("the series contains NaN (a call day without any calls?)")

    result = []
    for i in range(1, m - w + 1):          # i is the 1-based textbook index
        if i <= w:
            window = y[0:2 * i - 1]        # Y_1 .. Y_(2i-1) in 0-based Python
        else:
            window = y[i - w - 1:i + w]    # Y_(i-w) .. Y_(i+w) in 0-based Python
        result.append(sum(window) / len(window))
    return result
