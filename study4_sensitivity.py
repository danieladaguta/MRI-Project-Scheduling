"""Study 4: input sensitivity of the old vs new comparison.

Question: does the comparison still hold if the Part I estimates are off? The slot lengths
stay fixed at the study 2/3 choice (config.SLOTS_MIN): we test how robust the advice is,
we do not re-optimise.

Scenarios (13): central; each of the five inputs at its low and high value (bootstrap
quantiles, config.BOUND_LOW_QUANTILE / BOUND_HIGH_QUANTILE) with the rest central; "busy"
(everything unfavourable at once) and "quiet" (the opposite). Every stable scenario runs both
policies with the same seeds (common random numbers across policies and scenarios), and the
study 3 pre-set verdict is applied per scenario.

Reads: the Part I files (config.PARAMS_CSV, config.SAMPLES_CSV).
Writes: results/study4_kpis.csv, study4_drift.csv, study4_results.csv, study4_verdicts.csv
        and two figures in results/figures/.
Run from anywhere:
    python experiments/study4_sensitivity.py                 simulate, then analyse
    python experiments/study4_sensitivity.py --analyse-only  analyse the saved CSV files
"""
import math  # floor
import os    # paths and folders
import sys   # command-line flag, import path
import time  # run time

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))  # project root folder
sys.path.insert(0, ROOT)                                               # so the project modules can be imported

import matplotlib
matplotlib.use("Agg")              # draw to files, no window needed
import matplotlib.pyplot as plt
import pandas as pd

import inputs
from analysis import combine, paired_differences, stability_drift, summarise
from config import (ACCESS_GAIN_MIN_DAYS, BOUND_HIGH_QUANTILE, BOUND_LOW_QUANTILE, CONFIDENCE, DRIFT_MAX,
                    EVALUATION_SEEDS,
                    HORIZON_DAYS, HOURS_PER_DAY, MACHINES, N_MACHINES, OVERTIME_INCREASE_MAX,
                    P90_GAIN_MIN_DAYS, PATIENT_TYPES, SLOTS_HOURS, SLOTS_MIN,
                    WAITING_INCREASE_MAX_MIN, WARMUP_DAYS)
from kpis import compute_kpis
from simulate import simulate

POLICIES = ["old", "new"]
SEEDS = EVALUATION_SEEDS       # fresh seeds, not the ones study 2 chose the slots with
SLOT_TEXT = f"{SLOTS_MIN[1]}/{SLOTS_MIN[2]} min"   # for titles and printed lines

from config import PARAMS_CSV, SAMPLES_CSV   # the two Part I input files
RESULTS = os.path.join(ROOT, "results")
FIGURES = os.path.join(RESULTS, "figures")
KPI_PATH = os.path.join(RESULTS, "study4_kpis.csv")
DRIFT_PATH = os.path.join(RESULTS, "study4_drift.csv")          # needed for --analyse-only
RESULTS_PATH = os.path.join(RESULTS, "study4_results.csv")
VERDICT_PATH = os.path.join(RESULTS, "study4_verdicts.csv")

# indicators in the results table: (level, group, kpi, display name, unit, factor to that unit)
INDICATORS = [
    ("type", "1", "mean_access_days", "mean access, type 1", "days", 1),
    ("type", "2", "mean_access_days", "mean access, type 2", "days", 1),
    ("type", "1", "share_access_gt_1day", "share not next day, type 1", "%", 100),
    ("type", "2", "share_access_gt_1day", "share not next day, type 2", "%", 100),
    ("type", "1", "mean_waiting_hours", "mean waiting, type 1", "min", 60),
    ("type", "2", "mean_waiting_hours", "mean waiting, type 2", "min", 60),
    ("machine", "1", "p_overtime_gt_30min", "P(overtime > 30 min), machine 1", "%", 100),
    ("machine", "2", "p_overtime_gt_30min", "P(overtime > 30 min), machine 2", "%", 100),
    ("machine", "1", "mean_utilisation", "utilisation, machine 1", "%", 100),
    ("machine", "2", "mean_utilisation", "utilisation, machine 2", "%", 100),
]
KEY_INDICATORS = [  # in the tornado plot and the robustness summary
    "mean access, type 1", "share not next day, type 1", "mean waiting, type 1",
    "mean waiting, type 2", "P(overtime > 30 min), machine 1", "P(overtime > 30 min), machine 2",
]


def yes_no(flag):
    """'yes' or 'no'."""
    if flag:
        return "yes"
    return "no"


def sign(x):
    """'+', '-' or '0': the direction of a difference (exactly 0 is its own class)."""
    if x > 0:
        return "+"
    if x < 0:
        return "-"
    return "0"


def pick(table, level, group, kpi, policy):
    """The single row of one indicator (and one policy, unless policy is None)."""
    mask = (table["level"] == level) & (table["group"] == group) & (table["kpi"] == kpi)
    if policy is not None:
        mask = mask & (table["policy"] == policy)
    return table[mask].iloc[0]


# ======================= scenarios and capacity check =======================

def build_scenarios(central, bounds):
    """The 13 scenarios as a list of (name, params)."""
    scenarios = [("central", dict(central))]
    for name in inputs.INPUTS:                   # one input at a time, the rest central
        params = dict(central)
        params[name] = bounds[name][0]
        scenarios.append((f"{name}_low", params))
        params = dict(central)
        params[name] = bounds[name][1]
        scenarios.append((f"{name}_high", params))

    busy = dict(central)                         # everything unfavourable at once
    busy["lam1"] = bounds["lam1"][1]             # more type 1 calls
    busy["mu1"] = bounds["mu1"][1]               # longer type 1 scans
    busy["sd1"] = bounds["sd1"][1]               # more variable type 1 scans
    busy["mean_ia2"] = bounds["mean_ia2"][0]     # LOW: shorter gaps = MORE type 2 calls
    busy["mean_dur2"] = bounds["mean_dur2"][1]   # longer type 2 scans
    scenarios.append(("busy", busy))

    quiet = dict(central)                        # the opposite of busy
    quiet["lam1"] = bounds["lam1"][0]
    quiet["mu1"] = bounds["mu1"][0]
    quiet["sd1"] = bounds["sd1"][0]
    quiet["mean_ia2"] = bounds["mean_ia2"][1]    # HIGH: fewer type 2 calls
    quiet["mean_dur2"] = bounds["mean_dur2"][0]
    scenarios.append(("quiet", quiet))
    return scenarios


def calls_per_day(params):
    """Mean calls per working day: (type 1, type 2)."""
    calls1 = params["lam1"] * HOURS_PER_DAY          # Poisson rate x 9 hours
    calls2 = HOURS_PER_DAY / params["mean_ia2"]      # 9 hours / mean time between calls
    return calls1, calls2


def capacity_unstable(policy, params):
    """Unstable if mean demand >= capacity (design rule, the same as study 2).

    Old policy: on either machine, calls per day vs whole slots per day.
    New policy: slot hours demanded per day vs the 18 hours of both machines.
    """
    calls1, calls2 = calls_per_day(params)
    if policy == "old":
        slots1_per_day = math.floor(HOURS_PER_DAY / SLOTS_HOURS[1])
        slots2_per_day = math.floor(HOURS_PER_DAY / SLOTS_HOURS[2])
        return calls1 >= slots1_per_day or calls2 >= slots2_per_day
    demanded_hours = calls1 * SLOTS_HOURS[1] + calls2 * SLOTS_HOURS[2]
    return demanded_hours >= N_MACHINES * HOURS_PER_DAY


# ======================= simulation =======================

def run_simulations(scenarios, status, samples):
    """Simulate both policies for every capacity-stable scenario; save KPI rows and drifts to CSV.

    scenarios: list of (name, params); status: {scenario: {"simulate": True/False, ...}};
    samples: the type 2 observations (hours).
    """
    kpi_tables = []
    drift_rows = []
    floored = 0               # type 1 durations at the minimum (inputs.MIN_SCAN_HOURS)
    type1_patients = 0
    for name, params in scenarios:
        if not status[name]["simulate"]:
            print(f"  {name:<15} skipped: unstable (capacity)")
            continue
        t0 = time.perf_counter()
        for seed in SEEDS:                       # the same seeds in every scenario and for both policies
            for policy in POLICIES:
                patients, days = simulate(policy, params, samples, SLOTS_HOURS, HORIZON_DAYS, seed)
                k = compute_kpis(patients, days, WARMUP_DAYS)
                k.insert(0, "scenario", name)
                kpi_tables.append(k)
                drift = stability_drift(patients, WARMUP_DAYS, HORIZON_DAYS)
                for ptype in PATIENT_TYPES:
                    drift_rows.append({"scenario": name, "policy": policy, "seed": seed,
                                       "ptype": ptype, "drift": drift[ptype]})
                if policy == "old":              # the durations are the same under both policies
                    type1 = patients[patients["ptype"] == 1]
                    type1_patients = type1_patients + len(type1)
                    floored = floored + int((type1["duration"] <= inputs.MIN_SCAN_HOURS).sum())
        print(f"  {name:<15} simulated {len(SEEDS)} seeds x {len(POLICIES)} policies in "
              f"{time.perf_counter() - t0:.1f} s")
    print(f"type 1 durations at the {inputs.MIN_SCAN_HOURS} h floor: {floored} of {type1_patients}")
    os.makedirs(RESULTS, exist_ok=True)
    combine(kpi_tables).to_csv(KPI_PATH, index=False)          # so the analysis can be redone later
    pd.DataFrame(drift_rows).to_csv(DRIFT_PATH, index=False)


# ======================= analysis =======================

def set_drift_status(scenarios, status, drift):
    """Mark scenario-policy combinations whose access time keeps growing (mean drift > DRIFT_MAX).

    drift: table with scenario, policy, seed, ptype and drift (working days). Changes status in place.
    """
    for name, params in scenarios:
        if not status[name]["simulate"]:
            continue
        for policy in POLICIES:
            mine = drift[(drift["scenario"] == name) & (drift["policy"] == policy)]
            mean1 = mine[mine["ptype"] == 1]["drift"].mean()
            mean2 = mine[mine["ptype"] == 2]["drift"].mean()
            worst = max(mean1, mean2)            # unstable if either type keeps growing
            status[name][f"drift_{policy}"] = worst
            if worst > DRIFT_MAX:
                status[name][policy] = "unstable (drift)"
            else:
                status[name][policy] = "stable"


def is_stable(status, name):
    """True if both policies of this scenario are stable (only then can they be compared)."""
    return status[name]["old"] == "stable" and status[name]["new"] == "stable"


def results_rows(name, summary, diffs):
    """Results rows of one scenario: old, new, new - old with CI, in display units."""
    rows = []
    for level, group, kpi, label, unit, factor in INDICATORS:
        old = pick(summary, level, group, kpi, "old")
        new = pick(summary, level, group, kpi, "new")
        d = pick(diffs, level, group, kpi, None)
        rows.append({"scenario": name, "indicator": label, "unit": unit,
                     "old_mean": factor * old["mean"], "new_mean": factor * new["mean"],
                     "diff": factor * d["mean_diff"], "ci_low": factor * d["ci_low"],
                     "ci_high": factor * d["ci_high"], "significant": bool(d["significant"])})
    return rows


def verdict_rows(name, diffs):
    """The study 3 pre-set verdict for one scenario: one row per criterion plus the overall verdict."""
    rows = []
    gain = False
    for ptype in PATIENT_TYPES:
        for kpi, minimum in (("mean_access_days", ACCESS_GAIN_MIN_DAYS), ("p90_access_days", P90_GAIN_MIN_DAYS)):
            d = pick(diffs, "type", str(ptype), kpi, None)
            drop = -d["mean_diff"] + 0.0         # positive = new is lower; + 0.0 prints -0.0 as 0.0
            ok = drop >= minimum and bool(d["significant"]) and d["ci_high"] < 0
            rows.append({"scenario": name, "criterion": f"gain: drop in {kpi}, type {ptype}",
                         "value": drop, "threshold": f">= {minimum} and CI < 0", "passed": ok})
            if ok:
                gain = True
    no_harm = True
    for ptype in PATIENT_TYPES:
        rise_min = 60 * pick(diffs, "type", str(ptype), "mean_waiting_hours", None)["mean_diff"]
        ok = rise_min <= WAITING_INCREASE_MAX_MIN
        rows.append({"scenario": name, "criterion": f"no harm: rise in mean waiting (min), type {ptype}",
                     "value": rise_min, "threshold": f"<= {WAITING_INCREASE_MAX_MIN}", "passed": ok})
        if not ok:
            no_harm = False
    for machine in MACHINES:
        rise = pick(diffs, "machine", str(machine), "p_overtime_gt_30min", None)["mean_diff"]   # fraction
        ok = rise <= OVERTIME_INCREASE_MAX
        rows.append({"scenario": name, "criterion": f"no harm: rise in P(overtime > 30 min) (pp), machine {machine}",
                     "value": 100 * rise, "threshold": f"<= {100 * OVERTIME_INCREASE_MAX:.0f}", "passed": ok})
        if not ok:
            no_harm = False
    if gain and no_harm:
        overall = "MEANINGFUL IMPROVEMENT"
    else:
        overall = "NO MEANINGFUL IMPROVEMENT"
    rows.append({"scenario": name, "criterion": "VERDICT", "value": float("nan"),
                 "threshold": f"gain: {yes_no(gain)}, no harm: {yes_no(no_harm)}", "passed": gain and no_harm})
    return rows, overall


# ======================= printing =======================

def print_scenarios(scenarios, status):
    """All scenarios: input values, calls per day and stability status per policy."""
    rows = []
    for name, params in scenarios:
        calls1, calls2 = calls_per_day(params)
        row = {"scenario": name}
        for k in inputs.INPUTS:
            row[k] = params[k]
        row["calls1/day"] = calls1
        row["calls2/day"] = calls2
        row["old"] = status[name]["old"]
        row["new"] = status[name]["new"]
        rows.append(row)
    print("\n--- scenarios ---")
    with pd.option_context("display.float_format", "{:.4f}".format, "display.width", 200):
        print(pd.DataFrame(rows).to_string(index=False))


def fmt(row):
    """'diff [low, high]' with a star if significant."""
    if row["significant"]:
        star = "*"
    else:
        star = " "
    return f"{row['diff']:+.3f} [{row['ci_low']:+.3f},{row['ci_high']:+.3f}]{star}"


def print_differences(results, verdicts):
    """Per scenario: the key differences new - old with CI, and the pre-set verdict."""
    print("\n--- key differences new - old per scenario (95% CI; * = significant) ---")
    tables = [KEY_INDICATORS[:3], KEY_INDICATORS[3:]]   # two tables, so they fit on a screen
    for table_number in range(len(tables)):
        rows = []
        for name in results["scenario"].unique():
            row = {"scenario": name}
            for label in tables[table_number]:
                r = results[(results["scenario"] == name) & (results["indicator"] == label)].iloc[0]
                unit = r["unit"]
                if unit == "%":                  # differences of percentages are percentage points
                    unit = "pp"
                row[f"{label} [{unit}]"] = fmt(r)
            if table_number == len(tables) - 1:
                row["pre-set verdict"] = verdicts[name]
            rows.append(row)
        with pd.option_context("display.width", 250, "display.max_colwidth", 40):
            print(pd.DataFrame(rows).to_string(index=False))
        print()


def print_robustness(results):
    """Per key indicator: does the sign of new - old stay the same in all stable scenarios?

    Flips that are not significant are marked "(n.s.)": they may be noise.
    """
    print("--- robustness: sign of new - old across all stable scenarios ---")
    directions = {"+": "new higher", "-": "new lower", "0": "no difference"}
    for label in KEY_INDICATORS:
        mine = results[results["indicator"] == label]
        central = sign(mine[mine["scenario"] == "central"].iloc[0]["diff"])
        flips = []
        for _, r in mine.iterrows():
            if sign(r["diff"]) != central:
                if r["significant"]:
                    flips.append(r["scenario"])
                else:
                    flips.append(r["scenario"] + " (n.s.)")
        direction = directions[central]
        if len(flips) > 0:
            print(f"  {label:<33} central: {direction:<10}  same sign everywhere: NO  (flips in: {', '.join(flips)})")
        else:
            print(f"  {label:<33} central: {direction:<10}  same sign everywhere: yes")


# ======================= figures =======================

def bar_width(bar):
    """Sort key: the width of a tornado bar (input, low diff, high diff, width)."""
    return bar[3]


def tornado(results):
    """One panel per key indicator: a bar per input from its low to its high difference, widest on top."""
    fig, axes = plt.subplots(3, 2, figsize=(12, 11))
    for ax, label in zip(axes.flat, KEY_INDICATORS):
        mine = results[results["indicator"] == label]
        unit = mine.iloc[0]["unit"]
        if unit == "%":
            unit = "pp"
        diff_of = {}                             # scenario -> mean difference
        for _, r in mine.iterrows():
            diff_of[r["scenario"]] = r["diff"]
        central = diff_of["central"]

        bars = []
        for k in inputs.INPUTS:
            low_name = f"{k}_low"
            high_name = f"{k}_high"
            if low_name not in diff_of or high_name not in diff_of:   # an unstable end: leave the input out
                continue
            low = diff_of[low_name]
            high = diff_of[high_name]
            bars.append((k, low, high, abs(high - low)))
        bars.sort(key=bar_width)                 # narrowest first, so the widest ends up on top

        y = 0                                    # row position, from the bottom up
        ticks = []
        tick_labels = []
        for name in ("quiet", "busy"):           # the two combined scenarios below the input bars
            if name not in diff_of:
                continue
            if name == "busy":
                marker = "D"
                color = "tab:purple"
            else:
                marker = "^"
                color = "tab:olive"
            ax.plot(diff_of[name], y, marker, color=color, markersize=8, label=f"{name} scenario")
            ticks.append(y)
            tick_labels.append(name)
            y = y + 1
        y = y + 0.5                              # a small gap above them
        for k, low, high, width in bars:
            ax.plot([min(low, high), max(low, high)], [y, y], color="lightsteelblue", linewidth=10,
                    solid_capstyle="butt", label="range low - high input")
            ax.plot(low, y, "o", color="tab:blue", markersize=6, label="input at low value")
            ax.plot(high, y, "s", color="tab:red", markersize=6, label="input at high value")
            ticks.append(y)
            tick_labels.append(k)
            y = y + 1
        ax.axvline(central, color="tab:green", linestyle="--", linewidth=1.2, label="central difference")
        ax.axvline(0, color="black", linewidth=0.8, label="no difference (0)")
        ax.set_yticks(ticks)
        ax.set_yticklabels(tick_labels, fontsize=8)
        ax.set_ylim(-0.7, y - 0.3)
        ax.set_title(label, fontsize=10)
        ax.set_xlabel(f"difference new - old ({unit})", fontsize=8)
        ax.grid(axis="x", alpha=0.3)

    seen = {}
    for ax in axes.flat:
        handles, labels = ax.get_legend_handles_labels()
        for h, l in zip(handles, labels):
            if l not in seen:
                seen[l] = h
    fig.legend(list(seen.values()), list(seen.keys()), loc="lower center", ncol=4, frameon=False,
               fontsize=8, bbox_to_anchor=(0.5, 0.01))
    fig.suptitle(f"Study 4: sensitivity of new - old to the Part I inputs (slots {SLOT_TEXT}, {len(SEEDS)} replications)")
    fig.tight_layout(rect=(0, 0.06, 1, 1))       # room below for the legend
    path = os.path.join(FIGURES, "study4_tornado.png")
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def busy_quiet_figure(summaries):
    """Old vs new (mean, 95% CI) in the quiet, central and busy scenario, for four indicators."""
    panels = [  # (title, level, group, kpi, factor, unit)
        ("mean access, type 1", "type", "1", "mean_access_days", 1, "working days"),
        ("share not next day, type 1", "type", "1", "share_access_gt_1day", 100, "%"),
        ("P(overtime > 30 min), machine 1", "machine", "1", "p_overtime_gt_30min", 100, "%"),
        ("P(overtime > 30 min), machine 2", "machine", "2", "p_overtime_gt_30min", 100, "%"),
    ]
    order = []
    for name in ("quiet", "central", "busy"):
        if name in summaries:                    # only the simulated ones
            order.append(name)
    fig, axes = plt.subplots(1, 4, figsize=(15, 4.5))
    for ax, (title, level, group, kpi, factor, unit) in zip(axes, panels):
        for offset, policy, color in ((-0.12, "old", "tab:gray"), (0.12, "new", "tab:blue")):
            xs = []
            ys = []
            errors = []
            for i in range(len(order)):
                r = pick(summaries[order[i]], level, group, kpi, policy)
                xs.append(i + offset)            # old slightly left, new slightly right
                ys.append(factor * r["mean"])
                errors.append(factor * r["half_width"])
            ax.errorbar(xs, ys, yerr=errors, fmt="o", color=color, capsize=3, label=f"{policy} policy")
        ax.set_xticks(range(len(order)))
        ax.set_xticklabels(order)
        ax.set_title(title, fontsize=10)
        ax.set_ylabel(unit)
        ax.grid(axis="y", alpha=0.3)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=2, frameon=False, bbox_to_anchor=(0.5, 0.01))
    fig.suptitle("Study 4: old vs new in the quiet, central and busy scenario (mean, 95% CI)")
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    path = os.path.join(FIGURES, "study4_busy_quiet.png")
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


# ======================= main =======================

def main():
    """Scenarios, capacity check, (optional) simulation, drift check, analysis, printing and figures."""
    started = time.perf_counter()
    p, samples = inputs.load(PARAMS_CSV, SAMPLES_CSV)
    bounds = inputs.bounds(p, BOUND_LOW_QUANTILE, BOUND_HIGH_QUANTILE)
    scenarios = build_scenarios(inputs.central(p), bounds)

    status = {}                                  # scenario -> {"old": ..., "new": ..., "simulate": ...}
    for name, params in scenarios:
        status[name] = {}
        for policy in POLICIES:
            if capacity_unstable(policy, params):
                status[name][policy] = "unstable (capacity)"
            else:
                status[name][policy] = "not simulated"   # replaced after the drift check
        # a paired comparison needs both policies, so simulate only if both pass
        status[name]["simulate"] = (status[name]["old"] != "unstable (capacity)"
                                    and status[name]["new"] != "unstable (capacity)")

    if "--analyse-only" in sys.argv:
        print("analyse only: using saved results")
    else:
        print(f"simulating ({len(SEEDS)} seeds, H = {HORIZON_DAYS}, warm-up {WARMUP_DAYS}, slots {SLOT_TEXT}):")
        run_simulations(scenarios, status, samples)

    kpis = pd.read_csv(KPI_PATH)                 # always analyse from the CSV, so both paths are identical
    kpis["group"] = kpis["group"].astype(str)
    drift = pd.read_csv(DRIFT_PATH)
    set_drift_status(scenarios, status, drift)
    print_scenarios(scenarios, status)

    result_rows = []
    verdict_table = []
    verdicts = {}                                # scenario -> overall verdict
    summaries = {}                               # scenario -> summarise() output, for the busy/quiet figure
    for name, params in scenarios:
        if not is_stable(status, name):
            continue
        mine = kpis[kpis["scenario"] == name]
        summaries[name] = summarise(mine, CONFIDENCE)
        diffs = paired_differences(mine, "old", "new", CONFIDENCE)
        result_rows.extend(results_rows(name, summaries[name], diffs))
        rows, overall = verdict_rows(name, diffs)
        verdict_table.extend(rows)
        verdicts[name] = overall
    results = pd.DataFrame(result_rows)
    results.to_csv(RESULTS_PATH, index=False)
    pd.DataFrame(verdict_table).to_csv(VERDICT_PATH, index=False)

    print_differences(results, verdicts)
    print_robustness(results)

    os.makedirs(FIGURES, exist_ok=True)
    print("\nfigures:")
    print("  " + tornado(results))
    print("  " + busy_quiet_figure(summaries))
    print(f"tables: {RESULTS_PATH}\n        {VERDICT_PATH}")
    elapsed = time.perf_counter() - started
    print(f"\ntotal run time: {elapsed:.1f} s ({elapsed / 60:.1f} min)")


if __name__ == "__main__":
    main()
