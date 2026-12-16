"""Study 1 (pilot): warm-up and number of replications.

Runs the old and new policy at the final slot lengths (config.SLOTS_HOURS) with the central
Part I inputs, for the pilot's own seeds:
1. Welch plots to check the warm-up:
   - mean access time per call day (all patients, type 1, type 2);
   - P(overtime > 30 min) and utilisation per machine-day (machines 1 and 2);
2. paired old/new confidence intervals per type and machine, and the number of replications
   needed for the target half-width of the mean access time difference.
(The first pilot ran at 30/45-minute slots with placeholder inputs; WARMUP_DAYS and SEEDS in
config.py come from that run. This version rechecks them at the final slots.)
Reads: the Part I files (config.PARAMS_CSV, config.SAMPLES_CSV).
Writes: results/study1_kpis.csv and five Welch figures in results/figures/.
Run from anywhere: python experiments/study1_pilot.py
"""
import os    # paths and folders
import sys   # import path
import time  # run time

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))  # project root folder
sys.path.insert(0, ROOT)                                               # so the project modules can be imported

import matplotlib
matplotlib.use("Agg")              # draw to files, no window needed
import matplotlib.pyplot as plt
import pandas as pd

import inputs
from analysis import combine, paired_differences, replications_needed, welch_moving_average
from config import (CONFIDENCE, HORIZON_DAYS, MACHINES, PATIENT_TYPES, SLOTS_HOURS, SLOTS_MIN,
                    TARGET_HALF_WIDTH, WARMUP_DAYS)
from kpis import OVERTIME_LIMIT_HOURS, compute_kpis
from simulate import simulate

# ---------------- settings of this pilot only ----------------
SEEDS = list(range(50))           # the pilot's own 50 replications
POLICIES = ["old", "new"]
WELCH_WINDOWS = [5, 10, 20]       # Welch moving-average windows (days)
SLOT_TEXT = f"{SLOTS_MIN[1]}/{SLOTS_MIN[2]} min"

from config import PARAMS_CSV, SAMPLES_CSV   # the two Part I input files
FIGURE_DIR = os.path.join(ROOT, "results", "figures")
KPI_PATH = os.path.join(ROOT, "results", "study1_kpis.csv")


# ======================= series per day, averaged over the seeds =======================

def access_per_call_day(patients, horizon_days):
    """Mean access_days of the patients who called on each call day 0..H-1 (NaN if nobody called)."""
    per_day = patients.groupby("call_day")["access_days"].mean()
    return per_day.reindex(range(horizon_days))      # every call day present, also days without calls


def access_series(runs, policy, ptype):
    """Mean access time per call day, averaged over the seeds; ptype None = all patients."""
    columns = {}
    for seed in SEEDS:
        patients, days = runs[(policy, seed)]
        if ptype is not None:
            patients = patients[patients["ptype"] == ptype]
        columns[seed] = access_per_call_day(patients, HORIZON_DAYS)
    return pd.DataFrame(columns).mean(axis=1)        # average over the replications per call day


def machine_day_series(runs, policy, machine, indicator):
    """Per day 1..H, averaged over the seeds: P(overtime > 30 min) ("overtime") or utilisation."""
    columns = {}
    for seed in SEEDS:
        patients, days = runs[(policy, seed)]
        mine = days[days["machine"] == machine].set_index("day").sort_index()
        if indicator == "overtime":
            columns[seed] = (mine["overtime"] > OVERTIME_LIMIT_HOURS).astype(float)   # 1 if overtime > 30 min
        else:
            columns[seed] = mine["utilisation"]
    return pd.DataFrame(columns).mean(axis=1)        # share of seeds (overtime) or mean (utilisation) per day


# ======================= figures =======================

def welch_figure(lines, title, y_label, x_label, first_x, path):
    """One panel per Welch window; lines = {legend label: series}; dashed line at the warm-up."""
    fig, axes = plt.subplots(len(WELCH_WINDOWS), 1, figsize=(9, 3.2 * len(WELCH_WINDOWS)), sharex=True)
    for ax, w in zip(axes, WELCH_WINDOWS):
        for label in lines:
            smooth = welch_moving_average(lines[label], w)     # length = series length - w
            xs = []
            for i in range(len(smooth)):
                xs.append(first_x + i)               # textbook index i + 1 belongs to the (i + 1)-th day
            ax.plot(xs, smooth, label=label)
        ax.axvline(WARMUP_DAYS, color="grey", linestyle="--", linewidth=1,
                   label=f"current warm-up ({WARMUP_DAYS} days)")
        ax.set_title(f"Welch moving average, window w = {w}")
        ax.set_ylabel(y_label)
        ax.grid(alpha=0.3)
    axes[-1].set_xlabel(x_label)
    fig.suptitle(f"{title} ({len(SEEDS)} replications, H = {HORIZON_DAYS}, slots {SLOT_TEXT})")
    handles, labels = axes[0].get_legend_handles_labels()  # the same lines in every panel
    fig.legend(handles, labels, loc="lower center", ncol=3, frameon=False)   # below all panels
    fig.tight_layout(rect=(0, 0.06, 1, 1))       # keep a strip free for the legend
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"Welch figure saved to {path}")


def make_figures(runs):
    """Welch figures for access time (all, type 1, type 2) and for overtime and utilisation per machine."""
    for ptype, name, file_name in ((None, "all patients", "study1_welch.png"),
                                   (1, "type 1 only", "study1_welch_type1.png"),
                                   (2, "type 2 only", "study1_welch_type2.png")):
        lines = {}
        for policy in POLICIES:
            lines[f"{policy} policy"] = access_series(runs, policy, ptype)
        welch_figure(lines, f"Study 1: warm-up, mean access time, {name}", "mean access time\n(working days)",
                     "call day", 0, os.path.join(FIGURE_DIR, file_name))   # call days start at 0

    for indicator, y_label, file_name in (("overtime", "P(overtime > 30 min)", "study1_welch_overtime.png"),
                                          ("utilisation", "utilisation", "study1_welch_utilisation.png")):
        lines = {}
        for policy in POLICIES:
            for machine in MACHINES:
                lines[f"{policy} policy, machine {machine}"] = machine_day_series(runs, policy, machine, indicator)
        welch_figure(lines, f"Study 1: warm-up, {y_label} per machine-day", y_label,
                     "day", 1, os.path.join(FIGURE_DIR, file_name))       # machine-days start at day 1


# ======================= main =======================

def main():
    """Run all replications, make the Welch plots and print the replication analysis."""
    started = time.perf_counter()
    p, samples = inputs.load(PARAMS_CSV, SAMPLES_CSV)
    params = inputs.central(p)

    runs = {}                                    # (policy, seed) -> (patients, days)
    for seed in SEEDS:
        for policy in POLICIES:                  # same seed for both policies: common random numbers
            runs[(policy, seed)] = simulate(policy, params, samples, SLOTS_HOURS, HORIZON_DAYS, seed)
    print(f"ran {len(runs)} replications ({len(SEEDS)} seeds x {len(POLICIES)} policies, "
          f"H = {HORIZON_DAYS}, slots {SLOT_TEXT})")

    make_figures(runs)

    tables = []
    for seed in SEEDS:
        for policy in POLICIES:
            patients, days = runs[(policy, seed)]
            tables.append(compute_kpis(patients, days, WARMUP_DAYS))
    kpis = combine(tables)
    diffs = paired_differences(kpis, "old", "new", CONFIDENCE)

    print(f"\nnew - old with {len(SEEDS)} seeds (warm-up {WARMUP_DAYS} days, target half-width {TARGET_HALF_WIDTH})")
    recommendation = 0                           # the largest number needed over the types
    for ptype in PATIENT_TYPES:
        row = diffs[(diffs["kpi"] == "mean_access_days") & (diffs["level"] == "type")
                    & (diffs["group"] == ptype)].iloc[0]
        needed = replications_needed(row["half_width"], row["n"], TARGET_HALF_WIDTH)
        if needed > recommendation:
            recommendation = needed
        print(f"  mean access, type {ptype}: mean_diff = {row['mean_diff']:+.4f} days, "
              f"half_width = {row['half_width']:.4f}, replications_needed = {needed}")
    print(f"recommended number of replications (access target): {recommendation}")
    print("for information (no target): half-widths of the other differences")
    for kpi, level, unit, factor in (("mean_waiting_hours", "type", "min", 60),
                                     ("p_overtime_gt_30min", "machine", "pp", 100),
                                     ("mean_utilisation", "machine", "pp", 100)):
        for group in (1, 2):
            row = diffs[(diffs["kpi"] == kpi) & (diffs["level"] == level) & (diffs["group"] == group)].iloc[0]
            print(f"  {kpi}, {level} {group}: mean_diff = {factor * row['mean_diff']:+.3f} {unit}, "
                  f"half_width = {factor * row['half_width']:.3f} {unit}")

    os.makedirs(os.path.dirname(KPI_PATH), exist_ok=True)
    kpis.to_csv(KPI_PATH, index=False)
    print(f"KPI table saved to {KPI_PATH}")
    elapsed = time.perf_counter() - started
    print(f"total run time: {elapsed:.1f} s ({elapsed / 60:.1f} min)")


if __name__ == "__main__":
    main()
