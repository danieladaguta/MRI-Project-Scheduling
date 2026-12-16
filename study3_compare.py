"""Study 3: main comparison of the old and new booking policy.

Both policies use the slot lengths chosen in study 2 (config.SLOTS_MIN) and the same seeds
(common random numbers). Prints a precision check, a results table (old, new, new - old with
a 95% CI), the verdict against thresholds fixed before seeing the results, and a clearly
separated post-hoc analysis. A forest plot shows all differences.

Reads: the Part I files (config.PARAMS_CSV, config.SAMPLES_CSV).
Writes: results/study3_kpis.csv, results/study3_results.csv, results/figures/study3_forest.png.
Run from anywhere:
    python experiments/study3_compare.py                 simulate, then analyse
    python experiments/study3_compare.py --analyse-only  analyse the saved results/study3_kpis.csv
"""
import os    # paths and folders
import sys   # command-line flag, import path
import time  # run time

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))  # project root folder
sys.path.insert(0, ROOT)                                               # so the project modules can be imported

import matplotlib
matplotlib.use("Agg")              # draw to a file, no window needed
import matplotlib.pyplot as plt
import pandas as pd

import inputs
from analysis import combine, paired_differences, replications_needed, summarise
from config import (ACCESS_GAIN_MIN_DAYS, CONFIDENCE, EVALUATION_SEEDS, HORIZON_DAYS, MACHINES, OVERTIME_INCREASE_MAX,
                    P90_GAIN_MIN_DAYS, PATIENT_TYPES, SLOTS_HOURS, SLOTS_MIN, TARGET_HALF_WIDTH,
                    WAITING_INCREASE_MAX_MIN, WARMUP_DAYS)
from kpis import compute_kpis
from simulate import simulate

# The thresholds for a meaningful improvement (config.py) were fixed before seeing the results and
# stay the primary result. Note added afterwards: the access thresholds turned out to be unreachable.
# Access time cannot go below 1 working day (nobody is booked on the day they call); the old-policy
# type 1 mean is already about 1.04, so the largest possible gain is about 0.04 days, and the 90th
# percentile is already at its minimum of 1 day. The verdict is kept; see the post-hoc analysis.

POLICIES = ["old", "new"]
SEEDS = EVALUATION_SEEDS       # fresh seeds, not the ones study 2 chose the slots with
SLOT_TEXT = f"{SLOTS_MIN[1]}/{SLOTS_MIN[2]} min"   # for titles and printed lines
PROGRESS_EVERY = 20                                 # print a progress line every 20 seeds

from config import PARAMS_CSV, SAMPLES_CSV   # the two Part I input files
KPI_PATH = os.path.join(ROOT, "results", "study3_kpis.csv")
RESULTS_PATH = os.path.join(ROOT, "results", "study3_results.csv")
FIGURE_PATH = os.path.join(ROOT, "results", "figures", "study3_forest.png")

# how each indicator is shown: kpi -> (display name, unit, factor to that unit)
DISPLAY = {
    "mean_access_days": ("mean access", "days", 1),
    "p90_access_days": ("p90 access", "days", 1),
    "mean_waiting_hours": ("mean waiting", "min", 60),          # hours -> minutes
    "p_overtime_gt_30min": ("P(overtime > 30 min)", "%", 100),  # fraction -> percent
    "mean_utilisation": ("utilisation", "%", 100),              # fraction -> percent
    "share_access_gt_1day": ("share access > 1 day", "%", 100),
}
NOT_REPORTED = ["p90_access_days"]   # used by the pre-set verdict, but 1 everywhere: not in the table, CSV or plot
POST_HOC = ["share_access_gt_1day"]  # defined after seeing the results: reported separately, never in the verdict
POST_HOC_HEADER = "POST-HOC ANALYSIS (defined after seeing the results; not part of the pre-set verdict)"


def yes_no(flag):
    """'yes' or 'no'."""
    if flag:
        return "yes"
    return "no"


def pass_fail(flag):
    """'PASS' or 'FAIL'."""
    if flag:
        return "PASS"
    return "FAIL"


def pick(table, level, group, kpi, policy):
    """The single row of one indicator (and one policy, unless policy is None)."""
    mask = (table["level"] == level) & (table["group"] == group) & (table["kpi"] == kpi)
    if policy is not None:
        mask = mask & (table["policy"] == policy)
    return table[mask].iloc[0]


# ======================= simulation =======================

def run_simulations(params, samples):
    """Simulate both policies for every seed; save all KPI rows; report how often the duration floor was used.

    params, samples: the central Part I values and the type 2 observations (hours).
    """
    tables = []
    floored = 0               # type 1 durations at the minimum (inputs.MIN_SCAN_HOURS)
    type1_patients = 0
    for i in range(len(SEEDS)):
        seed = SEEDS[i]
        for policy in POLICIES:                  # same seed for both policies: common random numbers
            patients, days = simulate(policy, params, samples, SLOTS_HOURS, HORIZON_DAYS, seed)
            tables.append(compute_kpis(patients, days, WARMUP_DAYS))
            if policy == "old":                  # the durations are the same under both policies
                type1 = patients[patients["ptype"] == 1]
                type1_patients = type1_patients + len(type1)
                floored = floored + int((type1["duration"] <= inputs.MIN_SCAN_HOURS).sum())
        if (i + 1) % PROGRESS_EVERY == 0:
            print(f"  {i + 1} of {len(SEEDS)} seeds done")
    print(f"type 1 durations at the {inputs.MIN_SCAN_HOURS} h floor: {floored} of {type1_patients}")
    os.makedirs(os.path.dirname(KPI_PATH), exist_ok=True)
    combine(tables).to_csv(KPI_PATH, index=False)   # so the analysis can be redone without simulating


# ======================= analysis =======================

def precision_check(diffs):
    """Is the half-width of the mean access difference per type within the target?"""
    print(f"\n--- precision check (target half-width {TARGET_HALF_WIDTH} days) ---")
    for ptype in PATIENT_TYPES:
        row = pick(diffs, "type", str(ptype), "mean_access_days", None)
        half_width = row["half_width"]
        if half_width <= TARGET_HALF_WIDTH:
            print(f"type {ptype}: half-width {half_width:.4f} <= {TARGET_HALF_WIDTH}: OK with n = {row['n']}")
        else:
            needed = replications_needed(half_width, row["n"], TARGET_HALF_WIDTH)
            print(f"type {ptype}: half-width {half_width:.4f} > {TARGET_HALF_WIDTH}: NOT precise enough, "
                  f"about {needed} replications needed (now {row['n']})")


def results_table(summary, diffs):
    """One row per indicator: old and new mean +- half-width, new - old with CI, in display units."""
    rows = []
    for _, d in diffs.iterrows():
        if d["kpi"] not in DISPLAY:              # skip the counts (n_patients, n_machine_days)
            continue
        unit = DISPLAY[d["kpi"]][1]
        factor = DISPLAY[d["kpi"]][2]
        old = pick(summary, d["level"], d["group"], d["kpi"], "old")
        new = pick(summary, d["level"], d["group"], d["kpi"], "new")
        rows.append({
            "level": d["level"], "group": d["group"], "kpi": d["kpi"], "unit": unit,
            "old_mean": factor * old["mean"], "old_hw": factor * old["half_width"],
            "new_mean": factor * new["mean"], "new_hw": factor * new["half_width"],
            "diff": factor * d["mean_diff"],
            "ci_low": factor * d["ci_low"], "ci_high": factor * d["ci_high"],
            "significant": d["significant"],
            "post_hoc": d["kpi"] in POST_HOC,
        })
    return pd.DataFrame(rows)


def reported(table):
    """The results table without the indicators that are not reported (p90)."""
    keep = []
    for kpi in table["kpi"]:
        keep.append(kpi not in NOT_REPORTED)
    return table[keep].reset_index(drop=True)


def print_results(table):
    """The pre-set indicators of the results table (post-hoc rows are printed separately)."""
    print(f"\n--- results ({len(SEEDS)} replications; mean +- 95% half-width; diff = new - old) ---")
    lines = []
    for _, r in table.iterrows():
        if r["post_hoc"]:
            continue
        name = DISPLAY[r["kpi"]][0]
        unit = DISPLAY[r["kpi"]][1]
        lines.append({
            "indicator": f"{name} [{unit}]",
            "level/group": f"{r['level']} {r['group']}",
            "old": f"{r['old_mean']:.3f} +- {r['old_hw']:.3f}",
            "new": f"{r['new_mean']:.3f} +- {r['new_hw']:.3f}",
            "new - old [95% CI]": f"{r['diff']:+.3f} [{r['ci_low']:+.3f}, {r['ci_high']:+.3f}]",
            "significant": yes_no(r["significant"]),
        })
    with pd.option_context("display.width", 160, "display.max_colwidth", 40):
        print(pd.DataFrame(lines).to_string(index=False))


def print_post_hoc(table):
    """Post-hoc: share of patients not booked on the next working day, per type. No threshold, no verdict."""
    print(f"\n--- {POST_HOC_HEADER} ---")
    print("share of patients NOT booked on the next working day (access_days > 1), in %")
    for ptype in PATIENT_TYPES:
        r = pick(table, "type", str(ptype), "share_access_gt_1day", None)
        print(f"  type {ptype}: old {r['old_mean']:.2f}% +- {r['old_hw']:.2f}, new {r['new_mean']:.2f}% +- {r['new_hw']:.2f}; "
              f"new - old = {r['diff']:+.2f} pp [95% CI {r['ci_low']:+.2f}, {r['ci_high']:+.2f}], "
              f"significant: {yes_no(r['significant'])}")


def verdict(table):
    """The pre-set decision rule; prints every criterion and the verdict.

    Gain: for at least one type, mean access drops by >= ACCESS_GAIN_MIN_DAYS or p90 by
    >= P90_GAIN_MIN_DAYS, with the CI entirely below 0. No harm: waiting per type rises by
    at most WAITING_INCREASE_MAX_MIN, P(overtime) per machine by at most OVERTIME_INCREASE_MAX.
    Needs the full table (with p90).
    """
    criteria = []                                # (description, value text, threshold text, passed)
    gain = False
    for ptype in PATIENT_TYPES:
        for kpi, minimum in (("mean_access_days", ACCESS_GAIN_MIN_DAYS), ("p90_access_days", P90_GAIN_MIN_DAYS)):
            r = pick(table, "type", str(ptype), kpi, None)
            drop = -r["diff"] + 0.0              # positive = new is lower; + 0.0 prints -0.0 as 0.0
            ok = drop >= minimum and r["significant"] and r["ci_high"] < 0
            criteria.append((f"gain: drop in {DISPLAY[kpi][0]}, type {ptype} (CI high {r['ci_high']:+.3f})",
                             f"{drop:+.3f} days", f">= {minimum} and CI < 0", ok))
            if ok:
                gain = True

    no_harm = True
    for ptype in PATIENT_TYPES:
        r = pick(table, "type", str(ptype), "mean_waiting_hours", None)
        ok = r["diff"] <= WAITING_INCREASE_MAX_MIN       # diff is in minutes
        criteria.append((f"no harm: rise in mean waiting, type {ptype}", f"{r['diff']:+.2f} min",
                         f"<= {WAITING_INCREASE_MAX_MIN} min", ok))
        if not ok:
            no_harm = False
    for machine in MACHINES:
        r = pick(table, "machine", str(machine), "p_overtime_gt_30min", None)
        ok = r["diff"] <= 100 * OVERTIME_INCREASE_MAX    # diff is in percentage points
        criteria.append((f"no harm: rise in P(overtime > 30 min), machine {machine}", f"{r['diff']:+.2f} pp",
                         f"<= {100 * OVERTIME_INCREASE_MAX:.0f} pp", ok))
        if not ok:
            no_harm = False

    print("\n--- verdict ---")
    for description, value_text, threshold, ok in criteria:
        print(f"  [{pass_fail(ok)}] {description}: {value_text} (threshold {threshold})")
    print(f"  gain: {yes_no(gain)} (at least one gain criterion must pass)")
    print(f"  no harm: {yes_no(no_harm)} (all no-harm criteria must pass)")
    if gain and no_harm:
        print("  ==> MEANINGFUL IMPROVEMENT")
    else:
        print("  ==> NO MEANINGFUL IMPROVEMENT")


# ======================= forest plot =======================

def forest_plot(table):
    """All differences new - old, in five panels with their own units."""
    panels = [  # (title, unit label, [(row label, level, group, kpi, threshold, kind)])
        ("Access time", "difference (working days)", [
            ("mean access, type 1", "type", "1", "mean_access_days", -ACCESS_GAIN_MIN_DAYS, "gain"),
            ("mean access, type 2", "type", "2", "mean_access_days", -ACCESS_GAIN_MIN_DAYS, "gain")]),
        ("Share with access > 1 day  (POST-HOC, not part of the verdict)", "difference (percentage points)", [
            ("share > 1 day, type 1", "type", "1", "share_access_gt_1day", None, None),
            ("share > 1 day, type 2", "type", "2", "share_access_gt_1day", None, None)]),
        ("Waiting on the day", "difference (minutes)", [
            ("mean waiting, type 1", "type", "1", "mean_waiting_hours", WAITING_INCREASE_MAX_MIN, "harm"),
            ("mean waiting, type 2", "type", "2", "mean_waiting_hours", WAITING_INCREASE_MAX_MIN, "harm")]),
        ("P(overtime > 30 min)", "difference (percentage points)", [
            ("machine 1", "machine", "1", "p_overtime_gt_30min", 100 * OVERTIME_INCREASE_MAX, "harm"),
            ("machine 2", "machine", "2", "p_overtime_gt_30min", 100 * OVERTIME_INCREASE_MAX, "harm")]),
        ("Utilisation", "difference (percentage points)", [
            ("machine 1", "machine", "1", "mean_utilisation", None, None),
            ("machine 2", "machine", "2", "mean_utilisation", None, None)]),
    ]
    heights = []
    for title, unit, rows in panels:
        heights.append(len(rows) + 1)            # taller panels for more rows
    fig, axes = plt.subplots(len(panels), 1, figsize=(9, 11), gridspec_kw={"height_ratios": heights})

    for ax, (title, unit, rows) in zip(axes, panels):
        if "POST-HOC" in title:
            ax.set_facecolor("#f0f0f0")          # grey background marks the post-hoc panel
        xs = [0.0]                               # every x that must be visible
        for i in range(len(rows)):
            label, level, group, kpi, threshold, kind = rows[i]
            r = pick(table, level, group, kpi, None)
            y = len(rows) - 1 - i                # first row at the top
            ax.plot([r["ci_low"], r["ci_high"]], [y, y], color="tab:blue", linewidth=2, label="95% CI")
            if r["significant"]:
                face = "tab:blue"
                point_label = "mean difference (significant)"
            else:
                face = "white"
                point_label = "mean difference (not significant)"
            ax.plot(r["diff"], y, "o", color="tab:blue", markerfacecolor=face, markersize=7, label=point_label)
            xs.append(r["ci_low"])
            xs.append(r["ci_high"])
            if threshold is not None:
                xs.append(threshold)
                if kind == "gain":
                    color = "tab:green"
                    text = "threshold: meaningful gain"
                else:
                    color = "tab:red"
                    text = "threshold: maximum allowed rise"
                ax.plot([threshold, threshold], [y - 0.35, y + 0.35], linestyle="--", color=color,
                        linewidth=1.5, label=text)   # only on this row
        ax.axvline(0, color="black", linewidth=0.8, label="no difference (0)")
        low = min(xs)
        high = max(xs)
        if high > low:
            pad = 0.08 * (high - low)
        else:
            pad = 1.0
        ax.set_xlim(low - pad, high + pad)
        ax.set_yticks(range(len(rows)))
        tick_labels = []
        for row in reversed(rows):               # y = 0 is the last row
            tick_labels.append(row[0])
        ax.set_yticklabels(tick_labels)
        ax.set_ylim(-0.7, len(rows) - 0.3)
        ax.set_title(title, fontsize=10, loc="left")
        ax.set_xlabel(unit, fontsize=9)
        ax.grid(axis="x", alpha=0.3)

    seen = {}                                    # one legend entry per label, from all panels
    for ax in axes:
        handles, labels = ax.get_legend_handles_labels()
        for h, l in zip(handles, labels):
            if l not in seen:
                seen[l] = h
    fig.legend(list(seen.values()), list(seen.keys()), loc="lower center", ncol=3, frameon=False,
               fontsize=8, bbox_to_anchor=(0.5, 0.03))
    fig.text(0.5, 0.01, "difference = new - old; left of 0 = new is lower; grey panel = post-hoc",
             ha="center", fontsize=9)
    fig.suptitle(f"Study 3: new vs old policy, slots {SLOT_TEXT} ({len(SEEDS)} replications, 95% CI)")
    fig.tight_layout(rect=(0, 0.09, 1, 1))       # room below for the legend and the note
    os.makedirs(os.path.dirname(FIGURE_PATH), exist_ok=True)
    fig.savefig(FIGURE_PATH, dpi=150)
    plt.close(fig)


# ======================= main =======================

def main():
    """Simulate (unless --analyse-only), then precision check, results, verdict, post-hoc and forest plot."""
    started = time.perf_counter()
    if "--analyse-only" in sys.argv:
        print("analyse only: using saved results")
    else:
        p, samples = inputs.load(PARAMS_CSV, SAMPLES_CSV)
        params = inputs.central(p)
        print(f"simulating {len(SEEDS)} seeds x {len(POLICIES)} policies (H = {HORIZON_DAYS}, "
              f"warm-up {WARMUP_DAYS}, slots {SLOT_TEXT}):")
        run_simulations(params, samples)

    kpis = pd.read_csv(KPI_PATH)                 # always analyse from the CSV, so both paths are identical
    kpis["group"] = kpis["group"].astype(str)    # "all", "1", "2" as text
    summary = summarise(kpis, CONFIDENCE)
    diffs = paired_differences(kpis, "old", "new", CONFIDENCE)

    precision_check(diffs)
    full = results_table(summary, diffs)         # with p90, needed by the verdict
    table = reported(full)                       # without p90: printed, saved and plotted
    print_results(table)
    verdict(full)
    print_post_hoc(table)
    table.to_csv(RESULTS_PATH, index=False)
    forest_plot(table)
    print(f"\nresults table: {RESULTS_PATH}")
    print(f"forest plot:   {FIGURE_PATH}")
    elapsed = time.perf_counter() - started
    print(f"total run time: {elapsed:.1f} s ({elapsed / 60:.1f} min)")


if __name__ == "__main__":
    main()
