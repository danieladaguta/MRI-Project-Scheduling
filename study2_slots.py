"""Study 2: slot lengths.

Simulates a grid of slot lengths for both policies with the central Part I inputs:
- old policy, type 1: type 1 slot varies, type 2 slot fixed (only machine 1 / type 1 is used);
- old policy, type 2: type 2 slot varies, type 1 slot fixed (only machine 2 / type 2 is used);
- new policy: every combination of type 1 and type 2 slot lengths.
A setting whose mean demand reaches its capacity is "unstable (capacity)" and not simulated;
a simulated setting whose access time keeps growing is "unstable (drift)". All settings use
the same seeds (common random numbers). The decision rule picks the slots per policy, and
three figures show the trade-offs.

Reads: the Part I files (config.PARAMS_CSV, config.SAMPLES_CSV).
Writes: results/study2_kpis.csv, study2_drift.csv, study2_summary.csv, study2_choice.csv
        and three figures in results/figures/.
Run from anywhere:
    python experiments/study2_slots.py                 simulate everything, then analyse
    python experiments/study2_slots.py --analyse-only  redo the analysis from the saved CSV files
"""
import math  # floor, isnan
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
from config import (CONFIDENCE, DRIFT_MAX, HORIZON_DAYS, HOURS_PER_DAY, MACHINES, N_MACHINES,
                    OVERTIME_MAX, PATIENT_TYPES, SEEDS, WAITING_MAX_MIN, WARMUP_DAYS)
from kpis import compute_kpis
from simulate import simulate

# ---------------- settings of this study only (design decisions) ----------------
SLOTS_TYPE1_MIN = [20, 25, 30, 35]      # type 1 slot lengths to try, minutes
SLOTS_TYPE2_MIN = [35, 40, 45, 50, 55]  # type 2 slot lengths to try, minutes
FIXED_TYPE1_MIN = 30                    # old policy: type 1 slot while type 2 is studied (keeps machine 1 stable)
FIXED_TYPE2_MIN = 45                    # old policy: type 2 slot while type 1 is studied (keeps machine 2 stable)

# ---------------- plot layout (only affects the figures) ----------------
INSET_X_SHARE = 0.10        # new-policy plot: zoom on points within the lowest 10% of the access-time range ...
INSET_Y_SHARE = 0.50        # ... and in the lower half of the overtime range
INSET_MIN_POINTS = 4        # fewer crowded points than this: no inset needed
INSET_POSITION = [0.40, 0.20, 0.57, 0.58]   # inset in main-panel fractions: x0, y0, width, height
Y_HEADROOM = 1.3            # main panel top = 1.3 x the highest value, so the inset does not cover data

from config import PARAMS_CSV, SAMPLES_CSV   # the two Part I input files
RESULTS = os.path.join(ROOT, "results")
FIGURES = os.path.join(RESULTS, "figures")
KPI_PATH = os.path.join(RESULTS, "study2_kpis.csv")
DRIFT_PATH = os.path.join(RESULTS, "study2_drift.csv")
SUMMARY_PATH = os.path.join(RESULTS, "study2_summary.csv")
CHOICE_PATH = os.path.join(RESULTS, "study2_choice.csv")

# Indicators kept in the summary: (level, group, kpi). Groups are text because the analysis
# always reads the CSV file, where 1 and 2 come back as "1" and "2".
INDICATORS = [
    ("type", "1", "mean_access_days"), ("type", "2", "mean_access_days"),
    ("type", "1", "p90_access_days"), ("type", "2", "p90_access_days"),
    ("type", "1", "mean_waiting_hours"), ("type", "2", "mean_waiting_hours"),
    ("all", "all", "mean_access_days"),       # new-policy rule: lowest mean access over all patients
    ("all", "all", "mean_waiting_hours"),     # new-policy tie-break: lowest mean waiting
    ("machine", "1", "p_overtime_gt_30min"), ("machine", "2", "p_overtime_gt_30min"),
    ("machine", "1", "mean_utilisation"), ("machine", "2", "mean_utilisation"),
]
STATISTICS = ["n", "mean", "sd", "half_width", "ci_low", "ci_high"]


# ======================= settings and capacity check =======================

def build_settings():
    """All settings to try: list of dicts with study, policy, slot1_min, slot2_min, setting (name)."""
    settings = []
    for slot1 in SLOTS_TYPE1_MIN:
        settings.append({"study": "old_type1", "policy": "old", "slot1_min": slot1, "slot2_min": FIXED_TYPE2_MIN})
    for slot2 in SLOTS_TYPE2_MIN:
        settings.append({"study": "old_type2", "policy": "old", "slot1_min": FIXED_TYPE1_MIN, "slot2_min": slot2})
    for slot1 in SLOTS_TYPE1_MIN:
        for slot2 in SLOTS_TYPE2_MIN:
            settings.append({"study": "new", "policy": "new", "slot1_min": slot1, "slot2_min": slot2})
    for s in settings:
        s["setting"] = f"{s['study']}_t1-{s['slot1_min']}_t2-{s['slot2_min']}"
    return settings


def is_unstable(setting, calls1_per_day, calls2_per_day):
    """Capacity check: unstable if mean demand >= capacity (design rule, the same as study 4).

    Old policy: calls per day of the studied type vs whole slots per day on its machine.
    New policy: slot hours demanded per day vs the 18 hours of both machines.
    """
    slot1_hours = setting["slot1_min"] / 60
    slot2_hours = setting["slot2_min"] / 60
    if setting["study"] == "old_type1":
        slots_per_day = math.floor(HOURS_PER_DAY / slot1_hours)
        return calls1_per_day >= slots_per_day
    if setting["study"] == "old_type2":
        slots_per_day = math.floor(HOURS_PER_DAY / slot2_hours)
        return calls2_per_day >= slots_per_day
    demanded_hours = calls1_per_day * slot1_hours + calls2_per_day * slot2_hours
    return demanded_hours >= N_MACHINES * HOURS_PER_DAY


def short_label(setting):
    """Plot label: the studied slot for the old policy, "L1/L2" for the new one."""
    if setting["study"] == "old_type1":
        return f"{setting['slot1_min']}"
    if setting["study"] == "old_type2":
        return f"{setting['slot2_min']}"
    return f"{setting['slot1_min']}/{setting['slot2_min']}"


# ======================= simulation =======================

def run_simulations(settings, params, samples):
    """Simulate every capacity-stable setting for every seed; save the KPI rows and drifts to CSV.

    settings: list from build_settings (with "capacity_unstable" filled in);
    params, samples: the central Part I values and the type 2 observations (hours).
    """
    kpi_tables = []
    drift_rows = []
    for s in settings:
        if s["capacity_unstable"]:
            print(f"  {s['setting']:<24} skipped: unstable (capacity)")
            continue
        slot_hours = {1: s["slot1_min"] / 60, 2: s["slot2_min"] / 60}
        t0 = time.perf_counter()
        for seed in SEEDS:                       # the same seeds for every setting
            patients, days = simulate(s["policy"], params, samples, slot_hours, HORIZON_DAYS, seed)
            k = compute_kpis(patients, days, WARMUP_DAYS)
            k.insert(0, "setting", s["setting"])
            kpi_tables.append(k)
            drift = stability_drift(patients, WARMUP_DAYS, HORIZON_DAYS)
            for ptype in PATIENT_TYPES:
                drift_rows.append({"setting": s["setting"], "seed": seed, "ptype": ptype, "drift": drift[ptype]})
        print(f"  {s['setting']:<24} simulated {len(SEEDS)} seeds in {time.perf_counter() - t0:.1f} s")

    os.makedirs(RESULTS, exist_ok=True)
    combine(kpi_tables).to_csv(KPI_PATH, index=False)          # so the analysis can be redone later
    pd.DataFrame(drift_rows).to_csv(DRIFT_PATH, index=False)


# ======================= analysis =======================

def set_status(settings, drift):
    """Give every setting a status: unstable (capacity), unstable (drift) or stable.

    drift: table with setting, seed, ptype and drift (working days). Changes the setting dicts in place
    ("status" and "drift", the mean drift over the replications).
    """
    for s in settings:
        if s["capacity_unstable"]:
            s["status"] = "unstable (capacity)"
            s["drift"] = float("nan")             # not simulated
            continue
        mine = drift[drift["setting"] == s["setting"]]
        mean1 = mine[mine["ptype"] == 1]["drift"].mean()
        mean2 = mine[mine["ptype"] == 2]["drift"].mean()
        if s["study"] == "old_type1":             # old policy: only the studied type counts
            s["drift"] = mean1
        elif s["study"] == "old_type2":
            s["drift"] = mean2
        else:                                     # new policy: the worse of the two types
            s["drift"] = max(mean1, mean2)
        if s["drift"] > DRIFT_MAX:                # access time still growing in the second half
            s["status"] = "unstable (drift)"
        else:
            s["status"] = "stable"


def build_summary(settings, kpis):
    """Summary table: one row per setting x indicator with the statistics over the replications and the status.

    kpis: all KPI rows of all runs, with a "setting" column. Output: DataFrame.
    """
    rows = []
    for s in settings:
        base = {"setting": s["setting"], "study": s["study"], "policy": s["policy"],
                "slot1_min": s["slot1_min"], "slot2_min": s["slot2_min"], "status": s["status"]}
        if s["capacity_unstable"]:                # not simulated: keep the rows, values NaN
            for level, group, kpi in INDICATORS:
                row = dict(base)
                row.update({"level": level, "group": group, "kpi": kpi})
                for column in STATISTICS:
                    row[column] = float("nan")
                row["n"] = 0
                rows.append(row)
            continue
        summ = summarise(kpis[kpis["setting"] == s["setting"]], CONFIDENCE)
        for level, group, kpi in INDICATORS:
            match = summ[(summ["level"] == level) & (summ["group"] == group) & (summ["kpi"] == kpi)]
            row = dict(base)
            row.update({"level": level, "group": group, "kpi": kpi})
            for column in STATISTICS:
                row[column] = match.iloc[0][column]
            rows.append(row)
    return pd.DataFrame(rows)


def value(summary, setting, level, group, kpi, column):
    """One statistic (e.g. "mean") of one indicator of one setting."""
    row = summary[(summary["setting"] == setting) & (summary["level"] == level)
                  & (summary["group"] == group) & (summary["kpi"] == kpi)]
    return row.iloc[0][column]


def studied_types(setting):
    """Patient types (= machines under the old policy) the decision rule looks at."""
    if setting["study"] == "old_type1":
        return [1]
    if setting["study"] == "old_type2":
        return [2]
    return PATIENT_TYPES                         # new policy: both types and both machines


def fails_overtime(setting, summary):
    """True if mean P(overtime > 30 min) exceeds OVERTIME_MAX on a machine the rule looks at."""
    for t in studied_types(setting):
        p_overtime = value(summary, setting["setting"], "machine", str(t), "p_overtime_gt_30min", "mean")
        if p_overtime > OVERTIME_MAX:
            return True
    return False


def fails_waiting(setting, summary):
    """True if the mean waiting of a studied type exceeds WAITING_MAX_MIN minutes."""
    for t in studied_types(setting):
        waiting_min = 60 * value(summary, setting["setting"], "type", str(t), "mean_waiting_hours", "mean")
        if waiting_min > WAITING_MAX_MIN:
            return True
    return False


def meets_rule(setting, summary):
    """True if the setting is stable and meets the overtime and the waiting limit."""
    if setting["status"] != "stable":
        return False
    if fails_overtime(setting, summary):
        return False
    if fails_waiting(setting, summary):
        return False
    return True


def worst_overtime(setting, summary):
    """The higher of the two machines' mean P(overtime > 30 min)."""
    highest = 0.0
    for machine in MACHINES:
        p_overtime = value(summary, setting["setting"], "machine", str(machine), "p_overtime_gt_30min", "mean")
        if p_overtime > highest:
            highest = p_overtime
    return highest


def access_tie(kpis, best, candidate):
    """True if candidate's mean access (all patients) does not differ significantly from best's.

    Paired on seed (common random numbers): a 95% CI of candidate - best that contains 0 is a tie.
    """
    rows = kpis[(kpis["level"] == "all") & (kpis["group"] == "all") & (kpis["kpi"] == "mean_access_days")]
    pair = rows[(rows["setting"] == best["setting"]) | (rows["setting"] == candidate["setting"])].copy()
    pair["policy"] = pair["setting"]              # paired_differences compares two "policies"
    diff = paired_differences(pair, best["setting"], candidate["setting"], CONFIDENCE)
    return not diff.iloc[0]["significant"]


def choose(settings, summary, kpis):
    """Apply the decision rule: {study: chosen setting or None}, plus the tied new-policy settings.

    Old policy, per type: the shortest slot among the settings that meet the rule.
    New policy: among the settings that meet the rule, the lowest mean access over all patients;
    settings whose access is not significantly different count as ties (design decision), broken
    on the lowest mean waiting, then the lowest P(overtime) of the worse machine.
    """
    choice = {}
    for study, ptype in (("old_type1", 1), ("old_type2", 2)):
        best = None
        for s in settings:
            if s["study"] != study or not meets_rule(s, summary):
                continue
            if best is None or s[f"slot{ptype}_min"] < best[f"slot{ptype}_min"]:
                best = s
        choice[study] = best

    qualifying = []
    for s in settings:
        if s["study"] == "new" and meets_rule(s, summary):
            qualifying.append(s)
    if len(qualifying) == 0:
        choice["new"] = None
        return choice, []

    lowest = qualifying[0]                        # the lowest mean access
    for s in qualifying:
        access = value(summary, s["setting"], "all", "all", "mean_access_days", "mean")
        if access < value(summary, lowest["setting"], "all", "all", "mean_access_days", "mean"):
            lowest = s
    tied = []
    for s in qualifying:
        if s is lowest or access_tie(kpis, lowest, s):
            tied.append(s)

    best = tied[0]
    for s in tied:
        waiting = value(summary, s["setting"], "all", "all", "mean_waiting_hours", "mean")
        best_waiting = value(summary, best["setting"], "all", "all", "mean_waiting_hours", "mean")
        if waiting < best_waiting:
            best = s
        elif waiting == best_waiting and worst_overtime(s, summary) < worst_overtime(best, summary):
            best = s
    choice["new"] = best
    return choice, tied


# ======================= figures =======================

def point_style(setting, summary, choice):
    """How to draw a stable setting: "chosen", "fails_waiting" or "stable"."""
    chosen = choice[setting["study"]]
    if chosen is not None and chosen["setting"] == setting["setting"]:
        return "chosen"
    if fails_waiting(setting, summary):
        return "fails_waiting"
    return "stable"


def errorbar_point(ax, x, y, xerr, yerr, style, label, in_legend):
    """One setting as a point with error bars and an optional text label."""
    if math.isnan(xerr):                          # no error bar where the half-width is unknown
        xerr = 0
    if math.isnan(yerr):
        yerr = 0
    if style == "chosen":                         # red star, drawn on top
        marker, color, size, face, layer = "*", "tab:red", 14, "tab:red", 3
        legend = "chosen setting"
    elif style == "fails_waiting":                # hollow circle
        marker, color, size, face, layer = "o", "tab:blue", 7, "white", 2
        legend = f"stable, mean waiting > {WAITING_MAX_MIN} min"
    else:                                         # filled circle
        marker, color, size, face, layer = "o", "tab:blue", 6, "tab:blue", 2
        legend = f"stable, mean waiting <= {WAITING_MAX_MIN} min"
    if not in_legend:
        legend = "_nolegend_"                     # matplotlib leaves labels starting with "_" out
    ax.errorbar(x, y, xerr=xerr, yerr=yerr, fmt=marker, color=color, markersize=size,
                markerfacecolor=face, ecolor=color, capsize=3, label=legend, zorder=layer)
    if label is not None:
        ax.annotate(label, (x, y), textcoords="offset points", xytext=(6, 6), fontsize=8)


def unique_legend(fig, axes, ncol):
    """One legend below the panels (outside the data), each label once."""
    seen = {}
    for ax in axes:
        handles, labels = ax.get_legend_handles_labels()
        for h, l in zip(handles, labels):
            if l not in seen:
                seen[l] = h
    if ncol is None:
        ncol = len(seen)
    fig.legend(list(seen.values()), list(seen.keys()), loc="lower center",
               ncol=ncol, frameon=False, bbox_to_anchor=(0.5, 0.04))


def excluded_text(settings, studies):
    """Note listing the unstable settings of these studies."""
    names = []
    for s in settings:
        if s["study"] in studies and s["status"] != "stable":
            names.append(f"{short_label(s)} min ({s['status']})")
    if len(names) == 0:
        return "Excluded as unstable: none"
    return "Excluded as unstable: " + ", ".join(names)


def save(fig, name):
    """Save a figure in results/figures and return its path."""
    path = os.path.join(FIGURES, name)
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def figure_tradeoff_old(settings, summary, choice):
    """Old policy: access time vs P(overtime) per type, one point per stable setting."""
    fig, axes = plt.subplots(1, 2, figsize=(11, 5.5))
    for ax, (study, ptype) in zip(axes, (("old_type1", 1), ("old_type2", 2))):
        for s in settings:
            if s["study"] != study or s["status"] != "stable":
                continue
            name = s["setting"]
            x = value(summary, name, "type", str(ptype), "mean_access_days", "mean")
            xerr = value(summary, name, "type", str(ptype), "mean_access_days", "half_width")
            y = value(summary, name, "machine", str(ptype), "p_overtime_gt_30min", "mean")
            yerr = value(summary, name, "machine", str(ptype), "p_overtime_gt_30min", "half_width")
            errorbar_point(ax, x, y, xerr, yerr, point_style(s, summary, choice), f"{short_label(s)} min", True)
        ax.axhline(OVERTIME_MAX, color="grey", linestyle="--", linewidth=1,
                   label=f"limit P(overtime > 30 min) = {OVERTIME_MAX:.0%}")
        ax.set_title(f"Old policy, type {ptype} (machine {ptype})")
        ax.set_xlabel(f"mean access time type {ptype} (working days)")
        ax.set_ylabel(f"P(overtime > 30 min) on machine {ptype}")
        ax.grid(alpha=0.3)
    fig.suptitle(f"Study 2: slot length trade-off, old policy ({len(SEEDS)} replications, 95% CI)")
    unique_legend(fig, axes, None)
    fig.text(0.5, 0.01, excluded_text(settings, ("old_type1", "old_type2")), ha="center", fontsize=9)
    fig.tight_layout(rect=(0, 0.11, 1, 1))        # room below for the legend and the note
    return save(fig, "study2_tradeoff_old.png")


def figure_tradeoff_new(settings, summary, choice):
    """New policy: access time (all patients) vs the worse machine's P(overtime).

    Crowded points near the lowest access time are repeated in a zoomed inset, each with its
    own label in a column; the zoom area is computed from the data.
    """
    fig, ax = plt.subplots(figsize=(10, 7.5))
    points = []                                   # (setting, x, y, xerr, yerr, style)
    for s in settings:
        if s["study"] != "new" or s["status"] != "stable":
            continue
        name = s["setting"]
        x = value(summary, name, "all", "all", "mean_access_days", "mean")
        xerr = value(summary, name, "all", "all", "mean_access_days", "half_width")
        p1 = value(summary, name, "machine", "1", "p_overtime_gt_30min", "mean")
        p2 = value(summary, name, "machine", "2", "p_overtime_gt_30min", "mean")
        if p1 >= p2:
            worst_machine = "1"
        else:
            worst_machine = "2"
        y = max(p1, p2)
        yerr = value(summary, name, "machine", worst_machine, "p_overtime_gt_30min", "half_width")
        points.append((s, x, y, xerr, yerr, point_style(s, summary, choice)))

    xs = []
    ys = []
    for point in points:
        xs.append(point[1])
        ys.append(point[2])
    highest = max(ys + [OVERTIME_MAX])            # top of the data and the limit line
    x_limit = min(xs) + INSET_X_SHARE * (max(xs) - min(xs))
    y_limit = INSET_Y_SHARE * highest
    crowded = []
    crowded_names = []
    for point in points:
        if point[1] <= x_limit and point[2] <= y_limit:
            crowded.append(point)
            crowded_names.append(point[0]["setting"])
    use_inset = len(crowded) >= INSET_MIN_POINTS

    for s, x, y, xerr, yerr, style in points:
        if use_inset and s["setting"] in crowded_names:
            label = None                          # labelled in the inset instead
        else:
            label = short_label(s)
        errorbar_point(ax, x, y, xerr, yerr, style, label, True)
    ax.axhline(OVERTIME_MAX, color="grey", linestyle="--", linewidth=1,
               label=f"limit P(overtime > 30 min) = {OVERTIME_MAX:.0%}")
    ax.set_ylim(-0.005, highest * Y_HEADROOM)

    if use_inset:
        inset = ax.inset_axes(INSET_POSITION)
        cx = []
        cy = []
        for s, x, y, xerr, yerr, style in crowded:
            errorbar_point(inset, x, y, xerr, yerr, style, None, False)
            cx.append(x)
            cy.append(y)
        x_pad = 0.1 * (max(cx) - min(cx)) + 0.001     # small margin around the crowded points
        y_pad = 0.1 * (max(cy) - min(cy)) + 0.001
        width = max(cx) - min(cx) + 2 * x_pad
        inset.set_xlim(min(cx) - x_pad, max(cx) + x_pad + 0.55 * width)   # extra room right for the labels
        inset.set_ylim(min(cy) - y_pad, max(cy) + y_pad)
        inset.tick_params(labelsize=7)
        inset.grid(alpha=0.3)
        inset.set_title("zoom: crowded area", fontsize=8)

        ordered = sorted(crowded, key=point_height)   # by height, so the leader lines hardly cross
        n = len(ordered)
        for i in range(n):
            s, x, y = ordered[i][0], ordered[i][1], ordered[i][2]
            label_height = 0.05 + 0.90 * i / (n - 1)  # evenly spaced, in inset fractions
            inset.annotate(short_label(s), xy=(x, y), xytext=(0.80, label_height), textcoords="axes fraction",
                           fontsize=7, va="center", arrowprops={"arrowstyle": "-", "color": "grey", "linewidth": 0.5})
        ax.indicate_inset_zoom(inset, edgecolor="grey")

    ax.set_title(f"Study 2: slot length trade-off, new policy ({len(SEEDS)} replications, 95% CI)\n"
                 "labels: type 1 / type 2 slot length in minutes")
    ax.set_xlabel("mean access time, all patients (working days)")
    ax.set_ylabel("max over machines of P(overtime > 30 min)")
    ax.grid(alpha=0.3)
    unique_legend(fig, [ax], 2)                   # two columns: four long entries
    note = excluded_text(settings, ("new",)).replace(" min", "")
    fig.text(0.5, 0.01, note, ha="center", fontsize=8, wrap=True)
    fig.tight_layout(rect=(0, 0.15, 1, 1))
    return save(fig, "study2_tradeoff_new.png")


def point_height(point):
    """Sort key: the y value of a (setting, x, y, xerr, yerr, style) point."""
    return point[2]


def figure_waiting(settings, summary):
    """Old policy: mean waiting time (minutes) per type against slot length."""
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.8))
    for ax, (study, ptype) in zip(axes, (("old_type1", 1), ("old_type2", 2))):
        slots = []
        waits_min = []
        errors_min = []
        for s in settings:
            if s["study"] != study or s["status"] != "stable":
                continue
            slots.append(s[f"slot{ptype}_min"])
            waits_min.append(60 * value(summary, s["setting"], "type", str(ptype), "mean_waiting_hours", "mean"))
            half_width = value(summary, s["setting"], "type", str(ptype), "mean_waiting_hours", "half_width")
            if math.isnan(half_width):
                errors_min.append(0)
            else:
                errors_min.append(60 * half_width)
        ax.errorbar(slots, waits_min, yerr=errors_min, fmt="o-", capsize=3, label="mean waiting (95% CI)")
        ax.axhline(WAITING_MAX_MIN, color="grey", linestyle="--", linewidth=1,
                   label=f"waiting limit = {WAITING_MAX_MIN} min")
        ax.set_title(f"Old policy, type {ptype}")
        ax.set_xlabel(f"type {ptype} slot length (minutes)")
        ax.set_ylabel("mean waiting on the day (minutes)")
        ax.set_xticks(slots)
        ax.grid(alpha=0.3)
    fig.suptitle("Study 2: waiting time after the slot start, old policy (stable settings)")
    unique_legend(fig, axes, None)
    fig.text(0.5, 0.01, excluded_text(settings, ("old_type1", "old_type2")), ha="center", fontsize=9)
    fig.tight_layout(rect=(0, 0.12, 1, 1))
    return save(fig, "study2_waiting.png")


# ======================= printing =======================

def print_tables(settings, summary):
    """Compact table per policy: status, access time, P(overtime), waiting in minutes."""
    for policy in ("old", "new"):
        rows = []
        for s in settings:
            if s["policy"] != policy:
                continue
            name = s["setting"]
            if policy == "new":
                label = short_label(s)                                          # e.g. "25/40"
            else:
                label = s["study"].replace("old_", "") + " " + short_label(s)   # e.g. "type1 25"
            if meets_rule(s, summary):
                meets = "yes"
            else:
                meets = "no"
            rows.append({
                "setting": label,
                "status": s["status"],
                "drift": s["drift"],
                "access_t1": value(summary, name, "type", "1", "mean_access_days", "mean"),
                "access_t2": value(summary, name, "type", "2", "mean_access_days", "mean"),
                "P(ot)_m1": value(summary, name, "machine", "1", "p_overtime_gt_30min", "mean"),
                "P(ot)_m2": value(summary, name, "machine", "2", "p_overtime_gt_30min", "mean"),
                "wait_t1_min": 60 * value(summary, name, "type", "1", "mean_waiting_hours", "mean"),
                "wait_t2_min": 60 * value(summary, name, "type", "2", "mean_waiting_hours", "mean"),
                "meets rule": meets,
            })
        print(f"\n--- {policy} policy (means over {len(SEEDS)} replications) ---")
        with pd.option_context("display.float_format", "{:.3f}".format, "display.width", 140):
            print(pd.DataFrame(rows).to_string(index=False))


# ======================= main =======================

def main():
    """Capacity check, (optionally) simulate, then stability check, summary, decision and figures."""
    started = time.perf_counter()
    analyse_only = "--analyse-only" in sys.argv

    p, samples = inputs.load(PARAMS_CSV, SAMPLES_CSV)
    params = inputs.central(p)
    calls1_per_day = params["lam1"] * HOURS_PER_DAY       # Poisson rate x 9 hours
    calls2_per_day = HOURS_PER_DAY / params["mean_ia2"]   # 9 hours / mean time between calls
    print(f"mean calls per day: type 1 = {calls1_per_day:.3f}, type 2 = {calls2_per_day:.3f}")

    settings = build_settings()
    for s in settings:
        s["capacity_unstable"] = is_unstable(s, calls1_per_day, calls2_per_day)

    if analyse_only:
        print("analyse only: using saved results")
    else:
        print(f"simulating ({len(SEEDS)} seeds, H = {HORIZON_DAYS}, warm-up {WARMUP_DAYS}):")
        run_simulations(settings, params, samples)

    kpis = pd.read_csv(KPI_PATH)                  # always analyse from the CSV, so both paths are identical
    drift = pd.read_csv(DRIFT_PATH)
    kpis["group"] = kpis["group"].astype(str)     # "all", "1", "2" as text, matching INDICATORS

    set_status(settings, drift)
    summary = build_summary(settings, kpis)
    summary.to_csv(SUMMARY_PATH, index=False)

    choice, tied = choose(settings, summary, kpis)
    print_tables(settings, summary)

    print("\n--- chosen slot lengths ---")
    choice_rows = []
    descriptions = {"old_type1": "old policy, type 1", "old_type2": "old policy, type 2",
                    "new": "new policy, both types"}
    for study in ("old_type1", "old_type2", "new"):
        s = choice[study]
        if s is None:                             # nothing met the rule: say so, choose nothing
            print(f"{descriptions[study]}: NO setting meets the decision rule")
            choice_rows.append({"study": study, "setting": None, "slot1_min": None, "slot2_min": None,
                                "note": "no setting meets the decision rule"})
            continue
        if study == "old_type1":
            text = f"type 1 slot = {s['slot1_min']} min"
        elif study == "old_type2":
            text = f"type 2 slot = {s['slot2_min']} min"
        else:
            text = f"type 1 slot = {s['slot1_min']} min, type 2 slot = {s['slot2_min']} min"
        print(f"{descriptions[study]}: {text}")
        choice_rows.append({"study": study, "setting": s["setting"], "slot1_min": s["slot1_min"],
                            "slot2_min": s["slot2_min"], "note": ""})
    tied_labels = []
    for s in tied:
        tied_labels.append(short_label(s))
    print(f"new policy: tied on mean access (95% CI of the difference contains 0): {', '.join(tied_labels)}; "
          f"tie broken on lowest mean waiting, then lowest P(overtime)")
    pd.DataFrame(choice_rows).to_csv(CHOICE_PATH, index=False)   # read by run_all.py's slot check

    os.makedirs(FIGURES, exist_ok=True)
    print("\nfigures:")
    print("  " + figure_tradeoff_old(settings, summary, choice))
    print("  " + figure_tradeoff_new(settings, summary, choice))
    print("  " + figure_waiting(settings, summary))
    print(f"tables: {SUMMARY_PATH}\n        {CHOICE_PATH}")

    elapsed = time.perf_counter() - started
    print(f"\ntotal run time: {elapsed:.1f} s ({elapsed / 60:.1f} min)")


if __name__ == "__main__":
    main()
