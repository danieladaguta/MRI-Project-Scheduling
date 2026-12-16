"""Shared settings of the MRI simulation, in one place.

Purpose: every module and study takes its shared numbers and file paths from
here, so one change applies everywhere. Settings used by only one study stay
in that study's script.
Reads: nothing. Writes: nothing. Run: not run directly; imported by the other files.
"""
from pathlib import Path   # file paths that work on Windows and Mac/Linux

# ---- Part I input files: ../output/, written by make_csv_part_files.R (Part I) ----
# relative to this file, so the scripts work from any folder
PARAMS_CSV = Path(__file__).resolve().parent.parent / "output" / "partI_inputs.csv"           # point estimates + bootstrap replicates
SAMPLES_CSV = Path(__file__).resolve().parent.parent / "output" / "partI_type2_samples.csv"   # observed type 2 gaps and durations

# ---- the working day (case description) ----
OPEN_HOUR = 8.0                          # machines open at 08:00
CLOSE_HOUR = 17.0                        # regular hours end at 17:00; later work is overtime
HOURS_PER_DAY = CLOSE_HOUR - OPEN_HOUR   # 9 regular hours per working day
EARLY_ARRIVAL_HOURS = 0.25               # patients arrive 15 minutes before their slot (design decision)

# ---- machines and patient types (case description) ----
MACHINES = [1, 2]                        # two MRI machines
PATIENT_TYPES = [1, 2]                   # type 1 belongs to machine 1, type 2 to machine 2
N_MACHINES = len(MACHINES)               # 2

# ---- run length and precision (study 1) ----
HORIZON_DAYS = 500            # working days per replication (study 1 pilot)
# Warm-up: the first pilot (30/45-min slots) showed type 1 access under the old policy levelling off around
# day 80-90. Rechecked at the final 25/40 slots (study 1): access, overtime and utilisation settle well before 100.
WARMUP_DAYS = 100
# Replications: the first pilot recommended 79 for the target half-width below; at 25/40 the half-width
# is about 0.002 days with 80 seeds, so 80 is more than enough.
SEEDS = list(range(80))
# Studies 3 and 4 evaluate the slots that study 2 chose with SEEDS. Fresh seeds keep that choice from being
# judged on the same random numbers it was selected on (design decision): same number, different seeds.
EVALUATION_SEEDS = list(range(1000, 1080))
TARGET_HALF_WIDTH = 0.02      # wanted 95% CI half-width of the mean access time difference (working days)
CONFIDENCE = 0.95             # confidence level of every interval (design decision)

# ---- Part I input bounds for the sensitivity analysis (design decision) ----
BOUND_LOW_QUANTILE = 0.025    # low value of an input = 2.5% quantile of the bootstrap replicates
BOUND_HIGH_QUANTILE = 0.975   # high value of an input = 97.5% quantile of the bootstrap replicates

# ---- slot lengths (study 2 old-policy choice, shared by both policies in studies 3 and 4) ----
SLOTS_MIN = {1: 25, 2: 40}    # minutes per patient type
SLOTS_HOURS = {}              # the same slot lengths in hours, as the simulation uses them
for ptype in SLOTS_MIN:       # convert every type's slot length
    SLOTS_HOURS[ptype] = SLOTS_MIN[ptype] / 60

# ---- study 2 decision rule and stability check (design decisions) ----
OVERTIME_MAX = 0.10           # P(overtime > 30 min) at most 10% on the relevant machine(s)
WAITING_MAX_MIN = 15          # mean waiting on the day at most 15 minutes per type
DRIFT_MAX = 0.1               # stability: mean drift of access time at most 0.1 working days

# ---- study 3 thresholds for a meaningful improvement (design decisions, fixed before seeing the results) ----
ACCESS_GAIN_MIN_DAYS = 0.5    # mean access time must drop by at least this much (working days) ...
P90_GAIN_MIN_DAYS = 1.0       # ... or the 90th percentile must drop by at least this much
WAITING_INCREASE_MAX_MIN = 5  # mean waiting may rise by at most this many minutes, per type
OVERTIME_INCREASE_MAX = 0.05  # P(overtime > 30 min) may rise by at most 5 percentage points, per machine
