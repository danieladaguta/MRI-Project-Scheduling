"""Rerun the whole Part II pipeline, in order, stopping at the first failure.

Purpose: one command that reproduces every result. The steps:
  inputs   show which Part I files are used (path, last modified, short MD5 hash)
  tests    the test suite
  study 1  warm-up and replications (experiments/study1_pilot.py)
  study 2  slot lengths (experiments/study2_slots.py)
  check    does the study 2 old-policy slot choice still match config.SLOTS_MIN?
           If not, stop, so studies 3 and 4 never run with outdated slots.
  study 3  main comparison (experiments/study3_compare.py)
  study 4  input sensitivity (experiments/study4_sensitivity.py)
Every study runs as a separate process, so each starts clean.
Reads: the Part I files (config.py) and, for the check, results/study2_choice.csv.
Writes: everything the studies write, plus results/run_all_log.txt (a copy of all printed output).
Run (from the project folder):
  python run_all.py                      everything
  python run_all.py --from 3             tests, check, studies 3 and 4
  python run_all.py --only 2             tests and study 2
  python run_all.py --analyse-only       studies 2-4 reuse their saved CSV files
"""
import argparse    # command-line options
import datetime    # timestamps in the log
import hashlib     # MD5 hash of the input files
import os          # paths and file times
import subprocess  # run every step as a separate process
import sys         # the current Python interpreter
import time        # time each step

import pandas as pd  # to read results/study2_choice.csv

import config

ROOT = os.path.dirname(os.path.abspath(__file__))
LOG_PATH = os.path.join(ROOT, "results", "run_all_log.txt")
CHOICE_PATH = os.path.join(ROOT, "results", "study2_choice.csv")     # written by study 2
INPUT_FILES = [config.PARAMS_CSV, config.SAMPLES_CSV]

STEPS = ["inputs", "tests", "study 1", "study 2", "check", "study 3", "study 4"]   # in running order

STUDIES = {   # study number -> (description, script)
    1: ("warm-up and replications", "experiments/study1_pilot.py"),
    2: ("slot lengths", "experiments/study2_slots.py"),
    3: ("main comparison", "experiments/study3_compare.py"),
    4: ("input sensitivity", "experiments/study4_sensitivity.py"),
}

REMINDER = ("After new Part I inputs: check the study 1 Welch plots (results/figures/study1_welch_type1.png) "
            "and update WARMUP_DAYS / SEEDS in config.py if needed, then rerun from study 2.")

log_file = None  # the open log file; set in main(), used by say()


# ======================= printing and logging =======================

def say(text=""):
    """Print one line and write it to the log file as well."""
    print(text, flush=True)          # flush: show it now, not after the studies' own output
    if log_file is not None:
        log_file.write(text + "\n")
        log_file.flush()             # so the log is complete even if the run crashes


def header(title):
    """Print a clear header before a step."""
    say()
    say("=" * 78)
    say(title)
    say("=" * 78)


# ======================= the steps =======================

def run_process(args):
    """Run a command (list of arguments) in a separate process, showing and logging its output.

    Output: True if the command succeeded (exit code 0).
    """
    env = dict(os.environ)
    env["PYTHONUNBUFFERED"] = "1"          # the child prints each line at once, so progress is visible
    env["PYTHONIOENCODING"] = "utf-8"      # the same encoding we read with below
    process = subprocess.Popen(args, cwd=ROOT, env=env,
                               stdout=subprocess.PIPE, stderr=subprocess.STDOUT,   # errors go into the log too
                               text=True, encoding="utf-8", errors="replace")
    for line in process.stdout:
        say(line.rstrip("\n"))
    exit_code = process.wait()
    return exit_code == 0


def show_inputs():
    """Print path, last-modified time and short MD5 hash of both Part I files, so the log shows which inputs were used."""
    header("inputs: Part I input files")
    for path in INPUT_FILES:
        with open(path, "rb") as f:
            digest = hashlib.md5(f.read()).hexdigest()[:8]    # 8 characters are enough to tell files apart
        modified = datetime.datetime.fromtimestamp(os.path.getmtime(path))
        say(f"  {path}")
        say(f"    last modified {modified:%Y-%m-%d %H:%M:%S}, md5 {digest}")
    return True


def run_tests():
    """Run the test suite; True if all tests pass."""
    header("tests: python -m pytest tests -q")
    return run_process([sys.executable, "-m", "pytest", "tests", "-q"])


def run_study(number, analyse_only):
    """Run study number (1-4) as a separate process; analyse_only passes --analyse-only to studies 2-4."""
    description, script = STUDIES[number]
    args = [sys.executable, script]                # the same Python (and so the same venv) as run_all.py
    if analyse_only and number >= 2:
        args.append("--analyse-only")
    header(f"study {number}: {description} ({' '.join(args[1:])})")
    if analyse_only and number == 1:
        say("note: study 1 always simulates (it has no --analyse-only option)")
    return run_process(args)


def check_slots():
    """Compare the study 2 old-policy slot choice with config.SLOTS_MIN; False (stop) if they differ or study 2 never ran."""
    header("check: study 2 slot choice vs config.SLOTS_MIN")
    if not os.path.exists(CHOICE_PATH):            # e.g. a fresh download: study 2 has not run yet
        say(f"  Study 2 has not been run yet: {CHOICE_PATH} does not exist.")
        say("  Run study 2 first, for example:  python run_all.py --from 2")
        say("  Stopping here, so studies 3 and 4 are not run without a checked slot choice.")
        return False
    choice = pd.read_csv(CHOICE_PATH)
    chosen = {}                                    # patient type -> chosen slot in minutes, None if nothing qualified
    for ptype in config.PATIENT_TYPES:
        row = choice[choice["study"] == f"old_type{ptype}"].iloc[0]
        value = row[f"slot{ptype}_min"]
        if pd.isna(value):
            chosen[ptype] = None
        else:
            chosen[ptype] = int(value)
    say(f"  study 2 old-policy choice: type 1 = {chosen[1]} min, type 2 = {chosen[2]} min")
    say(f"  config.SLOTS_MIN:          type 1 = {config.SLOTS_MIN[1]} min, type 2 = {config.SLOTS_MIN[2]} min")
    if chosen[1] == config.SLOTS_MIN[1] and chosen[2] == config.SLOTS_MIN[2]:
        say("  OK: the slot choice is unchanged")
        return True
    say("  WARNING: the slot choice changed with these inputs.")
    say(f"  Update SLOTS_MIN in config.py (e.g. {{1: {chosen[1]}, 2: {chosen[2]}}}) and rerun studies 3 and 4:")
    say("      python run_all.py --from 3")
    say("  Stopping here, so studies 3 and 4 are not run with outdated slots.")
    return False


# ======================= which steps to run =======================

def is_selected(step, options, studies):
    """True if this step (a name from STEPS) should run with these options and selected study numbers."""
    if step == "inputs":
        return True
    if step == "tests":
        return not options.skip_tests
    if step == "check":                      # the check only matters when study 3 or 4 will run
        return 3 in studies or 4 in studies
    number = int(step.split()[1])            # "study 3" -> 3
    return number in studies


def run_step(step, options):
    """Run one step (a name from STEPS); True if it succeeded."""
    if step == "inputs":
        return show_inputs()
    if step == "tests":
        return run_tests()
    if step == "check":
        return check_slots()
    number = int(step.split()[1])            # "study 3" -> 3
    return run_study(number, options.analyse_only)


# ======================= main =======================

def main():
    """Read the options, run the selected steps in order, stop at the first failure, print a summary."""
    global log_file

    parser = argparse.ArgumentParser(description="Rerun the Part II pipeline.")
    which = parser.add_mutually_exclusive_group()    # --from and --only cannot be combined
    which.add_argument("--from", dest="start", type=int, choices=[1, 2, 3, 4], default=1,
                       help="start at study N (earlier studies are skipped; tests still run)")
    which.add_argument("--only", type=int, choices=[1, 2, 3, 4], help="run only study N")
    parser.add_argument("--skip-tests", action="store_true", help="skip the test suite")
    parser.add_argument("--analyse-only", action="store_true",
                        help="pass --analyse-only to studies 2, 3 and 4")
    options = parser.parse_args()

    if options.only is not None:
        studies = [options.only]
    else:
        studies = list(range(options.start, 5))      # from N up to and including study 4

    os.makedirs(os.path.dirname(LOG_PATH), exist_ok=True)
    log_file = open(LOG_PATH, "w", encoding="utf-8")       # a fresh log for every run
    started = time.perf_counter()
    say(f"run_all.py started {datetime.datetime.now():%Y-%m-%d %H:%M:%S}")
    arguments = " ".join(sys.argv[1:])
    if arguments == "":
        arguments = "(none)"
    say(f"options: {arguments}; studies selected: {studies}")

    summary = []                                     # (step, status, seconds)
    failed = False
    for step in STEPS:
        if failed or not is_selected(step, options, studies):   # after a failure every later step is skipped
            summary.append((step, "skipped", 0.0))
            continue
        t0 = time.perf_counter()
        ok = run_step(step, options)
        seconds = time.perf_counter() - t0
        if ok:
            status = "ok"
        else:
            status = "failed"
            failed = True
        say(f"--> {step}: {status} ({seconds:.1f} s)")
        summary.append((step, status, seconds))

    header("summary")
    say(f"  {'step':<10} {'status':<8} {'time':>10}")
    for step, status, seconds in summary:
        if status == "skipped":
            time_text = "-"
        else:
            time_text = f"{seconds:.1f} s"
        say(f"  {step:<10} {status:<8} {time_text:>10}")
    total = time.perf_counter() - started
    say(f"  total run time: {total:.1f} s ({total / 60:.1f} min)")
    say(f"  log: {LOG_PATH}")
    say()
    say(REMINDER)
    log_file.close()
    if failed:
        sys.exit(1)                                  # a non-zero exit code tells the shell something failed
    sys.exit(0)


if __name__ == "__main__":
    main()
