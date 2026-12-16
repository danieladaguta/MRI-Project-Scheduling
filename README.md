# Part II – discrete event simulation of MRI booking

Part II compares two ways of booking MRI scans on the hospital's two machines with a
discrete event simulation:

- **old policy**: each patient type has its own machine (type 1 → machine 1, type 2 → machine 2);
- **new policy**: a patient gets the earliest free slot on either machine.

Calls are generated over many working days, booked one by one into fixed-length slots,
and every machine-day is then executed with the actual scan durations. The studies
compare access time, waiting on the day, overtime and utilisation, with 95% confidence
intervals from paired replications (common random numbers).

## Inputs from Part I

Part II reads the two files that Part I's `make_csv_part_files.R` writes to the
repository's `output/` folder:

- `../output/partI_inputs.csv` – point estimates (replicate 0) and bootstrap replicates of
  `lam1`, `mu1`, `sd1`, `mean_ia2`, `mean_dur2`;
- `../output/partI_type2_samples.csv` – the observed type 2 inter-arrival times and durations.

The paths are set once, in `config.py` (`PARAMS_CSV`, `SAMPLES_CSV`), relative to the code,
so the scripts work from any folder. `inputs.load` checks the expected columns and that
replicate 0 is present.

## How to run (Windows)

```
cd part2
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe -m pytest tests -v
.venv\Scripts\python.exe run_all.py
```

`run_all.py` runs the tests and studies 1–4 in order, stops at the first failure, and
checks that the study 2 slot choice still matches `SLOTS_MIN` in `config.py` before
studies 3 and 4 run. A full run takes about 15–20 minutes. Options: `--from N`,
`--only N`, `--skip-tests`, `--analyse-only` (studies 2–4 reuse their saved CSV files).

All output goes to `results/` (CSV tables, figures and `run_all_log.txt`). It is generated
by the scripts and not committed.

## Modules

- `config.py` – every shared number and the input paths, each with a note on where it comes from.
- `inputs.py` – reads the Part I files and draws inter-arrival times and scan durations.
- `booking.py` – books each call into the earliest allowed slot under the old or new policy.
- `execution.py` – runs one machine for one working day: start and end of each scan, waiting, overtime, idle time, utilisation.
- `simulate.py` – one replication: generate calls, book them, execute every machine-day.
- `kpis.py` – removes the warm-up and computes the indicators of one replication.
- `analysis.py` – combines replications: confidence intervals, paired old/new differences, replications needed, stability drift, Welch moving average.
- `run_all.py` – reruns the whole pipeline.
- `tests/` – pytest tests for every module.

## Studies (`experiments/`)

- `study1_pilot.py` – warm-up (Welch plots of access time, overtime and utilisation) and the number of replications.
- `study2_slots.py` – slot lengths: a grid of type 1 / type 2 slots for both policies, stability checks and the decision rule (P(overtime > 30 min) ≤ 10%, mean waiting ≤ 15 min).
- `study3_compare.py` – main comparison of old vs new at the chosen slots, with a verdict against thresholds fixed before the results, a clearly separated post-hoc analysis and a forest plot.
- `study4_sensitivity.py` – sensitivity to the Part I estimates: 13 scenarios (each input at its 2.5% / 97.5% bootstrap value, a busy and a quiet scenario).

## Authors and tools

Part II: [my name]. Code written with the help of Claude Code; design choices and understanding made and ensured by me.
