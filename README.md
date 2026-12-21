# MRI-Project-Scheduling

Computational Research Skills case: booking MRI scans for two patient types on two machines.

## Part I – statistical analysis (R)
- `comp_research_skills_type1_parametric.R` – type 1 patients: normal scan durations, Poisson calls.
- `type1_figures.R` – Type 1 figures and bootstrap intervals (run after make_csv_part_files.R)
- `comp_research_skills_type2_nonparametric.Rmd` – type 2 patients: descriptive and bootstrap analysis.
- `make_csv_part_files.R` – writes `output/partI_inputs.csv` and `output/partI_type2_samples.csv` for Part II.
- Data: `ScanRecords.csv`. Results and figures: `output/`.

## Part II – discrete event simulation (Python)
`part2/` simulates the old and new booking policy and compares them; see `part2/README.md`.

## Order to run
1. Part I: run the R scripts from the repository root (at least `make_csv_part_files.R`).
2. Part II: `cd part2`, set up `.venv` as in `part2/README.md`, then `.venv\Scripts\python.exe run_all.py`.
