# writes the two CSV files the simulation reads

#   partI_inputs.csv        one row per bootstrap replicate
#                           replicate 0 = point estimates, 1..B = bootstrap replicates
#                           columns: replicate, lam1, mu1, sd1, mean_ia2, mean_dur2
#   partI_type2_samples.csv the observed Type 2 data used for resampling
#                           columns: kind ("interarrival" / "duration"), value

# All values in hours, on the working-time clock (9-hour days 8:00-17:00,
# nights and weekends skipped).
#
# Bootstrap design:
#   Type 1: parametric bootstrap. The distributions are known (normal durations,
#           exponential inter-arrival times), so each replicate simulates a new data
#           set of the same size from the fitted model and re-estimates lam1, mu1, sd1.
#   Type 2: non-parametric bootstrap. The distributions are unknown, so each replicate
#           resamples the observed inter-arrival times and durations with replacement
#           and recomputes the means.
#
# Needs comp_research_skills_type1_parametric.R in the same folder 

source(file.path(getwd(), "comp_research_skills_type1_parametric.R"))

n_boot    <- 1000   # number of bootstrap replicates (B)
boot_seed <- 2026   # fixed seed 

scans <- read.csv(data_path, stringsAsFactors = FALSE)


# ---- Type 2 data on the same working-time clock ----

prepare_type2 <- function(scans, day_start = opening_hour, hours_per_day = hours_open) {
  scans$Date   <- as.Date(scans$Date)
  working_days <- sort(unique(scans$Date))
  
  t2 <- scans[scans$PatientType == "Type 2", ]
  t2 <- t2[order(t2$Date, t2$Time), ]
  
  day_index <- match(t2$Date, working_days)
  clock     <- (day_index - 1) * hours_per_day + (t2$Time - day_start)
  
  list(durations = t2$Duration, interarrival = diff(clock))
}


# ---- Point estimates (replicate 0) -----

d1 <- prepare_type1(scans)
d2 <- prepare_type2(scans)

p1 <- estimate_parameters(d1$durations, d1$interarrival)   # mu, sigma, lambda

point <- data.frame(
  replicate = 0,
  lam1      = p1[["lambda"]],
  mu1       = p1[["mu"]],
  sd1       = p1[["sigma"]],
  mean_ia2  = mean(d2$interarrival),
  mean_dur2 = mean(d2$durations)
)


# ---- Bootstrap replicates (1..B) ----

set.seed(boot_seed)
n1_dur <- length(d1$durations)
n1_ia  <- length(d1$interarrival)

boot <- t(replicate(n_boot, {
  # Type 1: simulate from the fitted model, re-estimate
  sim_dur <- rnorm(n1_dur, mean = p1[["mu"]], sd = p1[["sigma"]])
  sim_ia  <- rexp(n1_ia, rate = p1[["lambda"]])
  pb      <- estimate_parameters(sim_dur, sim_ia)
  
  # Type 2: resample the observed values with replacement
  ia2  <- sample(d2$interarrival, replace = TRUE)
  dur2 <- sample(d2$durations,    replace = TRUE)
  
  c(lam1 = pb[["lambda"]], mu1 = pb[["mu"]], sd1 = pb[["sigma"]],
    mean_ia2 = mean(ia2), mean_dur2 = mean(dur2))
}))

inputs <- rbind(point, data.frame(replicate = seq_len(n_boot), boot))


# ---- Type 2 samples file ----

type2_samples <- rbind(
  data.frame(kind = "interarrival", value = d2$interarrival),
  data.frame(kind = "duration",     value = d2$durations)
)


# ---- Write ----

out_dir <- file.path(project_root, "output")
dir.create(out_dir, recursive = TRUE, showWarnings = FALSE)
write.csv(inputs,        file.path(out_dir, "partI_inputs.csv"),        row.names = FALSE, quote = FALSE)
write.csv(type2_samples, file.path(out_dir, "partI_type2_samples.csv"), row.names = FALSE, quote = FALSE)

cat("Written to", out_dir, "\n\n")
cat("Replicate 0 (point estimates):\n"); print(point, digits = 6, row.names = FALSE, quote = FALSE)
cat("\nBootstrap 95% percentile intervals:\n")
print(apply(inputs[-1, -1], 2, quantile, probs = c(0.025, 0.975)), digits = 4)
cat("\nType 2 samples:", sum(type2_samples$kind == "interarrival"), "inter-arrival times,",
    sum(type2_samples$kind == "duration"), "durations\n")