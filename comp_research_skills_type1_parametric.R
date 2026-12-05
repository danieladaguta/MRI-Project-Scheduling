# Computational Research Skills - MRI scheduling case

# Part 1 - Statistical analysis: Type 1 patients (parametric)

# Model (from case description):
#   - Scan duration            ~ Normal(mu, sigma^2)
#   - Inter-arrival time (hrs) ~ Exponential(lambda)  <=> calls per day ~ Poisson(9 * lambda)

#   1. Prepares the Type 1 data (durations, inter-arrival times, daily counts)
#   2. Checks the distributional assumptions (plots + tests)
#   3. Estimates mu, sigma, lambda by maximum likelihood, with exact confidence intervals
#   4. Translates the parameters into quantities the hospital can interpret


# File locations are relative to the project root (the folder of the Git repo), so the
# script works on every group member's computer, wherever they cloned the repo.
# The 'here' package finds that root automatically (it looks for the .Rproj or .git
# folder). Without 'here', open the project in RStudio (the .Rproj file) or setwd()
# to the repo folder, and the same relative paths work.
project_root <- if (requireNamespace("here", quietly = TRUE)) here::here() else getwd()

data_path <- file.path(project_root, "ScanRecords.csv")
output_dir <- file.path(project_root, "output", "type1")

opening_hour       <- 8                  # calls can be made from 8:00 ...
hours_open         <- 9                  # ... until 17:00, so 9 working hours per day
slot_quantiles     <- c(0.80, 0.90, 0.95, 0.99)  # candidate slots: the length that 80/90/95/99% of scans fit into
alpha_level        <- 0.05               # 95% confidence intervals

# --- 1. Data preparation ----

# Returns a list with the three series we need for Type 1
   # durations: scan durations in hours
   # interarrival: time between consecutive calls in hours, counting working hours only
   # counts: number of type 1 calls on each working day (days without calls count as 0)
prepare_type1 <- function(scans, day_start = opening_hour, hours_per_day = hours_open) {
  scans$Date <- as.Date(scans$Date)
  
  # Working days = every date that appears in the data set (both patient types), so that a day without
  # any Type 1 call is still counted
  working_days <- sort(unique(scans$Date))
  
  t1 <- scans[scans$PatientType == "Type 1",]
  t1 <- t1[order(t1$Date, t1$Time),]
  
  # Continuous "working-hours clock": time outside 8:00-17:00 does not exists
  # Example: 16:45 on day 1 -> 8.75, 8:15 on day 2 -> 9.25, difference 0.5 hours.
  day_index <- match(t1$Date, working_days)
  clock <- (day_index - 1) * hours_per_day + (t1$Time - day_start)
  
  counts <- table(factor(t1$Date, levels = working_days))
  
  list(
    durations = t1$Duration,
    interarrival = diff(clock),
    counts = as.vector(counts),
    n_days = length(working_days)
  )
}


# ---- 2. Parameter estimation ----

# Maximum likelihood estimates of the three model parameters.
# the exact MLE of sigma divides by n; we use sd() (divides by n-1), the
# unbiased version of the variance. With n = 356 the difference is negligible
estimate_parameters <- function(durations, interarrival) {
  c(mu     = mean(durations),
    sigma  = sd(durations),
    lambda = 1/mean(interarrival))
}


# Exact (finite-sample) confidence intervals under the assumed model.
# Useful benchmark for the bootstrap intervals
#   mu     : t-interval
#   sigma  : chi-square interval for the variance
#   lambda : 2 * lambda * sum(X) ~ chi-square(2m) for m exponential inter-arrival times
exact_intervals <- function(durations, interarrival, alpha = alpha_level) {
  n <- length(durations)
  m <- length(interarrival)
  mu <- mean(durations)
  s <- sd(durations)
  total <- sum(interarrival)
  
  ci_mu     <- mu + qt(c(alpha / 2, 1 - alpha / 2), df = n - 1) * s / sqrt(n)
  ci_sigma  <- sqrt((n - 1) * s^2 / qchisq(c(1 - alpha / 2, alpha / 2), df = n - 1))
  ci_lambda <- qchisq(c(alpha / 2, 1 - alpha / 2), df = 2 * m) / (2 * total)
  
  data.frame(
    parameter = c("mu (hours)", "sigma (hours)", "lambda (calls per hour)"),
    estimate = c(mu, s, 1/mean(interarrival)),
    lower = c(ci_mu[1], ci_sigma[1], ci_lambda[1]),
    upper = c(ci_mu[2], ci_sigma[2], ci_lambda[2])
  )
}

# ---- 3. Quantities the hospital can interpret ----

#   - Candidate slot lengths are quantiles of the scan duration: with the q90 slot,
#     90% of scans finish within their slot (so P(scan runs over) = 10% by construction).
#   - For each slot length: how many slots fit in one working day, and the probability
#     that more Type 1 patients call on a day than there are slots (Poisson).
estimate_type1 <- function(durations, interarrival,
                           quantiles     = slot_quantiles,
                           hours_per_day = hours_open) {
  p <- estimate_parameters(durations, interarrival)
  mu     <- p[["mu"]]
  sigma  <- p[["sigma"]]
  lambda <- p[["lambda"]]
  per_day <- lambda * hours_per_day
  
  slot_min        <- 60 * qnorm(quantiles, mu, sigma)
  slots_per_day   <- floor(hours_per_day * 60 / slot_min)
  p_over_capacity <- 1 - ppois(slots_per_day, per_day)   # P(N > number of slots)
  
  tag <- paste0("q", 100 * quantiles)
  names(slot_min)        <- paste0("slot_", tag, "_min")
  names(slots_per_day)   <- paste0("slots_per_day_", tag)
  names(p_over_capacity) <- paste0("p_calls_exceed_slots_", tag)
  
  c(
    mean_duration_min     = 60 * mu,
    sd_duration_min       = 60 * sigma,
    slot_min,
    slots_per_day,
    p_over_capacity,
    calls_per_hour        = lambda,
    mean_interarrival_min = 60 / lambda,
    expected_per_day      = per_day
  )
}

# ---- 4. Assumption checks ----

check_assumptions <- function(d) {
  lambda <- 1 / mean(d$interarrival)
  
  # Normality of durations
  shapiro <- shapiro.test(d$durations)
  
  # Exponential inter-arrival times. Times are recorded to 0.01 hour, so there are
  # ties and ks.test() warns; we suppress that. Because lambda is estimated from the
  # same data, the KS p-value is conservative (Lilliefors issue) - mention in report.
  ks <- suppressWarnings(ks.test(d$interarrival, "pexp", rate = lambda))
  
  # Poisson daily counts: variance should be close to the mean.
  # Dispersion test: (n - 1) * var / mean - chi-square(n - 1) under Poisson.
  k <- length(d$counts)
  dispersion <- var(d$counts) / mean(d$counts)
  disp_stat <- (k - 1) * dispersion
  disp_p <- 2 * min(pchisq(disp_stat, k - 1), 1 - pchisq(disp_stat, k - 1))
  
  data.frame(
    check = c("Durations normal (Shapiro-Wilk)",
              "Inter-arrivals exponential (Kolmogorov-Smirnov)",
              "Daily counts Poisson (dispersion test)"),
    statistic = c(unname(shapiro$statistic), unname(ks$statistic), disp_stat),
    p_value = c(shapiro$p.value, ks$p.value, disp_p),
    note = c("", "", sprintf("variance / mean = %.2f (Poisson: 1)", dispersion))
  )
}

make_plots <- function (d, out_dir) {
  mu <- mean (d$durations)
  sigma <- sd(d$durations)
  lambda <- 1 / mean(d$interarrival)
  
  png(file.path(out_dir, "type1_diagnostics.png"), width = 1400, height = 900, res = 130)
  op <- par(mfrow = c(2, 3), mar = c(4.5, 4.5, 3, 1))
  
  # Durations: histogram + fitted normal density, and normal QQ-plot
  hist(60 * d$durations, breaks = 25, freq = FALSE, col = "grey85", border = "white",
       main = "Scan duration", xlab = "Minutes")
  curve(dnorm(x, 60 * mu, 60 * sigma), add = TRUE, lwd = 2, col = "steelblue")
  qqnorm(d$durations, main = "Duration: normal QQ-plot", pch = 20, col = "grey40")
  qqline(d$durations, lwd = 2, col = "steelblue")
  
  # Inter-arrival times: histogram + fitted exponential density, and exponential QQ-plot
  hist(60 * d$interarrival, breaks = 25, freq = FALSE, col = "grey85", border = "white",
       main = "Time between calls", xlab = "Minutes (working hours only)")
  curve(dexp(x, rate = lambda / 60), add = TRUE, lwd = 2, col = "steelblue")
  m <- length(d$interarrival)
  plot(qexp(ppoints(m), rate = lambda), sort(d$interarrival), pch = 20, col = "grey40",
       main = "Inter-arrival: exponential QQ-plot",
       xlab = "Theoretical quantiles (hours)", ylab = "Sample quantiles (hours)")
  abline(0, 1, lwd = 2, col = "steelblue")
  
  # Daily counts: observed frequencies vs Poisson probabilities
  per_day <- lambda * hours_open
  rng  <- seq(max(0, min(d$counts) - 3), max(d$counts) + 3)
  obs  <- table(factor(d$counts, levels = rng)) / length(d$counts)
  bp   <- barplot(obs, col = "grey85", border = "white", ylim = c(0, max(obs, dpois(rng, per_day)) * 1.15),
                  main = "Calls per day", xlab = "Number of Type 1 calls", ylab = "Proportion of days")
  points(bp, dpois(rng, per_day), type = "b", pch = 19, lwd = 2, col = "steelblue")
  legend("topright", c("Observed", "Poisson fit"), fill = c("grey85", NA), border = c("white", NA),
         lty = c(NA, 1), pch = c(NA, 19), col = c(NA, "steelblue"), bty = "n")
  
  # Overrun probability as a function of slot length (link to Part 2)
  slot <- seq(20, 45, by = 0.5)
  plot(slot, 1 - pnorm(slot / 60, mu, sigma), type = "l", lwd = 2, col = "steelblue",
       main = "P(scan runs over the slot)", xlab = "Slot length (minutes)", ylab = "Probability")
  abline(h = c(0.10, 0.05), lty = 3, col = "grey50")
  
  par(op)
  dev.off()
}


# ---- 5. Run the analysis ----
if (sys.nframe() == 0) {
  dir.create(output_dir, recursive = TRUE, showWarnings = FALSE)
  
  scans <- read.csv(data_path, stringsAsFactors = FALSE)
  d     <- prepare_type1(scans)
  
  cat("Type 1 data:", length(d$durations), "scans,", d$n_days, "working days,",
      length(d$interarrival), "inter-arrival times\n\n")
  
  checks <- check_assumptions(d)
  cat("Assumption checks\n"); print(checks, digits = 3, row.names = FALSE); cat("\n")
  
  params <- exact_intervals(d$durations, d$interarrival)
  cat("Parameter estimates with exact 95% CIs\n"); print(params, digits = 4, row.names = FALSE); cat("\n")
  
  quantities <- estimate_type1(d$durations, d$interarrival)
  results <- data.frame(quantity = names(quantities), estimate = unname(quantities))
  cat("Hospital quantities (point estimates; CIs come from the bootstrap)\n")
  print(results, digits = 4, row.names = FALSE)
  
  write.csv(checks,  file.path(output_dir, "type1_assumption_checks.csv"), row.names = FALSE)
  write.csv(params,  file.path(output_dir, "type1_parameters.csv"),        row.names = FALSE)
  write.csv(results, file.path(output_dir, "type1_quantities.csv"),        row.names = FALSE)
  saveRDS(d,         file.path(output_dir, "type1_prepared_data.rds"))   # input for the bootstrap
  make_plots(d, output_dir)
  
  cat("\nOutputs written to", output_dir, "\n")
}























































