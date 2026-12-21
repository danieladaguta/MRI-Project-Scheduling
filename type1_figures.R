# Uses the parametric bootstrap replicates of the Type 1 parameters to make:
#   1. type1_slot_tradeoff.png         P(scan runs over) and slots per day
#                                      as a function of the slot length
#   2. type1_bootstrap.png             bootstrap distributions of lambda, mu, sigma
#   3. type1_quantities_bootstrap.csv  hospital quantities with 95% bootstrap intervals
#
# Reads output/partI_inputs.csv

project_root <- if (requireNamespace("here", quietly = TRUE)) here::here() else getwd()
inputs_path  <- file.path(project_root, "output", "partI_inputs.csv")
output_dir   <- file.path(project_root, "output", "type1")
dir.create(output_dir, recursive = TRUE, showWarnings = FALSE)

hours_open     <- 9                          # 9 working hours per day (8:00-17:00)
slot_quantiles <- c(0.80, 0.90, 0.95, 0.99)  # slots that 80/90/95/99% of scans fit into

inputs <- read.csv(inputs_path)
point  <- inputs[inputs$replicate == 0, ]    # point estimates
boot   <- inputs[inputs$replicate >  0, ]    # bootstrap replicates
lam0 <- point$lam1; mu0 <- point$mu1; sd0 <- point$sd1


# ---- Hospital quantities with 95% bootstrap intervals ----

# All quantities for one parameter set (lam in calls per hour, mu and sigma in hours)
quantities <- function(lam, mu, sigma) {
  slot_min        <- 60 * qnorm(slot_quantiles, mu, sigma)        # slot length (minutes)
  slots_per_day   <- floor(hours_open * 60 / slot_min)            # slots that fit in 9 hours
  p_over_capacity <- 1 - ppois(slots_per_day, hours_open * lam)   # P(more calls than slots)
  
  tag <- paste0("q", 100 * slot_quantiles)
  names(slot_min)        <- paste0("slot_", tag, "_min")
  names(slots_per_day)   <- paste0("slots_per_day_", tag)
  names(p_over_capacity) <- paste0("p_calls_exceed_slots_", tag)
  
  c(expected_per_day      = hours_open * lam,
    mean_interarrival_min = 60 / lam,
    mean_duration_min     = 60 * mu,
    sd_duration_min       = 60 * sigma,
    slot_min, slots_per_day, p_over_capacity)
}

estimate   <- quantities(lam0, mu0, sd0)
boot_quant <- t(sapply(seq_len(nrow(boot)), function(i)
  quantities(boot$lam1[i], boot$mu1[i], boot$sd1[i])))
ci <- apply(boot_quant, 2, quantile, probs = c(0.025, 0.975))

quant_table <- data.frame(quantity = names(estimate),
                          estimate = unname(estimate),
                          lower    = unname(ci[1, ]),
                          upper    = unname(ci[2, ]))
write.csv(quant_table, file.path(output_dir, "type1_quantities_bootstrap.csv"), row.names = FALSE)
print(quant_table, digits = 4, row.names = FALSE)


# ---- Figure 1: slot length trade-off (main text part) ----

band_col <- adjustcolor("steelblue", alpha.f = 0.25)
dem_col  <- adjustcolor("firebrick", alpha.f = 0.15)
L        <- seq(20, 45, by = 0.05)                     # slot lengths in minutes

png(file.path(output_dir, "type1_slot_tradeoff.png"), width = 1600, height = 650, res = 150)
op <- par(mfrow = c(1, 2), mar = c(4.5, 4.5, 3, 1))

# (a) P(scan takes longer than the slot), with a 95% bootstrap band
over0  <- 1 - pnorm(L / 60, mu0, sd0)
over_b <- sapply(L, function(l) 1 - pnorm(l / 60, boot$mu1, boot$sd1))   # replicates x slot lengths
band   <- apply(over_b, 2, quantile, probs = c(0.025, 0.975))

plot(L, over0, type = "n", ylim = c(0, 1), xlab = "Slot length (minutes)",
     ylab = "P(scan takes longer than slot)", main = "(a) Probability that a scan runs over")
polygon(c(L, rev(L)), c(band[1, ], rev(band[2, ])), col = band_col, border = NA)
lines(L, over0, lwd = 2, col = "steelblue")

slot_q <- 60 * qnorm(slot_quantiles, mu0, sd0)
lab_x  <- c(31.5, 34.0, 36.5, 39.0)                    # label positions, kept apart
lab_y  <- c(0.46, 0.36, 0.26, 0.16)
segments(slot_q, 1 - slot_quantiles, lab_x, lab_y, col = "grey50")
points(slot_q, 1 - slot_quantiles, pch = 19)
text(lab_x, lab_y, sprintf("%d%% fit: %.1f min", 100 * slot_quantiles, slot_q),
     adj = c(0, -0.3), cex = 0.8)
legend("topright", c("Point estimate", "95% bootstrap band"), bty = "n", cex = 0.85,
       col = c("steelblue", NA), lwd = c(2, NA), fill = c(NA, band_col), border = NA)

# (b) Slots per day versus expected calls per day
slots  <- floor(hours_open * 60 / L)
dem0   <- hours_open * lam0
dem_ci <- quantile(hours_open * boot$lam1, c(0.025, 0.975))
be     <- hours_open * 60 / dem0                       # break-even slot length (minutes)

plot(L, slots, type = "n", ylim = c(10, 25), xlab = "Slot length (minutes)",
     ylab = "Number per day", main = "(b) Daily capacity versus demand")
rect(par("usr")[1], dem_ci[1], par("usr")[2], dem_ci[2], col = dem_col, border = NA)
abline(h = dem0, col = "firebrick", lwd = 2, lty = 2)
lines(L, slots, type = "s", lwd = 2, col = "steelblue")
abline(v = be, lty = 3)
text(be, 10.6, sprintf("break-even: %.1f min", be), pos = 4, cex = 0.8)
legend("topright", bty = "n", cex = 0.85,
       c("Slots per day (9 hours)", sprintf("Expected calls per day (%.1f)", dem0),
         "95% bootstrap interval"),
       col = c("steelblue", "firebrick", NA), lwd = c(2, 2, NA), lty = c(1, 2, NA),
       fill = c(NA, NA, dem_col), border = NA)

par(op)
dev.off()


# ---- Figure 2: bootstrap distributions (appendix) ----
# red = estimate, blue dashed = 95% interval

png(file.path(output_dir, "type1_bootstrap.png"), width = 1600, height = 500, res = 150)
op <- par(mfrow = c(1, 3), mar = c(4.5, 4.5, 2, 1))
labels <- list(lam1 = expression(lambda ~ "(calls per hour)"),
               mu1  = expression(mu ~ "(hours)"),
               sd1  = expression(sigma ~ "(hours)"))
for (col in c("lam1", "mu1", "sd1")) {
  hist(boot[[col]], breaks = 50, main = "", xlab = labels[[col]], col = "grey60", border = NA)
  abline(v = point[[col]], col = "red", lwd = 3)
  abline(v = quantile(boot[[col]], c(0.025, 0.975)), col = "blue", lwd = 2, lty = 2)
}
par(op)
dev.off()

cat("\nFigures and table written to", output_dir, "\n")