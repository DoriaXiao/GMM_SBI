# ==============================================================================
# COMPUTE ECE FOR v4 CLASSIFIERS
# Run from gmm_sbi_revision/ directory
# Requires: rf_classifier_v4.rds, results_v4/all_test_stats_v4.csv
# ==============================================================================

library(randomForest)
library(dplyr)
library(readr)
library(diptest)

set.seed(2026)

rf_model <- readRDS("rf_classifier_v4.rds")

stat_names_v4 <- c(
  paste0("mean_t", 0:4), paste0("var_t", 0:4),
  paste0("skew_t", 0:4), paste0("kurt_t", 0:4),
  paste0("q10_t", 0:4), paste0("q90_t", 0:4),
  "dip_t3", "dip_t4"
)

# --- ECE Function ---
calc_ece <- function(preds, probs, true_k, n_bins = 10) {
  confidences <- apply(probs, 1, max)
  correct <- preds == true_k
  bins <- cut(confidences, breaks = seq(0, 1, length.out = n_bins + 1), include.lowest = TRUE)
  ece <- 0
  for (b in levels(bins)) {
    idx <- which(bins == b)
    if (length(idx) > 0) {
      acc <- mean(correct[idx])
      conf <- mean(confidences[idx])
      ece <- ece + (length(idx) / length(preds)) * abs(acc - conf)
    }
  }
  return(ece)
}

# --- Simulate and compute ECE for key conditions ---
simulate_GMM <- function(n_pers, n_time, K, class_params, sigma = 1.0) {
  pi_vec <- class_params$pi; beta0_vec <- class_params$beta0
  beta1_vec <- class_params$beta1
  beta2_vec <- if (is.null(class_params$beta2)) rep(0, K) else class_params$beta2
  latent_group <- sample(1:K, prob = pi_vec, size = n_pers, replace = TRUE)
  re_int <- rnorm(n_pers, 0, 1.0); re_slp <- rnorm(n_pers, 0, 0.2)
  dat <- data.frame(ID = rep(1:n_pers, each = n_time), time = rep(0:(n_time-1), times = n_pers))
  dat$y <- (beta0_vec[latent_group[dat$ID]] + re_int[dat$ID]) +
    (beta1_vec[latent_group[dat$ID]] + re_slp[dat$ID]) * dat$time +
    (beta2_vec[latent_group[dat$ID]]) * dat$time^2 + rnorm(nrow(dat), 0, sigma)
  return(dat)
}

calc_stats_v4 <- function(df) {
  stats <- df %>% group_by(time) %>%
    summarise(m = mean(y), v = var(y),
      s = { y_c <- y - mean(y); sd_y <- sd(y); if (sd_y < 1e-6) 0 else mean(y_c^3)/sd_y^3 },
      k = { y_c <- y - mean(y); sd_y <- sd(y); if (sd_y < 1e-6) 0 else mean(y_c^4)/sd_y^4 - 3 },
      q10 = quantile(y, 0.10), q90 = quantile(y, 0.90),
      dip = tryCatch(dip.test(y)$statistic, error = function(e) 0), .groups = 'drop')
  as.numeric(c(stats$m, stats$v, stats$s, stats$k, stats$q10, stats$q90, stats$dip[4:5]))
}

conditions <- list(
  "K2_weak" = list(K = 2, params = list(pi = c(0.5, 0.5), beta0 = c(5.0, 5.8),
    beta1 = c(1.0, 1.2), beta2 = c(0, 0.1))),
  "K4_moderate" = list(K = 4, params = list(pi = c(0.25, 0.25, 0.25, 0.25),
    beta0 = c(4.0, 5.8, 7.6, 9.4), beta1 = c(0.7, 1.1, 1.5, 1.9),
    beta2 = c(0, 0.03, 0.07, 0.1)))
)

cat("Computing ECE for v4 classifiers...\n\n")

for (cond_name in names(conditions)) {
  cond <- conditions[[cond_name]]
  n_datasets <- 100
  preds_vec <- integer(n_datasets)
  probs_mat <- matrix(NA, n_datasets, 4)

  for (i in 1:n_datasets) {
    dat <- simulate_GMM(250, 5, cond$K, cond$params, sigma = 1.0)
    stats <- calc_stats_v4(dat)
    stats_mat <- matrix(stats, nrow = 1); colnames(stats_mat) <- stat_names_v4
    preds_vec[i] <- as.integer(as.character(predict(rf_model, stats_mat)))
    probs_mat[i, ] <- as.numeric(predict(rf_model, stats_mat, type = "prob"))
  }

  ece <- calc_ece(preds_vec, probs_mat, cond$K)
  acc <- mean(preds_vec == cond$K)
  cat(sprintf("%s (true K=%d):\n", cond_name, cond$K))
  cat(sprintf("  RF Accuracy: %.0f%%\n", acc * 100))
  cat(sprintf("  RF ECE: %.4f\n\n", ece))
}

cat("Done. Copy these values into Table S3 of main.tex.\n")
