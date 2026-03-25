# ==============================================================================
# DIAGNOSTIC: Which additional summary statistics separate K=3 from K=4?
#
# Strategy: simulate matched K=3 and K=4 datasets, compute candidate features,
# report Cohen's d for each. Only add features with d > 1.5 to the classifier.
#
# RUNTIME: ~5 minutes
# ==============================================================================

library(dplyr)
library(readr)

set.seed(2026)

simulate_GMM <- function(n_pers, n_time, K, class_params, sigma = 1.0) {
  pi_vec   <- class_params$pi
  beta0_vec <- class_params$beta0
  beta1_vec <- class_params$beta1
  beta2_vec <- if (is.null(class_params$beta2)) rep(0, K) else class_params$beta2
  latent_group <- sample(1:K, prob = pi_vec, size = n_pers, replace = TRUE)
  re_int <- rnorm(n_pers, 0, 1.0)
  re_slp <- rnorm(n_pers, 0, 0.2)
  dat <- data.frame(
    ID   = rep(1:n_pers, each = n_time),
    time = rep(0:(n_time - 1), times = n_pers)
  )
  dat$y <- (beta0_vec[latent_group[dat$ID]] + re_int[dat$ID]) +
    (beta1_vec[latent_group[dat$ID]] + re_slp[dat$ID]) * dat$time +
    (beta2_vec[latent_group[dat$ID]]) * dat$time^2 +
    rnorm(nrow(dat), 0, sigma)
  return(dat)
}

# ======================================================================
# Candidate feature functions
# ======================================================================

# 1. Quantile-based: IQR, Q10, Q90, and quantile ratio
calc_quantile_features <- function(df) {
  stats <- df %>%
    group_by(time) %>%
    summarise(
      q10 = quantile(y, 0.10),
      q25 = quantile(y, 0.25),
      q75 = quantile(y, 0.75),
      q90 = quantile(y, 0.90),
      iqr = IQR(y),
      # Tail ratio: how heavy are the tails relative to middle
      tail_ratio = (q90 - q75) / pmax(q75 - q25, 0.01),
      # Quantile asymmetry
      q_asym = ((q90 - q75) - (q25 - q10)) / pmax(q90 - q10, 0.01),
      .groups = 'drop'
    )
  as.numeric(c(stats$iqr, stats$tail_ratio, stats$q_asym,
               stats$q10, stats$q90))
}

# 2. Hartigan's dip test (multimodality)
calc_dip_features <- function(df) {
  stats <- df %>%
    group_by(time) %>%
    summarise(
      dip = tryCatch(diptest::dip.test(y)$statistic, error = function(e) 0),
      .groups = 'drop'
    )
  as.numeric(stats$dip)
}

# 3. Bimodality coefficient: (skew^2 + 1) / kurt_excess
# Higher = more multimodal
calc_bimodality <- function(df) {
  stats <- df %>%
    group_by(time) %>%
    summarise(
      bc = {
        y_c <- y - mean(y)
        sd_y <- sd(y)
        if (sd_y < 1e-6) { 0 } else {
          s <- mean(y_c^3) / sd_y^3
          k <- mean(y_c^4) / sd_y^4
          n <- length(y)
          (s^2 + 1) / k  # bimodality coefficient
        }
      },
      .groups = 'drop'
    )
  as.numeric(stats$bc)
}

# 4. Number of local modes in kernel density
calc_n_modes <- function(df) {
  stats <- df %>%
    group_by(time) %>%
    summarise(
      n_modes = {
        d <- density(y, n = 512)
        # Count sign changes in first derivative
        dy <- diff(d$y)
        signs <- diff(sign(dy))
        sum(signs < 0)  # number of peaks
      },
      .groups = 'drop'
    )
  as.numeric(stats$n_modes)
}

# 5. Temporal features: variance growth rate, correlation structure
calc_temporal_features <- function(df) {
  # Variance at each time
  var_by_t <- df %>%
    group_by(time) %>%
    summarise(v = var(y), .groups = 'drop')
  
  # Rate of variance increase (slope of var over time)
  var_slope <- coef(lm(v ~ time, data = var_by_t))[2]
  
  # Acceleration of variance (quadratic term)
  if (nrow(var_by_t) >= 3) {
    var_accel <- coef(lm(v ~ time + I(time^2), data = var_by_t))[3]
  } else {
    var_accel <- 0
  }
  
  # Range growth
  range_by_t <- df %>%
    group_by(time) %>%
    summarise(r = diff(range(y)), .groups = 'drop')
  range_slope <- coef(lm(r ~ time, data = range_by_t))[2]
  
  as.numeric(c(var_slope, var_accel, range_slope))
}

# ======================================================================
# Generate matched K=2, K=3, K=4 datasets
# ======================================================================
cat(paste(rep("=", 60), collapse = ""), "\n")
cat("DIAGNOSTIC: Testing candidate features\n")
cat(paste(rep("=", 60), collapse = ""), "\n\n")

n_diag <- 500  # More samples for stable d estimates

# Test with similar total spread for all K
K_configs <- list(
  "K2" = list(K = 2, params = list(
    pi = c(0.5, 0.5), beta0 = c(4.5, 8.5),
    beta1 = c(0.9, 1.5), beta2 = c(0, 0.1))),
  "K3" = list(K = 3, params = list(
    pi = c(1/3, 1/3, 1/3), beta0 = c(4.5, 6.5, 8.5),
    beta1 = c(0.8, 1.2, 1.6), beta2 = c(0, 0.05, 0.1))),
  "K4" = list(K = 4, params = list(
    pi = c(0.25, 0.25, 0.25, 0.25), beta0 = c(4.0, 5.5, 7.0, 8.5),
    beta1 = c(0.7, 1.0, 1.3, 1.6), beta2 = c(0, 0.03, 0.07, 0.1)))
)

# Also test K=3 vs K=4 with larger K=4 spread
K_configs_wide <- list(
  "K3w" = list(K = 3, params = list(
    pi = c(1/3, 1/3, 1/3), beta0 = c(4.0, 6.5, 9.0),
    beta1 = c(0.8, 1.3, 1.8), beta2 = c(0, 0.05, 0.1))),
  "K4w" = list(K = 4, params = list(
    pi = c(0.25, 0.25, 0.25, 0.25), beta0 = c(4.0, 5.8, 7.6, 9.4),
    beta1 = c(0.7, 1.1, 1.5, 1.9), beta2 = c(0, 0.03, 0.07, 0.1)))
)

# Check if diptest is available
has_diptest <- requireNamespace("diptest", quietly = TRUE)
if (!has_diptest) {
  cat("Installing diptest package...\n")
  install.packages("diptest", repos = "https://cloud.r-project.org")
}
library(diptest)

# Collect all features
all_features <- list()

cat("Simulating datasets...\n")
for (config_name in names(K_configs)) {
  cfg <- K_configs[[config_name]]
  cat(sprintf("  %s: ", config_name))
  
  features_list <- list()
  for (i in 1:n_diag) {
    dat <- simulate_GMM(250, 5, cfg$K, cfg$params, sigma = 1.0)
    
    f <- c(
      calc_quantile_features(dat),   # 25 features
      calc_dip_features(dat),         # 5 features
      calc_bimodality(dat),           # 5 features
      calc_n_modes(dat),              # 5 features
      calc_temporal_features(dat)     # 3 features
    )
    features_list[[i]] <- f
    if (i %% 100 == 0) cat(".")
  }
  
  all_features[[config_name]] <- do.call(rbind, features_list)
  cat(sprintf(" %d done\n", n_diag))
}

# Also compute for wider spread
for (config_name in names(K_configs_wide)) {
  cfg <- K_configs_wide[[config_name]]
  cat(sprintf("  %s: ", config_name))
  
  features_list <- list()
  for (i in 1:n_diag) {
    dat <- simulate_GMM(250, 5, cfg$K, cfg$params, sigma = 1.0)
    f <- c(
      calc_quantile_features(dat),
      calc_dip_features(dat),
      calc_bimodality(dat),
      calc_n_modes(dat),
      calc_temporal_features(dat)
    )
    features_list[[i]] <- f
    if (i %% 100 == 0) cat(".")
  }
  all_features[[config_name]] <- do.call(rbind, features_list)
  cat(sprintf(" %d done\n", n_diag))
}

# ======================================================================
# Feature names
# ======================================================================
feature_names <- c(
  paste0("iqr_t", 0:4),
  paste0("tailratio_t", 0:4),
  paste0("qasym_t", 0:4),
  paste0("q10_t", 0:4),
  paste0("q90_t", 0:4),
  paste0("dip_t", 0:4),
  paste0("bimod_t", 0:4),
  paste0("nmodes_t", 0:4),
  "var_slope", "var_accel", "range_slope"
)

# ======================================================================
# Compute Cohen's d for each feature: K=3 vs K=4
# ======================================================================
cat("\n")
cat(paste(rep("=", 60), collapse = ""), "\n")
cat("Cohen's d: K=3 vs K=4 (matched spread)\n")
cat(paste(rep("=", 60), collapse = ""), "\n\n")

cohens_d <- function(x, y) {
  abs(mean(x) - mean(y)) / sqrt((var(x) + var(y)) / 2)
}

d_34 <- numeric(length(feature_names))
d_23 <- numeric(length(feature_names))
d_34w <- numeric(length(feature_names))

for (j in 1:length(feature_names)) {
  d_34[j]  <- cohens_d(all_features[["K3"]][, j], all_features[["K4"]][, j])
  d_23[j]  <- cohens_d(all_features[["K2"]][, j], all_features[["K3"]][, j])
  d_34w[j] <- cohens_d(all_features[["K3w"]][, j], all_features[["K4w"]][, j])
}

results <- data.frame(
  feature = feature_names,
  d_K2_K3 = round(d_23, 3),
  d_K3_K4_matched = round(d_34, 3),
  d_K3_K4_wide = round(d_34w, 3)
)

# Sort by K3 vs K4 separation
results <- results[order(-results$d_K3_K4_matched), ]

cat("TOP 20 FEATURES BY K=3 vs K=4 SEPARATION:\n\n")
cat(sprintf("%-20s %10s %10s %10s\n",
            "Feature", "d(K2vK3)", "d(K3vK4)", "d(K3vK4w)"))
cat(paste(rep("-", 55), collapse = ""), "\n")
for (i in 1:min(20, nrow(results))) {
  cat(sprintf("%-20s %10.3f %10.3f %10.3f\n",
              results$feature[i], results$d_K2_K3[i],
              results$d_K3_K4_matched[i], results$d_K3_K4_wide[i]))
}

# ======================================================================
# Recommendation
# ======================================================================
good_features <- results$feature[results$d_K3_K4_matched > 1.5]

cat("\n\n")
cat(paste(rep("=", 60), collapse = ""), "\n")
cat("RECOMMENDATION\n")
cat(paste(rep("=", 60), collapse = ""), "\n\n")

cat(sprintf("Features with d(K3 vs K4) > 1.5: %d\n", length(good_features)))
if (length(good_features) > 0) {
  cat("Add these to classifier:\n")
  for (f in good_features) {
    idx <- which(results$feature == f)
    cat(sprintf("  %-20s d = %.3f\n", f, results$d_K3_K4_matched[idx]))
  }
  cat("\nThis should improve K=4 accuracy substantially.\n")
} else {
  cat("No single feature has d > 1.5.\n")
  cat("Best candidates:\n")
  for (i in 1:min(10, nrow(results))) {
    cat(sprintf("  %-20s d = %.3f\n", results$feature[i], results$d_K3_K4_matched[i]))
  }
  cat("\nConsider combining top features — ensemble may still help.\n")
}

# Also report: do new features help K=2 vs K=3 beyond kurtosis?
cat("\n\nBONUS: Top features for K=2 vs K=3:\n")
results_23 <- results[order(-results$d_K2_K3), ]
for (i in 1:min(10, nrow(results_23))) {
  cat(sprintf("  %-20s d = %.3f\n", results_23$feature[i], results_23$d_K2_K3[i]))
}

write_csv(results, "results_v3/feature_diagnostic.csv")
cat("\n✓ Saved: results_v3/feature_diagnostic.csv\n")
