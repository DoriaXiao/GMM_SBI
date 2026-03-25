# ==============================================================================
# EMPIRICAL ILLUSTRATION: Cognitive Decline Trajectories (paquid dataset)
#
# Dataset: PAQUID cohort study (Proust-Lima et al., 2017, J Stat Software)
#   - MMSE (Mini-Mental State Examination) scores over time
#   - 500 elderly subjects, multiple visits over ~12 years
#   - Classic dataset for GMM/LCGA with debated class structure
#
# This script:
#   1. Preprocesses paquid into 5 equally-spaced time bins
#   2. Fits K=1..4 via lcmm, computes BIC_J
#   3. Runs v4 RF classifier on summary statistics
#   4. Compares recommendations
#
# PREREQUISITES:
#   - rf_classifier_v4.rds (from retrain_v4.R)
#   - lcmm, randomForest, diptest packages
#
# OUTPUTS:
#   - results_v4/empirical_results.csv
#   - results_v4/empirical_bic_comparison.csv
# ==============================================================================

library(lcmm)
library(randomForest)
library(dplyr)
library(readr)
library(diptest)

# NormPsy for MMSE normalization (standard in lcmm workflow)
if (!requireNamespace("NormPsy", quietly = TRUE)) {
  install.packages("NormPsy", repos = "https://cloud.r-project.org")
}
library(NormPsy)

set.seed(2026)

dir.create("results_v4", showWarnings = FALSE)

# ======================================================================
# 1. LOAD AND PREPROCESS PAQUID DATA
# ======================================================================
cat(paste(rep("=", 60), collapse = ""), "\n")
cat("EMPIRICAL ILLUSTRATION: PAQUID Cognitive Decline\n")
cat(paste(rep("=", 60), collapse = ""), "\n\n")

data(paquid)

# Normalize MMSE (standard preprocessing, see Proust-Lima et al. 2017)
paquid$normMMSE <- normMMSE(paquid$MMSE)

cat("Raw data:\n")
cat(sprintf("  Subjects: %d\n", length(unique(paquid$ID))))
cat(sprintf("  Observations: %d\n", nrow(paquid)))
cat(sprintf("  Time range: %.1f to %.1f years\n", min(paquid$age_init), max(paquid$age_init)))
cat(sprintf("  Outcome: normalized MMSE (via NormPsy)\n\n"))

# --- Preprocessing ---
# Bin time into 5 equally-spaced periods based on time since baseline

# Calculate time since first visit for each subject
paquid_proc <- paquid %>%
  filter(!is.na(normMMSE)) %>%
  group_by(ID) %>%
  mutate(
    time_from_baseline = age - min(age),
    n_visits = n()
  ) %>%
  ungroup()

# Keep subjects with at least 3 visits (for reliable trajectory estimation)
eligible_ids <- paquid_proc %>%
  group_by(ID) %>%
  summarise(n_vis = n(), max_time = max(time_from_baseline), .groups = 'drop') %>%
  filter(n_vis >= 3, max_time >= 3)

cat(sprintf("After filtering (>=3 visits, >=3 years follow-up):\n"))
cat(sprintf("  Eligible subjects: %d\n", nrow(eligible_ids)))

paquid_clean <- paquid_proc %>%
  filter(ID %in% eligible_ids$ID)

# Bin into 5 time periods
max_followup <- 12  # years
breaks <- seq(0, max_followup, length.out = 6)  # 5 bins
labels_t <- 0:4

paquid_clean <- paquid_clean %>%
  mutate(
    time_bin = cut(time_from_baseline, breaks = breaks, labels = labels_t, 
                   include.lowest = TRUE, right = FALSE)
  ) %>%
  filter(!is.na(time_bin)) %>%
  mutate(time_bin = as.integer(as.character(time_bin)))

# Average within time bins (one obs per subject per bin)
paquid_binned <- paquid_clean %>%
  group_by(ID, time_bin) %>%
  summarise(y = mean(normMMSE, na.rm = TRUE), .groups = 'drop') %>%
  rename(time = time_bin)

cat(sprintf("  Observations after binning: %d\n", nrow(paquid_binned)))
cat(sprintf("  Subjects with data in all 5 bins: %d\n",
    paquid_binned %>% group_by(ID) %>% summarise(n = n()) %>% filter(n == 5) %>% nrow()))

# Subsample to ~250 subjects (match training N)
# Use subjects with most complete data first
complete_ids <- paquid_binned %>%
  group_by(ID) %>%
  summarise(n_bins = n(), .groups = 'drop') %>%
  arrange(desc(n_bins)) %>%
  slice_head(n = 250)

paquid_final <- paquid_binned %>%
  filter(ID %in% complete_ids$ID)

n_subj <- length(unique(paquid_final$ID))
cat(sprintf("\nFinal analysis sample: N = %d subjects\n", n_subj))

# Summary of data structure
cat("\nObservations per time bin:\n")
print(table(paquid_final$time))

cat("\nMMSE summary by time bin:\n")
paquid_final %>%
  group_by(time) %>%
  summarise(
    n = n(), mean = round(mean(y), 2), sd = round(sd(y), 2),
    min = round(min(y), 2), max = round(max(y), 2),
    .groups = 'drop'
  ) %>%
  print()

# ======================================================================
# 2. COMPUTE SUMMARY STATISTICS (v4: 32 features)
# ======================================================================
cat("\n")
cat(paste(rep("=", 60), collapse = ""), "\n")
cat("STEP 1: Compute summary statistics\n")
cat(paste(rep("=", 60), collapse = ""), "\n\n")

calc_stats_v4 <- function(df) {
  stats <- df %>%
    group_by(time) %>%
    summarise(
      m = mean(y, na.rm = TRUE),
      v = var(y, na.rm = TRUE),
      s = {
        y_c <- y - mean(y); sd_y <- sd(y)
        if (sd_y < 1e-6) 0 else mean(y_c^3) / sd_y^3
      },
      k = {
        y_c <- y - mean(y); sd_y <- sd(y)
        if (sd_y < 1e-6) 0 else mean(y_c^4) / sd_y^4 - 3
      },
      q10 = quantile(y, 0.10),
      q90 = quantile(y, 0.90),
      dip = tryCatch(dip.test(y)$statistic, error = function(e) 0),
      .groups = 'drop'
    )
  result <- as.numeric(c(
    stats$m, stats$v, stats$s, stats$k,
    stats$q10, stats$q90,
    stats$dip[4:5]
  ))
  result[is.na(result)] <- 0
  return(result)
}

stat_names_v4 <- c(
  paste0("mean_t", 0:4), paste0("var_t", 0:4),
  paste0("skew_t", 0:4), paste0("kurt_t", 0:4),
  paste0("q10_t", 0:4), paste0("q90_t", 0:4),
  "dip_t3", "dip_t4"
)

obs_stats <- calc_stats_v4(paquid_final)

cat("Observed summary statistics:\n")
stats_df <- data.frame(statistic = stat_names_v4, value = round(obs_stats, 4))
print(stats_df, row.names = FALSE)

# ======================================================================
# 3. SBI CLASSIFIER PREDICTION
# ======================================================================
cat("\n")
cat(paste(rep("=", 60), collapse = ""), "\n")
cat("STEP 2: SBI classifier prediction\n")
cat(paste(rep("=", 60), collapse = ""), "\n\n")

rf_model <- readRDS("rf_classifier_v4.rds")

stats_mat <- matrix(obs_stats, nrow = 1)
colnames(stats_mat) <- stat_names_v4

# Point prediction
rf_pred <- predict(rf_model, stats_mat)
cat(sprintf("RF predicted K: %s\n", as.character(rf_pred)))

# Class probabilities
rf_probs <- predict(rf_model, stats_mat, type = "prob")
cat("\nClass probabilities:\n")
cat(sprintf("  P(K=1) = %.3f\n", rf_probs[1, "1"]))
cat(sprintf("  P(K=2) = %.3f\n", rf_probs[1, "2"]))
cat(sprintf("  P(K=3) = %.3f\n", rf_probs[1, "3"]))
cat(sprintf("  P(K=4) = %.3f\n", rf_probs[1, "4"]))

# ======================================================================
# 4. TRADITIONAL BIC COMPARISON
# ======================================================================
cat("\n")
cat(paste(rep("=", 60), collapse = ""), "\n")
cat("STEP 3: Traditional BIC comparison (via lcmm)\n")
cat(paste(rep("=", 60), collapse = ""), "\n\n")

# Fit models K=1..4
cat("Fitting K=1...\n")
m1 <- hlme(y ~ time + I(time^2), random = ~ time, subject = 'ID',
            ng = 1, data = paquid_final, verbose = FALSE)

cat("Fitting K=2 (20 random starts)...\n")
m2 <- gridsearch(rep = 20, maxiter = 15, minit = m1,
                 hlme(y ~ time + I(time^2), mixture = ~ time + I(time^2),
                      random = ~ time, subject = 'ID',
                      ng = 2, data = paquid_final, verbose = FALSE))

cat("Fitting K=3 (20 random starts)...\n")
m3 <- gridsearch(rep = 20, maxiter = 15, minit = m1,
                 hlme(y ~ time + I(time^2), mixture = ~ time + I(time^2),
                      random = ~ time, subject = 'ID',
                      ng = 3, data = paquid_final, verbose = FALSE))

cat("Fitting K=4 (20 random starts)...\n")
m4 <- gridsearch(rep = 20, maxiter = 15, minit = m1,
                 hlme(y ~ time + I(time^2), mixture = ~ time + I(time^2),
                      random = ~ time, subject = 'ID',
                      ng = 4, data = paquid_final, verbose = FALSE))

# Extract BIC_J (using Level-2 sample size)
get_bic_j <- function(model) {
  if (is.null(model) || model$conv != 1) return(NA)
  -2 * model$loglik + length(model$best) * log(n_subj)
}

bic_results <- data.frame(
  K = 1:4,
  loglik = c(m1$loglik, m2$loglik, m3$loglik, m4$loglik),
  n_params = c(length(m1$best), length(m2$best), length(m3$best), length(m4$best)),
  converged = c(m1$conv == 1, m2$conv == 1, m3$conv == 1, m4$conv == 1),
  BIC_J = c(get_bic_j(m1), get_bic_j(m2), get_bic_j(m3), get_bic_j(m4))
)

cat("\nModel comparison:\n")
print(bic_results, row.names = FALSE)

bic_selected <- bic_results$K[which.min(bic_results$BIC_J)]
cat(sprintf("\nBIC_J selects: K = %d\n", bic_selected))

# Check for ambiguity
bic_diffs <- diff(sort(bic_results$BIC_J[!is.na(bic_results$BIC_J)]))
cat(sprintf("Smallest BIC_J difference: %.2f\n", min(bic_diffs)))

# Class sizes for best model
if (bic_selected == 2 && m2$conv == 1) {
  cat("\nBIC-selected model (K=2) class sizes:\n")
  print(table(m2$pprob$class))
} else if (bic_selected == 3 && m3$conv == 1) {
  cat("\nBIC-selected model (K=3) class sizes:\n")
  print(table(m3$pprob$class))
}

# ======================================================================
# 5. COMPARISON SUMMARY
# ======================================================================
cat("\n")
cat(paste(rep("=", 60), collapse = ""), "\n")
cat("COMPARISON: SBI vs Traditional\n")
cat(paste(rep("=", 60), collapse = ""), "\n\n")

cat(sprintf("SBI Random Forest:  K = %s  (P = %.3f)\n",
            as.character(rf_pred), max(rf_probs)))
cat(sprintf("Traditional BIC_J:  K = %d  (lowest BIC_J = %.2f)\n",
            bic_selected, min(bic_results$BIC_J, na.rm = TRUE)))

if (as.integer(as.character(rf_pred)) == bic_selected) {
  cat("\n=> AGREEMENT: Both methods select the same K.\n")
  cat("   Interpretation: Strong evidence for this class structure.\n")
} else {
  cat("\n=> DISAGREEMENT: Methods differ.\n")
  cat("   This is the scenario where SBI is most useful as a diagnostic.\n")
  cat("   Researchers should examine the RF class probabilities and consider\n")
  cat("   whether the BIC margin is substantial.\n")
}

# ======================================================================
# 6. SAVE RESULTS
# ======================================================================
empirical_summary <- data.frame(
  dataset = "PAQUID (normMMSE)",
  N = n_subj,
  T = 5,
  SBI_predicted_K = as.integer(as.character(rf_pred)),
  SBI_prob_K1 = round(rf_probs[1, "1"], 3),
  SBI_prob_K2 = round(rf_probs[1, "2"], 3),
  SBI_prob_K3 = round(rf_probs[1, "3"], 3),
  SBI_prob_K4 = round(rf_probs[1, "4"], 3),
  BIC_selected_K = bic_selected,
  BIC_J_K1 = round(bic_results$BIC_J[1], 2),
  BIC_J_K2 = round(bic_results$BIC_J[2], 2),
  BIC_J_K3 = round(bic_results$BIC_J[3], 2),
  BIC_J_K4 = round(bic_results$BIC_J[4], 2)
)

write_csv(empirical_summary, "results_v4/empirical_results.csv")
write_csv(bic_results, "results_v4/empirical_bic_comparison.csv")

cat("\n✓ Saved: results_v4/empirical_results.csv\n")
cat("✓ Saved: results_v4/empirical_bic_comparison.csv\n")

cat("\n")
cat(paste(rep("=", 60), collapse = ""), "\n")
cat("DONE: Use these results in the paper's Empirical Illustration section.\n")
cat(paste(rep("=", 60), collapse = ""), "\n")
