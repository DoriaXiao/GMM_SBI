# ==============================================================================
# RETRAIN v4: 32 features, K=1,2,3,4
#
# Features (32 total):
#   Base 20: mean(5) + var(5) + skew(5) + kurt(5)
#   New  12: Q10(5) + Q90(5) + dip_t3 + dip_t4
#
# Justification from diagnostic:
#   Q10:  d = 1.6-1.85 for K=3 vs K=4 (primary K4 separator)
#   Q90:  d = 1.1-1.4 for K=3 vs K=4 (complement to Q10)
#   Dip:  d = 5.9-7.3 for K=2 vs K=3 (strengthens K2/K3 boundary)
#
# RUNTIME: ~30-40 minutes
# ==============================================================================

library(randomForest)
library(dplyr)
library(readr)
library(MASS)
library(diptest)

set.seed(2026)

# ======================================================================
# 1. SIMULATION + FEATURES
# ======================================================================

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

# 32 features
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
  # 20 base + 5 q10 + 5 q90 + 2 dip (t=3,4 only)
  result <- as.numeric(c(
    stats$m, stats$v, stats$s, stats$k,          # 20
    stats$q10,                                     # 5
    stats$q90,                                     # 5
    stats$dip[4:5]                                 # 2 (t=3, t=4)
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

# ======================================================================
# 2. GENERATE TRAINING DATA
# ======================================================================
cat(paste(rep("=", 60), collapse = ""), "\n")
cat("GENERATING TRAINING DATA (32 features, K=1,2,3,4)\n")
cat(paste(rep("=", 60), collapse = ""), "\n\n")

n_train_per_K <- 7000
n_pers <- 250
n_time <- 5

train_data <- data.frame()

for (K in 1:4) {
  cat(sprintf("Generating K=%d: ", K))
  
  stats_list <- list()
  
  for (i in 1:n_train_per_K) {
    
    if (K == 1) {
      beta0 <- runif(1, 4, 9)
      beta1 <- runif(1, 0.8, 2.0)
      sigma <- runif(1, 0.8, 1.2)
      params <- list(pi = 1, beta0 = beta0, beta1 = beta1, beta2 = 0)
      
    } else if (K == 2) {
      beta0_1 <- runif(1, 4, 6)
      separation <- runif(1, 1, 5)
      beta0_2 <- beta0_1 + separation
      beta1_1 <- runif(1, 0.8, 1.2)
      slope_diff <- runif(1, 0.3, 1.2)
      beta1_2 <- beta1_1 + slope_diff
      pi2 <- runif(1, 0.3, 0.7)
      sigma <- runif(1, 0.8, 1.2)
      params <- list(
        pi = c(1 - pi2, pi2), beta0 = c(beta0_1, beta0_2),
        beta1 = c(beta1_1, beta1_2), beta2 = c(0, 0.1))
      
    } else if (K == 3) {
      pi2 <- runif(1, 0.2, 0.45); pi3 <- runif(1, 0.2, 0.45)
      pi1 <- 1 - pi2 - pi3
      if (pi1 < 0.15) { pi1 <- 1/3; pi2 <- 1/3; pi3 <- 1/3 }
      beta0_1 <- runif(1, 3, 5)
      beta0_2 <- beta0_1 + runif(1, 1.0, 3.0)
      beta0_3 <- beta0_2 + runif(1, 1.0, 3.0)
      beta1_1 <- runif(1, 0.4, 0.9)
      beta1_2 <- runif(1, 1.0, 1.5)
      beta1_3 <- runif(1, 1.6, 2.2)
      sigma <- runif(1, 0.8, 1.2)
      params <- list(
        pi = c(pi1, pi2, pi3), beta0 = c(beta0_1, beta0_2, beta0_3),
        beta1 = c(beta1_1, beta1_2, beta1_3), beta2 = c(0, 0.05, 0.1))
      
    } else {  # K=4
      pi2 <- runif(1, 0.15, 0.35); pi3 <- runif(1, 0.15, 0.35)
      pi4 <- runif(1, 0.15, 0.35)
      pi1 <- 1 - pi2 - pi3 - pi4
      if (pi1 < 0.10) { pi1 <- 0.25; pi2 <- 0.25; pi3 <- 0.25; pi4 <- 0.25 }
      beta0_1 <- runif(1, 2.5, 4.5)
      beta0_2 <- beta0_1 + runif(1, 1.0, 2.5)
      beta0_3 <- beta0_2 + runif(1, 1.0, 2.5)
      beta0_4 <- beta0_3 + runif(1, 1.0, 2.5)
      beta1_1 <- runif(1, 0.3, 0.7)
      beta1_2 <- runif(1, 0.8, 1.2)
      beta1_3 <- runif(1, 1.3, 1.7)
      beta1_4 <- runif(1, 1.8, 2.4)
      sigma <- runif(1, 0.8, 1.2)
      params <- list(
        pi = c(pi1, pi2, pi3, pi4),
        beta0 = c(beta0_1, beta0_2, beta0_3, beta0_4),
        beta1 = c(beta1_1, beta1_2, beta1_3, beta1_4),
        beta2 = c(0, 0.03, 0.07, 0.1))
    }
    
    dat <- simulate_GMM(n_pers, n_time, K, params, sigma)
    stats_list[[i]] <- calc_stats_v4(dat)
    if (i %% 1000 == 0) cat(".")
  }
  
  stats_matrix <- do.call(rbind, stats_list)
  df <- as.data.frame(stats_matrix)
  df$K <- K
  train_data <- rbind(train_data, df)
  cat(sprintf(" %d samples\n", nrow(df)))
}

colnames(train_data)[1:32] <- stat_names_v4
cat(sprintf("\nTotal training samples: %d\n", nrow(train_data)))
write_csv(train_data, "classifier_training_data_v4.csv")

# ======================================================================
# 3. TRAIN RANDOM FOREST
# ======================================================================
cat("\n")
cat(paste(rep("=", 60), collapse = ""), "\n")
cat("TRAINING RANDOM FOREST (v4, 32 features, K=1-4)\n")
cat(paste(rep("=", 60), collapse = ""), "\n\n")

X_all <- as.matrix(train_data[, 1:32])
y_all <- as.factor(train_data$K)

valid <- complete.cases(X_all) & apply(X_all, 1, function(x) all(is.finite(x)))
X_all <- X_all[valid, ]
y_all <- y_all[valid]

set.seed(2026)
val_idx <- sample(1:nrow(X_all), size = floor(0.1 * nrow(X_all)))
X_val <- X_all[val_idx, ]
y_val <- y_all[val_idx]
X_tr  <- X_all[-val_idx, ]
y_tr  <- y_all[-val_idx]

cat(sprintf("Training: %d | Validation: %d\n", length(y_tr), length(y_val)))

rf_model_v4 <- randomForest(
  x = X_tr, y = y_tr,
  ntree = 500, mtry = 6, importance = TRUE   # mtry=6 for 32 features (sqrt)
)

rf_pred_val <- predict(rf_model_v4, X_val)
rf_val_acc  <- mean(rf_pred_val == y_val)

cat(sprintf("RF Validation Accuracy: %.1f%%\n", rf_val_acc * 100))
cat(sprintf("OOB Error Rate: %.1f%%\n", rf_model_v4$err.rate[500, "OOB"] * 100))

cat("\nOOB Confusion Matrix:\n")
print(rf_model_v4$confusion)

cat("\nTop 15 Features by Importance:\n")
imp <- importance(rf_model_v4)
imp_sorted <- sort(imp[, "MeanDecreaseGini"], decreasing = TRUE)
for (j in 1:min(15, length(imp_sorted))) {
  cat(sprintf("  %2d. %-15s %.1f\n", j, names(imp_sorted)[j], imp_sorted[j]))
}

saveRDS(rf_model_v4, "rf_classifier_v4.rds")
cat("\n✓ Saved: rf_classifier_v4.rds\n")

# Export for MLP
write_csv(as.data.frame(X_tr),  "temp_X_tr.csv")
write_csv(data.frame(K = y_tr), "temp_y_tr.csv")
write_csv(as.data.frame(X_val), "temp_X_val.csv")
write_csv(data.frame(K = y_val),"temp_y_val.csv")
cat("✓ Exported for MLP training\n")

# ======================================================================
# 4. TEST
# ======================================================================
cat("\n")
cat(paste(rep("=", 60), collapse = ""), "\n")
cat("TESTING RF v4\n")
cat(paste(rep("=", 60), collapse = ""), "\n")

dir.create("results_v4", showWarnings = FALSE)

n_datasets <- 100

conditions <- list(
  "Null" = list(K = 1, params = list(
    pi = 1, beta0 = 5.0, beta1 = 1.0, beta2 = 0)),
  
  "K2_weak_bal" = list(K = 2, params = list(
    pi = c(0.5, 0.5), beta0 = c(5.0, 5.8), beta1 = c(1.0, 1.2), beta2 = c(0, 0.1))),
  "K2_med_bal" = list(K = 2, params = list(
    pi = c(0.5, 0.5), beta0 = c(5.0, 7.0), beta1 = c(1.0, 1.5), beta2 = c(0, 0.1))),
  "K2_strong_bal" = list(K = 2, params = list(
    pi = c(0.5, 0.5), beta0 = c(5.0, 9.0), beta1 = c(1.0, 2.0), beta2 = c(0, 0.1))),
  
  "K2_weak_70_30" = list(K = 2, params = list(
    pi = c(0.7, 0.3), beta0 = c(5.0, 5.8), beta1 = c(1.0, 1.2), beta2 = c(0, 0.1))),
  "K2_weak_90_10" = list(K = 2, params = list(
    pi = c(0.9, 0.1), beta0 = c(5.0, 5.8), beta1 = c(1.0, 1.2), beta2 = c(0, 0.1))),
  "K2_med_70_30" = list(K = 2, params = list(
    pi = c(0.7, 0.3), beta0 = c(5.0, 7.0), beta1 = c(1.0, 1.5), beta2 = c(0, 0.1))),
  "K2_med_90_10" = list(K = 2, params = list(
    pi = c(0.9, 0.1), beta0 = c(5.0, 7.0), beta1 = c(1.0, 1.5), beta2 = c(0, 0.1))),
  
  "K3_strong" = list(K = 3, params = list(
    pi = c(1/3, 1/3, 1/3), beta0 = c(4.0, 6.5, 9.0),
    beta1 = c(0.8, 1.3, 1.8), beta2 = c(0, 0.05, 0.1))),
  "K3_moderate" = list(K = 3, params = list(
    pi = c(1/3, 1/3, 1/3), beta0 = c(4.5, 6.5, 8.5),
    beta1 = c(0.8, 1.2, 1.6), beta2 = c(0, 0.05, 0.1))),
  "K3_weak" = list(K = 3, params = list(
    pi = c(1/3, 1/3, 1/3), beta0 = c(5.0, 6.5, 8.0),
    beta1 = c(0.9, 1.2, 1.5), beta2 = c(0, 0.05, 0.1))),
  "K3_mod_unbal" = list(K = 3, params = list(
    pi = c(0.5, 0.3, 0.2), beta0 = c(4.5, 6.5, 8.5),
    beta1 = c(0.8, 1.2, 1.6), beta2 = c(0, 0.05, 0.1))),
  
  "K4_strong" = list(K = 4, params = list(
    pi = c(0.25, 0.25, 0.25, 0.25), beta0 = c(3.5, 5.5, 7.5, 9.5),
    beta1 = c(0.6, 1.1, 1.6, 2.1), beta2 = c(0, 0.03, 0.07, 0.1))),
  "K4_moderate" = list(K = 4, params = list(
    pi = c(0.25, 0.25, 0.25, 0.25), beta0 = c(4.0, 5.8, 7.6, 9.4),
    beta1 = c(0.7, 1.1, 1.5, 1.9), beta2 = c(0, 0.03, 0.07, 0.1))),
  "K4_weak" = list(K = 4, params = list(
    pi = c(0.25, 0.25, 0.25, 0.25), beta0 = c(4.5, 6.0, 7.5, 9.0),
    beta1 = c(0.8, 1.1, 1.4, 1.7), beta2 = c(0, 0.03, 0.07, 0.1))),
  "K4_mod_unbal" = list(K = 4, params = list(
    pi = c(0.4, 0.25, 0.2, 0.15), beta0 = c(4.0, 5.8, 7.6, 9.4),
    beta1 = c(0.7, 1.1, 1.5, 1.9), beta2 = c(0, 0.03, 0.07, 0.1))),
  
  # Robustness
  "K2_weak_t3" = list(K = 2, params = list(
    pi = c(0.5, 0.5), beta0 = c(5.0, 5.8), beta1 = c(1.0, 1.2), beta2 = c(0, 0.1)),
    t3_errors = TRUE),
  "K3_mod_t3" = list(K = 3, params = list(
    pi = c(1/3, 1/3, 1/3), beta0 = c(4.5, 6.5, 8.5),
    beta1 = c(0.8, 1.2, 1.6), beta2 = c(0, 0.05, 0.1)),
    t3_errors = TRUE),
  "K4_mod_t3" = list(K = 4, params = list(
    pi = c(0.25, 0.25, 0.25, 0.25), beta0 = c(4.0, 5.8, 7.6, 9.4),
    beta1 = c(0.7, 1.1, 1.5, 1.9), beta2 = c(0, 0.03, 0.07, 0.1)),
    t3_errors = TRUE)
)

results <- data.frame()
all_test_stats <- data.frame()

for (cond_name in names(conditions)) {
  cond   <- conditions[[cond_name]]
  true_K <- cond$K
  t3     <- isTRUE(cond$t3_errors)
  
  cat(sprintf("\n  %-20s (K=%d%s): ", cond_name, true_K, ifelse(t3, ",t3", "")))
  
  preds <- character(n_datasets)
  
  for (i in 1:n_datasets) {
    dat <- simulate_GMM(n_pers, n_time, K = true_K, cond$params, sigma = 1.0)
    
    if (t3) {
      n_obs <- nrow(dat)
      latent_group <- rep(
        sample(1:true_K, prob = cond$params$pi, size = n_pers, replace = TRUE),
        each = n_time)
      re_int <- rep(rnorm(n_pers, 0, 1.0), each = n_time)
      re_slp <- rep(rnorm(n_pers, 0, 0.2), each = n_time)
      beta2_vec <- if (is.null(cond$params$beta2)) rep(0, true_K) else cond$params$beta2
      dat$y <- (cond$params$beta0[latent_group] + re_int) +
        (cond$params$beta1[latent_group] + re_slp) * dat$time +
        beta2_vec[latent_group] * dat$time^2 +
        (rt(n_obs, df = 3) / sqrt(3))
    }
    
    stats <- calc_stats_v4(dat)
    stats_mat <- matrix(stats, nrow = 1)
    colnames(stats_mat) <- stat_names_v4
    preds[i] <- as.character(predict(rf_model_v4, stats_mat))
    
    all_test_stats <- rbind(all_test_stats, data.frame(
      condition = cond_name, dataset = i, true_K = true_K, t(stats)))
  }
  
  acc <- mean(preds == as.character(true_K)) * 100
  cat(sprintf("RF=%3.0f%%  [K1:%d K2:%d K3:%d K4:%d]",
      acc, sum(preds=="1"), sum(preds=="2"), sum(preds=="3"), sum(preds=="4")))
  
  results <- rbind(results, data.frame(
    condition = cond_name, true_K = true_K, rf_accuracy = acc,
    rf_pred_K1 = sum(preds=="1"), rf_pred_K2 = sum(preds=="2"),
    rf_pred_K3 = sum(preds=="3"), rf_pred_K4 = sum(preds=="4")))
}

colnames(all_test_stats)[4:35] <- stat_names_v4
write_csv(all_test_stats, "results_v4/all_test_stats_v4.csv")

# ======================================================================
# 5. SUMMARY
# ======================================================================
cat("\n\n")
cat(paste(rep("=", 60), collapse = ""), "\n")
cat("FULL RESULTS (RF v4, 32 features)\n")
cat(paste(rep("=", 60), collapse = ""), "\n\n")
print(results, row.names = FALSE)

write_csv(results, "results_v4/test_results_v4.csv")

# ======================================================================
# 6. VERSION COMPARISON
# ======================================================================
cat("\n")
cat(paste(rep("=", 60), collapse = ""), "\n")
cat("VERSION COMPARISON (RF only)\n")
cat(paste(rep("=", 60), collapse = ""), "\n\n")

prev <- c(
  "Null"=100, "K2_weak_bal"=93, "K2_med_bal"=100, "K2_strong_bal"=100,
  "K3_strong"=64, "K3_moderate"=89, "K3_weak"=0,
  "K4_strong"=21, "K4_moderate"=0, "K4_weak"=0
)
v2 <- c(
  "Null"=100, "K2_weak_bal"=93, "K2_med_bal"=100, "K2_strong_bal"=100,
  "K3_strong"=100, "K3_moderate"=96, "K3_weak"=0
)
v3 <- c(
  "Null"=100, "K2_weak_bal"=89, "K2_med_bal"=100, "K2_strong_bal"=100,
  "K3_strong"=94, "K3_moderate"=100, "K3_weak"=2,
  "K4_strong"=100, "K4_moderate"=35, "K4_weak"=0
)

cat(sprintf("%-18s %6s %6s %6s %6s\n", "Condition", "v1(15)", "v2(20)", "v3(20)", "v4(32)"))
cat(paste(rep("-", 50), collapse = ""), "\n")

key_conds <- c("Null", "K2_weak_bal", "K2_med_bal", "K2_strong_bal",
               "K3_strong", "K3_moderate", "K3_weak",
               "K4_strong", "K4_moderate", "K4_weak")

for (cond in key_conds) {
  v4_acc <- results$rf_accuracy[results$condition == cond]
  v1_str <- ifelse(cond %in% names(prev), sprintf("%5.0f%%", prev[cond]), "   — ")
  v2_str <- ifelse(cond %in% names(v2),   sprintf("%5.0f%%", v2[cond]),   "   — ")
  v3_str <- ifelse(cond %in% names(v3),   sprintf("%5.0f%%", v3[cond]),   "   — ")
  v4_str <- ifelse(length(v4_acc) > 0,    sprintf("%5.0f%%", v4_acc),     "   — ")
  cat(sprintf("%-18s %6s %6s %6s %6s\n", cond, v1_str, v2_str, v3_str, v4_str))
}

cat("\nDone!\n")
