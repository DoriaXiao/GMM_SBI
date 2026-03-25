# ==============================================================================
# BIC BASELINE FOR K=3 AND K=4 (v4 test conditions)
# Fits K=1..5 via lcmm on same test conditions used in v4 evaluation
#
# RUNTIME: ~4-6 hours (checkpoints every 10 datasets)
# Run with: nohup Rscript bic_baseline_v4.R > bic_v4_log.txt 2>&1 &
#
# OUTPUTS:
#   - results_v4/bic_K3_moderate.csv
#   - results_v4/bic_K3_strong.csv
#   - results_v4/bic_K4_moderate.csv
#   - results_v4/bic_K4_strong.csv
# ==============================================================================

library(lcmm)
library(dplyr)

set.seed(2026)

dir.create("results_v4", showWarnings = FALSE)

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

n_datasets <- 100
n_pers     <- 250
n_time     <- 5
max_K_fit  <- 5

# Conditions matching v4 test conditions
conditions <- list(
  "K3_moderate" = list(
    true_K = 3,
    params = list(
      pi = c(1/3, 1/3, 1/3),
      beta0 = c(4.5, 6.5, 8.5),
      beta1 = c(0.8, 1.2, 1.6),
      beta2 = c(0, 0.05, 0.1)
    )
  ),
  "K3_strong" = list(
    true_K = 3,
    params = list(
      pi = c(1/3, 1/3, 1/3),
      beta0 = c(4.0, 6.5, 9.0),
      beta1 = c(0.8, 1.3, 1.8),
      beta2 = c(0, 0.05, 0.1)
    )
  ),
  "K4_moderate" = list(
    true_K = 4,
    params = list(
      pi = c(0.25, 0.25, 0.25, 0.25),
      beta0 = c(4.0, 5.8, 7.6, 9.4),
      beta1 = c(0.7, 1.1, 1.5, 1.9),
      beta2 = c(0, 0.03, 0.07, 0.1)
    )
  ),
  "K4_strong" = list(
    true_K = 4,
    params = list(
      pi = c(0.25, 0.25, 0.25, 0.25),
      beta0 = c(3.5, 5.5, 7.5, 9.5),
      beta1 = c(0.6, 1.1, 1.6, 2.1),
      beta2 = c(0, 0.03, 0.07, 0.1)
    )
  )
)

for (cond_name in names(conditions)) {
  cond    <- conditions[[cond_name]]
  true_K  <- cond$true_K
  params  <- cond$params
  outfile <- sprintf("results_v4/bic_%s.csv", cond_name)
  
  cat(paste(rep("=", 60), collapse = ""), "\n")
  cat(sprintf("CONDITION: %s (true K=%d)\n", cond_name, true_K))
  cat(paste(rep("=", 60), collapse = ""), "\n")
  
  results_df <- data.frame(
    dataset = 1:n_datasets,
    selected_K = NA
  )
  for (k in 1:max_K_fit) results_df[[paste0("BIC_J_K", k)]] <- NA
  for (k in 1:max_K_fit) results_df[[paste0("conv_K", k)]] <- NA
  
  pb <- txtProgressBar(min = 0, max = n_datasets, style = 3)
  
  for (i in 1:n_datasets) {
    dat <- simulate_GMM(n_pers, n_time, K = true_K, params, sigma = 1.0)
    
    bics <- rep(NA, max_K_fit)
    
    # Fit K=1
    m1 <- tryCatch({
      hlme(y ~ time + I(time^2), random = ~ time, subject = 'ID',
           ng = 1, data = dat, verbose = FALSE)
    }, error = function(e) NULL)
    
    if (!is.null(m1) && m1$conv == 1) {
      bics[1] <- -2 * m1$loglik + length(m1$best) * log(n_pers)
      results_df$conv_K1[i] <- TRUE
    } else {
      results_df$conv_K1[i] <- FALSE
    }
    
    # Fit K=2..max_K_fit
    for (k in 2:max_K_fit) {
      mk <- tryCatch({
        gridsearch(rep = 20, maxiter = 15, minit = m1,
                   hlme(y ~ time + I(time^2), mixture = ~ time + I(time^2),
                        random = ~ time, subject = 'ID',
                        ng = k, data = dat, verbose = FALSE))
      }, error = function(e) NULL)
      
      if (!is.null(mk) && mk$conv == 1) {
        bics[k] <- -2 * mk$loglik + length(mk$best) * log(n_pers)
        results_df[[paste0("conv_K", k)]][i] <- TRUE
      } else {
        results_df[[paste0("conv_K", k)]][i] <- FALSE
      }
    }
    
    for (k in 1:max_K_fit) results_df[[paste0("BIC_J_K", k)]][i] <- bics[k]
    
    if (!all(is.na(bics))) {
      results_df$selected_K[i] <- which.min(bics)
    }
    
    setTxtProgressBar(pb, i)
    
    if (i %% 10 == 0) {
      write.csv(results_df, outfile, row.names = FALSE)
    }
  }
  close(pb)
  
  write.csv(results_df, outfile, row.names = FALSE)
  
  # Summary
  tab <- table(factor(results_df$selected_K[!is.na(results_df$selected_K)], levels = 1:max_K_fit))
  acc <- mean(results_df$selected_K == true_K, na.rm = TRUE) * 100
  
  cat(sprintf("\nBIC_J accuracy: %.1f%%\n", acc))
  cat("Distribution: ")
  cat(paste(paste0("K=", 1:max_K_fit, ": ", tab), collapse = ", "))
  cat(sprintf("\nSaved: %s\n\n", outfile))
}

# Final summary
cat(paste(rep("=", 60), collapse = ""), "\n")
cat("SUMMARY: BIC_J vs RF (v4)\n")
cat(paste(rep("=", 60), collapse = ""), "\n\n")

rf_v4 <- c("K3_moderate" = 100, "K3_strong" = 93, "K4_moderate" = 68, "K4_strong" = 100)

cat(sprintf("%-20s %10s %10s\n", "Condition", "BIC_J", "RF (v4)"))
cat(paste(rep("-", 45), collapse = ""), "\n")

for (cond_name in names(conditions)) {
  f <- sprintf("results_v4/bic_%s.csv", cond_name)
  if (file.exists(f)) {
    df <- read.csv(f)
    true_K <- conditions[[cond_name]]$true_K
    bic_acc <- mean(df$selected_K == true_K, na.rm = TRUE) * 100
    cat(sprintf("%-20s %9.1f%% %9.1f%%\n", cond_name, bic_acc, rf_v4[cond_name]))
  }
}

cat("\nDone!\n")
