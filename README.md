# Simulation-Based Inference for Growth Mixture Model Class Enumeration

Code and trained models for the paper: "Simulation-Based Inference for Growth Mixture Model Class Enumeration: A Diagnostic-Driven Feature Selection Approach" (submitted to British Journal of Mathematical and Statistical Psychology).

## Overview

This repository implements a simulation-based inference (SBI) framework for determining the number of latent classes in growth mixture models (GMMs). The approach uses a Random Forest classifier trained on 32 summary statistics to predict K = 1, 2, 3, or 4 latent classes from longitudinal data.

The 32 summary statistics were selected through a diagnostic-driven procedure evaluating each candidate feature's discriminative capacity (Cohen's d) for distinguishing between adjacent model classes. The final feature set spans five families: marginal moments (mean, variance, skewness, kurtosis), tail quantiles (Q10, Q90), and multimodality (Hartigan's dip test).

## Repository Structure

```
├── R/
│   ├── retrain_v4.R              # Train RF classifier (32 features, K=1-4)
│   ├── diagnostic_features.R     # Feature selection diagnostic analysis
│   ├── bic_baseline_v4.R         # BIC_J baseline comparison
│   ├── empirical_illustration.R  # PAQUID cohort demonstration
│   └── compute_ece_v4.R          # Expected calibration error
├── python/
│   ├── train_mlp_v4.py           # Train MLP classifier
│   ├── gen_figures_v4.py         # Generate all paper figures
│   └── gen_workflow.py           # Generate workflow diagram
├── trained_models/
│   ├── rf_classifier_v4.rds      # Pre-trained Random Forest
│   ├── mlp_best_v4.pt            # Pre-trained MLP weights
│   └── mlp_scaler_v4.pkl         # MLP feature scaler
└── sbi_posteriors/
    ├── K1/sbi_model.pkl           # Neural density estimator (K=1)
    ├── K2/sbi_model.pkl           # Neural density estimator (K=2)
    ├── K3/sbi_model.pkl           # Neural density estimator (K=3)
    └── K4/sbi_model.pkl           # Neural density estimator (K=4)
```

## Quick Start: Apply the Classifier to Your Data

To use the pre-trained classifier on your own longitudinal data:

```r
library(randomForest)
library(dplyr)
library(diptest)

# Load pre-trained model
rf_model <- readRDS("trained_models/rf_classifier_v4.rds")

# Your data should be a data frame with columns: ID, time (0-4), y
# Compute the 32 summary statistics:
calc_stats <- function(df) {
  stats <- df %>%
    group_by(time) %>%
    summarise(
      m = mean(y, na.rm = TRUE),
      v = var(y, na.rm = TRUE),
      s = { y_c <- y - mean(y); sd_y <- sd(y)
            if (sd_y < 1e-6) 0 else mean(y_c^3) / sd_y^3 },
      k = { y_c <- y - mean(y); sd_y <- sd(y)
            if (sd_y < 1e-6) 0 else mean(y_c^4) / sd_y^4 - 3 },
      q10 = quantile(y, 0.10),
      q90 = quantile(y, 0.90),
      dip = tryCatch(dip.test(y)$statistic, error = function(e) 0),
      .groups = 'drop'
    )
  as.numeric(c(stats$m, stats$v, stats$s, stats$k,
               stats$q10, stats$q90, stats$dip[4:5]))
}

# Compute statistics and predict
stats <- calc_stats(your_data)
stats_mat <- matrix(stats, nrow = 1)
colnames(stats_mat) <- c(paste0("mean_t", 0:4), paste0("var_t", 0:4),
                          paste0("skew_t", 0:4), paste0("kurt_t", 0:4),
                          paste0("q10_t", 0:4), paste0("q90_t", 0:4),
                          "dip_t3", "dip_t4")

# Point prediction
predict(rf_model, stats_mat)

# Class probabilities
predict(rf_model, stats_mat, type = "prob")
```

## Requirements

**R packages:** randomForest, lcmm, dplyr, readr, diptest, MASS, NormPsy (for empirical illustration)

**Python packages:** torch, numpy, pandas, scikit-learn, matplotlib, sbi (version 0.22)

## Reproducing the Results

1. **Train the classifier:** `Rscript R/retrain_v4.R` (~30 min)
2. **Train the MLP:** `python python/train_mlp_v4.py` (~10 min)
3. **Run BIC baseline:** `Rscript R/bic_baseline_v4.R` (~5 hours)
4. **Run empirical illustration:** `Rscript R/empirical_illustration.R` (~15 min)
5. **Generate figures:** `python python/gen_figures_v4.py`

## Training Data Specifications

The classifier was trained on 28,000 simulated datasets (7,000 per K) with N = 250 individuals, T = 5 time points, and the following prior ranges:

| Model | Intercept separation | Slope ranges | Class proportions |
|-------|---------------------|--------------|-------------------|
| K=1 | n/a | U(0.8, 2.0) | n/a |
| K=2 | U(1, 5) | Non-overlapping | U(0.3, 0.7) |
| K=3 | Gaps U(1.0, 3.0) | Non-overlapping | Min 0.15 |
| K=4 | Gaps U(1.0, 2.5) | Non-overlapping | Min 0.10 |

## Citation

[Citation information will be added upon publication]

## License

MIT
