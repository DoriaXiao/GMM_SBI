"""
gen_figures_v4.py - Final fixed figures.
Changes from v3:
  Fig1: legend moved to center-left, away from BIC x at (Weak, 15)
  Fig3: BIC markers larger (s=90), thicker lines, darker gray
  Fig6: legend moved below title area with bbox_to_anchor
Run: python3 gen_figures_v4.py
"""

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Patch

plt.rcParams.update({
    'font.family': 'serif', 'font.size': 11, 'axes.labelsize': 12,
    'axes.titlesize': 13, 'xtick.labelsize': 10, 'ytick.labelsize': 10,
    'legend.fontsize': 10, 'figure.dpi': 300, 'savefig.dpi': 300,
    'savefig.bbox': 'tight', 'axes.spines.top': False, 'axes.spines.right': False,
    'axes.linewidth': 0.8, 'lines.linewidth': 1.5, 'lines.markersize': 7,
})

# === DATA ===
conditions_main = [
    'Null\n($K$=1)', 'Weak\n($K$=2)', 'Medium\n($K$=2)', 'Strong\n($K$=2)',
    'Strong\n($K$=3)', 'Moderate\n($K$=3)', 'Strong\n($K$=4)', 'Moderate\n($K$=4)',
]
rf_acc  = [100, 86, 100, 100, 93, 100, 100, 68]
mlp_acc = [100, 40, 100, 100, 88, 100, 100, 82]
bic_acc = [None, 15, 100, 100, 86, 31, 4, 1]

features = [
    'Var($t$=4)', 'Var($t$=3)', 'Dip($t$=4)', 'Var($t$=2)',
    '$Q_{10}$($t$=4)', 'Var($t$=1)', '$Q_{10}$($t$=3)', 'Kurt($t$=4)',
    'Dip($t$=3)', 'Kurt($t$=3)', '$Q_{10}$($t$=2)', 'Var($t$=0)',
    '$Q_{90}$($t$=4)', 'Kurt($t$=2)', '$Q_{10}$($t$=1)'
]
importance = [2607.4, 1913.6, 1568.2, 1541.6, 1522.0, 1158.0,
              969.6, 860.2, 789.3, 741.3, 723.9, 609.2, 441.8, 358.6, 343.4]
feat_type = ['var','var','dip','var','q10','var','q10','kurt',
             'dip','kurt','q10','var','q90','kurt','q10']

sep_labels_k2 = ['Weak\n($d$=0.57)', 'Medium\n($d$=1.42)', 'Strong\n($d$=2.84)']
rf_k2_sep = [86, 100, 100]; mlp_k2_sep = [40, 100, 100]; bic_k2_sep = [15, 100, 100]
sep_labels_k3 = ['Weak\n(gap=1.5)', 'Moderate\n(gap=2.0)', 'Strong\n(gap=2.5)']
rf_k3_sep = [2, 100, 93]; mlp_k3_sep = [24, 100, 88]; bic_k3_sep = [None, 31, 86]
sep_labels_k4 = ['Weak\n(gap=1.5)', 'Moderate\n(gap=1.8)', 'Strong\n(gap=2.0)']
rf_k4_sep = [0, 68, 100]; mlp_k4_sep = [1, 82, 100]; bic_k4_sep = [None, 1, 4]

robust_conditions = ['$K$=2\nweak', '$K$=3\nmoderate', '$K$=4\nmoderate']
rf_normal = [86, 100, 68]; rf_t3 = [80, 100, 73]
mlp_normal = [40, 100, 82]; mlp_t3 = [37, 81, 82]

imbal_labels = ['50/50', '70/30', '90/10']
rf_imbal_weak = [86, 53, 0]; rf_imbal_med = [100, 100, 94]

confusion_data = {
    'K2 weak': {'K1': 14, 'K2': 86, 'K3': 0, 'K4': 0},
    'K3 weak': {'K1': 0, 'K2': 98, 'K3': 2, 'K4': 0},
    'K4 weak': {'K1': 0, 'K2': 0, 'K3': 100, 'K4': 0},
    'K2 moderate': {'K1': 0, 'K2': 100, 'K3': 0, 'K4': 0},
    'K3 moderate': {'K1': 0, 'K2': 0, 'K3': 100, 'K4': 0},
    'K4 moderate': {'K1': 0, 'K2': 0, 'K3': 32, 'K4': 68},
}

diag_features = ['Kurtosis\n($t$=4)', '$Q_{10}$\n($t$=4)', '$Q_{10}$\n($t$=3)',
                  '$Q_{10}$\n($t$=2)', '$Q_{90}$\n($t$=4)', 'Dip\n($t$=4)']
d_k3k4 = [1.05, 1.85, 1.84, 1.75, 1.36, 0.40]
d_k2k3 = [5.87, 0.47, 0.77, 1.14, 0.56, 7.31]

# ======================================================================
# FIGURE 1 - FIXED: legend to upper-right, away from low BIC points
# ======================================================================
fig, ax = plt.subplots(figsize=(7.5, 4.5))
x = np.arange(len(conditions_main))
w = 0.25
ax.scatter(x - w, rf_acc, marker='o', s=60, color='black', zorder=5, label='Random Forest')
ax.scatter(x, mlp_acc, marker='^', s=60, facecolors='none', edgecolors='black', linewidths=1.2, zorder=5, label='MLP')
bic_x = [i for i, v in enumerate(bic_acc) if v is not None]
bic_y = [v for v in bic_acc if v is not None]
ax.scatter([x[i] + w for i in bic_x], bic_y, marker='x', s=70, color='0.4', linewidths=1.8, zorder=5, label='BIC$_J$')
for i in range(len(x)):
    vals = [rf_acc[i], mlp_acc[i]]; xs_line = [x[i] - w, x[i]]
    if bic_acc[i] is not None: vals.append(bic_acc[i]); xs_line.append(x[i] + w)
    ax.plot(xs_line, vals, '-', color='gray', linewidth=0.5, zorder=1)
ax.axhline(y=25, linestyle=':', color='gray', linewidth=0.8, zorder=0)
ax.text(len(x) - 0.5, 27, 'Chance', fontsize=8, color='gray', ha='right')
ax.set_xticks(x); ax.set_xticklabels(conditions_main, fontsize=9)
ax.set_ylabel('Accuracy (%)'); ax.set_ylim(-5, 115)
# Legend in upper-right where there's space (all points there are at 100)
ax.legend(loc='upper right', bbox_to_anchor=(1.0, 0.85),
          frameon=True, edgecolor='gray', fancybox=False)
for sep in [0.5, 3.5, 5.5]:
    ax.axvline(x=sep, linestyle='--', color='lightgray', linewidth=0.6, zorder=0)
plt.tight_layout()
plt.savefig('fig1_accuracy_comparison.png'); plt.savefig('fig1_accuracy_comparison.pdf'); plt.close()
print("+ Figure 1")

# ======================================================================
# FIGURE 2 - Feature importance (already fixed in v2)
# ======================================================================
fig, ax = plt.subplots(figsize=(6.5, 5.5))
y_pos = np.arange(len(features))[::-1]
fill_map = {'var': '0.3', 'kurt': '0.55', 'dip': '0.0', 'q10': '0.75', 'q90': '0.9'}
colors = [fill_map[ft] for ft in feat_type]
ax.barh(y_pos, importance, height=0.7, color=colors, edgecolor='black', linewidth=0.5)
ax.set_yticks(y_pos); ax.set_yticklabels(features, fontsize=9)
ax.set_xlabel('Mean Decrease in Gini Impurity')
legend_elements = [
    Patch(facecolor='0.3', edgecolor='black', linewidth=0.5, label='Variance'),
    Patch(facecolor='0.55', edgecolor='black', linewidth=0.5, label='Kurtosis'),
    Patch(facecolor='0.0', edgecolor='black', linewidth=0.5, label='Dip test'),
    Patch(facecolor='0.75', edgecolor='black', linewidth=0.5, label='$Q_{10}$'),
    Patch(facecolor='0.9', edgecolor='black', linewidth=0.5, label='$Q_{90}$'),
]
ax.legend(handles=legend_elements, loc='upper right', bbox_to_anchor=(1.0, 0.45),
          frameon=True, edgecolor='gray', fancybox=False, fontsize=9)
plt.tight_layout()
plt.savefig('fig2_feature_importance.png'); plt.savefig('fig2_feature_importance.pdf'); plt.close()
print("+ Figure 2")

# ======================================================================
# FIGURE 3 - FIXED: BIC markers much larger, darker, with labels
# ======================================================================
fig, axes = plt.subplots(1, 3, figsize=(9, 4), sharey=True)
for idx, (ax, title, labels, rf_vals, mlp_vals, bic_vals) in enumerate([
    (axes[0], '$K$ = 2', sep_labels_k2, rf_k2_sep, mlp_k2_sep, bic_k2_sep),
    (axes[1], '$K$ = 3', sep_labels_k3, rf_k3_sep, mlp_k3_sep, bic_k3_sep),
    (axes[2], '$K$ = 4', sep_labels_k4, rf_k4_sep, mlp_k4_sep, bic_k4_sep),
]):
    x = np.arange(len(labels))
    ax.plot(x, rf_vals, 'o-', color='black', label='RF', markersize=8, zorder=4)
    ax.plot(x, mlp_vals, '^--', color='black', markerfacecolor='none', markersize=8,
            label='MLP', zorder=3)
    if bic_vals is not None:
        bic_x_valid = [i for i, v in enumerate(bic_vals) if v is not None]
        bic_y_valid = [v for v in bic_vals if v is not None]
        if bic_y_valid:
            ax.plot(bic_x_valid, bic_y_valid, 'x:', color='0.4', markersize=10,
                    markeredgewidth=2.5, linewidth=1.5, label='BIC$_J$', zorder=5)
            # Add value labels next to BIC points for visibility
            for bx, by in zip(bic_x_valid, bic_y_valid):
                if by < 50:  # Only label low BIC values where they're hard to see
                    ax.annotate(f'{by}%', (bx, by), textcoords="offset points",
                                xytext=(8, 5), fontsize=8, color='0.4')
    ax.set_xticks(x); ax.set_xticklabels(labels, fontsize=8)
    ax.set_title(title, fontsize=12); ax.set_ylim(-5, 115)
    ax.axhline(y=25, linestyle=':', color='lightgray', linewidth=0.7)
    if idx == 0:
        ax.set_ylabel('Accuracy (%)')
        ax.legend(frameon=True, edgecolor='gray', fancybox=False, fontsize=9,
                  loc='center left')
plt.tight_layout()
plt.savefig('fig3_separation_gradient.png'); plt.savefig('fig3_separation_gradient.pdf'); plt.close()
print("+ Figure 3")

# ======================================================================
# FIGURE 4 - Robustness (already fixed in v2)
# ======================================================================
fig, ax = plt.subplots(figsize=(5.5, 4.0))
x = np.arange(len(robust_conditions))
w = 0.18
ax.bar(x - w*1.5, rf_normal, width=w, color='0.3', edgecolor='black', linewidth=0.5, label='RF (Normal)')
ax.bar(x - w*0.5, rf_t3, width=w, color='0.3', edgecolor='black', linewidth=0.5, hatch='///', label='RF ($t_3$)')
ax.bar(x + w*0.5, mlp_normal, width=w, color='0.7', edgecolor='black', linewidth=0.5, label='MLP (Normal)')
ax.bar(x + w*1.5, mlp_t3, width=w, color='0.7', edgecolor='black', linewidth=0.5, hatch='///', label='MLP ($t_3$)')
ax.set_xticks(x); ax.set_xticklabels(robust_conditions, fontsize=10)
ax.set_ylabel('Accuracy (%)')
ax.set_ylim(0, 125)
ax.legend(loc='upper center', bbox_to_anchor=(0.5, 1.0),
          frameon=True, edgecolor='gray', fancybox=False, fontsize=8, ncol=2)
plt.tight_layout()
plt.savefig('fig4_robustness.png'); plt.savefig('fig4_robustness.pdf'); plt.close()
print("+ Figure 4")

# ======================================================================
# FIGURE 5 - Class imbalance (unchanged)
# ======================================================================
fig, ax = plt.subplots(figsize=(4.5, 3.5))
x = np.arange(len(imbal_labels))
ax.plot(x, rf_imbal_weak, 'o-', color='black', label='Weak separation')
ax.plot(x, rf_imbal_med, 's--', color='black', markerfacecolor='none', markersize=8, label='Medium separation')
ax.set_xticks(x); ax.set_xticklabels(imbal_labels)
ax.set_xlabel('Class proportions ($\\pi_1$ / $\\pi_2$)')
ax.set_ylabel('RF Accuracy (%)')
ax.set_ylim(-5, 110)
ax.legend(frameon=True, edgecolor='gray', fancybox=False)
plt.tight_layout()
plt.savefig('fig5_class_imbalance.png'); plt.savefig('fig5_class_imbalance.pdf'); plt.close()
print("+ Figure 5")

# ======================================================================
# FIGURE 6 - FIXED: legend outside plot area
# ======================================================================
fig, ax = plt.subplots(figsize=(6.5, 4.0))  # taller for legend space
cond_labels = list(confusion_data.keys())
n_cond = len(cond_labels)
y_pos = np.arange(n_cond)
shade_map = {'K1': '0.85', 'K2': '0.6', 'K3': '0.35', 'K4': '0.1'}
for k_label in ['K1', 'K2', 'K3', 'K4']:
    vals = [confusion_data[c][k_label] for c in cond_labels]
    left = np.zeros(n_cond)
    for prev_k in ['K1', 'K2', 'K3', 'K4']:
        if prev_k == k_label: break
        left += [confusion_data[c][prev_k] for c in cond_labels]
    ax.barh(y_pos, vals, left=left, height=0.6, color=shade_map[k_label],
            edgecolor='black', linewidth=0.5, label=f'Predicted {k_label}')
ax.set_yticks(y_pos); ax.set_yticklabels(cond_labels, fontsize=9)
ax.set_xlabel('Datasets (out of 100)')
# Place legend below the plot
ax.legend(loc='upper center', bbox_to_anchor=(0.5, -0.12),
          frameon=True, edgecolor='gray', fancybox=False, fontsize=9, ncol=4)
plt.tight_layout()
plt.savefig('fig6_confusion_patterns.png'); plt.savefig('fig6_confusion_patterns.pdf'); plt.close()
print("+ Figure 6")

# ======================================================================
# FIGURE 7 - Feature diagnostic (already fixed in v2)
# ======================================================================
fig, ax = plt.subplots(figsize=(6, 3.5))
x = np.arange(len(diag_features))
w = 0.3
ax.bar(x - w/2, d_k2k3, width=w, color='0.3', edgecolor='black', linewidth=0.5, label='$K$=2 vs $K$=3')
ax.bar(x + w/2, d_k3k4, width=w, color='0.7', edgecolor='black', linewidth=0.5, label='$K$=3 vs $K$=4')
ax.axhline(y=1.5, linestyle='--', color='gray', linewidth=0.7)
ax.text(len(x) - 0.5, 1.65, '$d$ = 1.5', fontsize=8, color='gray', ha='right')
ax.set_xticks(x); ax.set_xticklabels(diag_features, fontsize=9)
ax.set_ylabel("Cohen's $d$")
ax.legend(loc='upper left', frameon=True, edgecolor='gray', fancybox=False, fontsize=9)
plt.tight_layout()
plt.savefig('fig7_feature_diagnostic.png'); plt.savefig('fig7_feature_diagnostic.pdf'); plt.close()
print("+ Figure 7")

print("\nAll 7 figures saved.")
