"""
Figure: Two-stage workflow for applied researchers.
Grayscale, no color, publication quality.
Run: python gen_workflow.py
"""

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

plt.rcParams.update({
    'font.family': 'serif',
    'font.size': 9,
    'figure.dpi': 300,
    'savefig.dpi': 300,
    'savefig.bbox': 'tight',
})

fig, ax = plt.subplots(figsize=(10, 5.5))
ax.set_xlim(0, 10)
ax.set_ylim(0, 5.5)
ax.axis('off')

# ---- Helper functions ----
def draw_box(ax, x, y, w, h, text, style='round', fill='white', lw=1.0, fontsize=8, bold=False):
    box = FancyBboxPatch((x - w/2, y - h/2), w, h,
                          boxstyle=f"round,pad=0.15" if style == 'round' else f"square,pad=0.1",
                          facecolor=fill, edgecolor='black', linewidth=lw)
    ax.add_patch(box)
    weight = 'bold' if bold else 'normal'
    ax.text(x, y, text, ha='center', va='center', fontsize=fontsize,
            fontweight=weight, wrap=True,
            bbox=dict(facecolor='none', edgecolor='none'))

def draw_diamond(ax, x, y, w, h, text, fill='0.92', fontsize=7.5):
    diamond = plt.Polygon([(x, y+h/2), (x+w/2, y), (x, y-h/2), (x-w/2, y)],
                           facecolor=fill, edgecolor='black', linewidth=1.0)
    ax.add_patch(diamond)
    ax.text(x, y, text, ha='center', va='center', fontsize=fontsize)

def arrow(ax, x1, y1, x2, y2, label='', label_side='above'):
    ax.annotate('', xy=(x2, y2), xytext=(x1, y1),
                arrowprops=dict(arrowstyle='->', color='black', lw=1.2))
    if label:
        mx, my = (x1+x2)/2, (y1+y2)/2
        offset = 0.12 if label_side == 'above' else -0.12
        ax.text(mx, my + offset, label, ha='center', va='center',
                fontsize=7, fontstyle='italic', color='0.3')

# ======================================================================
# STAGE 1 (top row)
# ======================================================================
stage1_y = 4.3

# Stage 1 label
ax.text(0.3, stage1_y + 0.6, 'Stage 1', fontsize=10, fontweight='bold',
        fontstyle='italic', color='0.3')

# Box 1: Fit models
draw_box(ax, 1.5, stage1_y, 2.2, 0.9,
         'Fit GMMs\n$K = 1, 2, 3, \\ldots$\nCompute BIC$_J$, WAIC,\nor LOO-CV',
         fill='0.95', fontsize=8, bold=False)

# Diamond: Ambiguous?
draw_diamond(ax, 4.2, stage1_y, 1.6, 0.9, 'Red flags?', fill='0.88')

# Box: Traditional decision (no ambiguity)
draw_box(ax, 7.0, stage1_y, 2.4, 0.7,
         'Adopt $K$ favored by\ntraditional criteria',
         fill='white', fontsize=8)

# Arrows stage 1
arrow(ax, 2.6, stage1_y, 3.4, stage1_y)
arrow(ax, 5.0, stage1_y, 5.8, stage1_y, 'No')

# ======================================================================
# Red flags box (middle, connecting)
# ======================================================================
flag_y = 2.8
ax.text(4.2, flag_y + 0.75, 'Yes', ha='center', fontsize=7,
        fontstyle='italic', color='0.3')
# Arrow down from diamond
arrow(ax, 4.2, stage1_y - 0.45, 4.2, flag_y + 0.45)

# Red flags detail box
draw_box(ax, 4.2, flag_y, 2.6, 0.7,
         'Red flags:\n$\\bullet$ $\\Delta$BIC $< 5$  $\\bullet$ Criteria disagree\n$\\bullet$ Near-zero $\\hat{\\pi}_k$  $\\bullet$ Numerical issues',
         fill='0.95', fontsize=7, style='round')

# ======================================================================
# STAGE 2 (bottom row)
# ======================================================================
stage2_y = 1.3

ax.text(0.3, stage2_y + 0.6, 'Stage 2', fontsize=10, fontweight='bold',
        fontstyle='italic', color='0.3')

# Arrow down from red flags
arrow(ax, 4.2, flag_y - 0.35, 4.2, stage2_y + 0.45)

# Box: Extract statistics
draw_box(ax, 1.8, stage2_y, 2.4, 0.7,
         'Extract 32 summary\nstatistics from raw data',
         fill='0.95', fontsize=8)

# Box: Classify
draw_box(ax, 4.8, stage2_y, 2.0, 0.7,
         'Input to pre-trained\nRandom Forest',
         fill='0.85', fontsize=8, bold=False)

# Box: Decision
draw_box(ax, 7.8, stage2_y, 2.4, 0.7,
         'Adopt $\\hat{K}$ from RF\n(conservative tie-breaker)',
         fill='white', fontsize=8)

# Arrows stage 2
arrow(ax, 3.0, stage2_y, 3.8, stage2_y)
arrow(ax, 5.8, stage2_y, 6.6, stage2_y)

# Connect red flags to extract box
arrow(ax, 4.2, flag_y - 0.35, 1.8, stage2_y + 0.35)

# ======================================================================
# Annotation: what the 32 statistics are
# ======================================================================
ax.text(1.8, stage2_y - 0.6,
        'Mean, Var, Skew, Kurt ($\\times$5 time points)\n'
        '$Q_{10}$, $Q_{90}$ ($\\times$5), Dip ($t$=3, $t$=4)',
        ha='center', va='top', fontsize=6.5, color='0.4',
        fontstyle='italic')

# ======================================================================
# Dashed box around stage 2
# ======================================================================
stage2_box = FancyBboxPatch((0.3, 0.45), 9.2, 1.65,
                             boxstyle="round,pad=0.1",
                             facecolor='none', edgecolor='0.5',
                             linewidth=0.8, linestyle='--')
ax.add_patch(stage2_box)
ax.text(9.3, 0.55, 'SBI', fontsize=8, fontstyle='italic', color='0.5',
        ha='right', va='bottom')

plt.tight_layout()
plt.savefig('fig_workflow.png', dpi=300)
plt.savefig('fig_workflow.pdf')
plt.close()
print("Saved: fig_workflow.png, fig_workflow.pdf")
