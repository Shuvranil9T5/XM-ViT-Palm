
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import MultipleLocator

# ==========================================
# PUBLICATION SETTINGS
# ==========================================

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "DejaVu Serif"],
    "font.size": 10,
    "axes.titlesize": 11,
    "axes.labelsize": 10,
    "axes.titleweight": "bold",
    "axes.linewidth": 0.8,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "legend.fontsize": 9,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "figure.dpi": 300,
    "savefig.dpi": 600,
    "figure.facecolor": "white",
    "axes.facecolor": "white"
})

# ==========================================
# EXPERIMENTAL DATA
# ==========================================

tasks = ["Gender", "Age group", "Ethnicity"]

accuracy = np.array([93.27, 79.52, 33.18])
macro_f1 = np.array([92.97, 66.74, 24.22])

dataset = np.array([3035, 661, 669])
total_images = dataset.sum()
total_subjects = 447
test_images = 669
age_mae = 4.29

# Colour-blind-friendly palette
NAVY = "#17365D"
BLUE = "#0072B2"
ORANGE = "#E69F00"
GREEN = "#009E73"
GREY = "#555555"
LIGHT_GREY = "#D9D9D9"

# ==========================================
# FIGURE LAYOUT
# ==========================================

fig = plt.figure(figsize=(7.2, 5.8))

gs = fig.add_gridspec(
    2, 2,
    height_ratios=[1, 1.25],
    hspace=0.55,
    wspace=0.35
)

ax1 = fig.add_subplot(gs[0, 0])
ax2 = fig.add_subplot(gs[0, 1])
ax3 = fig.add_subplot(gs[1, :])

# ==========================================
# PANEL (a): DATASET DISTRIBUTION
# ==========================================

ax1.set_title(
    "(a) Subject-disjoint dataset",
    loc="left",
    pad=12
)

labels = ["Training", "Validation", "Testing"]
colors = [BLUE, ORANGE, GREEN]

wedges, _ = ax1.pie(
    dataset,
    colors=colors,
    startangle=90,
    counterclock=False,
    radius=1.0,
    wedgeprops={
        "width": 0.32,
        "edgecolor": "white",
        "linewidth": 1.5
    }
)

ax1.text(
    0, 0.18,
    f"{total_images:,}",
    ha="center",
    va="center",
    fontsize=18,
    fontweight="bold",
    color=NAVY
)

ax1.text(
    0, -0.06,
    "Palm images",
    ha="center",
    fontsize=9,
    color=GREY
)

ax1.text(
    0, -0.30,
    f"{total_subjects} subjects",
    ha="center",
    fontsize=9,
    color=GREY
)

legend_labels = [
    f"{name}: {count:,} ({count/total_images*100:.1f}%)"
    for name, count in zip(labels, dataset)
]

ax1.legend(
    wedges,
    legend_labels,
    loc="upper center",
    bbox_to_anchor=(0.5, -0.03),
    frameon=False,
    fontsize=8,
    handlelength=1.2,
    labelspacing=0.5
)

ax1.set_aspect("equal")

# ==========================================
# PANEL (b): AGE REGRESSION
# ==========================================

ax2.set_title(
    "(b) Age-regression performance",
    loc="left",
    pad=12
)

ax2.set_xlim(0, 1)
ax2.set_ylim(0, 1)
ax2.axis("off")

ax2.text(
    0.5, 0.78,
    "Mean absolute error",
    ha="center",
    fontsize=11,
    color=GREY
)

ax2.text(
    0.5, 0.52,
    f"{age_mae:.2f}",
    ha="center",
    va="center",
    fontsize=36,
    fontweight="bold",
    color=NAVY
)

ax2.text(
    0.5, 0.32,
    "years",
    ha="center",
    fontsize=12,
    color=GREY
)

ax2.plot(
    [0.12, 0.88],
    [0.23, 0.23],
    color=LIGHT_GREY,
    linewidth=0.8
)

ax2.text(
    0.5, 0.12,
    f"Held-out test partition: {test_images} images",
    ha="center",
    fontsize=9,
    color=GREY
)

# ==========================================
# PANEL (c): CLASSIFICATION PERFORMANCE
# ==========================================

def classification_plot(ax):

    x = np.arange(len(tasks))
    width = 0.32

    bars1 = ax.bar(
        x - width / 2,
        accuracy,
        width,
        label="Accuracy",
        color=BLUE,
        edgecolor="black",
        linewidth=0.6,
        zorder=3
    )

    bars2 = ax.bar(
        x + width / 2,
        macro_f1,
        width,
        label="Macro F1-score",
        color=ORANGE,
        edgecolor="black",
        linewidth=0.6,
        hatch="//",
        zorder=3
    )

    ax.bar_label(
        bars1,
        fmt="%.2f",
        padding=4,
        fontsize=8
    )

    ax.bar_label(
        bars2,
        fmt="%.2f",
        padding=4,
        fontsize=8
    )

    ax.set_xticks(x)
    ax.set_xticklabels(tasks)

    ax.set_ylabel("Performance (%)")
    ax.set_ylim(0, 108)
    ax.set_xlim(-0.55, 2.55)

    ax.yaxis.set_major_locator(MultipleLocator(20))

    ax.grid(
        axis="y",
        color=LIGHT_GREY,
        linestyle="--",
        linewidth=0.6,
        zorder=0
    )

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    ax.tick_params(
        axis="both",
        direction="out",
        length=3,
        width=0.7
    )

    ax.legend(
        loc="upper right",
        frameon=False,
        fontsize=8
    )

    ax.set_axisbelow(True)


classification_plot(ax3)

ax3.set_title(
    "(c) Classification performance",
    loc="left",
    pad=10
)

fig.subplots_adjust(
    left=0.10,
    right=0.97,
    top=0.94,
    bottom=0.08
)

# ==========================================
# EXPORT FIGURE 5
# ==========================================

fig.savefig(
    "xmvit_empirical_overview.pdf",
    bbox_inches="tight",
    pad_inches=0.08
)

fig.savefig(
    "xmvit_empirical_overview.png",
    dpi=600,
    bbox_inches="tight",
    pad_inches=0.08
)

fig.savefig(
    "xmvit_empirical_overview.svg",
    bbox_inches="tight",
    pad_inches=0.08
)

fig.savefig(
    "xmvit_empirical_overview.tiff",
    dpi=600,
    bbox_inches="tight",
    pad_inches=0.08,
    pil_kwargs={"compression": "tiff_lzw"}
)

plt.close(fig)

# ==========================================
# FIGURE 6: STANDALONE CLASSIFICATION
# ==========================================

fig, ax = plt.subplots(figsize=(7.2, 3.6))

classification_plot(ax)

fig.tight_layout()

fig.savefig(
    "xmvit_classification_results.pdf",
    bbox_inches="tight",
    pad_inches=0.08
)

fig.savefig(
    "xmvit_classification_results.png",
    dpi=600,
    bbox_inches="tight"
)

fig.savefig(
    "xmvit_classification_results.svg",
    bbox_inches="tight"
)

fig.savefig(
    "xmvit_classification_results.tiff",
    dpi=600,
    bbox_inches="tight",
    pil_kwargs={"compression": "tiff_lzw"}
)

plt.close(fig)

print("=" * 50)
print("XM-ViT publication figures generated successfully")
print("=" * 50)
print("Formats: PDF, PNG, SVG and TIFF")
print("Raster resolution: 600 DPI")
print(f"Dataset: {total_images:,} images")
print(f"Subjects: {total_subjects}")
print(f"Age regression MAE: {age_mae} years")
