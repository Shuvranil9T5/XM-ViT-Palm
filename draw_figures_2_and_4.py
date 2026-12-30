
import matplotlib.pyplot as plt
from pathlib import Path
from matplotlib.patches import (
    FancyBboxPatch,
    FancyArrowPatch
)

# ==============================================
# PUBLICATION SETTINGS
# ==============================================

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "font.weight": "normal",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "svg.fonttype": "none",
    "figure.facecolor": "white",
    "savefig.facecolor": "white",
    "figure.dpi": 300,
    "savefig.dpi": 600
})

OUT = Path(__file__).resolve().parent

NAVY = "#19334C"
INK = "#24364B"
BLUE = "#DDEBF4"
TEAL = "#E0F0EC"
SAND = "#F7EBD8"
WHITE = "#FFFFFF"
LINE = "#53697E"
GRAY = "#617182"


# ==============================================
# COMMON DRAWING FUNCTIONS
# ==============================================

def canvas(w, h):

    fig = plt.figure(figsize=(w, h))
    ax = fig.add_axes([0, 0, 1, 1])

    ax.set_xlim(0, w)
    ax.set_ylim(0, h)
    ax.set_aspect("equal")
    ax.axis("off")

    return fig, ax


def rect(ax, x, y, w, h,
         fill=WHITE, edge=NAVY,
         lw=1, dashed=False):

    patch = FancyBboxPatch(
        (x, y), w, h,
        boxstyle="round,pad=0.025,rounding_size=0.07",
        facecolor=fill,
        edgecolor=edge,
        linewidth=lw,
        linestyle="--" if dashed else "-",
        zorder=2
    )

    ax.add_patch(patch)


def text(ax, x, y, content,
         size=10, bold=False,
         color=INK, ha="center", va="center"):

    ax.text(
        x, y,
        content,
        fontsize=size,
        fontweight="bold" if bold else "normal",
        color=color,
        ha=ha,
        va=va,
        zorder=3,
        linespacing=1.15
    )


def line(ax, points, color=LINE, lw=1.15):

    ax.plot(
        [p[0] for p in points],
        [p[1] for p in points],
        color=color,
        linewidth=lw,
        zorder=1,
        solid_capstyle="round"
    )


def arrow(ax, start, end, lw=1.15):

    ax.add_patch(
        FancyArrowPatch(
            start,
            end,
            arrowstyle="-|>",
            mutation_scale=10,
            linewidth=lw,
            color=LINE,
            shrinkA=0,
            shrinkB=0,
            zorder=1
        )
    )


def save(fig, name):

    for ext in ["pdf", "svg", "png"]:

        fig.savefig(
            OUT / f"{name}.{ext}",
            dpi=600,
            bbox_inches="tight",
            pad_inches=0.04,
            facecolor="white"
        )

    plt.close(fig)

    print(f"Created {name}.pdf, .svg and .png")


# ==============================================
# FIGURE 2
# EVIDENCE-AWARE REVIEW WORKFLOW
# ==============================================

fig, ax = canvas(7.2, 5.5)

# Stage 1: Literature identification and screening

top_y = 4.77
top_h = 0.57

stages = [
    (
        0.20,
        "Literature search",
        "Database and citation search"
    ),
    (
        2.55,
        "Title / abstract screening",
        "Task and acquisition modality"
    ),
    (
        4.90,
        "Full-text review",
        "Eligibility and data extraction"
    )
]

for x, title, subtitle in stages:

    rect(
        ax,
        x, top_y,
        2.10, top_h,
        fill=BLUE
    )

    text(
        ax,
        x+1.05,
        top_y+0.375,
        title,
        size=9.75,
        bold=True
    )

    text(
        ax,
        x+1.05,
        top_y+0.16,
        subtitle,
        size=8.05,
        color=GRAY
    )

# Connect literature review stages

arrow(ax, (2.30, 5.055), (2.55, 5.055))
arrow(ax, (4.65, 5.055), (4.90, 5.055))
arrow(ax, (5.95, 4.77), (5.95, 4.49))


# ==============================================
# STAGE 2: STRUCTURED DATA EXTRACTION
# ==============================================

rect(
    ax,
    0.20, 3.23,
    6.80, 1.25,
    fill=WHITE,
    edge="#89A1B4"
)

text(
    ax,
    3.60, 4.31,
    "Structured extraction fields",
    size=10.7,
    bold=True,
    color=NAVY
)

columns = [
    (
        0.35,
        "Acquisition and data",
        "Capture, subjects, hands,\n"
        "image count, ROI, resolution,\n"
        "labels and split unit"
    ),
    (
        2.59,
        "Model and training",
        "Architecture, pretraining,\n"
        "loss, optimizer and compute"
    ),
    (
        4.83,
        "Evaluation protocol",
        "Metrics, gallery, threshold,\n"
        "uncertainty and external\n"
        "validation"
    )
]

for x, title, details in columns:

    rect(
        ax,
        x, 3.35,
        2.02, 0.80,
        fill=BLUE,
        edge="#9AB3C6",
        lw=0.7
    )

    text(
        ax,
        x+1.01, 3.99,
        title,
        size=9.0,
        bold=True
    )

    text(
        ax,
        x+1.01, 3.66,
        details,
        size=8.25
    )

arrow(ax, (3.60, 3.23), (3.60, 2.93))


# ==============================================
# STAGE 3: EVIDENCE LEVEL CLASSIFICATION
# ==============================================

rect(
    ax,
    0.20, 1.49,
    6.80, 1.44,
    fill=WHITE,
    edge="#89A1B4"
)

text(
    ax,
    3.60, 2.76,
    "Assign evidence level",
    size=10.7,
    bold=True,
    color=NAVY
)

levels = [
    (
        0.34,
        "E1",
        "Direct latent palms\n"
        "Published protocol",
        TEAL
    ),
    (
        2.00,
        "E2",
        "Controlled or\n"
        "contactless palms",
        BLUE
    ),
    (
        3.66,
        "E3",
        "Transferable\n"
        "fingerprint research",
        BLUE
    ),
    (
        5.32,
        "E4",
        "General vision /\n"
        "architectural assumptions",
        BLUE
    )
]

for x, label, details, fill in levels:

    rect(
        ax,
        x, 1.92,
        1.54, 0.66,
        fill=fill,
        edge="#7893A7",
        lw=0.8
    )

    text(
        ax,
        x+0.77, 2.42,
        label,
        size=10.3,
        bold=True,
        color=NAVY
    )

    text(
        ax,
        x+0.77, 2.13,
        details,
        size=8.1
    )

text(
    ax,
    3.60, 1.68,
    "Only E1 directly supports forensic latent-palm performance claims.",
    size=9.1,
    bold=True,
    color=NAVY
)

arrow(ax, (3.60, 1.49), (3.60, 1.19))


# ==============================================
# STAGE 4: EVIDENCE-AWARE SYNTHESIS
# ==============================================

rect(
    ax,
    0.74, 0.18,
    5.72, 1.00,
    fill=SAND
)

text(
    ax,
    3.60, 0.94,
    "Evidence-aware synthesis",
    size=11,
    bold=True
)

text(
    ax,
    3.60, 0.61,
    "Narrative and tabular comparison of methods and protocols",
    size=9
)

text(
    ax,
    3.60, 0.34,
    "Comparable quantitative results only; no imputation of missing metrics.",
    size=8.8,
    color=GRAY
)

save(fig, "figure2_evidence_workflow_enhanced")


# ==============================================
# FIGURE 4
# TRANSFORMER EVOLUTION AND RESEARCH ROADMAP
# ==============================================

fig, ax = canvas(7.2, 5.22)

# Timeline milestones
# Year groupings follow the original manuscript.

milestones = [

    (
        "2017",
        "Transformer",
        "Self-attention architecture",
        BLUE
    ),

    (
        "2020",
        "Vision Transformer (ViT)",
        "Image patch tokenization and global attention",
        BLUE
    ),

    (
        "2021",
        "DeiT · Swin · PVT · CvT · SegFormer",
        "Efficient training, local/multiscale features and dense prediction",
        BLUE
    ),

    (
        "2022",
        "BEiT · MAE · MaxViT",
        "Masked pretraining and expanded attention designs",
        BLUE
    ),

    (
        "2023",
        "DINOv2",
        "Self-supervised visual representations",
        BLUE
    ),

    (
        "2024–26",
        "Palm-specific adaptation (research direction)",
        "Ridge-aware representation and latent-palm validation",
        SAND
    )

]


# ==============================================
# TIMELINE LAYOUT
# ==============================================

row_h = 0.65
gap = 0.16
y0 = 4.41

ys = [
    y0-i*(row_h+gap)
    for i in range(len(milestones))
]

dots = [
    y+row_h/2
    for y in ys
]

# Continuous timeline for established milestones

line(
    ax,
    [(1.15, dots[0]), (1.15, dots[-2])],
    lw=1.6
)

# Dashed line for palm-specific research direction

ax.plot(
    [1.15, 1.15],
    [dots[-2], dots[-1]],
    color=LINE,
    linewidth=1.4,
    linestyle="--",
    zorder=1
)

arrow(
    ax,
    (1.15, dots[-1]),
    (1.15, 0.16)
)


# ==============================================
# DRAW TIMELINE MILESTONES
# ==============================================

for i, (year, title, description, fill) in enumerate(milestones):

    y = ys[i]
    cy = dots[i]

    # Year label

    text(
        ax,
        0.96, cy,
        year,
        size=10,
        bold=True,
        color=NAVY,
        ha="right"
    )

    # Timeline marker

    ax.scatter(
        [1.15],
        [cy],
        s=37,
        color=NAVY if i < 5 else "#B2803E",
        edgecolor=WHITE,
        linewidth=0.7,
        zorder=3
    )

    # Connector

    line(
        ax,
        [(1.15, cy), (1.36, cy)],
        lw=1
    )

    # Architecture block

    rect(
        ax,
        1.36, y,
        5.62, row_h,
        fill=fill,
        dashed=(i == 5)
    )

    # Architecture title

    text(
        ax,
        1.54, y+0.435,
        title,
        size=10.3,
        bold=True,
        color=NAVY,
        ha="left"
    )

    # Architecture contribution

    text(
        ax,
        1.54, y+0.175,
        description,
        size=9.15,
        color=INK,
        ha="left"
    )

save(fig, "figure4_transformer_evolution_enhanced")


# ==============================================
# COMPLETION
# ==============================================

print("\n" + "="*50)
print("Figures 2 and 4 generated successfully!")
print("Formats: PDF, SVG and PNG")
print("Raster resolution: 600 DPI")
print("="*50)
