
import matplotlib.pyplot as plt
from pathlib import Path
from matplotlib.patches import (
    FancyBboxPatch,
    FancyArrowPatch,
    Rectangle,
    Circle
)

# =============================================
# PUBLICATION SETTINGS
# =============================================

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


# =============================================
# COMMON DRAWING FUNCTIONS
# =============================================

def canvas(w, h):

    fig = plt.figure(figsize=(w, h))
    ax = fig.add_axes([0, 0, 1, 1])

    ax.set_xlim(0, w)
    ax.set_ylim(0, h)
    ax.set_aspect("equal")
    ax.axis("off")

    return fig, ax


def box(ax, x, y, w, h, title,
        subtitle=None, fill=WHITE, size=10):

    patch = FancyBboxPatch(
        (x, y), w, h,
        boxstyle="round,pad=0.025,rounding_size=0.07",
        facecolor=fill,
        edgecolor=NAVY,
        linewidth=1.0,
        zorder=2
    )

    ax.add_patch(patch)

    if subtitle:

        ax.text(
            x + w/2,
            y + h*0.64,
            title,
            ha="center",
            va="center",
            fontsize=size,
            fontweight="bold",
            color=INK,
            zorder=3
        )

        ax.text(
            x + w/2,
            y + h*0.26,
            subtitle,
            ha="center",
            va="center",
            fontsize=size-1.2,
            fontweight="normal",
            color=GRAY,
            zorder=3
        )

    else:

        ax.text(
            x + w/2,
            y + h/2,
            title,
            ha="center",
            va="center",
            fontsize=size,
            fontweight="normal",
            color=INK,
            zorder=3
        )


def line(ax, points, color=LINE, lw=1.15):

    ax.plot(
        [p[0] for p in points],
        [p[1] for p in points],
        color=color,
        linewidth=lw,
        zorder=1
    )


def arrow(ax, start, end):

    ax.add_patch(
        FancyArrowPatch(
            start,
            end,
            arrowstyle="-|>",
            mutation_scale=10,
            linewidth=1.15,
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


# =============================================
# FIGURE 1
# CONCEPTUAL SURVEY SCOPE
# =============================================

fig, ax = canvas(7.2, 4.75)

# Stage 1: Input and representation

box(
    ax, 0.19, 3.94, 1.90, 0.65,
    "Latent palm evidence",
    "Probe impression",
    fill=BLUE,
    size=9.7
)

box(
    ax, 2.42, 3.94, 2.11, 0.65,
    "Quality and restoration",
    "ROI and enhancement",
    fill=BLUE,
    size=9.7
)

box(
    ax, 4.86, 3.94, 2.12, 0.65,
    "Token / feature encoding",
    "Shared representation",
    fill=BLUE,
    size=9.7
)

arrow(ax, (2.09, 4.265), (2.42, 4.265))
arrow(ax, (4.53, 4.265), (4.86, 4.265))

# Stage 2: Global and local branches

lc = 1.92
rc = 5.24
xc = 3.60

line(ax, [
    (5.92, 3.94),
    (5.92, 3.60),
    (lc, 3.60)
])

arrow(ax, (lc, 3.60), (lc, 3.32))
arrow(ax, (rc, 3.60), (rc, 3.32))

ax.scatter(
    [rc], [3.60],
    s=13,
    color=LINE,
    zorder=2
)

box(
    ax, 0.52, 2.70, 2.80, 0.62,
    "Global / regional descriptors",
    fill=TEAL,
    size=10
)

box(
    ax, 3.84, 2.70, 2.80, 0.62,
    "Dense minutiae and uncertainty",
    fill=TEAL,
    size=10
)

arrow(ax, (lc, 2.70), (lc, 2.35))

box(
    ax, 0.52, 1.80, 2.80, 0.55,
    "Coarse gallery retrieval",
    fill=TEAL
)

# Stage 3: Geometric correspondence

line(ax, [
    (lc, 1.80),
    (lc, 1.57),
    (xc, 1.57)
])

line(ax, [
    (rc, 2.70),
    (rc, 1.57),
    (xc, 1.57)
])

ax.scatter(
    [xc], [1.57],
    s=12,
    color=LINE,
    zorder=2
)

arrow(ax, (xc, 1.57), (xc, 1.34))

box(
    ax, 2.02, 0.81, 3.16, 0.53,
    "Geometric correspondence",
    fill=SAND,
    size=10.4
)

# Stage 4: Final decision

arrow(ax, (xc, 0.81), (xc, 0.58))

box(
    ax, 1.76, 0.08, 3.68, 0.50,
    "Score calibration, rank and abstention",
    fill=SAND,
    size=10
)

save(fig, "figure1_survey_scope_enhanced")


# =============================================
# FIGURE 3
# VISION TRANSFORMER ARCHITECTURE
# =============================================

fig, ax = canvas(7.2, 5.55)

# Panel headings

ax.text(
    0.18, 5.35,
    "(a) Patch embedding",
    fontsize=12,
    fontweight="bold",
    color=NAVY,
    va="center"
)

ax.text(
    3.82, 5.35,
    "(b) Pre-normalized encoder block",
    fontsize=11.5,
    fontweight="bold",
    color=NAVY,
    va="center"
)

# Panel separator

line(
    ax,
    [(3.60, 0.23), (3.60, 5.12)],
    color="#CFD9E0",
    lw=0.8
)


# =============================================
# PANEL A: PATCH EMBEDDING
# =============================================

gx = 0.28
gy = 3.53
side = 1.48

# Schematic input image

ax.add_patch(
    Rectangle(
        (gx, gy),
        side,
        side,
        facecolor="#E6EFF5",
        edgecolor=NAVY,
        linewidth=1
    )
)

# 14 x 14 patch grid

for k in range(1, 14):

    xx = gx + k*side/14
    yy = gy + k*side/14

    line(
        ax,
        [(xx, gy), (xx, gy+side)],
        color="#93A9BC",
        lw=0.46
    )

    line(
        ax,
        [(gx, yy), (gx+side, yy)],
        color="#93A9BC",
        lw=0.46
    )

# Highlight a single patch

q = side/14

ax.add_patch(
    Rectangle(
        (gx+9*q, gy+7*q),
        q,
        q,
        facecolor="#D49A45",
        edgecolor=NAVY,
        linewidth=0.65,
        zorder=2
    )
)

# Input specifications

ax.text(
    1.93, 4.80,
    "Model input",
    fontsize=10.4,
    fontweight="bold",
    color=INK,
    va="top"
)

ax.text(
    1.93, 4.53,
    "224 × 224 × 3",
    fontsize=9.7,
    color=GRAY,
    va="top"
)

ax.text(
    1.93, 4.24,
    "14 × 14 grid",
    fontsize=9.7,
    color=INK,
    va="top"
)

ax.text(
    1.93, 3.97,
    "16 × 16 patches",
    fontsize=9.7,
    color=INK,
    va="top"
)

ax.text(
    1.93, 3.70,
    "196 patches",
    fontsize=9.7,
    color=INK,
    va="top"
)

# Connect grid to linear projection

lc = 1.82

line(ax, [
    (gx+side/2, gy),
    (gx+side/2, 3.32),
    (lc, 3.32)
])

arrow(ax, (lc, 3.32), (lc, 3.15))

box(
    ax, 0.32, 2.55, 3.00, 0.60,
    "Flatten + linear projection",
    "196 patch embeddings × 768",
    fill=BLUE,
    size=10.4
)

arrow(ax, (lc, 2.55), (lc, 2.28))

# Class token and positional embedding

box(
    ax, 0.32, 1.60, 3.00, 0.68,
    "Prepend [CLS] + add position",
    "197 tokens × 768",
    fill=BLUE,
    size=10.2
)

arrow(ax, (lc, 1.60), (lc, 1.34))

# Token sequence

tokens = ["CLS", "1", "2", "...", "196"]

for i, token in enumerate(tokens):

    x = 0.33 + i*0.60

    ax.add_patch(
        Rectangle(
            (x, 0.79),
            0.54,
            0.43,
            facecolor=SAND if i == 0 else BLUE,
            edgecolor=NAVY,
            linewidth=0.8,
            zorder=2
        )
    )

    ax.text(
        x+0.27,
        1.005,
        token,
        ha="center",
        va="center",
        fontsize=9,
        color=INK
    )

ax.text(
    lc, 0.50,
    "Input sequence to encoder",
    ha="center",
    va="center",
    fontsize=10,
    color=INK
)


# =============================================
# PANEL B: TRANSFORMER ENCODER
# =============================================

cx = 5.03
right = 6.72

# Encoder input

ax.text(
    cx, 4.98,
    r"$Z_\ell$",
    ha="center",
    va="center",
    fontsize=12,
    color=INK
)

arrow(ax, (cx, 4.80), (cx, 4.60))

# Layer normalization

box(
    ax, 4.03, 4.16, 2.00, 0.44,
    "Layer normalization",
    size=9.6
)

arrow(ax, (cx, 4.16), (cx, 3.94))

# Multi-head self-attention

box(
    ax, 4.03, 3.42, 2.00, 0.52,
    "Multi-head self-attention",
    fill=TEAL,
    size=9.5
)

arrow(ax, (cx, 3.42), (cx, 3.17))

# First residual addition

ax.add_patch(
    Circle(
        (cx, 3.03),
        0.14,
        facecolor=SAND,
        edgecolor=NAVY,
        linewidth=1,
        zorder=3
    )
)

ax.text(
    cx, 3.03, "+",
    ha="center",
    va="center",
    fontsize=14,
    color=NAVY,
    zorder=4
)

# First residual shortcut

line(ax, [
    (cx, 4.75),
    (right, 4.75),
    (right, 3.03)
])

arrow(
    ax,
    (right, 3.03),
    (cx+0.14, 3.03)
)

ax.text(
    right+0.12,
    3.91,
    "Residual",
    rotation=90,
    ha="center",
    va="center",
    fontsize=8.5,
    color=GRAY
)

# Second layer normalization

arrow(ax, (cx, 2.89), (cx, 2.69))

box(
    ax, 4.03, 2.25, 2.00, 0.44,
    "Layer normalization",
    size=9.6
)

arrow(ax, (cx, 2.25), (cx, 2.03))

# Feed-forward network

box(
    ax, 4.03, 1.50, 2.00, 0.53,
    "MLP / feed-forward",
    fill=TEAL,
    size=9.7
)

arrow(ax, (cx, 1.50), (cx, 1.25))

# Second residual addition

ax.add_patch(
    Circle(
        (cx, 1.11),
        0.14,
        facecolor=SAND,
        edgecolor=NAVY,
        linewidth=1,
        zorder=3
    )
)

ax.text(
    cx, 1.11, "+",
    ha="center",
    va="center",
    fontsize=14,
    color=NAVY,
    zorder=4
)

# Second residual shortcut

line(ax, [
    (cx, 2.79),
    (right, 2.79),
    (right, 1.11)
])

arrow(
    ax,
    (right, 1.11),
    (cx+0.14, 1.11)
)

ax.text(
    right+0.12,
    1.96,
    "Residual",
    rotation=90,
    ha="center",
    va="center",
    fontsize=8.5,
    color=GRAY
)

# Final encoder output

arrow(ax, (cx, 0.97), (cx, 0.74))

ax.text(
    cx, 0.55,
    r"$Z_{\ell+1}$  (197 × 768)",
    ha="center",
    va="center",
    fontsize=11,
    color=INK
)

ax.text(
    cx, 0.25,
    "ViT-B/16: 12 encoder blocks",
    ha="center",
    va="center",
    fontsize=9.1,
    color=GRAY
)

save(fig, "figure3_vit_patch_embedding_enhanced")


# =============================================
# COMPLETION
# =============================================

print("\n" + "="*50)
print("Both publication figures generated successfully!")
print("Formats: PDF, SVG and PNG")
print("Raster resolution: 600 DPI")
print("="*50)
