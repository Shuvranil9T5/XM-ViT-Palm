"""Horizontal timeline redrawn from the manuscript's existing Figure 4."""
from pathlib import Path
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

OUT = Path(__file__).resolve().parent
plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "font.weight": "normal",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "svg.fonttype": "none",
    "figure.facecolor": "white",
    "savefig.facecolor": "white",
    "savefig.dpi": 600,
})
NAVY = "#19334C"
INK = "#24364B"
BLUE = "#DDEBF4"
SAND = "#F7EBD8"
LINE = "#53697E"
GOLD = "#B2803E"

# These year groupings are retained from the existing manuscript timeline.
milestones = [
    ("2017", "Transformer",
     "Self-attention\narchitecture"),
    ("2020", "Vision Transformer\n(ViT)",
     "Image patch tokens\nand global attention"),
    ("2021", "DeiT · Swin · PVT\nCvT · SegFormer",
     "Efficient training, local /\nmultiscale and dense features"),
    ("2022", "BEiT · MAE · MaxViT",
     "Masked pretraining and\nexpanded attention designs"),
    ("2023", "DINOv2",
     "Self-supervised visual\nrepresentations"),
    ("2024–26", "Palm-specific adaptation\n(research direction)",
     "Ridge-aware learning and\nlatent-palm validation"),
]

fig = plt.figure(figsize=(7.6, 3.4))
ax = fig.add_axes([0, 0, 1, 1])
ax.set_xlim(0, 7.6)
ax.set_ylim(0, 3.4)
ax.set_aspect("equal")
ax.axis("off")

# Horizontal chronology
axis_y = 1.70
positions = [1.12, 2.19, 3.26, 4.33, 5.40, 6.47]
ax.plot([0.20, positions[4]], [axis_y, axis_y],
        color=NAVY, lw=1.4, zorder=1)
ax.plot([positions[4], 7.20], [axis_y, axis_y],
        color=LINE, lw=1.4, ls="--", zorder=1)
ax.add_patch(FancyArrowPatch((7.20,axis_y),(7.42,axis_y),
    arrowstyle="-|>",mutation_scale=11,color=LINE,lw=1.4,
    shrinkA=0,shrinkB=0,zorder=1))

# Stagger cards above and below axis for readable model names.
card_w, card_h = 1.93, 1.08
for i, (year, title, desc) in enumerate(milestones):
    x = positions[i]
    top = (i % 2 == 0)
    future = (i == len(milestones)-1)
    color = GOLD if future else NAVY
    y = 2.06 if top else 0.26
    fill = SAND if future else BLUE

    # Connector from milestone to card.
    card_edge = y if top else y + card_h
    ax.plot([x,x], [axis_y,card_edge], color=color, lw=1.0,
            ls="--" if future else "-", zorder=1)

    # Timeline marker and year.
    ax.scatter([x], [axis_y], s=37, color=color,
               edgecolor="white", linewidth=.65, zorder=3)
    ax.text(x, axis_y-.15 if top else axis_y+.15,
            year, fontsize=10.1, color=NAVY, fontweight="bold",
            ha="center", va="top" if top else "bottom", zorder=3)

    # Card: future research direction intentionally distinguished.
    patch = FancyBboxPatch(
        (x-card_w/2,y),card_w,card_h,
        boxstyle="round,pad=0.025,rounding_size=0.07",
        facecolor=fill,edgecolor=NAVY,linewidth=1.0,
        linestyle="--" if future else "-",zorder=2)
    ax.add_patch(patch)
    ax.text(x,y+.76,title,ha="center",va="center",
            fontsize=9.6 if not future else 9.1,
            fontweight="bold",color=NAVY,linespacing=1.1,zorder=3)
    ax.text(x,y+.30,desc,ha="center",va="center",
            fontsize=8.8,fontweight="normal",color=INK,
            linespacing=1.15,zorder=3)

for ext in ["pdf","svg","png"]:
    fig.savefig(OUT/f"figure4_transformer_evolution_horizontal.{ext}",
                dpi=600,bbox_inches="tight",pad_inches=.04,
                facecolor="white")
plt.close(fig)
print("Horizontal Figure 4 generated in PDF, SVG and PNG formats.")
