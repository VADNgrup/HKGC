"""Generate English version of Figure 2.2 (localgraph.pdf) matching thesis typography."""

from pathlib import Path
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch


REPO_ROOT = Path(__file__).resolve().parents[2]
FIG_PDF = (
    REPO_ROOT.parent
    / "Thesis2026_Ngo_Thi_Tam"
    / "thesis-Tam"
    / "figs"
    / "localgraph.pdf"
)
PREVIEW_PNG = Path(
    r"C:\Users\Admin\.gemini\antigravity\brain\aa11c52c-5073-441c-9cd0-fa0d22dc5360\localgraph_en.png"
)


def draw_neighbor_node(ax, cx: float, cy: float, label: str, radius: float = 0.34) -> None:
    circle = Circle(
        (cx, cy),
        radius=radius,
        facecolor="#F8FAFC",
        edgecolor="#0F766E",
        linewidth=2.0,
        zorder=3,
    )
    ax.add_patch(circle)
    ax.text(
        cx,
        cy,
        label,
        ha="center",
        va="center",
        fontsize=12.5,
        fontweight="bold",
        color="#0F172A",
        zorder=4,
    )


def draw_entity_box(
    ax, x0: float, y0: float, width: float, height: float, title: str, subtitle: str
) -> None:
    box = FancyBboxPatch(
        (x0, y0),
        width,
        height,
        boxstyle="round,pad=0.05,rounding_size=0.14",
        facecolor="#EFF6FF",
        edgecolor="#1D4ED8",
        linewidth=1.8,
        zorder=3,
    )
    ax.add_patch(box)
    cx = x0 + width / 2.0
    cy = y0 + height / 2.0
    ax.text(
        cx,
        cy + 0.165,
        title,
        ha="center",
        va="center",
        fontsize=12.5,
        color="#0F172A",
        zorder=4,
    )
    ax.text(
        cx,
        cy - 0.165,
        subtitle,
        ha="center",
        va="center",
        fontsize=11.0,
        color="#1E293B",
        zorder=4,
    )


def draw_arrow(
    ax,
    start: tuple[float, float],
    end: tuple[float, float],
    color: str = "#1E293B",
    lw: float = 1.7,
    mutation_scale: float = 14.0,
) -> None:
    arrow = FancyArrowPatch(
        start,
        end,
        arrowstyle="-|>",
        mutation_scale=mutation_scale,
        linewidth=lw,
        color=color,
        shrinkA=0.0,
        shrinkB=0.0,
        zorder=2,
    )
    ax.add_patch(arrow)


def main() -> None:
    plt.rcParams["font.family"] = "DejaVu Sans"
    plt.rcParams["mathtext.fontset"] = "dejavusans"
    plt.rcParams["pdf.fonttype"] = 42
    plt.rcParams["ps.fonttype"] = 42

    fig, ax = plt.subplots(figsize=(8.6, 3.05), facecolor="white")
    ax.set_facecolor("white")
    ax.set_xlim(0.15, 10.75)
    ax.set_ylim(-0.12, 3.68)
    ax.set_aspect("equal")
    ax.axis("off")

    # Left panel: Before Merging
    ax.text(
        2.25,
        3.35,
        "Before Merging",
        ha="center",
        va="center",
        fontsize=13.0,
        fontweight="bold",
        color="#0F172A",
    )
    draw_neighbor_node(ax, 0.75, 2.45, "x")
    draw_neighbor_node(ax, 0.75, 1.05, "y")
    draw_entity_box(ax, 1.85, 2.05, 2.10, 0.80, r"$u_1$", r"Surface $A$")
    draw_entity_box(ax, 1.85, 0.65, 2.10, 0.80, r"$u_2$", r"Surface $A'$")
    draw_arrow(ax, (1.12, 2.45), (1.76, 2.45))
    draw_arrow(ax, (1.12, 1.05), (1.76, 1.05))

    # Center merge transition arrow
    draw_arrow(ax, (4.38, 1.75), (5.42, 1.75), color="#C2410C", lw=2.6, mutation_scale=18.0)

    # Right panel: After Merging
    ax.text(
        7.95,
        3.35,
        "After Merging",
        ha="center",
        va="center",
        fontsize=13.0,
        fontweight="bold",
        color="#0F172A",
    )
    draw_neighbor_node(ax, 6.15, 2.45, "x")
    draw_neighbor_node(ax, 6.15, 1.05, "y")
    draw_entity_box(ax, 7.55, 1.35, 2.20, 0.82, r"$u^*$", r"$A,\; A'$")
    draw_arrow(ax, (6.50, 2.34), (7.46, 1.92))
    draw_arrow(ax, (6.50, 1.16), (7.46, 1.58))

    ax.text(
        8.65,
        0.34,
        "Preserves both relational neighborhoods;\nreduces fragmentation, yet sensitive to FP errors",
        ha="center",
        va="center",
        fontsize=9.6,
        color="#334155",
        linespacing=1.35,
    )

    FIG_PDF.parent.mkdir(parents=True, exist_ok=True)
    PREVIEW_PNG.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_PDF, bbox_inches="tight", pad_inches=0.10, facecolor="white")
    fig.savefig(PREVIEW_PNG, dpi=300, bbox_inches="tight", pad_inches=0.10, facecolor="white")
    plt.close(fig)
    print(f"Saved PDF: {FIG_PDF}")
    print(f"Saved PNG: {PREVIEW_PNG}")


if __name__ == "__main__":
    main()
