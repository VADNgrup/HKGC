"""Generate the English version of Figure 4.3 (VNXXE entity and mention distribution)."""

from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np


def format_space_thousands(val: int) -> str:
    """Format an integer with space thousands separators."""
    return f"{val:,}".replace(",", " ")


def main() -> None:
    plt.rcParams["font.family"] = "DejaVu Sans"
    plt.rcParams["pdf.fonttype"] = 42
    plt.rcParams["ps.fonttype"] = 42

    labels = ["BDHV", "XVNT", "PTCV", "CTKN", "CDVB", "CMTT", "HCM", "CDDBP"]
    unique_entities = [84, 114, 83, 202, 231, 259, 406, 1030]
    mentions = [118, 192, 182, 384, 406, 522, 984, 2140]

    x = np.arange(len(labels))
    width = 0.36

    fig, ax = plt.subplots(figsize=(10.5, 4.6), facecolor="white")
    ax.set_facecolor("white")

    bars_entities = ax.bar(
        x - width / 2,
        unique_entities,
        width,
        label="Unique Entities",
        color="#116D64",
        edgecolor="#222222",
        linewidth=0.7,
        zorder=3,
    )
    bars_mentions = ax.bar(
        x + width / 2,
        mentions,
        width,
        label="Mentions",
        color="#E8590C",
        edgecolor="#222222",
        linewidth=0.7,
        zorder=3,
    )

    ax.set_ylabel("Count", fontsize=12, fontweight="bold", color="#1A1A1A", labelpad=8)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=10.5, fontweight="bold", color="#1A1A1A")

    yticks = [0, 500, 1000, 1500, 2000]
    ax.set_yticks(yticks)
    ax.set_yticklabels(
        [format_space_thousands(t) for t in yticks],
        fontsize=10,
        color="#333333",
    )
    ax.set_ylim(0, 2420)

    ax.yaxis.grid(True, linestyle="--", alpha=0.5, color="#CCCCCC", zorder=0)
    ax.set_axisbelow(True)

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#444444")
    ax.spines["bottom"].set_color("#444444")

    for bars in (bars_entities, bars_mentions):
        for bar in bars:
            height = int(bar.get_height())
            ax.annotate(
                format_space_thousands(height),
                xy=(bar.get_x() + bar.get_width() / 2, height),
                xytext=(0, 4),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=9.5,
                color="#1A1A1A",
            )

    legend = ax.legend(
        loc="upper left",
        frameon=True,
        framealpha=0.95,
        facecolor="white",
        edgecolor="#CCCCCC",
        fontsize=10.5,
    )
    legend.get_frame().set_linewidth(0.8)

    plt.tight_layout()

    pdf_out = Path(
        r"d:\KPPTMXH\movie-prj\HKGC\Thesis2026_Ngo_Thi_Tam\thesis-Tam\figs\vnh_distribution_en.pdf"
    )
    png_out = Path(
        r"C:\Users\Admin\.gemini\antigravity\brain\aa11c52c-5073-441c-9cd0-fa0d22dc5360\vnh_distribution_en.png"
    )
    pdf_out.parent.mkdir(parents=True, exist_ok=True)
    png_out.parent.mkdir(parents=True, exist_ok=True)

    fig.savefig(pdf_out, bbox_inches="tight", pad_inches=0.12)
    fig.savefig(png_out, dpi=300, bbox_inches="tight", pad_inches=0.12)
    plt.close(fig)
    print(f"Saved PDF: {pdf_out}")
    print(f"Saved PNG: {png_out}")


if __name__ == "__main__":
    main()
