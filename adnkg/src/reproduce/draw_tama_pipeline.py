"""Generate the TAMA pipeline diagram for the thesis.

Outputs:
- Thesis2026_Ngo_Thi_Tam/thesis-Tam/figs/tama_pipeline_overview.pdf
- Thesis2026_Ngo_Thi_Tam/thesis-Tam/figs/tama_pipeline_overview.png
- Artifact copy PNG when --artifact-png is supplied or default brain folder exists.
"""
from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Polygon


REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_OUT_DIR = REPO_ROOT / "Thesis2026_Ngo_Thi_Tam" / "thesis-Tam" / "figs"
DEFAULT_ARTIFACT_PNG = Path(
    r"C:\Users\Admin\.gemini\antigravity\brain\aa11c52c-5073-441c-9cd0-fa0d22dc5360\tama_pipeline_overview.png"
)


def configure_fonts() -> None:
    plt.rcParams["font.family"] = "DejaVu Sans"
    plt.rcParams["mathtext.fontset"] = "dejavusans"
    plt.rcParams["axes.unicode_minus"] = False


def rbox(
    ax,
    x: float,
    y: float,
    w: float,
    h: float,
    fc: str = "#FFFFFF",
    ec: str = "#1F2937",
    lw: float = 1.4,
    ls: str = "-",
    radius: float = 0.12,
    zorder: int = 2,
) -> FancyBboxPatch:
    patch = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle=f"round,pad=0.0,rounding_size={radius}",
        facecolor=fc,
        edgecolor=ec,
        linewidth=lw,
        linestyle=ls,
        zorder=zorder,
    )
    ax.add_patch(patch)
    return patch


def stage_container(
    ax,
    x: float,
    y: float,
    w: float,
    h: float,
    title: str,
    banner_w: float,
) -> None:
    outer = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle="round,pad=0.0,rounding_size=0.14",
        facecolor="#FAFCFF",
        edgecolor="#1E293B",
        linewidth=1.55,
        linestyle=(0, (5, 3.2)),
        zorder=1,
    )
    ax.add_patch(outer)
    bh = 0.44
    bx = x + (w - banner_w) / 2.0
    by = y + h - bh / 2.0
    rbox(
        ax,
        bx,
        by,
        banner_w,
        bh,
        fc="#D4ECFF",
        ec="#2563EB",
        lw=1.4,
        radius=0.09,
        zorder=5,
    )
    ax.text(
        bx + banner_w / 2.0,
        by + bh / 2.0,
        title,
        ha="center",
        va="center",
        fontsize=10.0,
        fontweight="bold",
        fontstyle="italic",
        color="#0F172A",
        zorder=6,
    )


def arrow(
    ax,
    x1: float,
    y1: float,
    x2: float,
    y2: float,
    color: str = "#1E293B",
    lw: float = 1.6,
    style: str = "-|>",
    ms: float = 12.0,
    ls: str = "-",
    zorder: int = 4,
) -> None:
    p = FancyArrowPatch(
        (x1, y1),
        (x2, y2),
        arrowstyle=style,
        mutation_scale=ms,
        linewidth=lw,
        linestyle=ls,
        color=color,
        zorder=zorder,
    )
    ax.add_patch(p)


def block_arrow(
    ax,
    x1: float,
    y: float,
    x2: float,
    fc: str = "#E2E8F0",
    ec: str = "#1E293B",
) -> None:
    arr = FancyArrowPatch(
        (x1, y),
        (x2, y),
        arrowstyle="simple,head_length=9,head_width=14,tail_width=5.5",
        facecolor=fc,
        edgecolor=ec,
        linewidth=1.25,
        zorder=6,
    )
    ax.add_patch(arr)


def doc_icon(ax, cx: float, cy: float, w: float = 0.24, h: float = 0.30, zorder: int = 5) -> None:
    fold = w * 0.32
    pts = [
        (cx - w / 2, cy - h / 2),
        (cx + w / 2, cy - h / 2),
        (cx + w / 2, cy + h / 2 - fold),
        (cx + w / 2 - fold, cy + h / 2),
        (cx - w / 2, cy + h / 2),
    ]
    ax.add_patch(Polygon(pts, closed=True, facecolor="#FFFFFF", edgecolor="#1E293B", linewidth=1.15, zorder=zorder))
    fold_pts = [
        (cx + w / 2 - fold, cy + h / 2),
        (cx + w / 2 - fold, cy + h / 2 - fold),
        (cx + w / 2, cy + h / 2 - fold),
    ]
    ax.add_patch(
        Polygon(fold_pts, closed=True, facecolor="#E2E8F0", edgecolor="#1E293B", linewidth=0.95, zorder=zorder + 1)
    )


def draw_node(
    ax,
    cx: float,
    cy: float,
    r: float,
    fc: str,
    ec: str = "#1E293B",
    lw: float = 1.35,
    zorder: int = 5,
) -> None:
    ax.add_patch(Circle((cx, cy), r, facecolor=fc, edgecolor=ec, linewidth=lw, zorder=zorder))


def build_figure(out_dir: Path, artifact_png: Path | None = None) -> tuple[Path, Path]:
    configure_fonts()
    fig, ax = plt.subplots(figsize=(14.4, 7.2), dpi=300)
    ax.set_xlim(0, 14.4)
    ax.set_ylim(0, 7.2)
    ax.axis("off")
    fig.patch.set_facecolor("#FFFFFF")

    c_person = "#3B82F6"   # blue
    c_org = "#10B981"      # emerald
    c_event = "#F59E0B"    # amber
    c_place = "#8B5CF6"    # purple
    c_dup = "#EF4444"      # red highlight

    # =========================================================================
    # 4 Compact Stage Containers (y: 0.22 .. 6.68, h = 6.46)
    # =========================================================================
    stage_container(ax, 0.14, 0.22, 3.10, 6.46, "(1) Extraction", banner_w=2.05)
    stage_container(ax, 3.56, 0.22, 2.80, 6.46, "(2) TAMA Phase 1: Local", banner_w=2.66)
    stage_container(ax, 6.68, 0.22, 4.30, 6.46, "(3) TAMA Phase 2: Global", banner_w=2.95)
    stage_container(ax, 11.30, 0.22, 2.96, 6.46, "(4) Historical KG", banner_w=2.25)

    # Bold Block Arrows between Stages
    block_arrow(ax, 3.26, 3.45, 3.54)
    block_arrow(ax, 6.38, 3.45, 6.66)
    block_arrow(ax, 11.00, 3.45, 11.28)

    # =========================================================================
    # STAGE (1): Extraction (x: 0.14 .. 3.24)
    # =========================================================================
    # Top row: Paragraphs -> LLM Extractor
    for dx, dy in [(0.08, 0.09), (0.04, 0.045), (0.0, 0.0)]:
        rbox(ax, 0.26 + dx, 5.26 + dy, 1.22, 0.96, fc="#FFFFFF", ec="#1E293B", lw=1.2, radius=0.08, zorder=3)
    ax.text(0.87, 5.86, "Paragraphs", ha="center", va="center", fontsize=9.4, fontweight="bold", color="#0F172A", zorder=5)
    ax.text(0.87, 5.48, "$c_1 \\dots c_N$", ha="center", va="center", fontsize=9.2, color="#334155", zorder=5)

    rbox(ax, 1.72, 5.26, 1.40, 1.04, fc="#EFF6FF", ec="#1D4ED8", lw=1.4, radius=0.10, zorder=3)
    ax.text(2.42, 5.95, "LLM Extractor", ha="center", va="center", fontsize=9.5, fontweight="bold", color="#1E3A8A", zorder=5)
    ax.text(2.42, 5.52, "gpt-4.1-mini", ha="center", va="center", fontsize=9.0, color="#1E40AF", zorder=5)
    arrow(ax, 1.50, 5.76, 1.70, 5.76, lw=1.5, ms=10.5)

    # Tuples Box
    rbox(ax, 0.28, 4.30, 2.82, 0.66, fc="#FFFFFF", ec="#475569", lw=1.25, radius=0.10, zorder=3)
    ax.text(1.69, 4.63, "Tuples $(R, S, O, t_{\\mathrm{start}}, t_{\\mathrm{end}})$", ha="center", va="center", fontsize=9.2, fontweight="bold", color="#0F172A", zorder=5)
    arrow(ax, 2.42, 5.24, 2.42, 4.98, lw=1.45, ms=10)

    # 8-Type Schema Box
    rbox(ax, 0.28, 2.90, 2.82, 1.14, fc="#E8F6EE", ec="#059669", lw=1.35, radius=0.10, zorder=3)
    ax.text(1.69, 3.76, "8-Type Schema", ha="center", va="center", fontsize=10.4, fontweight="bold", color="#065F46", zorder=5)
    ax.text(1.69, 3.24, "PERSON, ORG, EVENT,\nPLACE, TIME, ARTIFACT ...", ha="center", va="center", fontsize=8.8, color="#1E293B", linespacing=1.25, zorder=5)
    arrow(ax, 1.69, 4.28, 1.69, 4.06, lw=1.45, ms=10)

    # Raw Subgraph Cartoon
    rbox(ax, 0.28, 0.38, 2.82, 2.26, fc="#FFFFFF", ec="#64748B", lw=1.25, radius=0.10, zorder=3)
    ax.text(1.69, 2.44, "Raw Subgraph $G_{\\mathrm{local}}^{(k)}$", ha="center", va="center", fontsize=10.0, fontweight="bold", color="#0F172A", zorder=5)
    arrow(ax, 1.69, 2.88, 1.69, 2.66, lw=1.45, ms=10)

    doc_icon(ax, 0.48, 1.48, 0.18, 0.24, zorder=5)
    ax.text(0.48, 1.21, "$c_k$", ha="center", va="center", fontsize=8.5, color="#475569", zorder=5)

    rbox(ax, 0.78, 1.12, 1.58, 0.96, fc="#FEF2F2", ec=c_dup, lw=1.2, ls="--", radius=0.09, zorder=4)
    draw_node(ax, 0.96, 1.84, 0.115, c_person, zorder=6)
    ax.text(1.70, 1.84, "Tướng Giáp", ha="center", va="center", fontsize=8.4, color="#0F172A", zorder=6)
    draw_node(ax, 0.96, 1.36, 0.115, c_person, zorder=6)
    ax.text(1.70, 1.32, "V.N. Giáp", ha="center", va="center", fontsize=8.4, color="#0F172A", zorder=6)

    draw_node(ax, 2.74, 1.72, 0.12, c_event, zorder=6)
    ax.text(2.74, 1.34, "Việt Minh\n(NONE)", ha="center", va="center", fontsize=8.0, color="#B91C1C", zorder=6)

    ax.plot([0.58, 0.84], [1.55, 1.82], ls=":", color="#475569", lw=1.1, zorder=4)
    ax.plot([0.58, 0.84], [1.43, 1.37], ls=":", color="#475569", lw=1.1, zorder=4)
    ax.plot([1.07, 2.62], [1.40, 1.69], ls="-", color="#334155", lw=1.2, zorder=5)

    rbox(ax, 0.82, 0.48, 1.74, 0.36, fc="#FEE2E2", ec="#DC2626", lw=1.0, radius=0.07, zorder=5)
    ax.text(1.69, 0.66, "Duplicates + Noise", ha="center", va="center", fontsize=8.8, fontweight="bold", color="#991B1B", zorder=6)

    # =========================================================================
    # STAGE (2): Phase 1 — Local (x: 3.56 .. 6.36)
    # =========================================================================
    # Sanitization stack
    rbox(ax, 3.71, 4.44, 2.50, 1.86, fc="#FFFFFF", ec="#1E293B", lw=1.35, radius=0.10, zorder=3)
    ax.text(4.96, 6.08, "Sanitization", ha="center", va="center", fontsize=10.6, fontweight="bold", color="#0F172A", zorder=5)

    rbox(ax, 3.85, 5.26, 2.22, 0.54, fc="#F8FAFC", ec="#475569", lw=1.15, radius=0.08, zorder=4)
    ax.text(4.96, 5.53, "Drop NONE / N/A", ha="center", va="center", fontsize=9.4, color="#1E293B", zorder=5)

    rbox(ax, 3.85, 4.60, 2.22, 0.54, fc="#F8FAFC", ec="#475569", lw=1.15, radius=0.08, zorder=4)
    ax.text(4.96, 4.87, "Strip VN Titles", ha="center", va="center", fontsize=9.4, color="#1E293B", zorder=5)

    # Symmetric Jaccard
    rbox(ax, 3.71, 2.86, 2.50, 1.34, fc="#EFF6FF", ec="#2563EB", lw=1.4, radius=0.10, zorder=3)
    ax.text(4.96, 3.96, "Symmetric Jaccard", ha="center", va="center", fontsize=10.5, fontweight="bold", color="#1E3A8A", zorder=5)
    ax.text(
        4.96,
        3.42,
        "$S_{\\mathrm{id}} = \\max \\frac{|A \\cap B|}{|A \\cup B|}$",
        ha="center",
        va="center",
        fontsize=10.8,
        color="#0F172A",
        zorder=5,
    )
    ax.text(4.96, 2.99, "Blocks Substring Traps", ha="center", va="center", fontsize=8.8, style="italic", color="#1D4ED8", zorder=5)
    arrow(ax, 4.96, 4.42, 4.96, 4.22, lw=1.45, ms=10)

    # Complete-Linkage
    rbox(ax, 3.71, 1.32, 2.50, 1.30, fc="#EFE8FF", ec="#7C3AED", lw=1.4, radius=0.10, zorder=3)
    ax.text(4.96, 2.38, "Complete-Linkage", ha="center", va="center", fontsize=10.5, fontweight="bold", color="#5B21B6", zorder=5)
    ax.text(4.96, 1.94, "$\\forall (u,v): S_{\\mathrm{id}} \\geq \\tau_{\\mathrm{sim}}$", ha="center", va="center", fontsize=9.8, color="#0F172A", zorder=5)
    ax.text(4.96, 1.54, "Type-Compatible", ha="center", va="center", fontsize=9.2, fontweight="bold", color="#6D28D9", zorder=5)
    arrow(ax, 4.96, 2.84, 4.96, 2.64, lw=1.45, ms=10)

    # Output pill Stage 2
    rbox(ax, 3.71, 0.38, 2.50, 0.70, fc="#FFFFFF", ec="#0F172A", lw=1.35, radius=0.10, zorder=3)
    ax.text(4.96, 0.73, "Local Clusters $\\tilde{G}_{\\mathrm{local}}^{(k)}$", ha="center", va="center", fontsize=10.2, fontweight="bold", color="#0F172A", zorder=5)
    arrow(ax, 4.96, 1.30, 4.96, 1.10, lw=1.45, ms=10)

    # =========================================================================
    # STAGE (3): Phase 2 — Global Alignment (x: 6.68 .. 10.98)
    # =========================================================================
    # Top Input Pair
    rbox(ax, 6.84, 5.72, 1.90, 0.58, fc="#FFFFFF", ec="#1E293B", lw=1.25, radius=0.09, zorder=3)
    ax.text(7.79, 6.01, "Cand. $u \\in \\tilde{G}_{\\mathrm{local}}^{(k)}$", ha="center", va="center", fontsize=9.8, fontweight="bold", color="#0F172A", zorder=5)

    rbox(ax, 8.92, 5.72, 1.90, 0.58, fc="#F0FDF4", ec="#15803D", lw=1.25, radius=0.09, zorder=3)
    ax.text(9.87, 6.01, "Core $v \\in G_{\\mathrm{core}}^{(k-1)}$", ha="center", va="center", fontsize=9.8, fontweight="bold", color="#166534", zorder=5)

    arrow(ax, 7.79, 5.70, 7.79, 5.44, lw=1.4, ms=10)
    arrow(ax, 9.87, 5.70, 9.87, 5.44, lw=1.4, ms=10)

    # 2x2 Tight Grid
    # 1. Type / Entity Guard
    rbox(ax, 6.84, 4.14, 1.90, 1.28, fc="#E8F6EE", ec="#059669", lw=1.35, radius=0.10, zorder=3)
    ax.text(7.79, 5.18, "1. Entity Guards", ha="center", va="center", fontsize=10.2, fontweight="bold", color="#065F46", zorder=5)
    ax.text(7.79, 4.56, "• Type Match\n• ORG $\\geq n_{\\min}$ Nbr\n• EVENT Desc", ha="center", va="center", fontsize=9.0, color="#1E293B", linespacing=1.25, zorder=5)

    # 2. Identity
    rbox(ax, 8.92, 4.14, 1.90, 1.28, fc="#EFF6FF", ec="#2563EB", lw=1.35, radius=0.10, zorder=3)
    ax.text(9.87, 5.18, "2. Identity", ha="center", va="center", fontsize=10.2, fontweight="bold", color="#1E3A8A", zorder=5)
    ax.text(9.87, 4.68, "$S_{\\mathrm{id}}(u,v) \\geq \\tau_{\\mathrm{sim}}$", ha="center", va="center", fontsize=10.2, color="#0F172A", zorder=5)
    ax.text(9.87, 4.30, "Name + Alts", ha="center", va="center", fontsize=9.0, color="#1D4ED8", zorder=5)

    # 3. Smoothed Adamic-Adar Topology (highlighted)
    rbox(ax, 6.84, 2.02, 2.34, 1.96, fc="#FFF6E0", ec="#D97706", lw=1.7, radius=0.10, zorder=3)
    ax.text(8.01, 3.76, "3. Adamic–Adar Topo", ha="center", va="center", fontsize=10.2, fontweight="bold", color="#92400E", zorder=5)
    ax.text(8.01, 3.34, "$w(z) = \\frac{1}{\\log_2(2 + \\deg(z))}$", ha="center", va="center", fontsize=9.8, color="#0F172A", zorder=5)
    ax.text(8.01, 2.74, "$S_{\\mathrm{neigh}}^{\\mathrm{AA}} = \\frac{\\sum_{z \\in N_u \\cap N_v} w(z)}{\\sum_{z \\in N_u \\cup N_v} w(z) + \\lambda}$", ha="center", va="center", fontsize=9.8, color="#0F172A", zorder=5)
    ax.text(8.01, 2.18, "$\\lambda=0.20$  |  Hub Penalty", ha="center", va="center", fontsize=8.8, style="italic", color="#B45309", zorder=5)

    # 4. Temporal Guard
    rbox(ax, 9.34, 2.02, 1.48, 1.96, fc="#FFF1F2", ec="#E11D48", lw=1.35, radius=0.10, zorder=3)
    ax.text(10.08, 3.74, "4. Time Guard", ha="center", va="center", fontsize=10.2, fontweight="bold", color="#9F1239", zorder=5)
    ax.text(10.08, 3.24, "$[s_u,e_u]$ vs $[s_v,e_v]$", ha="center", va="center", fontsize=9.0, color="#0F172A", zorder=5)
    ax.text(10.08, 2.52, "OVERLAP\nUNKNOWN\nDISJOINT", ha="center", va="center", fontsize=8.8, fontweight="bold", color="#881337", linespacing=1.32, zorder=5)

    # Best-Match Hub
    arrow(ax, 8.83, 2.00, 8.83, 1.76, lw=1.5, ms=11)
    rbox(ax, 6.84, 1.06, 3.98, 0.68, fc="#EFE8FF", ec="#6D28D9", lw=1.45, radius=0.10, zorder=3)
    ax.text(8.83, 1.52, "Best-Match Selection", ha="center", va="center", fontsize=10.2, fontweight="bold", color="#4C1D95", zorder=5)
    ax.text(8.83, 1.22, "$v^* = \\arg\\max_v\\,(S_{\\mathrm{id}},\\; S_{\\mathrm{neigh}}^{\\mathrm{AA}})$", ha="center", va="center", fontsize=9.8, color="#1E293B", zorder=5)

    # 3 Outcome Pills (proportioned widths so text fits comfortably)
    outcomes = [
        (6.84, 1.16, "#DCFCE7", "#15803D", "MERGE"),
        (8.11, 1.44, "#FFEDD5", "#C2410C", "RENAMED_TO"),
        (9.66, 1.16, "#E0F2FE", "#0369A1", "ADD NEW"),
    ]
    for ox, ow, ofc, oec, otitle in outcomes:
        arrow(ax, ox + ow / 2.0, 1.04, ox + ow / 2.0, 0.80, lw=1.35, ms=9.5)
        rbox(ax, ox, 0.38, ow, 0.40, fc=ofc, ec=oec, lw=1.3, radius=0.08, zorder=3)
        ax.text(ox + ow / 2.0, 0.58, otitle, ha="center", va="center", fontsize=8.7, fontweight="bold", color=oec, zorder=5)

    # =========================================================================
    # STAGE (4): Historical KG (x: 11.30 .. 14.26)
    # =========================================================================
    rbox(ax, 11.44, 2.66, 2.68, 3.64, fc="#FFFFFF", ec="#475569", lw=1.25, radius=0.10, zorder=3)
    ax.text(12.78, 6.08, "Consolidated KG $G^*$", ha="center", va="center", fontsize=10.4, fontweight="bold", color="#0F172A", zorder=5)

    # Node coordinates with generous label clearances
    n_giap = (12.22, 5.22)
    n_vm = (13.42, 5.15)
    n_cmt8 = (12.72, 4.22)
    n_hn = (13.70, 4.10)
    n_dcsvn = (11.98, 3.24)
    n_dcsdd = (13.56, 3.24)

    c_1 = (11.66, 5.22)
    c_2 = (13.90, 5.15)
    c_3 = (11.66, 4.02)

    # Dotted entity-chunk edges
    ax.plot([c_1[0] + 0.11, n_giap[0] - 0.17], [c_1[1], n_giap[1]], ls=":", color="#475569", lw=1.2, zorder=4)
    ax.plot([c_2[0] - 0.10, n_vm[0] + 0.16], [c_2[1], n_vm[1]], ls=":", color="#475569", lw=1.2, zorder=4)
    ax.plot([c_3[0] + 0.11, n_cmt8[0] - 0.17], [c_3[1] + 0.04, n_cmt8[1] - 0.04], ls=":", color="#475569", lw=1.2, zorder=4)
    ax.plot([c_3[0] + 0.06, n_dcsvn[0] - 0.07], [c_3[1] - 0.13, n_dcsvn[1] + 0.15], ls=":", color="#475569", lw=1.2, zorder=4)

    # Solid entity-entity edges
    for a, b, col in [
        (n_giap, n_vm, "#1E293B"),
        (n_giap, n_cmt8, "#3B82F6"),
        (n_vm, n_cmt8, "#10B981"),
        (n_cmt8, n_hn, "#64748B"),
        (n_vm, n_hn, "#1E293B"),
        (n_dcsdd, n_vm, "#1E293B"),
    ]:
        ax.plot([a[0], b[0]], [a[1], b[1]], ls="-", color=col, lw=1.45, zorder=4)

    # RENAMED_TO directed edge
    arrow(
        ax,
        n_dcsvn[0] + 0.17,
        n_dcsvn[1],
        n_dcsdd[0] - 0.17,
        n_dcsdd[1],
        color="#EA580C",
        lw=1.8,
        ls="--",
        ms=11,
        zorder=5,
    )
    ax.text(12.77, 3.43, "RENAMED_TO", ha="center", va="center", fontsize=8.5, fontweight="bold", color="#EA580C", zorder=6)

    # Chunk Icons
    doc_icon(ax, c_1[0], c_1[1], 0.18, 0.23, zorder=6)
    doc_icon(ax, c_2[0], c_2[1], 0.18, 0.23, zorder=6)
    doc_icon(ax, c_3[0], c_3[1], 0.18, 0.23, zorder=6)

    # Entity Nodes + Concise Large Labels
    draw_node(ax, *n_giap, 0.16, c_person, zorder=6)
    ax.text(n_giap[0], n_giap[1] + 0.30, "V.N. Giáp", ha="center", va="center", fontsize=9.0, fontweight="bold", color="#1E3A8A", zorder=7)

    draw_node(ax, *n_vm, 0.16, c_org, zorder=6)
    ax.text(n_vm[0] - 0.02, n_vm[1] + 0.31, "Việt Minh", ha="center", va="center", fontsize=9.0, fontweight="bold", color="#065F46", zorder=7)

    draw_node(ax, *n_cmt8, 0.16, c_event, zorder=6)
    ax.text(n_cmt8[0] - 0.05, n_cmt8[1] - 0.29, "CM Tháng 8", ha="center", va="center", fontsize=8.8, fontweight="bold", color="#92400E", zorder=7)

    draw_node(ax, *n_hn, 0.15, c_place, zorder=6)
    ax.text(n_hn[0] + 0.02, n_hn[1] - 0.28, "Hà Nội", ha="center", va="center", fontsize=8.8, color="#4C1D95", zorder=7)

    draw_node(ax, *n_dcsvn, 0.15, c_org, zorder=6)
    ax.text(n_dcsvn[0] + 0.04, n_dcsvn[1] - 0.32, "ĐCS VN", ha="center", va="center", fontsize=8.8, color="#065F46", zorder=7)

    draw_node(ax, *n_dcsdd, 0.15, c_org, zorder=6)
    ax.text(n_dcsdd[0] - 0.04, n_dcsdd[1] - 0.32, "ĐCS ĐD", ha="center", va="center", fontsize=8.8, color="#065F46", zorder=7)

    # Compact Legend Box
    rbox(ax, 11.44, 1.12, 2.68, 1.38, fc="#F8FAFC", ec="#94A3B8", lw=1.15, radius=0.09, zorder=3)
    ax.text(12.78, 2.31, "Legend", ha="center", va="center", fontsize=9.6, fontweight="bold", color="#0F172A", zorder=5)

    doc_icon(ax, 11.65, 1.94, 0.14, 0.18, zorder=6)
    ax.text(11.82, 1.94, "Chunk $V_c$", ha="left", va="center", fontsize=8.6, color="#1E293B", zorder=5)

    draw_node(ax, 12.88, 1.94, 0.07, c_person, zorder=6)
    draw_node(ax, 13.04, 1.94, 0.07, c_org, zorder=6)
    draw_node(ax, 13.20, 1.94, 0.07, c_event, zorder=6)
    ax.text(13.34, 1.94, "Entity $V_e$", ha="left", va="center", fontsize=8.6, color="#1E293B", zorder=5)

    ax.plot([11.55, 11.79], [1.60, 1.60], ls="-", color="#1E293B", lw=1.5, zorder=5)
    ax.text(11.86, 1.60, "Rel $E_\\alpha$", ha="left", va="center", fontsize=8.6, color="#1E293B", zorder=5)

    ax.plot([12.82, 13.06], [1.60, 1.60], ls=":", color="#475569", lw=1.4, zorder=5)
    ax.text(13.14, 1.60, "Link $E_\\beta$", ha="left", va="center", fontsize=8.6, color="#1E293B", zorder=5)

    arrow(ax, 11.55, 1.28, 11.93, 1.28, color="#EA580C", lw=1.6, ls="--", ms=8.5, zorder=5)
    ax.text(12.00, 1.28, "RENAMED_TO (Disjoint)", ha="left", va="center", fontsize=8.4, fontweight="bold", color="#C2410C", zorder=5)

    # Bottom Output Storage Pill
    rbox(ax, 11.44, 0.38, 2.68, 0.56, fc="#E8F6EE", ec="#059669", lw=1.35, radius=0.10, zorder=3)
    ax.text(12.78, 0.66, "GraphML + VDB $\\rightarrow$ KG-RAG", ha="center", va="center", fontsize=9.6, fontweight="bold", color="#065F46", zorder=5)
    arrow(ax, 12.78, 1.10, 12.78, 0.96, lw=1.4, ms=9.5)

    out_dir.mkdir(parents=True, exist_ok=True)
    pdf_path = out_dir / "tama_pipeline_overview.pdf"
    png_path = out_dir / "tama_pipeline_overview.png"
    fig.savefig(pdf_path, bbox_inches="tight", pad_inches=0.05)
    fig.savefig(png_path, dpi=300, bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)

    if artifact_png is not None:
        artifact_png.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(png_path, artifact_png)

    return pdf_path, png_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--artifact-png", type=Path, default=DEFAULT_ARTIFACT_PNG)
    args = parser.parse_args()
    pdf_path, png_path = build_figure(args.out_dir, args.artifact_png)
    print(f"Saved PDF: {pdf_path}")
    print(f"Saved PNG: {png_path}")
    if args.artifact_png:
        print(f"Copied preview PNG: {args.artifact_png}")


if __name__ == "__main__":
    main()
