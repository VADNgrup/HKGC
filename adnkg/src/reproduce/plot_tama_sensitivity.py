"""Generate Human-only hyperparameter sensitivity summary JSON and publication figure for TAMA."""

import json
import re
import sys
import types
from pathlib import Path
from typing import Dict, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np

if "sentence_transformers" not in sys.modules:
    _st = types.ModuleType("sentence_transformers")
    _st.SentenceTransformer = object
    sys.modules["sentence_transformers"] = _st

REPRODUCE_ROOT = Path(__file__).resolve().parent
if str(REPRODUCE_ROOT) not in sys.path:
    sys.path.insert(0, str(REPRODUCE_ROOT))

import run_entity_dedup_eval as eval_mod
from run_tuple_pool_comparison import DEFAULT_GOLD

REPO_ROOT = REPRODUCE_ROOT.parents[1]
SWEEP_DIR = REPO_ROOT / "output" / "tuple-pool-eval" / "sensitivity-sweep"
HUMAN_DIR = SWEEP_DIR / "human"
TUNING_JSON = SWEEP_DIR / "tuning_human_results.json"
SUMMARY_JSON = SWEEP_DIR / "sensitivity_tables_summary.json"

FIG_PDF = REPO_ROOT.parent / "Thesis2026_Ngo_Thi_Tam" / "thesis-Tam" / "figs" / "tama_hyperparam_sensitivity.pdf"
ARTIFACT_PNG = Path(
    r"C:\Users\Admin\.gemini\antigravity\brain\aa11c52c-5073-441c-9cd0-fa0d22dc5360\tama_hyperparam_sensitivity.png"
)

TAU_KEYS = [
    "t060_n2_l020",
    "t065_n2_l020",
    "t070_n2_l020",
    "t075_n2_l020",
    "t080_n2_l020",
    "t085_n2_l020",
    "t090_n2_l020",
    "t095_n2_l020",
    "t100_n2_l020",
]

GRID9_T080_KEYS = [
    f"t080_n{n}_l{l:03d}"
    for n in (1, 2, 3)
    for l in (0, 20, 50)
]


def parse_log_breakdown(cfg_key: str) -> Dict[str, int]:
    log_path = HUMAN_DIR / cfg_key / "fuzzy_alignment_decision_log.txt"
    text = log_path.read_text(encoding="utf-8", errors="replace")
    sims = [float(x) for x in re.findall(r"Identity sim \(([0-9.]+)\)", text)]
    exact_1_0 = sum(1 for s in sims if s >= 1.0)
    fuzzy_lt_1_0 = sum(1 for s in sims if s < 1.0)
    nb = len(re.findall(r"neighbourhood sim", text))
    tm = len(re.findall(r"^\s*Decision:\s*TEMPORAL MAP\b", text, flags=re.MULTILINE))
    return {
        "exact_1_0": exact_1_0,
        "fuzzy_lt_1_0": fuzzy_lt_1_0,
        "nb": nb,
        "fuzzy_plus_nb": fuzzy_lt_1_0 + nb,
        "temporal_map": tm,
    }


def build_summary() -> dict:
    tuning = json.loads(TUNING_JSON.read_text(encoding="utf-8"))
    cfgs = tuning["configs"]

    tau_rows = []
    for ck in TAU_KEYS:
        item = cfgs[ck]
        br = parse_log_breakdown(ck)
        tau_rows.append(
            {
                "cfg_key": ck,
                "tau": item["tau"],
                "n_min": item["n_min"],
                "lambda": item["lambda"],
                "metrics": item["metrics"],
                "breakdown": br,
            }
        )

    gpaths = {ck: HUMAN_DIR / ck / "graph_chunk_entity_relation.graphml" for ck in GRID9_T080_KEYS}
    common_9way = eval_mod.evaluate_common_mentions(gpaths, DEFAULT_GOLD)

    grid9_rows = []
    for ck in GRID9_T080_KEYS:
        item = cfgs[ck]
        br = parse_log_breakdown(ck)
        grid9_rows.append(
            {
                "cfg_key": ck,
                "tau": item["tau"],
                "n_min": item["n_min"],
                "lambda": item["lambda"],
                "metrics": item["metrics"],
                "common_9way": common_9way["methods"][ck],
                "breakdown": br,
            }
        )

    payload = {
        "tau_curve": tau_rows,
        "grid9_t080": {
            "common_mentions_count": common_9way["common_mentions_count"],
            "rows": grid9_rows,
        },
    }
    SUMMARY_JSON.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return payload


def plot_figure(summary: dict) -> None:
    plt.rcParams["font.family"] = "DejaVu Sans"
    plt.rcParams["mathtext.fontset"] = "dejavusans"
    plt.rcParams["pdf.fonttype"] = 42
    plt.rcParams["ps.fonttype"] = 42
    plt.rcParams["axes.edgecolor"] = "#475569"
    plt.rcParams["axes.linewidth"] = 0.85

    fig, (ax1, ax2) = plt.subplots(
        1,
        2,
        figsize=(12.6, 4.9),
        facecolor="white",
        gridspec_kw={"width_ratios": [1.30, 1.02], "wspace": 0.32},
    )

    # --- Panel (a): tau_sim curve ---
    tau_rows = summary["tau_curve"]
    taus = [r["tau"] for r in tau_rows]
    pf1 = [r["metrics"]["pairwise_f1"] for r in tau_rows]
    b3 = [r["metrics"]["b3_f1"] for r in tau_rows]
    soft_nb = [r["breakdown"]["fuzzy_plus_nb"] for r in tau_rows]

    x = np.arange(len(taus))
    ax1.set_facecolor("white")
    ax1_r = ax1.twinx()

    bars = ax1_r.bar(
        x,
        soft_nb,
        width=0.52,
        color="#F6B89E",
        alpha=0.55,
        edgecolor="#D97A54",
        linewidth=0.85,
        label="Phase-2 Fuzzy + Neighbor Merges",
        zorder=1,
    )
    ax1_r.set_ylim(0, 355)
    ax1_r.set_ylabel("Phase-2 Fuzzy + Neighbor Merges", color="#B4532A", fontsize=9.5, fontweight="bold")
    ax1_r.tick_params(axis="y", colors="#B4532A", labelsize=8.5)
    ax1_r.spines["top"].set_visible(False)

    for idx, (bar, cnt) in enumerate(zip(bars, soft_nb)):
        txt_kwargs = dict(
            ha="center",
            va="bottom",
            fontsize=8.0,
            fontweight="bold",
            color="#9A3F1F",
            zorder=5,
        )
        if idx == 4:
            txt_kwargs["bbox"] = dict(
                boxstyle="square,pad=0.08",
                facecolor="white",
                edgecolor="none",
                alpha=0.88,
            )
        ax1_r.text(
            bar.get_x() + bar.get_width() / 2.0,
            cnt + 6,
            str(cnt),
            **txt_kwargs,
        )

    # Shaded degenerate zone (0.90 - 1.00)
    ax1.axvspan(5.5, 8.45, color="#EAF2FA", alpha=0.65, zorder=0)
    ax1.text(
        7.0,
        0.883,
        "Degenerate zone:\nfuzzy = 0, neighbor = 0",
        ha="center",
        va="center",
        fontsize=8.0,
        color="#334155",
        style="italic",
        bbox=dict(boxstyle="round,pad=0.28", facecolor="white", edgecolor="#CBD5E1", alpha=0.92),
        zorder=3,
    )

    # Selected tau = 0.80 highlight line (index 4)
    ax1.axvline(4, color="#D97A54", linestyle="--", linewidth=1.4, zorder=2)
    ax1.text(
        4.12,
        0.996,
        "Selected (0.80)",
        ha="left",
        va="top",
        fontsize=8.2,
        fontweight="bold",
        color="#B4532A",
    )

    # Reference baselines (Human full-pool Pairwise F1 from Table 4.1)
    ax1.axhline(0.7127, color="#64748B", linestyle=":", linewidth=1.15, zorder=2)
    ax1.text(8.38, 0.717, "MiniRAG PF1 (0.7127)", ha="right", va="bottom", fontsize=7.6, color="#475569")
    ax1.axhline(0.6874, color="#94A3B8", linestyle="-.", linewidth=1.05, zorder=2)
    ax1.text(8.38, 0.682, "ENM PF1 (0.6874)", ha="right", va="top", fontsize=7.6, color="#64748B")

    l1, = ax1.plot(
        x,
        b3,
        color="#2B5B84",
        marker="o",
        markersize=5.5,
        linewidth=2.0,
        label="B³ F1 (full pool)",
        zorder=4,
    )
    l2, = ax1.plot(
        x,
        pf1,
        color="#0F766E",
        marker="s",
        markersize=5.2,
        linewidth=2.0,
        label="Pairwise F1 (full pool)",
        zorder=4,
    )

    ax1.set_ylim(0.585, 1.018)
    ax1.set_xticks(x)
    ax1.set_xticklabels([f"{t:.2f}" for t in taus], fontsize=8.5)
    ax1.set_xlabel(r"Similarity Threshold $\tau_{\mathrm{sim}}$ ($n_{\min}=2,\; \lambda=0.20$)", fontsize=9.5, fontweight="bold")
    ax1.set_ylabel("F1 Score (Human tuple pool)", fontsize=9.5, fontweight="bold", color="#1E293B")
    ax1.tick_params(axis="y", labelsize=8.5)
    ax1.grid(axis="y", linestyle="--", alpha=0.25)
    ax1.spines["top"].set_visible(False)

    handles1 = [l1, l2, bars]
    labels1 = [h.get_label() for h in handles1]
    ax1.legend(
        handles1,
        labels1,
        loc="lower center",
        bbox_to_anchor=(0.5, 1.01),
        ncol=3,
        fontsize=7.4,
        frameon=True,
        facecolor="white",
        edgecolor="#CBD5E1",
        framealpha=0.95,
        columnspacing=0.8,
        handletextpad=0.4,
    )
    ax1.set_title(r"(a) Quality vs. Phase-2 Merge Trade-off across $\tau_{\mathrm{sim}}$", fontsize=10, fontweight="bold", pad=30)

    # --- Panel (b): 3x3 pastel regime grid n_min x lambda at tau_sim = 0.80 ---
    grid_rows = summary["grid9_t080"]["rows"]
    lookup = {(r["n_min"], round(r["lambda"], 2)): r for r in grid_rows}
    nmins = [1, 2, 3]
    lams = [0.00, 0.20, 0.50]

    ax2.set_facecolor("white")
    ax2.set_xlim(-0.5, 2.5)
    ax2.set_ylim(2.5, -0.5)

    for i, n in enumerate(nmins):
        for j, lam in enumerate(lams):
            r = lookup[(n, lam)]
            b3v = r["metrics"]["b3_f1"]
            fpv = r["metrics"]["fp_false_merge"]
            nbv = r["breakdown"]["nb"]
            is_collapse = (n == 1 and lam == 0.00)
            is_selected = (n == 2 and lam == 0.20)
            is_active = (nbv > 0 and not is_collapse)

            if is_collapse:
                fc, ec, lw, ls = "#FBD3C1", "#C85A32", 1.8, "--"
                txt_color, fw = "#7C2D12", "bold"
            elif is_selected:
                fc, ec, lw, ls = "#B5E6DC", "#0F766E", 2.4, "-"
                txt_color, fw = "#0F3D38", "bold"
            elif is_active:
                fc, ec, lw, ls = "#D6F0EA", "#8CCDC0", 1.0, "-"
                txt_color, fw = "#1E293B", "normal"
            else:
                fc, ec, lw, ls = "#EAF2FA", "#C5D6E8", 1.0, "-"
                txt_color, fw = "#1E293B", "normal"

            cell = patches.FancyBboxPatch(
                (j - 0.45, i - 0.45),
                0.90,
                0.90,
                boxstyle="round,pad=0.0,rounding_size=0.05",
                facecolor=fc,
                edgecolor=ec,
                linewidth=lw,
                linestyle=ls,
                zorder=2,
            )
            ax2.add_patch(cell)

            if is_collapse:
                ax2.text(
                    j,
                    i - 0.40,
                    "Over-merge",
                    ha="center",
                    va="top",
                    fontsize=7.3,
                    fontweight="bold",
                    color="#9A3412",
                    bbox=dict(boxstyle="round,pad=0.14", facecolor="#FFF1EA", edgecolor="#C85A32", linewidth=0.8),
                    zorder=4,
                )
            elif is_selected:
                ax2.text(
                    j,
                    i - 0.40,
                    "Selected*",
                    ha="center",
                    va="top",
                    fontsize=7.4,
                    fontweight="bold",
                    color="#0F5132",
                    bbox=dict(boxstyle="round,pad=0.14", facecolor="#FEF3C7", edgecolor="#0F766E", linewidth=0.9),
                    zorder=4,
                )

            y_txt = i + 0.11 if (is_collapse or is_selected) else i
            cell_txt = f"B³ F1: {b3v:.4f}\nFP: {fpv:,}\nNb merges: {nbv}"
            ax2.text(
                j,
                y_txt,
                cell_txt,
                ha="center",
                va="center",
                fontsize=8.2,
                fontweight=fw,
                color=txt_color,
                linespacing=1.35,
                zorder=3,
            )

    legend_patches = [
        patches.Patch(facecolor="#FBD3C1", edgecolor="#C85A32", linestyle="--", linewidth=1.2, label="Over-merge"),
        patches.Patch(facecolor="#D6F0EA", edgecolor="#0F766E", linewidth=1.2, label="Active & Controlled"),
        patches.Patch(facecolor="#EAF2FA", edgecolor="#94A3B8", linewidth=1.0, label="Inactive (0 merges)"),
    ]
    ax2.legend(
        handles=legend_patches,
        loc="lower center",
        bbox_to_anchor=(0.5, 1.01),
        ncol=3,
        fontsize=7.4,
        frameon=True,
        facecolor="white",
        edgecolor="#CBD5E1",
        framealpha=0.95,
        columnspacing=0.8,
        handletextpad=0.4,
    )

    ax2.set_xticks(np.arange(len(lams)))
    ax2.set_xticklabels([f"{l:.2f}" for l in lams], fontsize=9)
    ax2.set_yticks(np.arange(len(nmins)))
    ax2.set_yticklabels([str(n) for n in nmins], fontsize=9)
    ax2.set_xlabel("Adamic–Adar Smoothing Factor $\\lambda$", fontsize=9.5, fontweight="bold")
    ax2.set_ylabel(r"Min. Shared Neighbors $n_{\min}$", fontsize=9.5, fontweight="bold")
    ax2.set_title(r"(b) Interaction of $n_{\min}$ and $\lambda$ ($\tau_{\mathrm{sim}}=0.80$)", fontsize=10, fontweight="bold", pad=30)
    for spine in ax2.spines.values():
        spine.set_visible(False)
    ax2.tick_params(axis="both", length=0)

    fig.subplots_adjust(left=0.06, right=0.98, top=0.86, bottom=0.14, wspace=0.34)
    FIG_PDF.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_PDF, bbox_inches="tight", pad_inches=0.12)
    fig.savefig(ARTIFACT_PNG, bbox_inches="tight", pad_inches=0.12, dpi=300)
    plt.close(fig)


def main() -> None:
    summary = build_summary()
    plot_figure(summary)
    print(f"Saved summary JSON: {SUMMARY_JSON}")
    print(f"Saved PDF figure:   {FIG_PDF}")
    print(f"Saved PNG preview:  {ARTIFACT_PNG}")
    print(f"9-way common mentions count at tau=0.80: {summary['grid9_t080']['common_mentions_count']}")
    for r in summary["grid9_t080"]["rows"]:
        m = r["metrics"]
        c = r["common_9way"]
        b = r["breakdown"]
        print(
            f"  {r['cfg_key']}: N={m['nodes']:4d} Amb={m['gold_surface_forms_ambiguous']:2d} "
            f"nb={b['nb']:3d} | Full: PF1={m['pairwise_f1']:.4f} B3={m['b3_f1']:.4f} FP={m['fp_false_merge']:4d} "
            f"| Common9: PF1={c['pairwise_f1']:.4f} B3={c['b3_f1']:.4f}"
        )


if __name__ == "__main__":
    main()
