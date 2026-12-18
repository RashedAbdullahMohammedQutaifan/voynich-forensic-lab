"""Publication-grade 300 DPI scientific figures for Experiment E3.

Follows scientific-visualization guardrails:
  - Okabe-Ito colorblind-safe palette on opaque white background
  - Redundant visual cues (color + marker/hatch/direct labels)
  - Explicit n, sampling unit (physical leaves / lines / tokens), and 95% CIs
  - Matplotlib OO API with layout="constrained" (no tight_layout)
  - Four 300 DPI PNG deliverables under reports/figures/e3/:
      1. e3_0_rz_codicology_and_reg02b.png
      2. e3_1_blind_iconography.png
      3. e3_2_full_ms_ink_and_gaps.png
      4. e3_3_stroke_geometry.png
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from experiments.e3_visual_iconographic import FIGURES_E3_DIR

# Okabe-Ito accessible palette
OI = {
    "blue": "#0072B2",
    "orange": "#E69F00",
    "vermilion": "#D55E00",
    "bluish_green": "#009E73",
    "sky": "#56B4E9",
    "reddish_purple": "#CC79A7",
    "black": "#1A1A1A",
    "gray": "#6E6E6E",
}


def _apply_pub_style() -> None:
    plt.rcParams.update(
        {
            "figure.facecolor": "#FFFFFF",
            "axes.facecolor": "#FFFFFF",
            "savefig.facecolor": "#FFFFFF",
            "font.family": "DejaVu Sans",
            "font.size": 9.5,
            "axes.titlesize": 10.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 9.5,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "grid.linestyle": "--",
            "legend.frameon": True,
            "legend.framealpha": 0.92,
            "legend.edgecolor": "#CCCCCC",
        }
    )


def plot_e3_0_rz_codicology_and_reg02b(e3_0: dict[str, Any], out_dir: Path = FIGURES_E3_DIR) -> Path:
    """Figure E3.0: Within-H1 RZ Shift, Non-Circular Key-Block LOPO/ICC, and Confirmatory REG_02B + f58 vs H3_B."""
    _apply_pub_style()
    fig, axes = plt.subplots(1, 3, figsize=(15.2, 4.8), layout="constrained")

    # Panel A: Within-H1 External RZ Register Shift (54 physical leaves)
    ax = axes[0]
    h1m = e3_0["within_h1_rz"]["metrics"]
    cats = ["ed_ratio\n(ZL)", "ed_proxy\n(v101)", "V_E->DY\n(%/100)", "V_OA->BR\n(%/100)"]
    keys = ["ed_ratio", "ed_ratio_v101", "fsa_ve_to_dy_pct", "fsa_voa_to_bridge_pct"]
    scales = [1.0, 1.0, 0.01, 0.01]
    x = np.arange(len(cats))
    w = 0.26
    vals_a = [h1m[k]["by_leaf_class"]["A"]["mean"] * s for k, s in zip(keys, scales)]
    vals_ap = [h1m[k]["by_page_class"].get("A+", {}).get("mean", float("nan")) * s for k, s in zip(keys, scales)]
    vals_ae = [h1m[k]["by_leaf_class"]["Ae"]["mean"] * s for k, s in zip(keys, scales)]
    ax.bar(x - w, vals_a, w, label="RZ A (39 leaves)", color=OI["blue"], edgecolor="#111111", linewidth=0.6)
    ax.bar(x, vals_ap, w, label="RZ A+ (9 pages)", color=OI["orange"], hatch="//", edgecolor="#111111", linewidth=0.6)
    ax.bar(x + w, vals_ae, w, label="RZ Ae (9 leaves)", color=OI["vermilion"], hatch="..", edgecolor="#111111", linewidth=0.6)
    for i, k in enumerate(keys):
        p_v = h1m[k]["leaf_perm_kruskal"]["perm_p"]
        top_y = max(v for v in (vals_a[i], vals_ap[i], vals_ae[i]) if not math.isnan(v))
        ax.text(i, top_y + 0.005, f"p={p_v:.3f}" if p_v > 0.001 else "p<.001", ha="center", va="bottom", fontsize=7.8, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(cats)
    ax.set_ylabel("Mean Proportion (Leaf / Page Level)")
    ax.set_title("A. Within-H1 External RZ Shift (n=54 Leaves)")
    ax.set_ylim(0, max(vals_ae + vals_a) * 1.46)
    ax.legend(fontsize=7.6, loc="upper right")

    # Panel B: Non-Circular Physical Key-Block Discovery (LOPO OOS R2 + Nested Variance Share)
    ax = axes[1]
    lopo = e3_0["physical_unit_keyblock"]["lopo_full_manuscript"]
    feats = ["ed_ratio", "fsa_ve_to_dy_pct", "eo_rate", "q_init_rate", "orth_chsh_prefix_rate"]
    flabs = ["ed_ratio", "V_E->DY", "eo_rate", "q_init", "Orth ch/sh"]
    xf = np.arange(len(feats))
    w2 = 0.25
    r_leaf = [lopo[f]["lopo_models"]["same_leaf_opposite_side"]["oos_r2"] for f in feats]
    r_bif = [lopo[f]["lopo_models"]["same_bifolio_conjugate_leaf"]["oos_r2"] for f in feats]
    r_qui = [lopo[f]["lopo_models"]["same_quire_other_bifolios"]["oos_r2"] for f in feats]
    ax.bar(xf - w2, r_leaf, w2, label="Same Leaf (r<->v)", color=OI["sky"], edgecolor="#111111", linewidth=0.6)
    ax.bar(xf, r_bif, w2, label="Conjugate Leaf (Same Bifolio)", color=OI["bluish_green"], hatch="//", edgecolor="#111111", linewidth=0.6)
    ax.bar(xf + w2, r_qui, w2, label="Other Bifolios (Same Quire)", color=OI["gray"], hatch="xx", edgecolor="#111111", linewidth=0.6)
    ax.axhline(0.0, color="#222222", linewidth=0.8)
    ax.set_xticks(xf)
    ax.set_xticklabels(flabs, rotation=15, ha="right")
    ax.set_ylabel("Pure Codicological LOPO OOS R²")
    ax.set_title("B. Physical Unit of Switching (Bifolio Key-Block)")
    ax.legend(fontsize=7.8, loc="lower left")

    # Panel C: Confirmatory REG_02B 50/50 Holdout & f58 (H3_A) vs H3_B
    ax = axes[2]
    sp = e3_0["reg02b_confirmatory_and_h3"]["currier_b_50_50_holdout"]
    h3 = e3_0["reg02b_confirmatory_and_h3"]["h3_f58_vs_h3b"]["matched_lines"]
    groups = ["CurB Disc\n(20 Lf)", "CurB Conf\n(20 Lf)", "f58 H3_A\n(1 Lf, $I=S)", "H3_B\n(14 Lf)"]
    zl_s = [sp["discovery_zl"], sp["confirmatory_zl"], h3["H3_A_f58_zl"], h3["H3_B_zl"]]
    v1_s = [sp["discovery_v101"], sp["confirmatory_v101"], h3["H3_A_f58_v101"], h3["H3_B_v101"]]
    xg = np.arange(len(groups))
    w3 = 0.34
    z_m = [d["delta_paired_mean"] for d in zl_s]
    z_err = [[d["delta_paired_mean"] - d["ci95_lo"] for d in zl_s], [d["ci95_hi"] - d["delta_paired_mean"] for d in zl_s]]
    v_m = [d["delta_paired_mean"] for d in v1_s]
    v_err = [[d["delta_paired_mean"] - d["ci95_lo"] for d in v1_s], [d["ci95_hi"] - d["delta_paired_mean"] for d in v1_s]]
    ax.bar(xg - w3 / 2, z_m, w3, yerr=z_err, capsize=3, label="ZL3b-n (chars)", color=OI["blue"], edgecolor="#111111", linewidth=0.6)
    ax.bar(xg + w3 / 2, v_m, w3, yerr=v_err, capsize=3, label="v101 (glyphs)", color=OI["vermilion"], hatch="//", edgecolor="#111111", linewidth=0.6)
    ax.axhline(0.0, color="#111111", linewidth=0.9)
    ax.set_xticks(xg)
    ax.set_xticklabels(groups)
    ax.set_ylabel("Paired FINAL - BODY Length (95% Boot CI)")
    ax.set_title("C. Confirmatory REG_02B & f58 vs H3_B")
    ax.legend(fontsize=8, loc="upper left")

    fig.suptitle("Experiment E3.0 — External RZ Dialect Shift Within H1, Bifolio Key-Block & Confirmatory REG_02B", fontsize=11.5, fontweight="bold")
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "e3_0_rz_codicology_and_reg02b.png"
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    return out_path


def plot_e3_1_blind_iconography(e3_1: dict[str, Any], out_dir: Path = FIGURES_E3_DIR) -> Path:
    """Figure E3.1: Blind Zodiac @Lz vs @Cc Visual-Class Profiles, LOPLO Across All 4 Label Families, and Matched-N 5g KN."""
    _apply_pub_style()
    fig, axes = plt.subplots(1, 3, figsize=(15.2, 4.8), layout="constrained")

    # Panel A: Zodiac Blind Visual-Class Profile (@Lz vs @Cc on identical 12 panels / 4 leaves)
    ax = axes[0]
    z = e3_1["zodiac_lz_vs_cc"]
    metrics = ["a/(a+e)", "ed_ratio", "ot/(ot+ok)"]
    mkeys = ["a_over_ae", "ed_ratio", "ot_over_otok"]
    xm = np.arange(len(metrics))
    w = 0.19
    bar_lz = [z["ZL_Lz"]["metrics"][k]["mean_barreled_or_tub"] for k in mkeys]
    fre_lz = [z["ZL_Lz"]["metrics"][k]["mean_nude_free"] for k in mkeys]
    bar_cc = [z["ZL_Cc_control"]["metrics"][k]["mean_barreled_or_tub"] for k in mkeys]
    fre_cc = [z["ZL_Cc_control"]["metrics"][k]["mean_nude_free"] for k in mkeys]
    ax.bar(xm - 1.5 * w, bar_lz, w, label="@Lz Bar/Tub (5)", color=OI["blue"], edgecolor="#111")
    ax.bar(xm - 0.5 * w, fre_lz, w, label="@Lz NudeFree (7)", color=OI["vermilion"], edgecolor="#111")
    ax.bar(xm + 0.5 * w, bar_cc, w, label="@Cc Bar/Tub (ctrl)", color=OI["sky"], hatch="//", edgecolor="#111")
    ax.bar(xm + 1.5 * w, fre_cc, w, label="@Cc NudeFree (ctrl)", color=OI["orange"], hatch="//", edgecolor="#111")
    ax.set_xticks(xm)
    ax.set_xticklabels(metrics)
    ax.set_ylabel("Mean Panel Proportion (ZL3b-n)")
    ax.set_ylim(0, 1.08)
    ax.set_title("A. Blind Zodiac @Lz vs Running @Cc (12 Signs / 4 Lf)")
    ax.legend(fontsize=7.5, loc="upper right", ncol=2)

    # Panel B: Leave-One-Physical-Leaf-Out (LOPLO) Balanced Accuracy across All 4 Label Families (ZL & v101)
    ax = axes[1]
    bp = e3_1["bio_and_pharma_labels"]
    fams = ["Zodiac\n@Lz", "Zodiac\n@Cc (ctrl)", "Bio-B\n@Ln vs @Lt", "Pharma\n@Lc vs @Lf"]
    zl_ba = [
        z["ZL_Lz"]["loplo_centroid_perm"]["balanced_acc"],
        z["ZL_Cc_control"]["loplo_centroid_perm"]["balanced_acc"],
        bp["ZL_Bio_Ln_vs_Lt"]["loplo_balanced_acc"],
        bp["ZL_Pharma_Lc_vs_Lf"]["loplo_balanced_acc"],
    ]
    v1_ba = [
        z["v101_Lz"]["loplo_centroid_perm"]["balanced_acc"],
        z["v101_Cc_control"]["loplo_centroid_perm"]["balanced_acc"],
        bp["v101_Bio_Ln_vs_Lt"]["loplo_balanced_acc"],
        bp["v101_Pharma_Lc_vs_Lf"]["loplo_balanced_acc"],
    ]
    xf = np.arange(len(fams))
    w2 = 0.34
    ax.bar(xf - w2 / 2, zl_ba, w2, label="ZL3b-n (EVA)", color=OI["blue"], edgecolor="#111")
    ax.bar(xf + w2 / 2, v1_ba, w2, label="v101 (Claston)", color=OI["bluish_green"], hatch="//", edgecolor="#111")
    ax.axhline(0.50, color=OI["vermilion"], linestyle="--", linewidth=1.2, label="Chance (0.50)")
    for i in range(len(fams)):
        ax.text(i - w2 / 2, zl_ba[i] + 0.02, f"{zl_ba[i]:.2f}", ha="center", va="bottom", fontsize=7.8)
        ax.text(i + w2 / 2, v1_ba[i] + 0.02, f"{v1_ba[i]:.2f}", ha="center", va="bottom", fontsize=7.8)
    ax.set_xticks(xf)
    ax.set_xticklabels(fams)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("LOPLO Out-of-Sample Balanced Accuracy")
    ax.set_title("B. LOPLO Morphological Classification (Zero Leaf Leakage)")
    ax.legend(fontsize=7.8, loc="upper right")

    # Panel C: Isolated-Label vs Running-Text CompleteLink & 5g KN Persistence at Matched N
    ax = axes[2]
    cp = e3_1["label_compression_and_5gkn"]
    ckeys = ["ZL_Lz_vs_Cc", "v101_Lz_vs_Cc", "ZL_AllTargetLabels_vs_RunningP0", "v101_AllTargetLabels_vs_RunningP0"]
    clabs = ["ZL\n@Lz/@Cc", "v101\n@Lz/@Cc", "ZL AllLab\n/@P0", "v101 AllLab\n/@P0"]
    xc = np.arange(len(ckeys))
    w3 = 0.34
    lab_or = [cp[k]["labels_5gkn_or_mean"] for k in ckeys]
    run_or = [cp[k]["running_5gkn_or_mean"] for k in ckeys]
    lab_sd = [cp[k]["labels_5gkn_or_sd"] for k in ckeys]
    run_sd = [cp[k]["running_5gkn_or_sd"] for k in ckeys]
    ax.bar(xc - w3 / 2, lab_or, w3, yerr=lab_sd, capsize=3, label="Isolated Labels", color=OI["reddish_purple"], edgecolor="#111")
    ax.bar(xc + w3 / 2, run_or, w3, yerr=run_sd, capsize=3, label="Running Text (Matched N)", color=OI["orange"], hatch="//", edgecolor="#111")
    ax.axhline(1.0, color="#222", linestyle=":", linewidth=1.0, label="Null OR = 1.0")
    ax.set_xticks(xc)
    ax.set_xticklabels(clabs)
    ax.set_ylabel("5g KN 3-Way Persistence (Mantel-Haenszel OR)")
    ax.set_title("C. Label vs Running Persistence (Matched N, 10 Seeds)")
    ax.legend(fontsize=7.8, loc="upper left")

    zi = e3_1["blind_coding_intercoder"]["zodiac_intercoder"]
    fig.suptitle(
        f"Experiment E3.1 — Blind Iconographic Grounding (Zodiac Inter-Coder kappa={zi['cohen_kappa_binary']:.3f}, ICC={zi['icc_2_1_ordinal']:.3f})",
        fontsize=11.5,
        fontweight="bold",
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "e3_1_blind_iconography.png"
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    return out_path


def plot_e3_2_full_ms_ink_and_gaps(e3_2: dict[str, Any], out_dir: Path = FIGURES_E3_DIR) -> Path:
    """Figure E3.2: Blind 2-Extractor ICC(2,1) Pilot, Physical REG_02B (Voynich + Latin), and v101/D2e Gap Audits."""
    _apply_pub_style()
    fig, axes = plt.subplots(1, 3, figsize=(15.4, 4.8), layout="constrained")

    # Panel A: Two-Extractor Blind Pilot Scatter (Widths px) + ICC(2,1) Gate
    ax = axes[0]
    raw = e3_2["pilot_raw_arrays_for_audit"]
    w1 = np.asarray(raw["voynich_widths_e1"], dtype=np.float64)
    w2 = np.asarray(raw["voynich_widths_e2"], dtype=np.float64)
    lw1 = np.asarray(raw["latin_widths_e1"], dtype=np.float64)
    lw2 = np.asarray(raw["latin_widths_e2"], dtype=np.float64)
    icc_vw = e3_2["pilot_icc_hard_gate"]["voynich_all_width"]
    icc_vg = e3_2["pilot_icc_hard_gate"]["voynich_all_gap"]
    icc_lw = e3_2["pilot_icc_hard_gate"]["latin_control_width"]
    ax.scatter(w1, w2, s=10, alpha=0.35, color=OI["blue"], label=f"Voynich (n={len(w1)}, ICC={icc_vw['icc_2_1']:.3f})")
    if len(lw1):
        ax.scatter(lw1, lw2, s=14, alpha=0.55, marker="^", color=OI["vermilion"], label=f"Latin Ctrl (n={len(lw1)}, ICC={icc_lw['icc_2_1']:.3f})")
    mx = max(float(np.max(w1)) if len(w1) else 200.0, float(np.max(lw1)) if len(lw1) else 200.0) * 1.05
    ax.plot([0, mx], [0, mx], color="#111", linestyle="--", linewidth=1.0, label="y = x (Identity)")
    ax.set_xlim(0, mx)
    ax.set_ylim(0, mx)
    ax.set_xlabel("Extractor 1: Sauvola Projection Width (px)")
    ax.set_ylabel("Extractor 2: DoG Morph-CC Width (px)")
    ax.set_title(f"A. Blind Pilot Gate (Gap ICC={icc_vg['icc_2_1']:.3f} >= 0.80)")
    ax.legend(fontsize=7.6, loc="upper left")

    # Panel B: Physical REG_02B (FINAL - BODY in px) — Blind E1, Blind E2, and Strictly Text-Aligned Verified
    ax = axes[1]
    m1 = e3_2["measurement_1_physical_reg02b"]
    tva = m1.get("text_verified_aligned", {})
    slabs = ["Currier B\n(10 Lf)", "Currier A\n(7 Lf)", "f58 H3_A\n(1 Lf)", "H3_B\n(5 Lf)"]
    e1_keys = ["Currier_B_E1", "Currier_A_E1", "H3_A_f58_E1", "H3_B_E1"]
    e2_keys = ["Currier_B_E2", "Currier_A_E2", "H3_A_f58_E2", "H3_B_E2"]
    al_keys = ["Currier_B_Aligned", "Currier_A_Aligned", "H3_A_f58_Aligned", "H3_B_Aligned"]
    xs = np.arange(len(slabs))
    w = 0.25
    e1_v = [m1[k]["delta_px"] for k in e1_keys]
    e1_err = [[max(0.0, m1[k]["delta_px"] - m1[k]["delta_px_ci95"][0]) for k in e1_keys], [max(0.0, m1[k]["delta_px_ci95"][1] - m1[k]["delta_px"]) for k in e1_keys]]
    e2_v = [m1[k]["delta_px"] for k in e2_keys]
    e2_err = [[max(0.0, m1[k]["delta_px"] - m1[k]["delta_px_ci95"][0]) for k in e2_keys], [max(0.0, m1[k]["delta_px_ci95"][1] - m1[k]["delta_px"]) for k in e2_keys]]
    al_v = [tva[k]["delta_px"] for k in al_keys]
    al_err = [[max(0.0, tva[k]["delta_px"] - tva[k]["delta_px_ci95"][0]) for k in al_keys], [max(0.0, tva[k]["delta_px_ci95"][1] - tva[k]["delta_px"]) for k in al_keys]]
    ax.bar(xs - w, e1_v, w, yerr=e1_err, capsize=2.5, label="Blind E1 (Sauvola)", color=OI["blue"], edgecolor="#111")
    ax.bar(xs, e2_v, w, yerr=e2_err, capsize=2.5, label="Blind E2 (Morph-CC)", color=OI["orange"], hatch="//", edgecolor="#111")
    ax.bar(xs + w, al_v, w, yerr=al_err, capsize=2.5, label="Text-Aligned (r>=0.60)", color=OI["bluish_green"], hatch="..", edgecolor="#111")
    ax.axhline(0.0, color="#111", linewidth=0.9)
    ax.set_xticks(xs)
    ax.set_xticklabels(slabs, fontsize=8.3)
    ax.set_ylabel("Physical FINAL - BODY Ink Width (px, 95% CI)")
    ax.set_title("B. Physical REG_02B Ink-Width Test")
    ax.legend(fontsize=7.3, loc="lower left")

    # Panel C: Physical Inter-Word Gap Widths (v101-Disputed vs Consensus vs Intra-Word & D2e_SymMask Matched)
    ax = axes[2]
    m2 = e3_2["measurement_2_v101_disputed_spaces"]
    m3 = e3_2["measurement_3_d2e_symmask_matched_gaps"]
    gcats = ["Intra-Word\nMidpoint", "v101-Disputed\nSplits", "Same-Line\nConsensus", "D2e Top-30\n(Exact 1:1)", "Exact 1:1\nCtrl Spaces"]
    gvals = [
        m2["intraword_gap_mean_px"],
        m2["disputed_gap_mean_px"],
        m2["consensus_space_mean_px"],
        m3["extractor_1"].get("top_mean_px", float("nan")),
        m3["extractor_1"].get("ctrl_mean_px", float("nan")),
    ]
    gcols = [OI["gray"], OI["vermilion"], OI["blue"], OI["bluish_green"], OI["sky"]]
    ghatch = ["", "///", "", "..", ""]
    xg = np.arange(len(gcats))
    bars = ax.bar(xg, gvals, 0.58, color=gcols, edgecolor="#111", linewidth=0.7)
    for b, ht in zip(bars, ghatch):
        if ht:
            b.set_hatch(ht)
    for i, val in enumerate(gvals):
        if not math.isnan(val):
            ax.text(i, val + 0.8, f"{val:.1f}px", ha="center", va="bottom", fontsize=8.2, fontweight="bold")
    ax.set_xticks(xg)
    ax.set_xticklabels(gcats, fontsize=8.0)
    ax.set_ylabel("Mean Physical Whitespace Gap (px)")
    ax.set_ylim(0, max(v for v in gvals if not math.isnan(v)) * 1.24)
    ax.set_title("C. Physical Whitespace Audit: v101 & D2e_SymMask")

    fig.suptitle("Experiment E3.2 — Full-Manuscript Physical Ink-Width & Inter-Word Gap CV (Balanced Yale IIIF + Latin Control)", fontsize=11.5, fontweight="bold")
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "e3_2_full_ms_ink_and_gaps.png"
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    return out_path


def plot_e3_3_stroke_geometry(e3_3: dict[str, Any], out_dir: Path = FIGURES_E3_DIR) -> Path:
    """Figure E3.3: Line-Final -m/-p Flourish Geometry, a/e Physical Geometry, and Sub-EVA Hand vs RZ Variation."""
    _apply_pub_style()
    fig, axes = plt.subplots(1, 3, figsize=(15.2, 4.8), layout="constrained")

    # Panel A: Line-Final -m vs non-m Physical Tail Geometry
    ax = axes[0]
    fl = e3_3["line_final_m_flourish_audit"]["final_m_vs_final_nonm_zl"]
    fkeys = ["tail_vert_extent", "tail_lower_ink", "tail_upper_ink", "tail_ink_density", "tok_width_norm"]
    flabs = ["Tail Vert\nExtent", "Tail Lower\nInk Frac", "Tail Upper\nInk Frac", "Tail Ink\nDensity", "Token Width\n/ x-height"]
    xf = np.arange(len(fkeys))
    w = 0.34
    m_vals = [fl[k]["mean_a"] for k in fkeys]
    nm_vals = [fl[k]["mean_b"] for k in fkeys]
    ax.bar(xf - w / 2, m_vals, w, label=f"FINAL -m (n={fl['tail_vert_extent']['n_a']})", color=OI["vermilion"], edgecolor="#111")
    ax.bar(xf + w / 2, nm_vals, w, label=f"FINAL non-m (n={fl['tail_vert_extent']['n_b']})", color=OI["blue"], hatch="//", edgecolor="#111")
    for i, k in enumerate(fkeys):
        pv = fl[k]["perm_p"]
        top_y = max(m_vals[i], nm_vals[i])
        tag = "*" if pv < 0.05 else "ns"
        ax.text(i, top_y + 0.05, f"{tag}\np={pv:.3f}" if pv > 0.001 else "*\np<.001", ha="center", va="bottom", fontsize=7.3)
    ax.set_xticks(xf)
    ax.set_xticklabels(flabs, fontsize=8.0)
    ax.set_ylabel("Normalized Physical Stroke Metric")
    ax.set_ylim(0, max(m_vals + nm_vals) * 1.28)
    ax.set_title("A. Line-Final -m vs Non-m Stroke Geometry")
    ax.legend(fontsize=8, loc="upper left")

    # Panel B: Sub-EVA Visual Features Explained by Hand vs Currier/RZ (After Glyph Residualization!)
    ax = axes[1]
    ols = e3_3["sub_eva_hand_vs_rz_ols"]
    gkeys = ["tok_vert_extent", "tok_aspect_ratio", "tok_ink_density", "tok_loops", "tok_width_per_eva_char"]
    glabs = ["Vert\nExtent", "Aspect\nRatio", "Ink\nDensity", "Loop\nCount", "px / EVA\nChar"]
    xg = np.arange(len(gkeys))
    w2 = 0.34
    r2_h = [ols[k]["resid_hand_r2"] * 100.0 for k in gkeys]
    r2_c = [ols[k]["resid_currier_r2"] * 100.0 for k in gkeys]
    ax.bar(xg - w2 / 2, r2_h, w2, label="Davis Hand (H1/H2/H3, excl. H5)", color=OI["bluish_green"], edgecolor="#111")
    ax.bar(xg + w2 / 2, r2_c, w2, label="Currier / RZ (A vs B)", color=OI["reddish_purple"], hatch="//", edgecolor="#111")
    ax.set_xticks(xg)
    ax.set_xticklabels(glabs, fontsize=8.2)
    ax.set_ylabel("Residualized Variance Explained (% R²)")
    ax.set_ylim(0, max(r2_h + r2_c) * 1.28)
    ax.set_title("B. Sub-EVA Stroke Variation: Hand vs RZ (Glyph-Controlled)")
    ax.legend(fontsize=7.6, loc="upper right")

    # Panel C: LOPLO Leaf-Level Classification from Purely Glyph-Residualized Visual Features
    ax = axes[2]
    lh = e3_3["sub_eva_loplo_hand"]
    lc = e3_3["sub_eva_loplo_currier_rz"]
    cats = [f"Davis Hand\n(H1/H2/H3, n={lh['n_leaves']} Lf)", f"Currier / RZ\n(A vs B, n={lc['n_leaves']} Lf)"]
    lr_ba = [lh["loplo_logreg_bal_acc"], lc["loplo_logreg_bal_acc"]]
    ct_ba = [lh["loplo_centroid_bal_acc"], lc["loplo_centroid_bal_acc"]]
    chances = [1.0 / 3.0, 0.50]
    xc = np.arange(len(cats))
    w3 = 0.28
    ax.bar(xc - w3 / 2, lr_ba, w3, label="LOPLO LogReg BalAcc", color=OI["blue"], edgecolor="#111")
    ax.bar(xc + w3 / 2, ct_ba, w3, label="LOPLO Centroid BalAcc", color=OI["orange"], hatch="//", edgecolor="#111")
    for i in range(len(cats)):
        ax.plot([i - 0.38, i + 0.38], [chances[i], chances[i]], color=OI["vermilion"], linestyle="--", linewidth=1.4)
        pv = lh["perm_p"] if i == 0 else lc["perm_p"]
        ax.text(i, max(lr_ba[i], ct_ba[i]) + 0.03, f"perm p={pv:.3f}" if pv > 0.001 else "p<.001", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    ax.set_xticks(xc)
    ax.set_xticklabels(cats)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("LOPLO Balanced Accuracy (Dashed = Chance)")
    ax.set_title("C. Pure Sub-EVA Stroke LOPLO (Zero Glyph Leakage)")
    ax.legend(fontsize=8, loc="upper right")

    fig.suptitle(f"Experiment E3.3 — Direct Visual Stroke Geometry Pilot (N={e3_3['n_aligned_tokens']} Exact 1:1 Aligned Tokens)", fontsize=11.5, fontweight="bold")
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "e3_3_stroke_geometry.png"
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    return out_path


def generate_all_e3_figures(payload: dict[str, Any], out_dir: Path = FIGURES_E3_DIR) -> dict[str, str]:
    """Generate all 4 publication-grade 300 DPI E3 figures."""
    p0 = plot_e3_0_rz_codicology_and_reg02b(payload["e3_0"], out_dir=out_dir)
    p1 = plot_e3_1_blind_iconography(payload["e3_1"], out_dir=out_dir)
    p2 = plot_e3_2_full_ms_ink_and_gaps(payload["e3_2"], out_dir=out_dir)
    p3 = plot_e3_3_stroke_geometry(payload["e3_3"], out_dir=out_dir)
    return {
        "e3_0": str(p0),
        "e3_1": str(p1),
        "e3_2": str(p2),
        "e3_3": str(p3),
    }
