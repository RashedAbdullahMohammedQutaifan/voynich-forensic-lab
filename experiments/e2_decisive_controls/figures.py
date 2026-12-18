"""Publication-grade scientific figures for Experiment E2 (reports/figures/e2/).

Follows scientific-visualization standards:
  - Colorblind-safe Okabe-Ito palette with redundant markers, linestyles, and hatching
  - Honest zero baselines on bar charts, explicit units, sample sizes (n), and uncertainty bars
  - layout='constrained', opaque white background, 300 DPI PNG export
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from experiments.e2_decisive_controls.track_e2_4_naibbe_discriminator import (
    DISCRIMINATOR_CATEGORY,
    DISCRIMINATOR_SPECS,
    HARD_GATE_MIN_POWER,
    SEED_DETECT_MIN_Z,
)

# Okabe-Ito colorblind-safe palette (verified WCAG graphical contrast on white)
OI_BLUE = "#0072B2"
OI_VERMILION = "#D55E00"
OI_GREEN = "#009E73"
OI_ORANGE = "#E69F00"
OI_PURPLE = "#CC79A7"
OI_SKY = "#56B4E9"
OI_BLACK = "#1A1A1A"
OI_GRAY = "#707070"


def _apply_pub_rc() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9,
            "axes.titlesize": 10.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 9.5,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "grid.linestyle": "--",
            "legend.frameon": True,
            "legend.facecolor": "white",
            "legend.edgecolor": "#CCCCCC",
            "legend.fontsize": 8.2,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "savefig.facecolor": "white",
        }
    )


# ---------------------------------------------------------------------------
# Figure 1: Track E2.1 — Within-Scribe H3_A vs H3_B & Full 5-Hand Audit
# ---------------------------------------------------------------------------
def plot_e2_1_hands(res_e2_1: dict[str, Any], out_path: Path) -> Path:
    _apply_pub_rc()
    out_path.parent.mkdir(parents=True, exist_ok=True)

    hz = res_e2_1["h3_within_scribe_zl"]
    hv = res_e2_1["h3_within_scribe_v101"]
    hands_by_id = {r["slice_id"]: r for r in res_e2_1["all_hands_audit"]}

    fig, axes = plt.subplots(2, 2, figsize=(13.0, 9.2), dpi=300, layout="constrained")
    fig.suptitle(
        "Experiment E2.1: Within-Scribe Control (H3_A vs H3_B) & Full 5-Hand Audit (H1..H5)",
        fontsize=12.5,
        fontweight="bold",
    )

    # Panel A: ed_ratio across H1..H5 + H3_A vs H3_B (full, matched random, matched contiguous)
    ax = axes[0, 0]
    labels_a = [
        "H1 (A)",
        "H3_A\n(f58r/v)",
        "H3_B\nContig",
        "H3_B\nRand",
        "H3_B\nFull",
        "H2 (B)",
        "H5 (B)",
        "H4 Run\n(None)",
        "H4 Lab\n(None)",
    ]
    vals_a = [
        hands_by_id["H1_A_running"]["ed_ratio"],
        hz["H3_A"]["ed"]["ed_ratio"],
        hz["H3_B_matched_contiguous_blocks"]["ed_ratio_mean"],
        hz["H3_B_matched_random_lines"]["ed_ratio_mean"],
        hz["H3_B_full"]["ed"]["ed_ratio"],
        hands_by_id["H2_B_running"]["ed_ratio"],
        hands_by_id["H5_B_running"]["ed_ratio"],
        hands_by_id["H4_None_running"]["ed_ratio"],
        hands_by_id["H4_None_labels"]["ed_ratio"],
    ]
    # Error bars: Wilson half-width for single slices, SD across 10 seeds for matched subsamples
    errs_a = [
        0.5 * (hands_by_id["H1_A_running"]["ed_ratio_ci95"][1] - hands_by_id["H1_A_running"]["ed_ratio_ci95"][0]),
        0.5 * (hz["H3_A"]["ed"]["ed_ratio_ci95"][1] - hz["H3_A"]["ed"]["ed_ratio_ci95"][0]),
        hz["H3_B_matched_contiguous_blocks"]["ed_ratio_sd"],
        hz["H3_B_matched_random_lines"]["ed_ratio_sd"],
        0.5 * (hz["H3_B_full"]["ed"]["ed_ratio_ci95"][1] - hz["H3_B_full"]["ed"]["ed_ratio_ci95"][0]),
        0.5 * (hands_by_id["H2_B_running"]["ed_ratio_ci95"][1] - hands_by_id["H2_B_running"]["ed_ratio_ci95"][0]),
        0.5 * (hands_by_id["H5_B_running"]["ed_ratio_ci95"][1] - hands_by_id["H5_B_running"]["ed_ratio_ci95"][0]),
        0.5 * (hands_by_id["H4_None_running"]["ed_ratio_ci95"][1] - hands_by_id["H4_None_running"]["ed_ratio_ci95"][0]),
        0.5 * (hands_by_id["H4_None_labels"]["ed_ratio_ci95"][1] - hands_by_id["H4_None_labels"]["ed_ratio_ci95"][0]),
    ]
    colors_a = [OI_BLUE, OI_SKY, OI_VERMILION, OI_VERMILION, OI_VERMILION, OI_ORANGE, OI_PURPLE, OI_GREEN, OI_GRAY]
    hatches_a = ["", "//", "..", "xx", "", "", "", "--", ""]
    x_a = np.arange(len(labels_a))
    bars = ax.bar(x_a, vals_a, yerr=errs_a, capsize=3.5, color=colors_a, edgecolor=OI_BLACK, linewidth=0.8)
    for b, h in zip(bars, hatches_a):
        if h:
            b.set_hatch(h)
    for xi, v in zip(x_a, vals_a):
        if not math.isnan(v):
            ax.text(xi, min(0.98, v + 0.05), f"{v:.2f}", ha="center", va="bottom", fontsize=7.8, fontweight="bold")
    ax.set_xticks(x_a)
    ax.set_xticklabels(labels_a, fontsize=7.6)
    ax.set_ylim(0.0, 1.08)
    ax.set_ylabel("ed_ratio = count('ed') / (count('ed') + count('al'))")
    ax.set_title("A. Currier Dialect Switch Within Scribe H3 & Across H1..H5")

    # Panel B: 10-State Slot-FSA Dialect Path Weights across H1..H5
    ax = axes[0, 1]
    hand_keys_b = ["H1_A_running", "H3_A_running", "H3_B_running", "H2_B_running", "H5_B_running", "H4_None_running"]
    hand_lbls_b = ["H1 (A)", "H3_A (A)", "H3_B (B)", "H2 (B)", "H5 (B)", "H4 (None)"]
    ve_dy = [hands_by_id[k]["ve_to_coda_dy_pct"] for k in hand_keys_b]
    on_ve = [hands_by_id[k]["onset_to_ve_pct"] for k in hand_keys_b]
    voa_br = [hands_by_id[k]["voa_to_bridge_pct"] for k in hand_keys_b]
    xb = np.arange(len(hand_lbls_b))
    w = 0.26
    ax.bar(xb - w, ve_dy, width=w, color=OI_VERMILION, edgecolor=OI_BLACK, label="V_E -> CODA_DY (%)")
    ax.bar(xb, on_ve, width=w, color=OI_ORANGE, edgecolor=OI_BLACK, hatch="//", label="ONSET -> V_E (%)")
    ax.bar(xb + w, voa_br, width=w, color=OI_BLUE, edgecolor=OI_BLACK, hatch="..", label="V_OA -> BRIDGE (%)")
    ax.set_xticks(xb)
    ax.set_xticklabels(hand_lbls_b, fontsize=8.3)
    ax.set_ylim(0.0, max(ve_dy + on_ve + voa_br) * 1.25)
    ax.set_ylabel("Expected Transition Share (%)")
    ax.set_title("B. 10-State Slot-FSA Dialect Path Weights (Universal FSA)")
    ax.legend(loc="upper right")

    # Panel C: Right-Margin -m Jump (pp) vs a<->e Right-Cos across H1..H5
    ax = axes[1, 0]
    m_jumps = [
        hands_by_id[k]["edge"]["m_jump_pp"] if hands_by_id[k]["edge"] else 0.0 for k in hand_keys_b
    ]
    ae_cos = [hands_by_id[k]["ae_right_cos"] for k in hand_keys_b]
    bars_c = ax.bar(xb, m_jumps, width=0.52, color=OI_GREEN, edgecolor=OI_BLACK, label="Line-final -m Jump (pp)")
    for xi, (mj, ac) in enumerate(zip(m_jumps, ae_cos)):
        ax.text(
            xi,
            mj + (0.6 if mj >= 0 else -1.4),
            f"{mj:+.1f}pp\n(a<->e={ac:.3f})",
            ha="center",
            va="bottom" if mj >= 0 else "top",
            fontsize=7.5,
            fontweight="bold",
        )
    ax.axhline(0.0, color=OI_BLACK, linewidth=0.9)
    ax.set_xticks(xb)
    ax.set_xticklabels(hand_lbls_b, fontsize=8.3)
    ax.set_ylim(min(-3.0, min(m_jumps) - 3.5), max(m_jumps) + 5.5)
    ax.set_ylabel("Line-Final -m Jump vs BODY (percentage points)")
    ax.set_title("C. Line-Final -m Jump & Invariant a<->e Right-Cos (<0.05 in All 5 Hands)")

    # Panel D: Cross-Transcription JSD Triangulation & Contiguous vs Random U-Shape Sensitivity
    ax = axes[1, 1]
    jt_zl = hz["jsd_triangulation"]
    jt_v1 = hv["jsd_triangulation"]
    jsd_lbls = ["H3_A vs H1_A\n(Same Dialect)", "H3_A vs H3_B\n(Same Scribe)", "H3_B vs H2_B\n(Same Dialect)", "H1_A vs H2_B\n(Diff Both)"]
    jsd_zl_v = [
        jt_zl["jsd_H3A_vs_H1A_same_dialect"],
        jt_zl["jsd_H3A_vs_H3B_same_scribe"],
        jt_zl["jsd_H3B_vs_H2B_same_dialect"],
        jt_zl["jsd_H1A_vs_H2B_diff_both"],
    ]
    jsd_v1_v = [
        jt_v1["jsd_H3A_vs_H1A_same_dialect"],
        jt_v1["jsd_H3A_vs_H3B_same_scribe"],
        jt_v1["jsd_H3B_vs_H2B_same_dialect"],
        jt_v1["jsd_H1A_vs_H2B_diff_both"],
    ]
    xd = np.arange(len(jsd_lbls))
    wd = 0.35
    ax.bar(xd - wd / 2, jsd_zl_v, width=wd, color=OI_BLUE, edgecolor=OI_BLACK, label="ZL3b-n (EVA)")
    ax.bar(xd + wd / 2, jsd_v1_v, width=wd, color=OI_VERMILION, edgecolor=OI_BLACK, hatch="//", label="v101 (GC2a-n)")
    for xi, (vz, vv) in enumerate(zip(jsd_zl_v, jsd_v1_v)):
        ax.text(xi - wd / 2, vz + 0.008, f"{vz:.3f}", ha="center", va="bottom", fontsize=7.5)
        ax.text(xi + wd / 2, vv + 0.008, f"{vv:.3f}", ha="center", va="bottom", fontsize=7.5)
    ax.set_xticks(xd)
    ax.set_xticklabels(jsd_lbls, fontsize=8.0)
    ax.set_ylim(0.0, max(jsd_zl_v + jsd_v1_v) * 1.28)
    ax.set_ylabel("Glyph Bigram Jensen-Shannon Distance (bits)")
    ax.set_title("D. Dual-Transcription Bigram JSD: H3_A Hybrid Profile (Near-Equidistant)")
    ax.legend(loc="upper left")

    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    return out_path


# ---------------------------------------------------------------------------
# Figure 2: Track E2.2 — Non-EVA Dual-Transcription Replication (v101 vs ZL3b-n)
# ---------------------------------------------------------------------------
def plot_e2_2_eva_vs_v101(res_e2_2: dict[str, Any], out_path: Path) -> Path:
    _apply_pub_rc()
    out_path.parent.mkdir(parents=True, exist_ok=True)

    z = res_e2_2["zl3b_n"]
    v = res_e2_2["v101"]
    cls = res_e2_2["classifications"]

    fig, axes = plt.subplots(2, 2, figsize=(13.2, 9.2), dpi=300, layout="constrained")
    fig.suptitle(
        "Experiment E2.2: Non-EVA Dual-Transcription Replication (v101 GC2a-n vs ZL3b-n EVA)",
        fontsize=12.5,
        fontweight="bold",
    )

    # Panel A: Top-15 Glyph Pair Right-Cos vs Left-Cos (Complementary Positional Allography Quadrant)
    ax = axes[0, 0]
    for corpus_res, color, marker, lbl in [
        (z["right_context"]["full"], OI_BLUE, "o", "ZL3b-n (EVA top-15 pairs)"),
        (v["right_context"]["full"], OI_VERMILION, "^", "v101 (GC2a-n top-15 pairs)"),
    ]:
        rmat = np.array(corpus_res["right_cos_matrix"])
        lmat = np.array(corpus_res["left_cos_matrix"])
        k = rmat.shape[0]
        tri_i, tri_j = np.triu_indices(k, k=1)
        ax.scatter(
            rmat[tri_i, tri_j],
            lmat[tri_i, tri_j],
            c=color,
            marker=marker,
            s=28,
            alpha=0.55,
            edgecolors="none",
            label=lbl,
        )
    # Highlight complementary quadrant: Right-Cos < 0.05 & Left-Cos > 0.25
    ax.axvspan(0.0, 0.05, ymin=0.25, ymax=1.0, color=OI_GREEN, alpha=0.14, label="Allography Zone (R<0.05, L>0.25)")
    ax.axvline(0.05, color=OI_GREEN, linestyle=":", linewidth=1.1)
    ax.axhline(0.25, color=OI_GREEN, linestyle=":", linewidth=1.1)
    # Annotate EVA a<->e and v101 top complementary pair
    ax.annotate(
        f"EVA a<->e\n({z['right_context']['full']['ae_right_cos']:.4f})",
        xy=(z["right_context"]["full"]["ae_right_cos"], z["right_context"]["full"]["ae_left_cos"]),
        xytext=(0.14, 0.45),
        arrowprops={"arrowstyle": "->", "color": OI_BLUE, "lw": 1.0},
        fontsize=8.0,
        fontweight="bold",
        color=OI_BLUE,
    )
    v_comp = v["right_context"]["full"]["complementary_pairs_lt005_leftgt025"]
    if v_comp:
        top_p = v_comp[0]
        ax.annotate(
            f"v101 {top_p['pair']}\n({top_p['right_cos']:.4f})",
            xy=(top_p["right_cos"], top_p["left_cos"]),
            xytext=(0.18, min(0.90, top_p["left_cos"] + 0.16)),
            arrowprops={"arrowstyle": "->", "color": OI_VERMILION, "lw": 1.0},
            fontsize=7.8,
            fontweight="bold",
            color=OI_VERMILION,
        )
    ac_info = cls["REG_01_AE_RIGHT_CONTEXT"].get("v101_ae_equivalent_pair", {})
    if ac_info and not math.isnan(ac_info.get("right_cos", float("nan"))):
        ax.annotate(
            f"v101 a<->c (EVA a<->e)\n({ac_info['right_cos']:.4f})",
            xy=(ac_info["right_cos"], ac_info["left_cos"]),
            xytext=(0.22, 0.27),
            arrowprops={"arrowstyle": "->", "color": OI_ORANGE, "lw": 1.0},
            fontsize=7.6,
            fontweight="bold",
            color="#9C6500",
        )
    ax.set_xlim(-0.02, 1.02)
    ax.set_ylim(0.0, 1.02)
    ax.set_xlabel("Right-Context Cosine Similarity")
    ax.set_ylabel("Left-Context Cosine Similarity")
    ax.set_title(f"A. Top-15 Positional Allography [{cls['REG_01_AE_RIGHT_CONTEXT']['status']}]")
    ax.legend(loc="lower right", fontsize=7.6)

    # Panel B: Line-Final Glyph Conservation (Top-3 Rising vs Top-3 Falling) & Shortening
    ax = axes[0, 1]
    z_ef = z["edge_shift"]["full"]
    v_ef = v["edge_shift"]["full"]
    bar_lbls = (
        [f"ZL -{g}" for g, _ in z_ef["top3_rising_pp"][:2]]
        + [f"ZL -{g}" for g, _ in z_ef["top3_falling_pp"][:2]]
        + [f"v101 -{g}" for g, _ in v_ef["top3_rising_pp"][:2]]
        + [f"v101 -{g}" for g, _ in v_ef["top3_falling_pp"][:2]]
    )
    bar_vals = (
        [val for _, val in z_ef["top3_rising_pp"][:2]]
        + [val for _, val in z_ef["top3_falling_pp"][:2]]
        + [val for _, val in v_ef["top3_rising_pp"][:2]]
        + [val for _, val in v_ef["top3_falling_pp"][:2]]
    )
    bar_cols = [OI_BLUE, OI_BLUE, OI_SKY, OI_SKY, OI_VERMILION, OI_VERMILION, OI_ORANGE, OI_ORANGE]
    bar_hatch = ["", "", "//", "//", "", "", "//", "//"]
    xb = np.arange(len(bar_lbls))
    bars = ax.bar(xb, bar_vals, color=bar_cols, edgecolor=OI_BLACK, linewidth=0.8)
    for b, h in zip(bars, bar_hatch):
        if h:
            b.set_hatch(h)
    for xi, val in zip(xb, bar_vals):
        ax.text(xi, val + (0.45 if val >= 0 else -1.1), f"{val:+.1f}", ha="center", va="bottom" if val >= 0 else "top", fontsize=7.8, fontweight="bold")
    ax.axhline(0.0, color=OI_BLACK, linewidth=0.9)
    ax.axvline(3.5, color=OI_GRAY, linestyle="--", linewidth=0.9)
    ax.set_xticks(xb)
    ax.set_xticklabels(bar_lbls, fontsize=8.0)
    ax.set_ylim(min(bar_vals) - 3.0, max(bar_vals) + 3.5)
    ax.set_ylabel("FINAL - BODY Frequency Shift (pp)")
    ax.set_title(
        f"B. Edge Jump [INVARIANT] vs Shortening [EVA_ARTIFACT: v101 {v_ef['len_delta_glyphs']:+.2f}g]"
    )

    # Panel C: U-Shape Line Entropy Profile (INIT, BODY_MID, FINAL)
    ax = axes[1, 0]
    slots_x = np.array([0, 1, 2])
    slot_names = ["INIT (Pos 0)", "BODY_MID (Mid)", "FINAL (Last)"]
    for label, u_dict, col, mk, ls in [
        ("ZL3b-n Full", z["u_shape"]["full"], OI_BLUE, "o", "-"),
        ("v101 Full", v["u_shape"]["full"], OI_VERMILION, "^", "--"),
        ("ZL3b-n B (N=6k)", z["u_shape"]["currier_b_match"], OI_SKY, "s", "-."),
        ("v101 B (N=6k)", v["u_shape"]["currier_b_match"], OI_ORANGE, "D", ":"),
    ]:
        ys = [u_dict["h_init_bits"], u_dict["h_body_mid_bits"], u_dict["h_final_bits"]]
        ax.plot(slots_x, ys, color=col, marker=mk, linestyle=ls, linewidth=2.0, markersize=6.5, label=f"{label} (Ex={u_dict['u_excess_bits']:+.3f}b)")
    ax.set_xticks(slots_x)
    ax.set_xticklabels(slot_names, fontsize=8.8)
    ax.set_ylabel("Equal-n Slot Token Entropy H (bits)")
    ax.set_title(f"C. U-Shape Line-Edge Entropy [{cls['REG_03_U_SHAPE_LINE_ENTROPY']['status']}]")
    ax.legend(loc="best", fontsize=7.8)

    # Panel D: 1-Edit Topology & 5g KN Matched-N Parity Summary
    ax = axes[1, 1]
    metrics_d = ["1-Edit GCC\n(B 6k)", "1-Edit Clust\n(B 6k)", "1-Edit Assort\n(B 6k)", "5g KN OR/5\n(B ml=5)", "5g KN OR/5\n(B ml=4)"]
    z_vals_d = [
        z["one_edit"]["currier_b_k500"]["giant_cc_frac"],
        z["one_edit"]["currier_b_k500"]["clustering_coeff"],
        z["one_edit"]["currier_b_k500"]["assortativity"],
        z["five_g_kn"]["currier_b_minlen5"]["mh_or_mean"] / 5.0,
        z["five_g_kn"]["currier_b_minlen4"]["mh_or_mean"] / 5.0,
    ]
    v_vals_d = [
        v["one_edit"]["currier_b_k500"]["giant_cc_frac"],
        v["one_edit"]["currier_b_k500"]["clustering_coeff"],
        v["one_edit"]["currier_b_k500"]["assortativity"],
        v["five_g_kn"]["currier_b_minlen5"]["mh_or_mean"] / 5.0,
        v["five_g_kn"]["currier_b_minlen4"]["mh_or_mean"] / 5.0,
    ]
    z_lbl_d = [
        f"{z['one_edit']['currier_b_k500']['giant_cc_frac']:.2f}",
        f"{z['one_edit']['currier_b_k500']['clustering_coeff']:.2f}",
        f"{z['one_edit']['currier_b_k500']['assortativity']:+.2f}",
        f"OR={z['five_g_kn']['currier_b_minlen5']['mh_or_mean']:.2f}",
        f"OR={z['five_g_kn']['currier_b_minlen4']['mh_or_mean']:.2f}",
    ]
    v_lbl_d = [
        f"{v['one_edit']['currier_b_k500']['giant_cc_frac']:.2f}",
        f"{v['one_edit']['currier_b_k500']['clustering_coeff']:.2f}",
        f"{v['one_edit']['currier_b_k500']['assortativity']:+.2f}",
        f"OR={v['five_g_kn']['currier_b_minlen5']['mh_or_mean']:.2f}",
        f"OR={v['five_g_kn']['currier_b_minlen4']['mh_or_mean']:.2f}",
    ]
    xd = np.arange(len(metrics_d))
    wd = 0.36
    ax.bar(xd - wd / 2, z_vals_d, width=wd, color=OI_BLUE, edgecolor=OI_BLACK, label="ZL3b-n (EVA, N=6k)")
    ax.bar(xd + wd / 2, v_vals_d, width=wd, color=OI_VERMILION, edgecolor=OI_BLACK, hatch="//", label="v101 (GC2a-n, N=6k)")
    for xi, (vz, vv, lz, lv) in enumerate(zip(z_vals_d, v_vals_d, z_lbl_d, v_lbl_d)):
        ax.text(xi - wd / 2, max(0.0, vz) + 0.02, lz, ha="center", va="bottom", fontsize=7.2, fontweight="bold")
        ax.text(xi + wd / 2, max(0.0, vv) + 0.02, lv, ha="center", va="bottom", fontsize=7.2, fontweight="bold")
    ax.axhline(0.0, color=OI_BLACK, linewidth=0.8)
    ax.set_xticks(xd)
    ax.set_xticklabels(metrics_d, fontsize=7.8)
    ax.set_ylim(min(0.0, min(z_vals_d + v_vals_d) - 0.1), max(1.15, max(z_vals_d + v_vals_d) * 1.25))
    ax.set_ylabel("Metric Value (5g KN OR scaled / 5)")
    ax.set_title(f"D. 1-Edit & 5g KN Parity [{cls['REG_04_ONE_EDIT_STAR_TOPOLOGY']['status']}]")
    ax.legend(loc="upper right", fontsize=7.8)

    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    return out_path


# ---------------------------------------------------------------------------
# Figure 3: Track E2.3 — Residual Information Capacity Ceiling & Two-Part MDL
# ---------------------------------------------------------------------------
def plot_e2_3_mdl_capacity(res_e2_3: dict[str, Any], out_path: Path) -> Path:
    _apply_pub_rc()
    out_path.parent.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(2, 2, figsize=(13.4, 9.4), dpi=300, layout="constrained")
    fig.suptitle(
        "Experiment E2.3: Held-Out Folio MDL, Shuffled Control & Residual Bits/Page Capacity Ceiling",
        fontsize=12.5,
        fontweight="bold",
    )

    # Panel A: Currier B & A — Stacked Two-Part MDL (Data OOS bpc + Model Cost bpc)
    ax = axes[0, 0]
    a_items = [
        ("B Real\nSlotFSA", res_e2_3["voynich_currier_b_full"]["slot_fsa"]),
        ("B Real\nLearnFSA", res_e2_3["voynich_currier_b_full"]["learned_fsa"]),
        ("B Real\n5g KN", res_e2_3["voynich_currier_b_full"]["kn5"]),
        ("B Shuf\nSlotFSA", res_e2_3["voynich_currier_b_shuffled"]["slot_fsa"]),
        ("B Shuf\nLearnFSA", res_e2_3["voynich_currier_b_shuffled"]["learned_fsa"]),
        ("A Real\nSlotFSA", res_e2_3["voynich_currier_a_full"]["slot_fsa"]),
        ("A Real\n5g KN", res_e2_3["voynich_currier_a_full"]["kn5"]),
        ("A Shuf\nSlotFSA", res_e2_3["voynich_currier_a_shuffled"]["slot_fsa"]),
    ]
    xa = np.arange(len(a_items))
    data_bpcs = [m["bpc_with_eos_mean"] for _, m in a_items]
    model_bpcs = [m["total_mdl_bpc_mean"] - m["bpc_with_eos_mean"] for _, m in a_items]
    tot_mdls = [m["total_mdl_bpc_mean"] for _, m in a_items]
    ax.bar(xa, data_bpcs, color=OI_BLUE, edgecolor=OI_BLACK, label="OOS Data Cross-Entropy (bpc)")
    ax.bar(xa, model_bpcs, bottom=data_bpcs, color=OI_ORANGE, edgecolor=OI_BLACK, hatch="//", label="Model Complexity Cost (MDL bpc)")
    for xi, (d_v, t_v) in enumerate(zip(data_bpcs, tot_mdls)):
        ax.text(xi, t_v + 0.08, f"{t_v:.2f}\n({d_v:.2f})", ha="center", va="bottom", fontsize=7.2, fontweight="bold")
    ax.set_xticks(xa)
    ax.set_xticklabels([lbl for lbl, _ in a_items], fontsize=7.6)
    ax.set_ylim(0.0, max(tot_mdls) * 1.24)
    ax.set_ylabel("Bits per Symbol incl. <EOS> (bpc)")
    ax.set_title("A. Folio-Disjoint 5-Fold CV: Data bpc vs Two-Part MDL (Top=MDL, Par=Data)")
    ax.legend(loc="upper left", fontsize=7.8)

    # Panel B: Residual Free-Choice Capacity across Hands H1..H5 (Bits/Token & Empirical Bits/Page)
    ax = axes[0, 1]
    h_keys = ["H1_A", "H3_A", "H3_B", "H2_B", "H5_B", "H4_None"]
    hc = res_e2_3["hand_capacity_H1_H5"]
    xb = np.arange(len(h_keys))
    w = 0.36
    fsa_bt = [hc[k]["slot_fsa"]["bits_per_token_mean"] for k in h_keys]
    fsa_bt_sd = [hc[k]["slot_fsa"]["bits_per_token_sd"] for k in h_keys]
    kn_bt = [hc[k]["kn5"]["bits_per_token_mean"] for k in h_keys]
    kn_bt_sd = [hc[k]["kn5"]["bits_per_token_sd"] for k in h_keys]
    ax.bar(xb - w / 2, fsa_bt, width=w, yerr=fsa_bt_sd, capsize=3, color=OI_VERMILION, edgecolor=OI_BLACK, label="10-State Slot-FSA (b/tok)")
    ax.bar(xb + w / 2, kn_bt, width=w, yerr=kn_bt_sd, capsize=3, color=OI_GREEN, edgecolor=OI_BLACK, hatch="..", label="5g KN LM (b/tok)")
    for xi, (k, fb) in enumerate(zip(h_keys, fsa_bt)):
        emp_bp = hc[k]["empirical_folio_capacity"]["slot_fsa_bits_page_mean"]
        ax.text(xi, max(fb, kn_bt[xi]) + 0.55, f"{emp_bp:.0f}\nb/pg", ha="center", va="bottom", fontsize=7.3, fontweight="bold", color=OI_BLACK)
    ax.set_xticks(xb)
    ax.set_xticklabels(h_keys, fontsize=8.4)
    ax.set_ylim(0.0, max(fsa_bt) * 1.32)
    ax.set_ylabel("Out-of-Sample Residual Entropy (bits/token)")
    ax.set_title("B. Residual Entropy H(Text|Model) by Hand (Labels = Emp. b/pg)")
    ax.legend(loc="lower right", fontsize=7.8)

    # Panel C: Apples-to-Apples Matched-N (6,000) LearnedTenStateFSA OOS bpc & MDL across ALL 8 Corpora
    ax = axes[1, 0]
    bm = res_e2_3["matched_6k_benchmark"]
    c_order = [
        ("Voynich_ZL3b_Currier_B", "Voy ZL B"),
        ("Voynich_ZL3b_Currier_A", "Voy ZL A"),
        ("Voynich_v101_Currier_B", "Voy v101 B"),
        ("Voynich_ZL3b_ShuffledWords", "Voy Shuf B"),
        ("S3_naibbe_2025_official", "S3 Naibbe\n(Pliny)"),
        ("S3_naibbe_2025_official_it14", "S3 Naibbe\n(It 14c)"),
        ("S4_cardan_slot_table", "S4 Cardan"),
        ("S5_diplomatic_latin", "S5 Dipl.\nLatin"),
    ]
    xc = np.arange(len(c_order))
    l_data = [bm[k]["learned_fsa"]["bpc_with_eos_mean"] for k, _ in c_order]
    l_data_sd = [bm[k]["learned_fsa"]["bpc_with_eos_sd"] for k, _ in c_order]
    kn_data = [bm[k]["kn5"]["bpc_with_eos_mean"] for k, _ in c_order]
    kn_data_sd = [bm[k]["kn5"]["bpc_with_eos_sd"] for k, _ in c_order]
    wc = 0.36
    ax.bar(xc - wc / 2, l_data, width=wc, yerr=l_data_sd, capsize=3, color=OI_PURPLE, edgecolor=OI_BLACK, label="Learned 10-State FSA OOS bpc")
    ax.bar(xc + wc / 2, kn_data, width=wc, yerr=kn_data_sd, capsize=3, color=OI_BLUE, edgecolor=OI_BLACK, hatch="//", label="5g KN OOS bpc")
    for xi, (lv, kv) in enumerate(zip(l_data, kn_data)):
        ax.text(xi - wc / 2, lv + 0.06, f"{lv:.2f}", ha="center", va="bottom", fontsize=7.0, fontweight="bold")
        ax.text(xi + wc / 2, kv + 0.06, f"{kv:.2f}", ha="center", va="bottom", fontsize=7.0)
    ax.set_xticks(xc)
    ax.set_xticklabels([lbl for _, lbl in c_order], fontsize=7.5)
    ax.set_ylim(0.0, max(l_data + kn_data) * 1.25)
    ax.set_ylabel("Out-of-Sample Cross-Entropy (bpc incl. <EOS>)")
    ax.set_title("C. Matched-N (6,000, 10 Seeds) Apples-to-Apples Learned 10-State FSA vs 5g KN")
    ax.legend(loc="upper left", fontsize=7.8)

    # Panel D: Standardized 165-Token Page Information Ceiling (Bits/Page) across ALL 8 Corpora
    ax = axes[1, 1]
    std_bps = [bm[k]["learned_fsa"]["bits_per_std165_page_mean"] for k, _ in c_order]
    std_bps_sd = [bm[k]["learned_fsa"]["bits_per_std165_page_sd"] for k, _ in c_order]
    lat_eqs = [bm[k]["learned_fsa_equiv_latin_chars_std165"] for k, _ in c_order]
    cols_d = [OI_BLUE, OI_SKY, OI_VERMILION, OI_GRAY, OI_ORANGE, OI_ORANGE, OI_GREEN, OI_PURPLE]
    bars_d = ax.barh(xc, std_bps, xerr=std_bps_sd, capsize=3, color=cols_d, edgecolor=OI_BLACK, linewidth=0.8)
    bars_d[3].set_hatch("xx")
    bars_d[6].set_hatch("..")
    for yi, (bp, eq) in enumerate(zip(std_bps, lat_eqs)):
        ax.text(bp + 40, yi, f"{bp:.0f} b/pg (~{eq:.0f} Lat ch)", va="center", ha="left", fontsize=7.5, fontweight="bold")
    ax.set_yticks(xc)
    ax.set_yticklabels([lbl.replace("\n", " ") for _, lbl in c_order], fontsize=8.0)
    ax.invert_yaxis()
    ax.set_xlim(0.0, max(std_bps) * 1.42)
    ax.set_xlabel("Standardized 165-Token Page Residual Capacity (bits/page, Learned 10-State FSA)")
    ax.set_title("D. Residual Bits/Page Capacity Ceiling (Matched N=6,000)")

    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    return out_path


# ---------------------------------------------------------------------------
# Figure 4: Track E2.4 — Naibbe-vs-Cardan Hard-Gated Discriminator Suite
# ---------------------------------------------------------------------------
def plot_e2_4_naibbe_discriminator(
    res_e2_4: dict[str, Any],
    out_path: Path,
    *,
    ablation: dict[str, Any] | None = None,
) -> Path:
    _apply_pub_rc()
    out_path.parent.mkdir(parents=True, exist_ok=True)

    cal = res_e2_4["calibration"]
    voy = res_e2_4["voynich_qualified_eval"]

    # Order discriminators cleanly: LOCAL_STREAM first, then MACRO_TOPICAL
    local_specs = [s for s in DISCRIMINATOR_SPECS if s["category"] == "LOCAL_STREAM"]
    macro_specs = [s for s in DISCRIMINATOR_SPECS if s["category"] == "MACRO_TOPICAL"]
    ordered_specs = local_specs + macro_specs
    n_loc = len(local_specs)

    fig, axes = plt.subplots(1, 2, figsize=(14.0, 6.4), dpi=300, layout="constrained")
    fig.suptitle(
        "Experiment E2.4: Naibbe-vs-Cardan Calibration (Strict AND Hard Gate) & Qualified Voynich Evaluation",
        fontsize=12.0,
        fontweight="bold",
    )

    # Panel A: Blind Calibration Detection Power (S3 Pliny, S3 14c Italian, S4 Cardan FP)
    ax = axes[0]
    y = np.arange(len(ordered_specs))
    h = 0.26
    p_pliny = [cal["calibration_table"][s["id"]]["power_s3_pliny"] for s in ordered_specs]
    p_it14 = [cal["calibration_table"][s["id"]]["power_s3_it14"] for s in ordered_specs]
    p_card = [cal["calibration_table"][s["id"]]["fp_s4_cardan"] for s in ordered_specs]
    short_lbls = []
    for s in ordered_specs:
        did = s["id"]
        tag = "[PASS]" if cal["calibration_table"][did]["passed_hard_gate"] else "[BLOCK]"
        short_lbls.append(f"{did.split('_')[0]}:{'_'.join(did.split('_')[1:])[:18]} {tag}")

    ax.barh(y - h, p_pliny, height=h, color=OI_BLUE, edgecolor=OI_BLACK, linewidth=0.6, label="S3 Naibbe (Pliny Latin)")
    ax.barh(y, p_it14, height=h, color=OI_ORANGE, edgecolor=OI_BLACK, linewidth=0.6, hatch="//", label="S3 Naibbe (14c Italian)")
    ax.barh(y + h, p_card, height=h, color=OI_VERMILION, edgecolor=OI_BLACK, linewidth=0.6, hatch="xx", label="S4 Cardan (FP=0.00 all 14)")
    ax.axvline(HARD_GATE_MIN_POWER, color=OI_GREEN, linestyle="--", linewidth=1.6, label=f"Hard Gate Power >= {HARD_GATE_MIN_POWER:.2f}")
    ax.axhline(n_loc - 0.5, color=OI_BLACK, linestyle="-", linewidth=1.1)
    ax.text(0.98, 0.3, "LOCAL_STREAM", ha="right", va="top", fontsize=7.8, fontweight="bold", color=OI_BLACK, bbox={"fc": "#F4F4F4", "ec": "#CCCCCC", "pad": 2})
    ax.text(0.98, n_loc + 0.1, "MACRO_TOPICAL", ha="right", va="top", fontsize=7.8, fontweight="bold", color=OI_BLACK, bbox={"fc": "#F4F4F4", "ec": "#CCCCCC", "pad": 2})
    ax.set_yticks(y)
    ax.set_yticklabels(short_lbls, fontsize=7.8)
    ax.invert_yaxis()
    ax.set_xlim(0.0, 1.08)
    ax.set_xlabel("Detection Rate Across 10 Seeds (N_match=6,000; Z>=3 & p<0.01)")
    ax.set_title("A. Phase 1 Blind Calibration Power & Strict AND Hard Gate")
    ax.legend(loc="lower right", fontsize=7.4)

    # Panel B: Phase 2 Qualified Discriminators Only (S3 Pliny, S3 It14, S4 Cardan, Voynich ZL B/A & v101 B/A)
    ax = axes[1]
    q_ids = [s["id"] for s in ordered_specs if s["id"] in voy["evaluated_ids"]]
    if not q_ids:
        ax.text(0.5, 0.5, "No discriminators passed Hard Gate\n(Voynich evaluation structurally blocked)", ha="center", va="center", fontsize=11, fontweight="bold")
        ax.set_axis_off()
    else:
        yq = np.arange(len(q_ids))
        series_defs = [
            ("S3 Pliny", [cal["calibration_table"][d]["schemes"]["S3_naibbe_2025_official"]["z_mean"] for d in q_ids], OI_BLUE, "o"),
            ("S3 It 14c", [cal["calibration_table"][d]["schemes"]["S3_naibbe_2025_official_it14"]["z_mean"] for d in q_ids], OI_ORANGE, "s"),
            ("S4 Cardan", [cal["calibration_table"][d]["schemes"]["S4_cardan_slot_table"]["z_mean"] for d in q_ids], OI_GRAY, "x"),
            ("Voy ZL B", [voy["voynich_results"]["Voynich_ZL3b_Currier_B"]["discriminators"][d]["z_mean"] for d in q_ids], OI_VERMILION, "^"),
            ("Voy ZL A", [voy["voynich_results"]["Voynich_ZL3b_Currier_A"]["discriminators"][d]["z_mean"] for d in q_ids], OI_PURPLE, "v"),
            ("Voy v101 B", [voy["voynich_results"]["Voynich_v101_Currier_B"]["discriminators"][d]["z_mean"] for d in q_ids], OI_GREEN, "D"),
        ]
        if ablation and ablation.get("ran"):
            abl_b = ablation["targets"]["Voynich_ZL3b_Currier_B_no_yq"]["discriminators"]
            series_defs.append(
                ("Voy ZL B (-y|q- abl.)", [abl_b[d]["z_mean"] if d in abl_b else float("nan") for d in q_ids], OI_BLACK, "P")
            )

        offsets = np.linspace(-0.28, 0.28, len(series_defs))
        for (lbl, vals, col, mk), off in zip(series_defs, offsets):
            arr = np.array(vals, dtype=float)
            mask = ~np.isnan(arr)
            if np.any(mask):
                ax.scatter(arr[mask], yq[mask] + off, color=col, marker=mk, s=46, label=lbl, zorder=4)
        ax.axvline(SEED_DETECT_MIN_Z, color=OI_VERMILION, linestyle="--", linewidth=1.3, label=f"Detect Z={SEED_DETECT_MIN_Z:.1f}")
        ax.axvline(0.0, color=OI_BLACK, linewidth=0.8)

        # Draw category divider if both local and macro qualified
        n_q_loc = sum(1 for d in q_ids if DISCRIMINATOR_CATEGORY[d] == "LOCAL_STREAM")
        if 0 < n_q_loc < len(q_ids):
            ax.axhline(n_q_loc - 0.5, color=OI_BLACK, linestyle="-", linewidth=1.1)

        ax.set_yticks(yq)
        ax.set_yticklabels([f"{d.split('_')[0]} ({DISCRIMINATOR_CATEGORY[d][:5]})" for d in q_ids], fontsize=8.2)
        ax.invert_yaxis()
        ax.set_xlabel("Mean Permutation Z-Score Across 10 Seeds (N_match=6,000)")
        ax.set_title("B. Phase 2 Qualified Discriminators: Voynich vs Naibbe & Cardan")
        ax.legend(loc="best", fontsize=7.4, ncol=2)

    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    return out_path


def generate_all_e2_figures(
    e2_1: dict[str, Any],
    e2_2: dict[str, Any],
    e2_3: dict[str, Any],
    e2_4: dict[str, Any],
    *,
    figures_dir: Path,
    ablation: dict[str, Any] | None = None,
) -> dict[str, Path]:
    """Generate all 4 Experiment E2 publication figures under reports/figures/e2/."""
    figures_dir.mkdir(parents=True, exist_ok=True)
    return {
        "e2_1": plot_e2_1_hands(e2_1, figures_dir / "e2_1_hands_h1_h5.png"),
        "e2_2": plot_e2_2_eva_vs_v101(e2_2, figures_dir / "e2_2_eva_vs_v101.png"),
        "e2_3": plot_e2_3_mdl_capacity(e2_3, figures_dir / "e2_3_bits_per_page_mdl.png"),
        "e2_4": plot_e2_4_naibbe_discriminator(e2_4, figures_dir / "e2_4_naibbe_discriminator.png", ablation=ablation),
    }
