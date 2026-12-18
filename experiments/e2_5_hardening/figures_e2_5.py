"""Publication-grade 4-panel summary figure for Experiment E2.5 Hardening.

Output:
  reports/figures/e2_5/e2_5_s6_and_matched_lines.png (300 DPI, Okabe-Ito colorblind-safe palette)
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from experiments.e2_5_hardening import FIGURES_E2_5_DIR

# Okabe-Ito colorblind-safe palette
C_BLUE = "#0072B2"
C_ORANGE = "#E69F00"
C_VERMIL = "#D55E00"
C_GREEN = "#009E73"
C_PURPLE = "#CC79A7"
C_SKY = "#56B4E9"
C_GREY = "#7F7F7F"
C_DARK = "#222222"


def generate_e2_5_figure(
    payload: dict[str, Any],
    *,
    out_dir: Path = FIGURES_E2_5_DIR,
) -> Path:
    """Build 2x2 summary figure covering Tracks E2.5A, E2.5B, E2.5C, and E2.5D."""
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "e2_5_s6_and_matched_lines.png"

    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9.0,
            "axes.titlesize": 10.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 9.0,
            "xtick.labelsize": 8.2,
            "ytick.labelsize": 8.2,
            "legend.fontsize": 7.8,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )

    fig, axes = plt.subplots(2, 2, figsize=(15.8, 10.6), dpi=300)
    fig.subplots_adjust(left=0.06, right=0.97, top=0.91, bottom=0.07, wspace=0.25, hspace=0.34)

    # =========================================================================
    # PANEL A: Dual-Negative Hard Gate (S3 Pliny, S3 It14, S4 Cardan, S6 Markov)
    # =========================================================================
    ax = axes[0, 0]
    cal = payload["e2_5a"]["calibration"]["calibration_table"]
    disc_order = [
        ("D2a_SlotNorm_Bigram_MI", "D2a\n(raw)"),
        ("D2a_SlotNorm_Bigram_MI_SymMask", "D2a\n(SymMask)"),
        ("D2e_TokenBigram_Spectral_CA3", "D2e\n(raw)"),
        ("D2e_TokenBigram_Spectral_CA3_SymMask", "D2e\n(SymMask)"),
        ("D2f_Lag2_Spectral_CA3", "D2f\n(Lag-2 off)"),
        ("D2g_SingularValue_Decay", "D2g\n(CA 4..12)"),
    ]
    x = np.arange(len(disc_order))
    w = 0.19
    schemes = [
        ("S3_naibbe_2025_official", "S3 Naibbe Pliny (Pos)", C_BLUE, -1.5 * w),
        ("S3_naibbe_2025_official_it14", "S3 Naibbe 14c It (Pos)", C_SKY, -0.5 * w),
        ("S4_cardan_slot_table", "S4 Cardan i.i.d. (Neg)", C_GREEN, 0.5 * w),
        ("S6_markov_affix_drift", "S6 Markov-Affix-Drift (Neg)", C_VERMIL, 1.5 * w),
    ]
    for sid, lbl, col, offset in schemes:
        vals = [100.0 * cal[d]["schemes"][sid]["power"] for d, _ in disc_order]
        bars = ax.bar(x + offset, vals, width=w, color=col, edgecolor=C_DARK, linewidth=0.5, label=lbl, alpha=0.92)
        for idx_b, bar in enumerate(bars):
            did = disc_order[idx_b][0]
            z_m = cal[did]["schemes"][sid]["z_mean"]
            v = vals[idx_b]
            if v >= 10.0 or sid == "S6_markov_affix_drift":
                txt = f"{v:.0f}" if v >= 100.0 else f"{v:.0f}%"
                ax.text(
                    bar.get_x() + bar.get_width() / 2.0,
                    v + 2.0,
                    txt,
                    ha="center",
                    va="bottom",
                    fontsize=6.2,
                    color=C_VERMIL if (sid == "S6_markov_affix_drift" and v > 0) else C_DARK,
                    fontweight="bold" if (sid == "S6_markov_affix_drift" and v > 0) else "normal",
                )

    ax.axhline(80.0, color=C_DARK, linestyle="--", linewidth=1.0, alpha=0.75, label="80% Power Gate (S3)")
    ax.set_xticks(x)
    ax.set_xticklabels([lbl for _, lbl in disc_order])
    ax.set_ylim(0, 134)
    ax.set_ylabel("Seed Detection Rate (%) [10 Seeds, N=6,000]")
    n_qual = len(payload["e2_5a"]["calibration"]["qualified_ids"])
    ax.set_title(f"A. Dual-Negative Hard Gate (S4 & S6 Negatives | Qualified: {n_qual}/6)")
    ax.legend(loc="upper right", ncol=2, frameon=True, framealpha=0.95, fontsize=6.8)
    ax.grid(axis="y", linestyle=":", alpha=0.4)

    # =========================================================================
    # PANEL B: D2e Space-Divergence Audit (ZL3b-n vs v101 on Matched vs Disputed)
    # =========================================================================
    ax = axes[0, 1]
    aud_a = payload["e2_5a"]["v101_d2e_space_divergence_audit"]["currier_A"]
    aud_b = payload["e2_5a"]["v101_d2e_space_divergence_audit"]["currier_B"]
    cats_b = [
        ("Cur A\nAll (6k)", aud_a["evaluations"]["all_6k_zl"], aud_a["evaluations"]["all_6k_v101"]),
        (f"Cur A\nMatched ({aud_a['matched_n_eval']})", aud_a["evaluations"]["exact_matched_6k_zl"], aud_a["evaluations"]["exact_matched_6k_v101"]),
        (f"Cur A\nDisputed ({aud_a['disputed_n_eval']})", aud_a["evaluations"]["space_disputed_matched_n_zl"], aud_a["evaluations"]["space_disputed_matched_n_v101"]),
        ("Cur B\nAll (6k)", aud_b["evaluations"]["all_6k_zl"], aud_b["evaluations"]["all_6k_v101"]),
        (f"Cur B\nMatched ({aud_b['matched_n_eval']})", aud_b["evaluations"]["exact_matched_6k_zl"], aud_b["evaluations"]["exact_matched_6k_v101"]),
        (f"Cur B\nDisputed ({aud_b['disputed_n_eval']})", aud_b["evaluations"]["space_disputed_matched_n_zl"], aud_b["evaluations"]["space_disputed_matched_n_v101"]),
    ]
    xb = np.arange(len(cats_b))
    wb = 0.34
    zl_z = [c[1]["D2e_TokenBigram_Spectral_CA3"]["z_score"] for c in cats_b]
    v1_z = [c[2]["D2e_TokenBigram_Spectral_CA3"]["z_score"] for c in cats_b]

    b1 = ax.bar(xb - wb / 2, zl_z, width=wb, color=C_BLUE, edgecolor=C_DARK, linewidth=0.5, label="ZL3b-n (EVA) Raw D2e Z")
    b2 = ax.bar(xb + wb / 2, v1_z, width=wb, color=C_ORANGE, edgecolor=C_DARK, linewidth=0.5, label="v101 (GC) Raw D2e Z")
    for bars in (b1, b2):
        for bar in bars:
            val = bar.get_height()
            ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                val + 0.6,
                f"{val:+.1f}",
                ha="center",
                va="bottom",
                fontsize=7.3,
                color=C_DARK,
            )
    ax.axhline(3.0, color=C_GREY, linestyle="--", linewidth=0.9, label="Z = +3.0 Threshold")
    ax.axvline(2.5, color=C_GREY, linestyle=":", linewidth=1.0)
    top_a_v1 = aud_a["top20_residual_dispute_v101"]
    note_b = (
        f"v101 Cur A top-20 CA pairs:\n"
        f"• {top_a_v1['top_pairs_disputed_line_pct']:.1f}% on disputed lines "
        f"(base {top_a_v1['baseline_disputed_line_pct']:.1f}%)\n"
        f"• {top_a_v1['top_pairs_disputed_space_pct']:.1f}% on disputed spaces "
        f"(base {top_a_v1['baseline_disputed_space_pct']:.1f}%)"
    )
    ax.text(
        0.02,
        0.96,
        note_b,
        transform=ax.transAxes,
        va="top",
        ha="left",
        fontsize=7.4,
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#FFF8E7", edgecolor=C_ORANGE, alpha=0.95),
    )
    ymax_b = max(max(zl_z), max(v1_z)) * 1.28 + 3.0
    ax.set_ylim(0, ymax_b)
    ax.set_xticks(xb)
    ax.set_xticklabels([c[0] for c in cats_b])
    ax.set_ylabel("D2e Spectral CA3 Permutation Z-Score")
    ax.set_title("B. v101 vs ZL3b-n D2e Anomaly: Exact 1:1 Matched vs Space-Disputed Lines")
    ax.legend(loc="upper right", frameon=True, framealpha=0.92, fontsize=7.4)
    ax.grid(axis="y", linestyle=":", alpha=0.4)

    # =========================================================================
    # PANEL C: REG_02B Matched-Line Decomposition (Glyph-Splitting vs Space Divergence)
    # =========================================================================
    ax = axes[1, 0]
    reg02b = payload["e2_5c"]["reg02b_decomposition"]
    sl_c = reg02b["slices"]
    cats_c = [
        ("All Lines\n(Full)", "all_lines"),
        (f"Exact 1:1\n(N={sl_c['exact_matched_all']['n_lines_zl']})", "exact_matched_all"),
        (f"Disputed\n(N={sl_c['space_disputed_all']['n_lines_zl']})", "space_disputed_all"),
        ("Cur A\nExact 1:1", "exact_matched_currier_a"),
        ("Cur A\nDisputed", "space_disputed_currier_a"),
        ("Cur B\nExact 1:1", "exact_matched_currier_b"),
        ("Cur B\nDisputed", "space_disputed_currier_b"),
    ]
    xc = np.arange(len(cats_c))
    wc = 0.36
    dz_vals = [sl_c[k]["zl3b"]["len_delta_glyphs"] for _, k in cats_c]
    dv_vals = [sl_c[k]["v101"]["len_delta_glyphs"] for _, k in cats_c]

    bc1 = ax.bar(xc - wc / 2, dz_vals, width=wc, color=C_BLUE, edgecolor=C_DARK, linewidth=0.5, label="ZL3b-n (ch/token)")
    bc2 = ax.bar(xc + wc / 2, dv_vals, width=wc, color=C_PURPLE, edgecolor=C_DARK, linewidth=0.5, label="v101 (glyph/token)")
    for bars in (bc1, bc2):
        for bar in bars:
            val = bar.get_height()
            va = "bottom" if val >= 0 else "top"
            dy = 0.012 if val >= 0 else -0.015
            ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                val + dy,
                f"{val:+.3f}",
                ha="center",
                va=va,
                fontsize=6.3,
                color=C_DARK,
            )
    ax.axhline(0.0, color=C_DARK, linewidth=0.9)
    ax.axvline(2.5, color=C_GREY, linestyle=":", linewidth=1.0)
    pp = reg02b["paired_position_compression"]
    note_c = (
        f"Paired v101/ZL glyph ratio (Exact 1:1 lines):\n"
        f"• BODY = {pp['BODY']['mean_ratio_v101_over_zl']:.3f} | FINAL = {pp['FINAL']['mean_ratio_v101_over_zl']:.3f}\n"
        f"Verdict: SEGMENTATION_DEPENDENT\n"
        f"(physical scan width test pending in E3)"
    )
    ax.text(
        0.02,
        0.04,
        note_c,
        transform=ax.transAxes,
        va="bottom",
        ha="left",
        fontsize=7.3,
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#F7F1FA", edgecolor=C_PURPLE, alpha=0.95),
    )
    ymin_c = min(min(dz_vals), min(dv_vals)) - 0.14
    ymax_c = max(max(dz_vals), max(dv_vals)) + 0.10
    ax.set_ylim(ymin_c, ymax_c)
    ax.set_xticks(xc)
    ax.set_xticklabels([lbl for lbl, _ in cats_c])
    ax.set_ylabel("Mean Length Delta: FINAL - BODY")
    ax.set_title("C. REG_02B Decomposition: Intra-Word Glyph Splitting vs Word-Space Divergence")
    ax.legend(loc="upper right", frameon=True, framealpha=0.92, fontsize=7.6)
    ax.grid(axis="y", linestyle=":", alpha=0.4)

    # =========================================================================
    # PANEL D: Codicological Quire 8 / 7 / 17 / 20 / 13 ed_ratio + Capacity Note
    # =========================================================================
    ax = axes[1, 1]
    zls = payload["e2_5b"]["quire_section_controls"]["zl3b"]["slices"]
    rand_b = payload["e2_5b"]["h3_randomization"]
    slice_spec = [
        ("Q8_f58_H3_A", "Q8 f58 (H3, Cur A, 1 fol)", C_VERMIL),
        ("Q7_H1_A_adjacent", "Q7 adj. (H1, Cur A)", C_ORANGE),
        ("Q8_f57v_H1_None", "Q8 f57v (H1, Cur None)", C_GREY),
        ("Q8_f65v_H3_None", "Q8 f65v (H3, Cur None)", C_GREY),
        ("Q8_f57r_f66_H5_B", "Q8 f57r/f66 (H5, Cur B)", C_SKY),
        ("Q17_H3_B_HerbalB", "Q17 Herbal-B (H3, Cur B)", C_BLUE),
        ("Q20_H3_B_StarredB", "Q20 Starred-B (H3, Cur B)", C_BLUE),
        ("Q13_H2_B_BioB_ref", "Q13 Bio-B ref (H2, Cur B)", C_GREEN),
    ]
    yd = np.arange(len(slice_spec))
    for i, (k, lbl, col) in enumerate(slice_spec):
        g = zls[k]
        val = g["ed_ratio"]
        lo, hi = g["ed_ratio_ci95"]
        if np.isnan(val):
            continue
        ax.errorbar(
            val,
            i,
            xerr=[[val - lo], [hi - val]],
            fmt="o",
            color=col,
            ecolor=col,
            elinewidth=1.8,
            capsize=3.5,
            markersize=7.0,
            markeredgecolor=C_DARK,
            markeredgewidth=0.6,
        )
        ax.text(
            min(0.95, hi + 0.025),
            i,
            f"{val:.3f} (N={g['n_tokens']})",
            va="center",
            ha="left",
            fontsize=7.6,
            color=C_DARK,
        )

    ax.axvline(0.35, color=C_GREY, linestyle="--", linewidth=0.9, alpha=0.6)
    ax.set_yticks(yd)
    ax.set_yticklabels([lbl for _, lbl, _ in slice_spec])
    ax.invert_yaxis()
    ax.set_xlim(-0.03, 1.12)
    ax.set_xlabel("ed_ratio = count('ed') / (count('ed') + count('al'))  [Wilson 95% CI]")
    ax.set_title("D. Quire 8/7/17/20/13 Control & Folio Bootstrap Capacity Bounds")

    # Add compact verified summary box for randomization p & E2.5D folio bootstrap capacity bounds
    b6k = payload["e2_5d"]["matched_6k_learned_fsa_bootstrap"]
    cap_voy = b6k["Voynich_ZL_B_6k"]["std165_bits_per_page"]
    cap_s4 = b6k["S4_cardan_6k"]["std165_bits_per_page"]
    cap_s3 = b6k["S3_naibbe_Pliny_6k"]["std165_bits_per_page"]
    cap_s6 = b6k["S6_markov_affix_drift_6k"]["std165_bits_per_page"]
    note_d = (
        f"H3 Randomization (HC3 OLS deprecated):\n"
        f"• Contig blocks: {rand_b['contig_10seed_gt_f58']} | Phys-folio rank: "
        f"1/{rand_b['n_h3_total_physical_folios']} (p={rand_b['exact_phys_folio_rank_p']:.4f})\n"
        f"E2.5D Std-165 Capacity Bounds [95% Folio Boot CI]:\n"
        f"• Voynich ZL_B: {cap_voy['point']:.0f} [{cap_voy['ci95_lo']:.0f}, {cap_voy['ci95_hi']:.0f}] b/pg\n"
        f"• S4 Cardan: {cap_s4['point']:.0f} | S6 Markov: {cap_s6['point']:.0f} | S3 Naibbe: {cap_s3['point']:.0f}"
    )
    ax.text(
        0.02,
        0.04,
        note_d,
        transform=ax.transAxes,
        va="bottom",
        ha="left",
        fontsize=6.9,
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#F0F7FB", edgecolor=C_BLUE, alpha=0.95),
    )
    ax.grid(axis="x", linestyle=":", alpha=0.4)

    fig.suptitle(
        "Experiment E2.5 — Forensic Hardening: S6 Negative Control, v101 Space Divergence, Quire Codicology & Folio Bootstrap CIs",
        fontsize=12.5,
        fontweight="bold",
        y=0.965,
    )
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    return out_path
