"""Publication-grade 300 DPI figures for Hunter Sprint 3 (`scientific-visualization` compliant).

Generates two multi-panel figures under `experiments/hunter_sprints/sprint3_nomenclator/figures/`:
  1. `sprint3_gwot_nomenclator.png`: Track 3.1 GPU GWOT Nomenclator calibration vs negative
     ceilings vs blind Voynich (`ZL3b-n` & `v101`) strike + `M = 100` sensitivity check.
  2. `sprint3_errors_and_margin_pairs.png`: Track 3.2 scribal `d = 1` stutter rates, EVA
     confusion structure & PMI Partial Mantel correlations, plus Track 3.3 margin-pressure
     global suffix truncation vs context-specific lexical homophone audit.

Design guardrails:
  - Okabe-Ito colorblind-safe palette + redundant shape/marker/hatching encodings
  - Matplotlib OO API with `layout="constrained"`, opaque white background, explicit units & n
  - Exact 300 DPI PNG export + image metadata verification
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

from experiments.hunter_sprints.sprint3_nomenclator import FIGURES_DIR, LOGS_DIR

# Okabe-Ito high-contrast colorblind-safe palette on white
PAL = {
    "blue": "#0072B2",
    "vermillion": "#D55E00",
    "green": "#009E73",
    "orange": "#E69F00",
    "purple": "#CC79A7",
    "sky": "#56B4E9",
    "black": "#1A1A1A",
    "gray": "#6E6E6E",
    "light_gray": "#E6E6E6",
}


def _configure_rc() -> dict[str, Any]:
    return {
        "font.family": "DejaVu Sans",
        "font.size": 8.5,
        "axes.titlesize": 9.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 8.5,
        "xtick.labelsize": 7.5,
        "ytick.labelsize": 7.5,
        "legend.fontsize": 7.2,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.linewidth": 0.8,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "savefig.facecolor": "white",
    }


def make_figure_1_gwot(t31: dict[str, Any], out_path: Path) -> dict[str, Any]:
    """Generate 3-panel 300 DPI GPU GWOT Nomenclator calibration & Voynich strike figure."""
    cal = t31["calibration_summary"]
    neg_ceil = t31["negative_ceilings_by_lm"]
    voy = t31.get("voynich_results", {})
    sens100 = t31.get("sensitivity_M100_seed42", {})

    with plt.rc_context(_configure_rc()):
        fig, axes = plt.subplots(1, 3, figsize=(14.4, 4.9), layout="constrained")
        fig.suptitle(
            "Hunter Sprint 3 (Track 3.1): GPU Entropic Gromov-Wasserstein Nomenclator Alignment — Calibration vs. Voynich Strike (M = 150)",
            fontsize=10.5,
            fontweight="bold",
        )

        # --- Panel A: 10-Seed Positive Control vs Worst Negative Ceiling Z-Scores ---
        ax = axes[0]
        pos_order = [
            ("POSITIVE|Pos_Nom_It14_1Key|it14_tail", "It14 1:1\n(Pos, n=10)"),
            ("POSITIVE|Pos_Nom_Latin_1Key|latin_celsus_v", "Latin 1:1\n(Pos, n=10)"),
            ("POSITIVE|Pos_Nom_Latin_Homophonic2|latin_celsus_v", "Latin Hom2\n(+5% noise)"),
            ("NEGATIVE|S6_markov_affix_drift|latin_celsus_v", "S6 Markov\n(Neg, Lat)"),
            ("NEGATIVE|S4_cardan_slot_table|latin_celsus_v", "S4 Cardan\n(Neg, Lat)"),
            ("NEGATIVE|Sloane_MS3188|latin_celsus_v", "Sloane 3188\n(Neg, Lat)"),
        ]
        x = np.arange(len(pos_order))
        w = 0.26
        zp_vals = [cal[k]["z_perm_mean"] for k, _ in pos_order]
        zs_vals = [cal[k]["z_shuf_mean"] for k, _ in pos_order]
        zg_vals = [cal[k]["z_gw_mean"] for k, _ in pos_order]

        b1 = ax.bar(x - w, zp_vals, width=w, color=PAL["blue"], edgecolor=PAL["black"], linewidth=0.5, label=r"$Z_{\mathrm{word\text{-}perm}}$ (200 tier perms)")
        b2 = ax.bar(x, zs_vals, width=w, color=PAL["vermillion"], edgecolor=PAL["black"], linewidth=0.5, hatch="//", label=r"$Z_{\mathrm{word\text{-}shuf}}$ (200 line shuf)")
        b3 = ax.bar(x + w, zg_vals, width=w, color=PAL["green"], edgecolor=PAL["black"], linewidth=0.5, hatch="..", label=r"$Z_{\mathrm{GW\text{-}dist}}$ (200 graph perms)")

        ax.axhline(4.0, color=PAL["black"], linestyle="--", linewidth=0.9, label="Gate Z = 4.0")
        ax.axhline(0.0, color=PAL["gray"], linewidth=0.6)
        # Annotate top-1/top-5 shared recovery above positive groups
        for idx_p in range(3):
            cs = cal[pos_order[idx_p][0]]
            y_top = max(zp_vals[idx_p], zs_vals[idx_p], zg_vals[idx_p]) + 0.6
            ax.text(
                x[idx_p],
                y_top,
                f"T1={100*cs['gt_top1_shared_mean']:.0f}%\nT5={100*cs['gt_top5_shared_mean']:.0f}%",
                ha="center",
                va="bottom",
                fontsize=6.8,
                fontweight="bold",
                color=PAL["black"],
            )
        ax.set_xticks(x)
        ax.set_xticklabels([lbl for _, lbl in pos_order], fontsize=7.0)
        ax.set_ylabel("Held-Out Out-of-Sample Z-Score (SD units)")
        ax.set_title("A. 10-Seed Positive vs. Negative Calibration")
        ax.set_ylim(min(-1.0, min(zp_vals + zs_vals + zg_vals) - 1.0), max(zs_vals) + 4.2)
        ax.legend(loc="upper right", frameon=True, framealpha=0.92, fontsize=6.6)
        ax.grid(axis="y", linestyle=":", alpha=0.45)

        # --- Panel B: Out-of-Sample Z_word_perm vs Z_word_shuf (Positives vs Negatives vs 24 Voynich Targets) ---
        ax = axes[1]
        max_neg_zp = max(v["z_perm_max"] for v in neg_ceil.values())
        max_neg_zs = max(v["z_shuf_max"] for v in neg_ceil.values())

        # Shade Negative Control Ceiling zone & Signal Quadrant
        ax.axvspan(-1.2, max_neg_zp, color=PAL["light_gray"], alpha=0.35, zorder=0)
        ax.axhspan(-3.2, max_neg_zs, color=PAL["light_gray"], alpha=0.35, zorder=0)
        ax.axvline(4.0, color=PAL["black"], linestyle="--", linewidth=0.9, zorder=1)
        ax.axhline(4.0, color=PAL["black"], linestyle="--", linewidth=0.9, zorder=1)
        ax.axvline(max_neg_zp, color=PAL["gray"], linestyle=":", linewidth=0.9, zorder=1)
        ax.axhline(max_neg_zs, color=PAL["gray"], linestyle=":", linewidth=0.9, zorder=1)

        # Plot 9 negative-control 10-seed means
        neg_pts = [(v["z_perm_mean"], v["z_shuf_mean"]) for k, v in cal.items() if v["group"] == "NEGATIVE"]
        ax.scatter(
            [p[0] for p in neg_pts],
            [p[1] for p in neg_pts],
            marker="s",
            s=36,
            facecolor="white",
            edgecolor=PAL["gray"],
            linewidth=1.1,
            label="Neg Controls (9 cells, 10-seed mean)",
            zorder=3,
        )

        # Plot 24 Voynich targets (ZL3b circles vs v101 triangles)
        zl_pts = [(v["z_word_perm_mean"], v["z_word_shuf_mean"]) for v in voy.values() if v["alphabet"] == "ZL3b"]
        v1_pts = [(v["z_word_perm_mean"], v["z_word_shuf_mean"]) for v in voy.values() if v["alphabet"] == "v101"]
        if zl_pts:
            ax.scatter(
                [p[0] for p in zl_pts],
                [p[1] for p in zl_pts],
                marker="o",
                s=40,
                color=PAL["blue"],
                edgecolor=PAL["black"],
                linewidth=0.5,
                alpha=0.88,
                label=f"Voynich ZL3b-n (n={len(zl_pts)})",
                zorder=4,
            )
        if v1_pts:
            ax.scatter(
                [p[0] for p in v1_pts],
                [p[1] for p in v1_pts],
                marker="^",
                s=44,
                color=PAL["orange"],
                edgecolor=PAL["black"],
                linewidth=0.5,
                alpha=0.88,
                label=f"Voynich v101 (n={len(v1_pts)})",
                zorder=4,
            )

        # Plot 3 Positive Nomenclator 10-seed means with clean non-overlapping label offsets
        pos_markers = [
            ("POSITIVE|Pos_Nom_It14_1Key|it14_tail", "It14 1:1", "*", (-6, -14), "right"),
            ("POSITIVE|Pos_Nom_Latin_1Key|latin_celsus_v", "Lat 1:1", "D", (-4, -14), "center"),
            ("POSITIVE|Pos_Nom_Latin_Homophonic2|latin_celsus_v", "Lat Hom2", "P", (8, 3), "left"),
        ]
        for pk, plbl, pmk, xyoff, ha_lbl in pos_markers:
            cs = cal[pk]
            ax.scatter(
                [cs["z_perm_mean"]],
                [cs["z_shuf_mean"]],
                marker=pmk,
                s=115 if pmk == "*" else 68,
                color=PAL["green"],
                edgecolor=PAL["black"],
                linewidth=0.7,
                label=f"Pos: {plbl}",
                zorder=5,
            )
            ax.annotate(
                plbl,
                (cs["z_perm_mean"], cs["z_shuf_mean"]),
                xytext=xyoff,
                textcoords="offset points",
                ha=ha_lbl,
                fontsize=7.0,
                fontweight="bold",
                color="#005A40",
            )

        ax.text(
            4.55,
            16.2,
            "Escalation Zone\n(Z >= 4 & > negMax)",
            ha="left",
            va="center",
            fontsize=6.8,
            color="#005A40",
            bbox=dict(boxstyle="round,pad=0.25", facecolor="#E8F6F0", edgecolor=PAL["green"], linewidth=0.6),
        )
        ax.set_xlim(-1.0, 9.0)
        ax.set_ylim(-2.8, 24.8)
        ax.set_xlabel(r"Held-Out Map-Permutation $Z_{\mathrm{word\text{-}perm}}$ (SD)")
        ax.set_ylabel(r"Held-Out Line-Shuffle $Z_{\mathrm{word\text{-}shuf}}$ (SD)")
        ax.set_title("B. Blind Voynich Strike vs. Controls (24 Cells)")
        ax.legend(loc="upper left", frameon=True, framealpha=0.94, fontsize=6.4)
        ax.grid(linestyle=":", alpha=0.45)

        # --- Panel C: Held-Out Structural GW Distortion Drop (dGW) & M=100 Sensitivity ---
        ax = axes[2]
        entries_c: list[tuple[str, float, float, str, str]] = []
        # Positives (M=150 mean +/- SD)
        for pk, lbl in [
            ("POSITIVE|Pos_Nom_It14_1Key|it14_tail", "Pos: It14 1:1"),
            ("POSITIVE|Pos_Nom_Latin_1Key|latin_celsus_v", "Pos: Latin 1:1"),
            ("POSITIVE|Pos_Nom_Latin_Homophonic2|latin_celsus_v", "Pos: Lat Hom2"),
        ]:
            cs = cal[pk]
            entries_c.append((lbl, cs["d_gw_mean"], cs["d_gw_sd"], PAL["green"], ""))
        # Negatives (max/mean across LMs for S4, S6, Sloane on Latin)
        for nk, lbl in [
            ("NEGATIVE|S6_markov_affix_drift|latin_celsus_v", "Neg: S6 (Lat)"),
            ("NEGATIVE|S4_cardan_slot_table|latin_celsus_v", "Neg: S4 (Lat)"),
            ("NEGATIVE|Sloane_MS3188|latin_celsus_v", "Neg: Sloane"),
        ]:
            cs = cal[nk]
            entries_c.append((lbl, cs["d_gw_mean"], cs["d_gw_sd"], PAL["gray"], "//"))
        # Key Voynich units on Latin Celsus V + best Voynich overall
        for vk, lbl, col in [
            ("Voy_ZL3b_CurrierB_full|latin_celsus_v", "Voy ZL3b CurB (Lat)", PAL["blue"]),
            ("Voy_v101_CurrierB_full|latin_celsus_v", "Voy v101 CurB (Lat)", PAL["orange"]),
            ("Voy_ZL3b_Q20_Starred_B|latin_celsus_v", "Voy ZL3b Q20 (Lat)", PAL["blue"]),
            ("Voy_ZL3b_CurrierA_full|latin_celsus_v", "Voy ZL3b CurA (Lat)", PAL["sky"]),
        ]:
            if vk in voy:
                entries_c.append((lbl, voy[vk]["d_gw_dist_mean"], 0.0, col, ""))

        y = np.arange(len(entries_c))
        vals = [e[1] for e in entries_c]
        errs = [e[2] for e in entries_c]
        cols = [e[3] for e in entries_c]
        hatches = [e[4] for e in entries_c]
        bars = ax.barh(y, vals, xerr=errs, height=0.62, color=cols, edgecolor=PAL["black"], linewidth=0.5, capsize=2.5, error_kw={"linewidth": 0.8})
        for bar, hch in zip(bars, hatches):
            if hch:
                bar.set_hatch(hch)

        # Overlay M=100 sensitivity diamonds where available
        m100_map = {
            "Pos: It14 1:1": "Pos_Nom_It14_1Key|it14_tail",
            "Pos: Latin 1:1": "Pos_Nom_Latin_1Key|latin_celsus_v",
            "Pos: Lat Hom2": "Pos_Nom_Latin_Homophonic2|latin_celsus_v",
            "Neg: S6 (Lat)": "S6_markov|latin_celsus_v",
            "Voy ZL3b CurB (Lat)": "Voy_ZL3b_CurrierB_full|latin_celsus_v",
        }
        m100_x, m100_y = [], []
        for yi, e in enumerate(entries_c):
            mk = m100_map.get(e[0])
            if mk and mk in sens100:
                m100_x.append(sens100[mk]["d_gw_dist"])
                m100_y.append(yi)
        if m100_x:
            ax.scatter(
                m100_x,
                m100_y,
                marker="D",
                s=34,
                facecolor="white",
                edgecolor=PAL["vermillion"],
                linewidth=1.3,
                label="M = 100 sensitivity (seed=42)",
                zorder=6,
            )

        neg_gw_max = neg_ceil["latin_celsus_v"]["d_gw_max"]
        ax.axvline(neg_gw_max, color=PAL["vermillion"], linestyle="--", linewidth=0.9, label=f"Neg Max dGW ({neg_gw_max:+.3f})")
        ax.axvline(0.0, color=PAL["black"], linewidth=0.6)
        ax.set_xlim(-0.025, 0.365)
        ax.set_yticks(y)
        ax.set_yticklabels([e[0] for e in entries_c], fontsize=7.2)
        ax.invert_yaxis()
        ax.set_xlabel(r"Held-Out GW Distortion Drop $\Delta \mathcal{L}_{\mathrm{GW}}$ (z-norm units)")
        ax.set_title("C. Held-Out GW Distortion Drop & M = 100 Check")
        ax.legend(loc="lower right", frameon=True, framealpha=0.92, fontsize=6.4)
        ax.grid(axis="x", linestyle=":", alpha=0.45)

        out_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_path, dpi=300)
        plt.close(fig)

    with Image.open(out_path) as im:
        return {"path": str(out_path), "size_px": list(im.size), "dpi": [round(float(x), 1) for x in im.info.get("dpi", (0, 0))]}


def make_figure_2_errors_and_margin(t32: dict[str, Any], t33: dict[str, Any], out_path: Path) -> dict[str, Any]:
    """Generate 3-panel 300 DPI Track 3.2 (Scribal Errors & Mantel) + Track 3.3 (Margin Pressure) figure."""
    stut = t32["stutter_audit"]
    pmantel = t32["partial_mantel_results"]
    c33 = t33["corpus_results"]

    with plt.rc_context(_configure_rc()):
        fig, axes = plt.subplots(1, 3, figsize=(14.6, 5.0), layout="constrained")
        fig.suptitle(
            "Hunter Sprint 3 (Tracks 3.2 & 3.3): Scribal d=1 Stutters, EVA Confusion Partial Mantel Audit, & Currier B Right-Margin Substitution Test",
            fontsize=10.3,
            fontweight="bold",
        )

        # --- Panel A: Adjacent d=1 Stutter Rate (%) vs 1,000 Within-Line Shuffle Null ---
        ax = axes[0]
        order_st = [
            ("Voy_ZL3b_CurrierA", "Voy ZL3b CurA", PAL["vermillion"]),
            ("Voy_ZL3b_H1", "Voy ZL3b H1", PAL["vermillion"]),
            ("Voy_v101_CurrierA", "Voy v101 CurA", PAL["orange"]),
            ("Voy_ZL3b_All", "Voy ZL3b All", PAL["blue"]),
            ("Voy_v101_All", "Voy v101 All", PAL["sky"]),
            ("Voy_ZL3b_CurrierB", "Voy ZL3b CurB", PAL["blue"]),
            ("Voy_ZL3b_H2", "Voy ZL3b H2", PAL["blue"]),
            ("Voy_ZL3b_H3", "Voy ZL3b H3", PAL["blue"]),
            ("Ctrl_S4_cardan_slot", "Ctrl: S4 Cardan", PAL["gray"]),
            ("Ctrl_S6_markov_drift", "Ctrl: S6 Markov", PAL["gray"]),
            ("Ctrl_S3_naibbe_Pliny", "Ctrl: S3 Naibbe", PAL["gray"]),
            ("Ctrl_Sloane_MS3188", "Ctrl: Sloane", PAL["gray"]),
            ("Ctrl_Celsus_V_Latin", "Ctrl: Celsus Lat", PAL["green"]),
        ]
        y = np.arange(len(order_st))
        obs_r = [stut[k]["total_d1"]["rate_pct"] for k, _, _ in order_st]
        nul_m = [stut[k]["total_d1"]["null_mean_pct"] for k, _, _ in order_st]
        nul_s = [2.0 * stut[k]["total_d1"]["null_sd_pct"] for k, _, _ in order_st]
        cols = [c for _, _, c in order_st]

        # Plot null Mean +/- 2 SD interval as hollow squares with whiskers, observed as filled circles
        ax.errorbar(
            nul_m,
            y,
            xerr=nul_s,
            fmt="s",
            markersize=4.5,
            mfc="white",
            mec=PAL["black"],
            ecolor=PAL["gray"],
            elinewidth=1.0,
            capsize=2.5,
            label="Within-line shuffle null (Mean ± 2 SD, N=1,000)",
            zorder=2,
        )
        for yi, (k, _lbl, col) in enumerate(order_st):
            td = stut[k]["total_d1"]
            ax.scatter([td["rate_pct"]], [yi], marker="o", s=42, color=col, edgecolor=PAL["black"], linewidth=0.6, zorder=4)
            # Connect null to observed with a thin directional stem
            ax.plot([td["null_mean_pct"], td["rate_pct"]], [yi, yi], color=col, linewidth=1.2, alpha=0.8, zorder=3)
            sig_tag = "**" if td["q_bh_fdr"] < 0.01 else ("*" if td["q_bh_fdr"] < 0.05 else "")
            right_edge = max(td["rate_pct"], td["null_mean_pct"] + 2.0 * td["null_sd_pct"])
            if sig_tag:
                ax.text(right_edge + 0.09, yi, f"{sig_tag} Z={td['z_score']:+.1f}", va="center", fontsize=6.6, fontweight="bold", color=col)
            elif td["z_score"] <= -2.0:
                ax.text(right_edge + 0.09, yi, f"Z={td['z_score']:+.1f}", va="center", fontsize=6.4, color=PAL["gray"])

        ax.axhline(7.5, color=PAL["black"], linestyle=":", linewidth=0.7)
        ax.set_yticks(y)
        ax.set_yticklabels([lbl for _, lbl, _ in order_st], fontsize=7.0)
        ax.invert_yaxis()
        ax.set_xlabel("Adjacent d = 1 Stutter Rate (% of adjacent pairs, len >= 3)")
        ax.set_xlim(-0.1, 4.15)
        ax.set_title("A. Track 3.2: Adjacent d = 1 Stutters vs. Shuffle Null")
        ax.legend(loc="lower right", frameon=True, framealpha=0.92, fontsize=6.3)
        ax.grid(axis="x", linestyle=":", alpha=0.45)

        # --- Panel B: Frequency-Adjusted (PMI) Partial Mantel — Channel A ([a:b]) vs Channel B (d=1) ---
        ax = axes[1]
        tests_b = [
            ("S_vis|S_fsa", "Visual Stroke\n| Slot-FSA"),
            ("S_fsa|S_vis", "Slot-FSA\n| Visual Stroke"),
            ("S_naibbe_sub|S_vis+S_fsa", "Naibbe Table\n| Vis + FSA"),
        ]
        xb = np.arange(len(tests_b))
        wb = 0.25
        ch_specs = [
            ("ChA_brackets_ab", "pmi_err", "Ch A: [a:b] Ambiguity (PMI)", PAL["sky"], ""),
            ("ChB_stutters_d1_all", "pmi_err", "Ch B: d=1 Stutters All (PMI)", PAL["vermillion"], "//"),
            ("ChB_stutters_d1_CurB", "pmi_err", "Ch B: d=1 Currier B (PMI)", PAL["blue"], ".."),
        ]
        for ci, (ch_k, rep_k, lbl, col, hch) in enumerate(ch_specs):
            r_vals = [pmantel[f"{ch_k}|{rep_k}|{tk}"]["r_partial"] for tk, _ in tests_b]
            q_vals = [pmantel[f"{ch_k}|{rep_k}|{tk}"]["q_bh_fdr"] for tk, _ in tests_b]
            offs = (ci - 1) * wb
            bars = ax.bar(xb + offs, r_vals, width=wb, color=col, edgecolor=PAL["black"], linewidth=0.55, hatch=hch, label=lbl)
            for bx, rv, qv in zip(xb + offs, r_vals, q_vals):
                star = "*" if qv < 0.05 else ""
                va = "bottom" if rv >= 0 else "top"
                dy = 0.012 if rv >= 0 else -0.014
                ax.text(bx, rv + dy, f"{rv:+.2f}{star}", ha="center", va=va, fontsize=6.7, fontweight="bold" if star else "normal")

        ax.axhline(0.0, color=PAL["black"], linewidth=0.8)
        ax.set_xticks(xb)
        ax.set_xticklabels([lbl for _, lbl in tests_b], fontsize=7.6)
        ax.set_ylabel("Frequency-Adjusted Partial Mantel r (N = 1,000 perms)")
        ax.set_ylim(-0.18, 0.39)
        ax.set_title("B. Track 3.2: Partial Mantel (17 Core EVA Glyphs)")
        ax.text(
            0.03,
            0.04,
            "* BH-FDR q < 0.05\nRaw log1p Naibbe r=+0.59 collapses\nto r=+0.06 after PMI freq-control.",
            transform=ax.transAxes,
            fontsize=6.5,
            va="bottom",
            bbox=dict(boxstyle="round,pad=0.22", facecolor="#FAFAFA", edgecolor=PAL["gray"], linewidth=0.6),
        )
        ax.legend(loc="upper right", frameon=True, framealpha=0.92, fontsize=6.5)
        ax.grid(axis="y", linestyle=":", alpha=0.45)

        # --- Panel C: Track 3.3 Margin-Pressure Anchor-Specificity Z & Suffix vs Lexical Separation ---
        ax = axes[2]
        c_order = [
            ("Pos_Celsus_ContextLexical", "Pos: Context\nLexical (14/280*)", PAL["green"], ""),
            ("Pos_Celsus_UniformSuffix", "Pos: Uniform\nSuffix (0/269)", PAL["orange"], "//"),
            ("Celsus_Natural", "Celsus Nat\n(0/273)", PAL["gray"], ""),
            ("Ctrl_S6_Markov", "S6 Markov\n(0/682)", PAL["gray"], ".."),
            ("Voy_ZL3b_CurrierB", "Voy ZL3b B\n(0/585)", PAL["blue"], ""),
            ("Voy_v101_CurrierB", "Voy v101 B\n(0/512)", PAL["sky"], "//"),
        ]
        yc = np.arange(len(c_order))
        h = 0.35
        spec_z = [c33[k]["final_enriched_anchor_spec"]["z_spec"] for k, _, _, _ in c_order]
        ipf_w_z = [c33[k]["ipf_3way_words"]["g2_z"] for k, _, _, _ in c_order]
        ipf_s1_z = [c33[k]["ipf_3way_suffix1"]["g2_z"] for k, _, _, _ in c_order]

        ax.barh(yc - h / 2, spec_z, height=h, color=PAL["vermillion"], edgecolor=PAL["black"], linewidth=0.5, label="FINAL-Enriched Anchor-Spec Z")
        ax.barh(yc + h / 2, ipf_s1_z, height=h, color=PAL["blue"], edgecolor=PAL["black"], linewidth=0.5, hatch="//", label="IPF 3-Way Suffix-1 Interaction Z")
        ax.axvline(0.0, color=PAL["black"], linewidth=0.7)
        ax.axvline(3.0, color=PAL["gray"], linestyle="--", linewidth=0.8, label="Reference Z = 3.0")

        for yi, (k, _lbl, _col, _h) in enumerate(c_order):
            sz = c33[k]["final_enriched_anchor_spec"]["z_spec"]
            s1 = c33[k]["ipf_3way_suffix1"]["g2_z"]
            if sz >= 0:
                ax.text(sz + 0.4, yi - h / 2, f"{sz:+.1f}", va="center", ha="left", fontsize=6.6, fontweight="bold" if sz > 5 else "normal")
            else:
                ax.text(sz - 0.35, yi - h / 2, f"{sz:+.1f}", va="center", ha="right", fontsize=6.6)
            ax.text(max(s1, 0) + 0.4, yi + h / 2, f"{s1:+.1f}", va="center", ha="left", fontsize=6.6)

        ax.set_yticks(yc)
        ax.set_yticklabels([lbl for _, lbl, _, _ in c_order], fontsize=7.0)
        ax.invert_yaxis()
        ax.set_xlim(-4.8, 27.8)
        ax.set_xlabel("Conditional Permutation / IPF Interaction Z-Score (N = 1,000)")
        ax.set_title("C. Track 3.3: Margin-Pressure Substitution Audit")
        ax.text(
            0.97,
            0.35,
            "Currier B Global Suffix Shift:\nZL3b: -m +16.9pp (-am +14.5pp)\nv101: -p +15.7pp (-ap +13.5pp)\n(0 FDR context-specific pairs)",
            transform=ax.transAxes,
            ha="right",
            va="center",
            fontsize=6.4,
            bbox=dict(boxstyle="round,pad=0.24", facecolor="#F4F8FC", edgecolor=PAL["blue"], linewidth=0.6),
        )
        ax.legend(loc="lower right", frameon=True, framealpha=0.92, fontsize=6.3)
        ax.grid(axis="x", linestyle=":", alpha=0.45)

        out_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_path, dpi=300)
        plt.close(fig)

    with Image.open(out_path) as im:
        return {"path": str(out_path), "size_px": list(im.size), "dpi": [round(float(x), 1) for x in im.info.get("dpi", (0, 0))]}


def main() -> None:
    t31 = json.loads((LOGS_DIR / "track_3_1_gwot_nomenclator.json").read_text(encoding="utf-8"))
    t32 = json.loads((LOGS_DIR / "track_3_2_scribal_errors.json").read_text(encoding="utf-8"))
    t33 = json.loads((LOGS_DIR / "track_3_3_margin_homophones.json").read_text(encoding="utf-8"))

    m1 = make_figure_1_gwot(t31, FIGURES_DIR / "sprint3_gwot_nomenclator.png")
    m2 = make_figure_2_errors_and_margin(t32, t33, FIGURES_DIR / "sprint3_errors_and_margin_pairs.png")
    print(json.dumps({"figure_1": m1, "figure_2": m2}, indent=2))


if __name__ == "__main__":
    main()
