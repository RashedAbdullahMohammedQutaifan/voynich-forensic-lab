"""Publication Figures for Hunter Sprint 4.5 (300 DPI, Okabe-Ito Colorblind-Safe).

Strictly isolated under `experiments/hunter_sprints/sprint4_5_closure/figures/`.
Generates two audited 300 DPI figures directly from Track 4.5A, 4.5B, and 4.5C JSON payloads:
  1. `sprint4_5_lag_edge_and_scribes.png`
  2. `sprint4_5_combinatorial_equivalence.png`

Follows `scientific-visualization` guardrails: `layout="constrained"`, opaque white background,
Okabe-Ito palette with redundant marker/linestyle encodings, explicit 95% CIs & pre-registered
raw effect-size equivalence bands, zero hidden points, and automated Pillow DPI/mode audit.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np
from PIL import Image

from experiments.hunter_sprints.sprint4_5_closure import FIGURES_DIR, LOGS_DIR

# Okabe-Ito colorblind-safe palette (verified high contrast on white)
OI = {
    "blue": "#0072B2",
    "vermillion": "#D55E00",
    "green": "#009E73",
    "orange": "#E69F00",
    "purple": "#CC79A7",
    "sky": "#56B4E9",
    "black": "#111111",
    "gray": "#666666",
    "lightgray": "#D9D9D9",
}


def _configure_rc() -> None:
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 9.0,
        "axes.titlesize": 10.0,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.0,
        "xtick.labelsize": 8.2,
        "ytick.labelsize": 8.2,
        "legend.fontsize": 7.8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": "#333333",
        "axes.linewidth": 0.8,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "savefig.facecolor": "white",
        "savefig.dpi": 300,
    })


def _audit_png(path: Path) -> dict[str, Any]:
    with Image.open(path) as im:
        dpi = im.info.get("dpi", (0, 0))
        info = {
            "path": str(path),
            "size_px": [im.width, im.height],
            "dpi": [round(float(dpi[0]), 1), round(float(dpi[1]), 1)],
            "mode": im.mode,
            "file_kb": round(path.stat().st_size / 1024.0, 1),
        }
    assert info["dpi"][0] >= 299.0 and info["dpi"][1] >= 299.0, f"DPI below 300: {info}"
    return info


def make_figure_1_lag_and_scribes(t45a: dict[str, Any], t45b: dict[str, Any]) -> Path:
    """Figure 1: 3-mode lag disentanglement, full Scribe x Register x RZ forest plot, & Track 4.5B periodicity."""
    _configure_rc()
    fig, axes = plt.subplots(1, 3, figsize=(16.8, 6.4), layout="constrained", gridspec_kw={"width_ratios": [1.08, 1.32, 1.08]})

    zl = t45a["results"]["ZL3b"]
    v1 = t45a["results"]["v101"]
    ctrl = t45a["results"]["controls"]["Ctrl_Celsus_V_Latin"]

    # ------------------------------------------------------------------
    # Panel A: Within-Line Full vs BODY-Locked Edge Artifact Collapse
    # ------------------------------------------------------------------
    ax = axes[0]
    items_a = [
        ("CurA H1", "CurA_H1", "1"),
        ("H3 Star-B", "H3_StarB", "1"),
        ("H2 Bio-B", "H2_BioB", "2"),
        ("CurB Full", "CurrierB_full", "2"),
    ]
    y_pos = np.arange(len(items_a), dtype=float)
    y_labels_a: list[str] = []
    ax.axvspan(-1.96, 1.96, color="#EFEFEF", zorder=0, label="|Z| < 1.96 null band")
    ax.axvline(0.0, color="#444444", lw=0.9, ls="--", zorder=1)

    for i, (lbl, ckey, lag_k) in enumerate(items_a):
        z_wl_zl = float(zl[ckey]["within_line_only"]["d1_lags"][lag_k]["z_score"])
        z_bl_zl = float(zl[ckey]["within_line_body_locked"]["d1_lags"][lag_k]["z_score"])
        q_bl_zl = float(zl[ckey]["within_line_body_locked"]["d1_lags"][lag_k]["q_bh_fdr"])
        z_wl_v1 = float(v1[ckey]["within_line_only"]["d1_lags"][lag_k]["z_score"])
        z_bl_v1 = float(v1[ckey]["within_line_body_locked"]["d1_lags"][lag_k]["z_score"])
        q_bl_v1 = float(v1[ckey]["within_line_body_locked"]["d1_lags"][lag_k]["q_bh_fdr"])
        cr_pct = float(zl[ckey]["stream_order"]["pct_line_crossing_l1" if lag_k == "1" else "pct_line_crossing_l2"])
        y_labels_a.append(f"{lbl}\n(Lag {lag_k}; {cr_pct:.1f}% cross)")

        # ZL3b upper offset
        ax.annotate("", xy=(z_bl_zl, i - 0.14), xytext=(z_wl_zl, i - 0.14),
                    arrowprops=dict(arrowstyle="->", color=OI["blue"], lw=1.7, shrinkA=4, shrinkB=4), zorder=2)
        ax.scatter([z_wl_zl], [i - 0.14], facecolor="white", edgecolor=OI["blue"], marker="o", s=58, lw=1.6, zorder=3,
                   label="ZL3b Within-Line (unlocked)" if i == 0 else None)
        ax.scatter([z_bl_zl], [i - 0.14], facecolor=OI["blue"], edgecolor="white", marker="o", s=72, lw=0.7, zorder=4,
                   label="ZL3b BODY-Locked (primary)" if i == 0 else None)
        if q_bl_zl < 0.05:
            ax.text(z_bl_zl - 0.14, i - 0.30, f"q={q_bl_zl:.3f}*", ha="right", color=OI["blue"], fontsize=7.5, fontweight="bold")

        # v101 lower offset
        ax.annotate("", xy=(z_bl_v1, i + 0.14), xytext=(z_wl_v1, i + 0.14),
                    arrowprops=dict(arrowstyle="->", color=OI["vermillion"], lw=1.7, shrinkA=4, shrinkB=4), zorder=2)
        ax.scatter([z_wl_v1], [i + 0.14], facecolor="white", edgecolor=OI["vermillion"], marker="^", s=62, lw=1.6, zorder=3,
                   label="v101 Within-Line (unlocked)" if i == 0 else None)
        ax.scatter([z_bl_v1], [i + 0.14], facecolor=OI["vermillion"], edgecolor="white", marker="^", s=76, lw=0.7, zorder=4,
                   label="v101 BODY-Locked (primary)" if i == 0 else None)
        if q_bl_v1 < 0.05:
            ax.text(z_bl_v1 - 0.14, i + 0.32, f"q={q_bl_v1:.3f}*", ha="right", color=OI["vermillion"], fontsize=7.5, fontweight="bold")

    ax.set_yticks(y_pos)
    ax.set_yticklabels(y_labels_a)
    ax.set_ylim(3.60, -0.58)
    ax.set_xlim(-1.0, 6.9)
    ax.set_xlabel("d = 1 Lag Excess Z-Score (1,000 Permutations)")
    ax.set_title("A. Edge-Lock Collapse (H1/H3) vs Survival (H2 L2)")
    ax.legend(loc="center right", bbox_to_anchor=(0.99, 0.63), frameon=True, framealpha=0.95, edgecolor="#CCCCCC", fontsize=7.4)

    # ------------------------------------------------------------------
    # Panel B: Full Scribe x Register x RZ Forest Plot (L1 - L2 BODY-Locked)
    # ------------------------------------------------------------------
    ax = axes[1]
    forest_order = [
        ("CurA_H1", "CurA H1 (N=10.5k)"),
        ("H2_BioB", "H2 Bio-B (N=11.0k)"),
        ("H3_StarB", "H3 Star-B (N=10.9k)"),
        ("H5_B", "H5 B [4 lf, N=874]"),
        ("H4", "H4 None [7 lf, N=2.5k]"),
        ("f58_H3_A", "f58 H3-A [1 lf, N=752]"),
        ("H1_RZ_A", "H1 x RZ: A (N=6.0k)"),
        ("H1_RZ_Aplus", "H1 x RZ: A+ [N=637]"),
        ("H1_RZ_Ae", "H1 x RZ: Ae (N=2.2k)"),
        ("H1_RZ_Aminus", "H1 x RZ: A- [N=982]"),
        ("CurrierB_full", "Currier B Full (N=23.3k)"),
        ("CTRL", "Ctrl: Celsus V Latin"),
    ]
    yf = np.arange(len(forest_order), dtype=float)
    ax.axvline(0.0, color="#333333", lw=1.0, ls="--", zorder=1)
    ax.axhspan(5.5, 9.5, color="#F7F9FC", zorder=0)

    for i, (ckey, label) in enumerate(forest_order):
        if ckey == "CTRL":
            bl = ctrl["within_line_body_locked"]
            diff = float(bl["l1_minus_l2_d1"]["obs_diff_pp"])
            ci = bl["line_block_boot_ci95"]["l1_minus_l2_raw_ci95_pp"]
            ax.errorbar([diff], [i], xerr=[[diff - ci[0]], [ci[1] - diff]], fmt="s", color=OI["black"],
                        markersize=5.5, elinewidth=1.4, capsize=2.8, zorder=3, label="Latin Control" if i == len(forest_order) - 1 else None)
            continue

        # ZL3b
        bl_z = zl[ckey]["within_line_body_locked"]
        dz = float(bl_z["l1_minus_l2_d1"]["obs_diff_pp"])
        ciz = bl_z["line_block_boot_ci95"]["l1_minus_l2_raw_ci95_pp"]
        qz = float(bl_z["l1_minus_l2_d1"]["q_bh_fdr"])
        ax.errorbar([dz], [i - 0.14], xerr=[[max(0.0, dz - ciz[0])], [max(0.0, ciz[1] - dz)]],
                    fmt="o", color=OI["blue"], markersize=5.5, elinewidth=1.4, capsize=2.5, zorder=3,
                    label="ZL3b-n (mean & 95% line-boot CI)" if i == 0 else None)
        if qz < 0.05:
            ax.text(ciz[0] - 0.10, i - 0.18, f"*q={qz:.3f}", ha="right", va="center", color=OI["blue"], fontsize=7.3, fontweight="bold")

        # v101
        bl_v = v1[ckey]["within_line_body_locked"]
        dv = float(bl_v["l1_minus_l2_d1"]["obs_diff_pp"])
        civ = bl_v["line_block_boot_ci95"]["l1_minus_l2_raw_ci95_pp"]
        qv = float(bl_v["l1_minus_l2_d1"]["q_bh_fdr"])
        ax.errorbar([dv], [i + 0.14], xerr=[[max(0.0, dv - civ[0])], [max(0.0, civ[1] - dv)]],
                    fmt="^", color=OI["vermillion"], markerfacecolor="white", markeredgewidth=1.3,
                    markersize=5.8, elinewidth=1.2, capsize=2.5, zorder=3,
                    label="v101 (mean & 95% line-boot CI)" if i == 0 else None)
        if qv < 0.05:
            ax.text(civ[0] - 0.10, i + 0.18, f"*q={qv:.3f}", ha="right", va="center", color=OI["vermillion"], fontsize=7.3, fontweight="bold")

    ax.set_yticks(yf)
    ax.set_yticklabels([x[1] for x in forest_order])
    ax.invert_yaxis()
    ax.set_xlim(-3.4, 3.4)
    ax.set_xlabel("BODY-Locked (Lag 1 − Lag 2) d = 1 Rate Contrast (pp)\n← Lag-2 Dominant   |   Lag-1 Dominant →")
    ax.set_title("B. Scribe vs Register x RZ Contrast (95% Line-Block Boot CI)")
    ax.legend(loc="lower left", frameon=True, framealpha=0.95, edgecolor="#CCCCCC")

    # ------------------------------------------------------------------
    # Panel C: Track 4.5B Periodicity Scan (k = 2..8) & Alternating-Key Outcome
    # ------------------------------------------------------------------
    ax = axes[2]
    ks = np.array([int(k) for k in t45b["config"]["periods"]], dtype=int)
    scans = t45b["periodicity_scans"]
    ax.axhspan(-1.96, 1.96, color="#EFEFEF", zorder=0)
    ax.axhline(0.0, color="#444444", lw=0.8, ls="--", zorder=1)

    series_c = [
        ("ZL3b_H2_BioB", "continuous_stream", "ic_word", "ZL3b H2 ICw (cont.)", OI["blue"], "o", "-"),
        ("ZL3b_CurrierB_full", "line_local_body", "ic_word", "ZL3b CurB ICw (line)", OI["vermillion"], "^", "--"),
        ("ZL3b_CurrierB_full", "line_local_body", "jsd_affix", "ZL3b CurB JSD_aff (line)", OI["green"], "s", "-"),
        ("v101_CurrierB_full", "line_local_body", "ic_word", "v101 CurB ICw (line)", OI["purple"], "D", ":"),
        ("CTRL_Celsus_V_Latin", "continuous_stream", "ic_word", "Celsus V ICw (cont.)", OI["gray"], "x", "-."),
    ]
    for skey, pmode, mkey, lbl, col, mk, ls in series_c:
        zs = [float(scans[skey]["phase_modes"][pmode][mkey][str(k)]["z_score"]) for k in ks]
        ax.plot(ks, zs, color=col, marker=mk, ls=ls, lw=1.6, markersize=5.2, label=lbl, zorder=3)

    alt = t45b["alt2_conditional_strike"]
    p2_icw = float(t45b["pos_alt2_periodicity_sanity"]["phase_modes"]["continuous_stream"]["ic_word"]["2"]["z_score"])
    if alt["triggered"]:
        box_txt = (
            f"Pos_Alt2_S2_Latin (true 2-key):\n"
            f"  k=2 ICw Z = {p2_icw:+.1f} (off-scale)\n"
            f"  Pooled chAcc={alt['cal_pooled_chAcc']:.3f} ->\n"
            f"  Even={alt['cal_even_chAcc']:.3f}, Odd={alt['cal_odd_chAcc']:.3f}\n"
            f"Blind CurB Even/Odd Strike:\n"
            f"  {alt['n_voy_escalated']}/{alt['n_voy_runs']} escalations ({alt['verdict']})"
        )
    else:
        box_txt = f"Pos_Alt2 k=2 ICw Z={p2_icw:+.1f}\n{alt['verdict']}"

    ax.text(
        0.03, 0.98, box_txt, transform=ax.transAxes, ha="left", va="top", fontsize=7.4,
        bbox=dict(boxstyle="round,pad=0.38", facecolor="#FFFDF7", edgecolor="#BBBBBB", lw=0.9),
        zorder=5,
    )
    ax.set_xticks(ks)
    ax.set_xlabel("Period k (within_line_body_locked, 1,000 perms)")
    ax.set_ylabel("Periodicity Excess Z-Score")
    ax.set_ylim(-2.6, 9.5)
    ax.set_title("C. Periodicity k = 2..8 & Alternating-Key Closure")
    ax.legend(loc="lower right", frameon=True, framealpha=0.95, edgecolor="#CCCCCC", fontsize=7.3)

    fig.suptitle(
        "Hunter Sprint 4.5 — Track 4.5A Edge-Lock Disentanglement & Track 4.5B Alternating-Key Closure",
        fontsize=11.5, fontweight="bold",
    )
    out_path = FIGURES_DIR / "sprint4_5_lag_edge_and_scribes.png"
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    return out_path


def make_figure_2_combinatorial_equivalence(t45c: dict[str, Any]) -> Path:
    """Figure 2: Strictly separated CurB (row 1) & CurA (row 2) raw effect-size equivalence gauntlet."""
    _configure_rc()
    fig, axes = plt.subplots(2, 4, figsize=(17.0, 8.6), layout="constrained")

    models_order = [
        ("M_SlotFSA_v4_comb", "M_SlotFSA_v4\n(Comb.)", OI["green"], "o"),
        ("M_DriftCompound", "M_Drift\nCompound", OI["blue"], "s"),
        ("S7_copy_mutate_visual", "S7 Visual\n(Buckets)", OI["vermillion"], "^"),
        ("S6_markov", "S6 Markov\nAffix", OI["purple"], "D"),
        ("S4_cardan", "S4 Cardan\nGrille", OI["orange"], "v"),
    ]
    ym = np.arange(len(models_order), dtype=float)

    for row_i, (reg, reg_title) in enumerate([("CurB", "Currier B (N = 23,270)"), ("CurA", "Currier A (N = 11,294)")]):
        ref = t45c["references"][reg]
        sc_map = t45c["scorecards"][reg]
        ab0 = t45c["ablation_seed100"][reg]["M_SlotFSA_v4_comb_p0"]
        prim_lag = sc_map["M_SlotFSA_v4_comb"]["primary_s1_lag"].lower()

        # --------------------------------------------------------------
        # Col 0: S1 BODY-Locked Primary Lag d=1 Rate (%)
        # --------------------------------------------------------------
        ax = axes[row_i, 0]
        ref_s1 = float(ref["sig1_body_locked"][f"{prim_lag}_rate_pct"])
        lo_s1, hi_s1 = ref_s1 * math.exp(-0.25), ref_s1 * math.exp(0.25)
        ax.axvspan(lo_s1, hi_s1, color="#D8F3E5", zorder=0, label="±0.25 log equiv. band" if row_i == 1 else None)
        ax.axvline(ref_s1, color=OI["black"], lw=1.3, ls="--", zorder=1, label="Voynich Ref (CurB/CurA)" if row_i == 1 else None)

        for mi, (mkey, mlbl, col, mk) in enumerate(models_order):
            sc = sc_map[mkey]
            st = sc["stats"]["s1_primary_rate_pct"]
            v = sc["verdicts"]["S1"]
            raw_vals = [float(r["sig1_body_locked"][f"{prim_lag}_rate_pct"]) for r in sc["runs"]]
            ax.scatter(raw_vals, np.full(len(raw_vals), mi) + np.linspace(-0.14, 0.14, len(raw_vals)),
                       color=col, alpha=0.40, s=18, zorder=2)
            ax.errorbar([st["mean"]], [mi], xerr=[st["ci95_half"]], fmt=mk, color=col,
                        markeredgecolor="white" if v == "PASS" else OI["black"], markeredgewidth=0.9,
                        markersize=7.0, elinewidth=1.7, capsize=3.0, zorder=4)
            tag = "PASS" if v == "PASS" else ("UNDER" if "UNDER" in v else "OVER")
            ax.text(st["mean"] + st["ci95_half"] + 0.10, mi, tag, va="center", fontsize=7.1,
                    color=OI["green"] if v == "PASS" else OI["vermillion"], fontweight="bold")

        # Overlay seed=100 p_prime=0 ablation on M_SlotFSA_v4_comb row
        ab0_s1 = float(ab0["stats"]["s1_primary_rate_pct"]["mean"])
        ax.scatter([ab0_s1], [-0.30], marker="P", color=OI["black"], s=46, zorder=5,
                   label="p_prime=0 ablation (s100)" if row_i == 1 else None)

        ax.set_yticks(ym)
        ax.set_yticklabels([x[1] for x in models_order])
        ax.invert_yaxis()
        ax.set_xlim(0.0, max(5.5, ref_s1 * 1.65))
        ax.set_xlabel(f"BODY-Locked {prim_lag.upper()} d = 1 Rate (%)")
        ax.set_title(f"{reg_title}\nS1: BODY-Locked {prim_lag.upper()} Rate")
        if row_i == 1:
            ax.legend(loc="lower right", frameon=True, framealpha=0.95, edgecolor="#CCCCCC", fontsize=7.2)

        # --------------------------------------------------------------
        # Col 1: S2 PMI Partial Mantel r(S_vis | S_fsa)
        # --------------------------------------------------------------
        ax = axes[row_i, 1]
        ref_s2 = float(ref["sig2_pmi"]["r_vis_given_fsa"])
        ax.axvspan(ref_s2 - 0.08, ref_s2 + 0.08, color="#D8F3E5", zorder=0)
        ax.axvline(ref_s2, color=OI["black"], lw=1.3, ls="--", zorder=1)
        ax.axvline(0.0, color="#999999", lw=0.7, ls=":", zorder=1)

        for mi, (mkey, _mlbl, col, mk) in enumerate(models_order):
            sc = sc_map[mkey]
            st = sc["stats"]["s2_r_vis_given_fsa"]
            v = sc["verdicts"]["S2"]
            raw_vals = [float(r["sig2_pmi"]["r_vis_given_fsa"]) for r in sc["runs"]]
            ax.scatter(raw_vals, np.full(len(raw_vals), mi) + np.linspace(-0.14, 0.14, len(raw_vals)),
                       color=col, alpha=0.40, s=18, zorder=2)
            ax.errorbar([st["mean"]], [mi], xerr=[st["ci95_half"]], fmt=mk, color=col,
                        markeredgecolor="white" if v == "PASS" else OI["black"], markeredgewidth=0.9,
                        markersize=7.0, elinewidth=1.7, capsize=3.0, zorder=4)
            tag = "PASS" if v == "PASS" else ("OVER" if "OVER" in v else "UNDER")
            ax.text(st["mean"] + st["ci95_half"] + 0.015, mi, tag, va="center", fontsize=7.1,
                    color=OI["green"] if v == "PASS" else OI["vermillion"], fontweight="bold")

        ab0_s2 = float(ab0["stats"]["s2_r_vis_given_fsa"]["mean"])
        ax.scatter([ab0_s2], [-0.30], marker="P", color=OI["black"], s=46, zorder=5)
        ax.set_yticks(ym)
        ax.set_yticklabels([])
        ax.invert_yaxis()
        ax.set_xlim(-0.15, 0.78)
        ax.set_xlabel("Partial Mantel r(S_vis | S_fsa)  [band: ref ± 0.08]")
        ax.set_title("S2: Visual Confusion (S_vis | S_fsa)")

        # --------------------------------------------------------------
        # Col 2: S3 GPU GWOT Raw mean_dGW (vs Lat/It/DE)
        # --------------------------------------------------------------
        ax = axes[row_i, 2]
        ref_s3 = float(ref["sig3_gwot"]["mean_d_gw"])
        if ref_s3 > 0:
            ax.axvspan(ref_s3 * math.exp(-0.30), ref_s3 * math.exp(0.30), color="#D8F3E5", zorder=0)
        ax.axvline(ref_s3, color=OI["black"], lw=1.3, ls="--", zorder=1)
        ax.axvline(0.0, color="#999999", lw=0.7, ls=":", zorder=1)

        for mi, (mkey, _mlbl, col, mk) in enumerate(models_order):
            sc = sc_map[mkey]
            st = sc["stats"]["s3_mean_d_gw"]
            zs = sc["stats"]["s3_mean_z_s"]["mean"]
            v = sc["verdicts"]["S3"]
            raw_vals = [float(r["sig3_gwot"]["mean_d_gw"]) for r in sc["runs"]]
            ax.scatter(raw_vals, np.full(len(raw_vals), mi) + np.linspace(-0.14, 0.14, len(raw_vals)),
                       color=col, alpha=0.40, s=18, zorder=2)
            ax.errorbar([st["mean"]], [mi], xerr=[st["ci95_half"]], fmt=mk, color=col,
                        markeredgecolor="white" if v == "PASS" else OI["black"], markeredgewidth=0.9,
                        markersize=7.0, elinewidth=1.7, capsize=3.0, zorder=4)
            tag = "PASS" if v == "PASS" else ("OVER" if "OVER" in v else "UNDER")
            ax.text(st["mean"] + st["ci95_half"] + 0.008, mi, f"{tag} (Zs={zs:+.1f})", va="center", fontsize=6.9,
                    color=OI["green"] if v == "PASS" else OI["vermillion"], fontweight="bold")

        ab0_s3 = float(ab0["stats"]["s3_mean_d_gw"]["mean"])
        ax.scatter([ab0_s3], [-0.30], marker="P", color=OI["black"], s=46, zorder=5)
        ax.set_yticks(ym)
        ax.set_yticklabels([])
        ax.invert_yaxis()
        ax.set_xlim(-0.02, max(0.36, ref_s3 * 1.85))
        ax.set_xlabel("GPU GWOT mean dGW (Lat/It/DE)  [±0.30 log]")
        ax.set_title("S3: Macro Modularity dGW & Flat Z_S")

        # --------------------------------------------------------------
        # Col 3: S4 Joint 5g KN MH-OR vs 1-Edit GCC (+ mean_deg)
        # --------------------------------------------------------------
        ax = axes[row_i, 3]
        ref_mh = float(ref["sig4_kn5_gcc"]["mh_or"])
        ref_gc = float(ref["sig4_kn5_gcc"]["gcc_frac"])
        ref_dg = float(ref["sig4_kn5_gcc"]["mean_deg"])
        mh_lo, mh_hi = ref_mh * math.exp(-0.25), ref_mh * math.exp(0.25)
        gc_lo, gc_hi = ref_gc * math.exp(-0.15), min(1.0, ref_gc * math.exp(0.15))
        rect = patches.Rectangle((mh_lo, gc_lo), mh_hi - mh_lo, gc_hi - gc_lo,
                                 facecolor="#D8F3E5", edgecolor=OI["green"], lw=1.0, ls="--", zorder=0)
        ax.add_patch(rect)
        ax.scatter([ref_mh], [ref_gc], marker="*", s=160, color=OI["black"], zorder=5,
                   label=f"Voynich {reg} (deg={ref_dg:.1f})")

        # Non-overlapping leader annotations for upper-left clustered models + clean direct labels for S4/S7
        callout_pos = {
            "M_SlotFSA_v4_comb": (3.65, 0.99),
            "M_DriftCompound": (3.65, 0.88),
            "S6_markov": (3.65, 0.77),
        }
        for mi, (mkey, mlbl, col, mk) in enumerate(models_order):
            sc = sc_map[mkey]
            stm = sc["stats"]["s4_mh_or"]
            stg = sc["stats"]["s4_gcc_frac"]
            stdg = sc["stats"]["s4_mean_deg"]["mean"]
            ax.errorbar([stm["mean"]], [stg["mean"]], xerr=[stm["ci95_half"]], yerr=[stg["ci95_half"]],
                        fmt=mk, color=col, markersize=6.8, elinewidth=1.5, capsize=2.8, zorder=4)
            short_nm = mlbl.replace("\n", " ")
            if mkey in callout_pos:
                tx, ty = callout_pos[mkey]
                ax.annotate(
                    f"{short_nm} (deg={stdg:.1f})",
                    xy=(stm["mean"], stg["mean"]),
                    xytext=(tx, ty),
                    color=col, fontsize=7.1, fontweight="bold", va="center", ha="left",
                    arrowprops=dict(arrowstyle="-", color=col, lw=0.9, alpha=0.8, shrinkA=2, shrinkB=5),
                    zorder=6,
                )
            elif mkey == "S7_copy_mutate_visual":
                ax.text(stm["mean"], stg["mean"] + 0.085, f"{short_nm}\n(deg={stdg:.1f})",
                        fontsize=7.0, color=col, ha="center", va="bottom", fontweight="bold")
            else:
                ax.text(stm["mean"] + 0.16, stg["mean"], f"{short_nm}\n(deg={stdg:.1f})",
                        fontsize=7.0, color=col, ha="left", va="center", fontweight="bold")

        ab0_mh = float(ab0["stats"]["s4_mh_or"]["mean"])
        ab0_gc = float(ab0["stats"]["s4_gcc_frac"]["mean"])
        ax.scatter([ab0_mh], [ab0_gc], marker="P", color=OI["black"], s=46, zorder=5)

        ax.set_xlim(0.3, max(6.8, max(sc_map[m[0]]["stats"]["s4_mh_or"]["mean"] for m in models_order) + 1.2))
        ax.set_ylim(0.45, 1.05)
        ax.set_xlabel("5-gram KN 3-Way MH-OR  [±0.25 log]")
        ax.set_ylabel("1-Edit Levenshtein GCC  [±0.15 log]")
        ax.set_title("S4: Persistence (MH-OR) vs Lattice (GCC)")
        ax.legend(loc="lower right", frameon=True, framealpha=0.93, edgecolor="#CCCCCC")

    fig.suptitle(
        "Hunter Sprint 4.5 — Track 4.5C Separate Currier B & Currier A Raw Effect-Size Equivalence Gauntlet (5 Out-of-Sample Seeds 42..46 ± 95% t-CI)",
        fontsize=11.5, fontweight="bold",
    )
    out_path = FIGURES_DIR / "sprint4_5_combinatorial_equivalence.png"
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    return out_path


def main() -> None:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    t45a = json.loads((LOGS_DIR / "track_4_5a_lag_disentangle.json").read_text(encoding="utf-8"))
    t45b = json.loads((LOGS_DIR / "track_4_5b_periodic_gate.json").read_text(encoding="utf-8"))
    t45c = json.loads((LOGS_DIR / "track_4_5c_combinatorial_gauntlet.json").read_text(encoding="utf-8"))

    p1 = make_figure_1_lag_and_scribes(t45a, t45b)
    p2 = make_figure_2_combinatorial_equivalence(t45c)
    a1 = _audit_png(p1)
    a2 = _audit_png(p2)
    print(f"[Figure 1 PASS] {a1}", flush=True)
    print(f"[Figure 2 PASS] {a2}", flush=True)


if __name__ == "__main__":
    main()
