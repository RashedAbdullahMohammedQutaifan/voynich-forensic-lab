"""Publication-grade 300 DPI figures for Experiment E4 (Tracks E4.1–E4.4).

Uses Okabe-Ito colorblind-safe palette, redundant markers/linestyles/hatching,
`layout="constrained"`, explicit sample sizes / units / 95% CIs / LOA bounds,
and saves to `reports/figures/e4/`:
  1. e4_1_fair_bifolio_and_zodiac.png
  2. e4_2_latin_ctrl_and_unified_cv.png
  3. e4_3_solver_v3_calibration.png
  4. e4_4_voynich_decryption_audit.png
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from experiments.e4_cryptanalysis import FIGURES_E4_DIR, ICC_HARD_GATE, SOLVER_POS_RECOVERY_GATE

# Okabe-Ito colorblind-safe palette
OI = {
    "blue": "#0072B2",
    "orange": "#E69F00",
    "vermilion": "#D55E00",
    "green": "#009E73",
    "sky": "#56B4E9",
    "purple": "#CC79A7",
    "yellow": "#F0E442",
    "black": "#1A1A1A",
    "gray": "#6E6E6E",
}

plt.rcParams.update({
    "font.size": 9,
    "axes.titlesize": 10,
    "axes.titleweight": "bold",
    "axes.labelsize": 9,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "legend.fontsize": 7.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.dpi": 150,
    "savefig.dpi": 300,
})


def _fval(x: Any, default: float = float("nan")) -> float:
    try:
        v = float(x)
        return v if math.isfinite(v) else default
    except (TypeError, ValueError):
        return default


def make_fig_e4_1(e4_1: dict[str, Any], out_path: Path) -> Path:
    """Figure E4.1: Fair 1v1 LOPO (ZL & v101), binding decay, orthogonal H1/H4, and Zandbergen zodiac."""
    fig, axes = plt.subplots(2, 2, figsize=(12.2, 8.2), layout="constrained")

    # Panel A: Fair 1-vs-1 LOPO OOS R^2 (ZL & v101 headline features) vs E3 asymmetric 2-page
    ax = axes[0, 0]
    specs = [
        ("ZL ed_ratio", e4_1["fair_1v1_lopo_zl"]["ed_ratio"]),
        ("v101 ed_ratio", e4_1["fair_1v1_lopo_v101"]["ed_ratio_v101"]),
        ("ZL VE->DY", e4_1["fair_1v1_lopo_zl"]["fsa_ve_to_dy_pct"]),
        ("ZL eo_rate", e4_1["fair_1v1_lopo_zl"]["eo_rate"]),
        ("v101 co_rate", e4_1["fair_1v1_lopo_v101"]["co_rate_v101"]),
        ("ZL orth ch/sh", e4_1["fair_1v1_lopo_zl"]["orth_chsh_prefix"]),
    ]
    labels = [s[0] for s in specs]
    x = np.arange(len(labels))
    w = 0.21
    leaf_r2 = [_fval(s[1]["models"]["same_leaf"]["r2_mean_50s"]) for s in specs]
    conj_r2 = [_fval(s[1]["models"]["conj_1pg"]["r2_mean_50s"]) for s in specs]
    conj_sd = [_fval(s[1]["models"]["conj_1pg"].get("r2_sd_50s"), 0.0) for s in specs]
    e3_r2 = [_fval(s[1]["asym_e3_conj_mean_r2"]) for s in specs]
    q_r2 = [_fval(s[1]["models"]["other_q_1pg"]["r2_mean_50s"]) for s in specs]

    ax.bar(x - 1.5 * w, leaf_r2, w, color=OI["blue"], label="Same-leaf 1-pg (50s)")
    ax.bar(x - 0.5 * w, conj_r2, w, yerr=conj_sd, capsize=2, color=OI["green"], hatch="//", edgecolor="white", label="Conjugate 1-pg (50s ± SD)")
    ax.bar(x + 0.5 * w, e3_r2, w, color=OI["orange"], alpha=0.85, label="E3 asym 2-pg mean")
    ax.bar(x + 1.5 * w, q_r2, w, color=OI["gray"], hatch="..", edgecolor="white", label="Other-bif quire 1-pg")
    ax.axhline(0.0, color=OI["black"], lw=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=18, ha="right")
    ax.set_ylabel("Out-of-sample R² (LOPO)")
    ax.set_ylim(-1.18, 0.92)
    ax.set_title("A. Fair 1-Page vs 1-Page LOPO (ZL3b-n & v101, 50 seeds)")
    ax.legend(loc="lower left", frameon=True, framealpha=0.9)

    # Panel B: Progressive singulion/re-pairing corruption decay + No-Centerfold AdjNC contrast
    ax = axes[0, 1]
    pcts = [0, 10, 25, 50, 100]
    pkeys = ["0pct", "10pct", "25pct", "50pct", "100pct"]
    curves = [
        ("ZL ed_ratio", "ZL_ed_ratio", OI["blue"], "o", "-"),
        ("v101 ed_ratio", "v101_ed_ratio_v101", OI["sky"], "s", "--"),
        ("ZL VE->DY", "ZL_fsa_ve_to_dy_pct", OI["green"], "^", "-"),
        ("ZL orth ch/sh", "ZL_orth_chsh_prefix", OI["vermilion"], "D", "-."),
    ]
    for lbl, ck, col, mk, ls in curves:
        dec = e4_1["alternate_binding_sensitivity"][ck]["progressive_corruption_decay"]
        ys = [_fval(dec[pk]["r2_mean"]) for pk in pkeys]
        sds = [_fval(dec[pk].get("r2_sd"), 0.0) for pk in pkeys]
        ax.errorbar(pcts, ys, yerr=sds, color=col, marker=mk, linestyle=ls, lw=1.8, capsize=3, label=lbl)
    # Mark Adjacent non-conjugate (NoCF) for ZL ed_ratio
    adj_nc_ed = _fval(e4_1["alternate_binding_sensitivity"]["ZL_ed_ratio"]["no_centerfold_with_adj_control"]["models"]["adj_nc_1pg"]["r2_exact_expected"])
    ax.axhline(adj_nc_ed, color=OI["blue"], ls=":", lw=1.1, alpha=0.8)
    ax.text(56, adj_nc_ed + 0.04, f"No-CF adj. non-conj\n(ZL ed_ratio): R² = {adj_nc_ed:+.2f}", fontsize=7.0, color=OI["blue"])
    ax.axhline(0.0, color=OI["black"], lw=0.8)
    ax.set_xlabel("Fraction of bifolios randomly re-paired within quire (%)")
    ax.set_ylabel("Conjugate 1-page OOS R² (50 seeds ± SD)")
    ax.set_xticks(pcts)
    ax.set_title("B. Alternate-Binding / Singulion Corruption Decay")
    ax.legend(loc="upper right", frameon=True, framealpha=0.9)

    # Panel C: Strictly orthogonal features (no ed/eo/q-/ol/al) in H1 (n=52L) & H4 (n=25p)
    ax = axes[1, 0]
    orth_keys = [
        ("ch/sh prefix", "orth_chsh_prefix"),
        ("-in suffix", "orth_in_suffix"),
        ("Mean len", "orth_mean_len"),
        ("VOA->BRIDGE", "orth_voa_to_bridge_pct"),
    ]
    y_pos = np.arange(len(orth_keys))
    h1_m = e4_1["strict_orthogonal_h1_h4_running"]["H1"]["orthogonal_metrics"]
    h4_m = e4_1["strict_orthogonal_h1_h4_running"]["H4"]["orthogonal_metrics"]
    p_h1 = [-math.log10(max(1e-4, _fval(h1_m[k]["leaf_perm_kw"]["perm_p"], 1.0))) for _, k in orth_keys]
    p_h4_pg = [-math.log10(max(1e-4, _fval(h4_m[k]["page_perm_kw_collapsed_4"]["perm_p"], 1.0))) for _, k in orth_keys]
    p_h4_wl = [-math.log10(max(1e-4, _fval(h4_m[k]["within_leaf_perm_kw_p"], 1.0))) for _, k in orth_keys]
    bh = 0.25
    ax.barh(y_pos - bh, p_h1, bh, color=OI["blue"], label="H1 leaf-perm KW (n=52 leaves)")
    ax.barh(y_pos, p_h4_pg, bh, color=OI["orange"], hatch="//", edgecolor="white", label="H4 page-perm KW (n=25 pages)")
    ax.barh(y_pos + bh, p_h4_wl, bh, color=OI["purple"], label="H4 within-leaf perm KW (7 leaves)")
    ax.axvline(-math.log10(0.05), color=OI["vermilion"], ls="--", lw=1.2, label="Nominal α = 0.05")
    ax.set_yticks(y_pos)
    ax.set_yticklabels([x[0] for x in orth_keys])
    ax.set_xlabel("-log₁₀(permutation p)  [all 0/12 orthogonal tests < 0.05]")
    ax.set_xlim(0, 1.85)
    ax.set_title("C. Strictly Orthogonal RZ Features (excl. ed, eo, q-, ol, al)")
    ax.legend(loc="lower right", frameon=True, framealpha=0.9)

    # Panel D: Published Zandbergen Zodiac ot/(ot+ok) by folio (@Lz vs @Cc + f72r1 inner/outer)
    ax = axes[1, 1]
    lz_tab = e4_1["zandbergen_zodiac_reeval"]["by_slice"]["ZL_Lz"]["panel_table"]
    cc_tab = {r["folio"]: r for r in e4_1["zandbergen_zodiac_reeval"]["by_slice"]["ZL_Cc_ctrl"]["panel_table"]}
    f_labels = [f"{r['folio']}\n({r['sign'][:3]})" for r in lz_tab]
    xf = np.arange(len(lz_tab))
    lz_y = [_fval(r["ot_over_otok"]) for r in lz_tab]
    cc_y = [_fval(cc_tab[r["folio"]]["ot_over_otok"]) for r in lz_tab]
    col_map = {"yes": OI["green"], "mixed": OI["orange"], "no": OI["vermilion"]}
    hatch_map = {"yes": "", "mixed": "xx", "no": "//"}
    bars = ax.bar(xf, lz_y, width=0.62, color=[col_map[r["tubs"]] for r in lz_tab], edgecolor=OI["black"], lw=0.7)
    for bar, r in zip(bars, lz_tab):
        if hatch_map[r["tubs"]]:
            bar.set_hatch(hatch_map[r["tubs"]])
    ax.plot(xf, cc_y, color=OI["black"], marker="o", ms=4.5, lw=1.2, ls="--", label="@Cc circular text (ctrl, p=0.779)")
    # Annotate f72r1 inner/outer rings
    idx_72r1 = [r["folio"] for r in lz_tab].index("f72r1")
    f72 = e4_1["f72r1_within_page_test"]["ZL3b"]
    ax.scatter([idx_72r1 - 0.14], [f72["inner_tubs_rates"]["ot_over_otok"]], color=OI["blue"], marker="^", s=45, zorder=5, label="f72r1 inner tubs (3/4)")
    ax.scatter([idx_72r1 + 0.14], [f72["outer_no_tubs_rates"]["ot_over_otok"]], color=OI["purple"], marker="v", s=45, zorder=5, label="f72r1 outer no-tubs (4/5)")
    # Custom legend patches for tubs
    from matplotlib.patches import Patch
    handles, leg_lbls = ax.get_legend_handles_labels()
    handles = [
        Patch(facecolor=OI["green"], edgecolor=OI["black"], label="Tubs = yes (n=5, incl. f72r3)"),
        Patch(facecolor=OI["orange"], edgecolor=OI["black"], hatch="xx", label="Tubs = mixed (f72r1)"),
        Patch(facecolor=OI["vermilion"], edgecolor=OI["black"], hatch="//", label="Tubs = no (n=6)"),
    ] + handles
    ax.set_xticks(xf)
    ax.set_xticklabels(f_labels, fontsize=7.0)
    ax.set_ylabel("ot / (ot + ok) prefix ratio (ZL3b-n)")
    ax.set_ylim(0, 1.05)
    p_st = e4_1["zandbergen_zodiac_reeval"]["by_slice"]["ZL_Lz"]["metrics"]["ot_over_otok"]["strict_yes5_vs_no6"]["p"]
    ax.set_title(f"D. Zandbergen Zodiac (@Lz 5v6 p={p_st:.4f}; 4-leaf p=0.333)")
    ax.legend(handles=handles, loc="lower left", fontsize=6.6, ncol=2, frameon=True, framealpha=0.9)

    fig.suptitle("Experiment E4 — Track E4.1: Fair Bifolio LOPO, Orthogonal H1/H4 RZ & Published Zodiac Iconography", fontsize=11.5, fontweight="bold")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    return out_path


def make_fig_e4_2(e4_2: dict[str, Any], out_path: Path) -> Path:
    """Figure E4.2: Bland-Altman & ICC, unified vs legacy E2 REG_02B, D2e/-m, and exposure OLS."""
    fig, axes = plt.subplots(2, 2, figsize=(12.4, 8.2), layout="constrained")

    # Panel A: Per-leaf FINAL - BODY Bland-Altman (Latin 7 leaves vs Voynich 44 leaves)
    ax = axes[0, 0]
    raw = e4_2["raw_arrays_for_audit"]
    vx1 = np.asarray(raw["voy_exp_leaf_deltas_e1"], dtype=np.float64)
    vx2 = np.asarray(raw["voy_exp_leaf_deltas_e2"], dtype=np.float64)
    lx1 = np.asarray(raw["latin_p7_leaf_deltas_e1"], dtype=np.float64)
    lx2 = np.asarray(raw["latin_p7_leaf_deltas_e2"], dtype=np.float64)
    ax.scatter(0.5 * (vx1 + vx2), vx1 - vx2, color=OI["blue"], alpha=0.8, s=28, marker="o",
               label=f"Voynich (n={len(vx1)} leaves, ICC={e4_2['voynich_expanded_unified']['leaf_delta_agreement']['icc']['icc_2_1']:.3f})")
    ax.scatter(0.5 * (lx1 + lx2), lx1 - lx2, color=OI["vermilion"], s=52, marker="^", edgecolor=OI["black"], lw=0.6,
               label=f"Latin 14–15c (n={len(lx1)} leaves, ICC={e4_2['latin_positive_control']['primary']['latin_14_15c_pooled_7']['leaf_delta_agreement']['icc']['icc_2_1']:.3f})")
    vba = e4_2["voynich_expanded_unified"]["leaf_delta_agreement"]["bland_altman"]
    ax.axhline(vba["bias_e1_minus_e2"], color=OI["blue"], lw=1.2, ls="-", label=f"Voynich bias={vba['bias_e1_minus_e2']:+.2f} px")
    ax.axhline(vba["loa_hi"], color=OI["blue"], lw=0.9, ls="--", label=f"95% LOA=[{vba['loa_lo']:+.1f}, {vba['loa_hi']:+.1f}] px")
    ax.axhline(vba["loa_lo"], color=OI["blue"], lw=0.9, ls="--")
    ax.axhline(0.0, color=OI["gray"], lw=0.7, ls=":")
    ax.set_xlabel("Mean of E1 & E2 per-leaf FINAL − BODY (px)")
    ax.set_ylabel("Difference E1 − E2 (px)")
    ax.set_title("A. Per-Leaf FINAL − BODY Bland–Altman (Unified 10×9 px Filter)")
    ax.legend(loc="upper left", fontsize=7.0, frameon=True, framealpha=0.9)

    # Panel B: Unified (10x9x45) FINAL - BODY delta px with leaf bootstrap 95% CIs (67-scan + Latin + legacy ablation)
    ax = axes[0, 1]
    vexp = e4_2["voynich_expanded_unified"]["reg02b_slices"]
    leg = e4_2["voynich_19_legacy_e2_ablation"]
    lp4 = e4_2["latin_positive_control"]["primary"]["csg756_primary_4"]
    rows_b = [
        ("Latin p4 E1 (4lf)", lp4["reg02b_e1"], OI["orange"]),
        ("Latin p4 E2 (4lf)", lp4["reg02b_e2"], OI["orange"]),
        ("CurA E2 legacy 19s", leg["Currier_A_E2"]["legacy_5x5x14"], OI["gray"]),
        ("CurA E2 unif 67s", vexp["Currier_A_E2"], OI["vermilion"]),
        ("CurA E1 unif 67s", vexp["Currier_A_E1"], OI["vermilion"]),
        ("CurA Aligned (15lf)", vexp["Currier_A_Aligned"], OI["purple"]),
        ("H3_A f58 E2 unif", vexp["H3_A_f58_E2"], OI["vermilion"]),
        ("H3_A f58 Aligned (1lf)", vexp["H3_A_f58_Aligned"], OI["purple"]),
        ("CurB E1 unif 67s", vexp["Currier_B_E1"], OI["blue"]),
        ("CurB E2 unif 67s", vexp["Currier_B_E2"], OI["sky"]),
        ("CurB Aligned (26lf)", vexp["Currier_B_Aligned"], OI["green"]),
        ("H3_B Aligned (13lf)", vexp["H3_B_Aligned"], OI["green"]),
    ]
    yb = np.arange(len(rows_b))
    for i, (lbl, d, col) in enumerate(rows_b):
        mu = _fval(d["delta_px"])
        lo, hi = _fval(d["delta_px_ci95"][0]), _fval(d["delta_px_ci95"][1])
        ax.errorbar(mu, i, xerr=[[max(0.0, mu - lo)], [max(0.0, hi - mu)]], fmt="o", color=col, capsize=3, lw=1.6, ms=5)
    ax.axvline(0.0, color=OI["black"], lw=0.9, ls="--")
    ax.set_yticks(yb)
    ax.set_yticklabels([r[0] for r in rows_b], fontsize=7.5)
    ax.set_xlabel("FINAL − BODY width delta (px, 95% leaf-cluster bootstrap CI)")
    ax.set_title("B. Physical REG_02B & Legacy E2 (5×5) Ablation")

    # Panel C: Word/Gap/Leaf ICC(2,1) summary vs 0.80 gate
    ax = axes[1, 0]
    icc_items = [
        ("Latin p4\nwidth", _fval(lp4["width_agreement"]["icc"]["icc_2_1"]), OI["orange"]),
        ("Latin p4\nleaf Δ", _fval(lp4["leaf_delta_agreement"]["icc"]["icc_2_1"]), OI["orange"]),
        ("Latin p7\nleaf Δ", _fval(e4_2["latin_positive_control"]["primary"]["latin_14_15c_pooled_7"]["leaf_delta_agreement"]["icc"]["icc_2_1"]), OI["orange"]),
        ("Voy 19s\nwidth", _fval(e4_2["voynich_19_scan_unified"]["width_agreement_all"]["icc"]["icc_2_1"]), OI["blue"]),
        ("Voy 19s\nleaf Δ", _fval(e4_2["voynich_19_scan_unified"]["leaf_delta_agreement"]["icc"]["icc_2_1"]), OI["sky"]),
        ("Voy 67s\nwidth", _fval(e4_2["voynich_expanded_unified"]["width_agreement_all"]["icc"]["icc_2_1"]), OI["green"]),
        ("Voy 67s\ngap", _fval(e4_2["voynich_expanded_unified"]["gap_agreement_all"]["icc"]["icc_2_1"]), OI["green"]),
        ("Voy 67s\nleaf Δ", _fval(e4_2["voynich_expanded_unified"]["leaf_delta_agreement"]["icc"]["icc_2_1"]), OI["vermilion"]),
    ]
    xi = np.arange(len(icc_items))
    bars = ax.bar(xi, [it[1] for it in icc_items], color=[it[2] for it in icc_items], edgecolor=OI["black"], lw=0.6)
    for b, it in zip(bars, icc_items):
        ax.text(b.get_x() + b.get_width() / 2, it[1] + 0.02, f"{it[1]:.2f}", ha="center", va="bottom", fontsize=7.0)
    ax.axhline(ICC_HARD_GATE, color=OI["vermilion"], ls="--", lw=1.3, label=f"Hard gate ICC = {ICC_HARD_GATE:.2f}")
    ax.set_xticks(xi)
    ax.set_xticklabels([it[0] for it in icc_items], fontsize=7.2)
    ax.set_ylim(0, 1.09)
    ax.set_ylabel("Shrout–Fleiss ICC(2,1)")
    ax.set_title("C. E1 vs E2 Agreement: Word/Gap vs Per-Leaf Delta ICC(2,1)")
    ax.legend(loc="lower right", frameon=True, framealpha=0.9)

    # Panel D: tok_ink_density exposure/fading OLS attenuation (19-scan & 67-scan) + LOPLO Hand BalAcc
    ax = axes[1, 1]
    s19 = e4_2["stroke_and_exposure_19_scan"]["exposure_confound"]
    sexp = e4_2["stroke_and_exposure_expanded"]["exposure_confound"]
    cats = ["Raw\n(glyph resid)", "+ bg_bright\n+ ink_dark", "+ bg_sd\n+ min_delta"]
    xc = np.arange(len(cats))
    r2_19 = [
        100 * s19["per_feature_ols"]["tok_ink_density"]["raw_glyph_resid"]["hand_r2"],
        100 * s19["per_feature_ols"]["tok_ink_density"]["double_resid_photo2"]["hand_r2"],
        100 * s19["per_feature_ols"]["tok_ink_density"]["double_resid_photo4"]["hand_r2"],
    ]
    r2_67 = [
        100 * sexp["per_feature_ols"]["tok_ink_density"]["raw_glyph_resid"]["hand_r2"],
        100 * sexp["per_feature_ols"]["tok_ink_density"]["double_resid_photo2"]["hand_r2"],
        100 * sexp["per_feature_ols"]["tok_ink_density"]["double_resid_photo4"]["hand_r2"],
    ]
    ax.bar(xc - 0.18, r2_19, 0.34, color=OI["blue"], label="19-scan (N=631 tok, 15 lf) Hand R² (%)")
    ax.bar(xc + 0.18, r2_67, 0.34, color=OI["green"], hatch="//", edgecolor="white", label="67-scan (N=2,061 tok, 39 lf) Hand R² (%)")
    for i in range(3):
        ax.text(i - 0.18, r2_19[i] + 0.25, f"{r2_19[i]:.2f}%", ha="center", fontsize=7.0)
        ax.text(i + 0.18, r2_67[i] + 0.25, f"{r2_67[i]:.2f}%", ha="center", fontsize=7.0)
    ax.set_xticks(xc)
    ax.set_xticklabels(cats)
    ax.set_ylabel("Davis Hand (H1/H2/H3) R² on tok_ink_density (%)")
    ax.set_ylim(0, max(r2_19) * 1.25)
    ax2 = ax.twinx()
    ax2.spines["top"].set_visible(False)
    ba_67 = [
        sexp["loplo_classification"]["hand_raw_glyph_resid"]["loplo_centroid_bal_acc"],
        sexp["loplo_classification"]["hand_double_resid_photo2"]["loplo_centroid_bal_acc"],
        sexp["loplo_classification"]["hand_double_resid_photo4"]["loplo_centroid_bal_acc"],
    ]
    ax2.plot(xc, ba_67, color=OI["vermilion"], marker="s", lw=1.8, ms=6, label="67-scan LOPLO Hand BalAcc (7 feats)")
    ax2.axhline(1.0 / 3.0, color=OI["vermilion"], ls=":", lw=0.9)
    ax2.set_ylabel("LOPLO Hand Balanced Acc (chance = 0.33)", color=OI["vermilion"])
    ax2.set_ylim(0.15, 0.75)
    ax.set_title("D. Photometric Exposure/Fading Confound Attenuation (OLS)")
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="upper right", fontsize=6.6, frameon=True, framealpha=0.9)

    fig.suptitle("Experiment E4 — Track E4.2: Latin CV Control, Unified Box Filter, 67-Scan Scaling & Exposure OLS", fontsize=11.5, fontweight="bold")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    return out_path


def make_fig_e4_3(e4_3: dict[str, Any], out_path: Path) -> Path:
    """Figure E4.3: Solver v3 calibration heatmap (char acc), key-switched contrast, & anti-hallucination gate."""
    fig, axes = plt.subplots(1, 3, figsize=(13.6, 4.9), layout="constrained")
    st = e4_3["summary_table"]
    modes = ["ModeA_mdl", "ModeA_slot_fsa", "B1", "B2a", "B2b", "B3"]
    cols = [
        ("S1\n6k", 6000, "latin_celsus_v", "S1_monoalphabetic"),
        ("S2\n6k", 6000, "latin_celsus_v", "S2_verbose_homophonic"),
        ("S2\n1.2k", 1200, "latin_celsus_v", "S2_verbose_homophonic"),
        ("S3 Lat\n6k", 6000, "latin_celsus_v", "S3_naibbe_2025_official"),
        ("S3 Lat\n1.2k", 1200, "latin_celsus_v", "S3_naibbe_2025_official"),
        ("S3 It14\n6k", 6000, "it14_tail", "S3_naibbe_2025_official_it14"),
        ("S3 KS\n1.2k", 1200, "latin_celsus_v", "S3_key_switched_bifolio"),
        ("S3 KS\n6k", 6000, "latin_celsus_v", "S3_key_switched_bifolio"),
    ]
    mat = np.full((len(modes), len(cols)), np.nan)
    for i, m in enumerate(modes):
        for j, (_, sc, lmn, sch) in enumerate(cols):
            k = f"{m}|N{sc}|{lmn}|{sch}"
            if k in st:
                mat[i, j] = _fval(st[k]["gt_char_acc"]["mean"])

    ax = axes[0]
    cmap = plt.cm.viridis.copy()
    cmap.set_bad(color="#E8E8E8")
    im = ax.imshow(mat, vmin=0.0, vmax=1.0, aspect="auto", cmap=cmap)
    for i in range(len(modes)):
        for j in range(len(cols)):
            v = mat[i, j]
            if math.isfinite(v):
                txt_c = "black" if v > 0.6 else "white"
                ax.text(j, i, f"{v:.2f}", ha="center", va="center", color=txt_c, fontsize=7.2, fontweight="bold")
            else:
                ax.text(j, i, "—", ha="center", va="center", color="#666666", fontsize=7.5)
    ax.set_xticks(np.arange(len(cols)))
    ax.set_xticklabels([c[0] for c in cols], fontsize=7.0)
    ax.set_yticks(np.arange(len(modes)))
    ax.set_yticklabels(modes, fontsize=8.0)
    ax.set_title("A. Ground-Truth Char Acc (10-seed mean)")
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
    cbar.set_label("Char accuracy")

    # Panel B: Anti-hallucination held-out hit4 vs negative controls (N=6000, Latin LM)
    ax = axes[1]
    xm = np.arange(len(modes))
    w = 0.20
    pos_keys = ["S2_verbose_homophonic", "S2_verbose_homophonic", "S3_naibbe_2025_official", "S3_naibbe_2025_official", "S3_naibbe_2025_official", "S3_naibbe_2025_official"]
    y_pos = [_fval(st[f"{m}|N6000|latin_celsus_v|{pk}"]["content_word_hit_rate_ge4"]["mean"], 0.0) for m, pk in zip(modes, pos_keys)]
    y_s4 = [_fval(st[f"{m}|N6000|latin_celsus_v|S4_cardan_slot_table"]["content_word_hit_rate_ge4"]["max"], 0.0) for m in modes]
    y_s6 = [_fval(st[f"{m}|N6000|latin_celsus_v|S6_markov_affix_drift"]["content_word_hit_rate_ge4"]["max"], 0.0) for m in modes]
    y_sl = [_fval(st[f"{m}|N6000|latin_celsus_v|Sloane_MS3188"]["content_word_hit_rate_ge4"]["max"], 0.0) for m in modes]
    ax.bar(xm - 1.5 * w, y_pos, w, color=OI["green"], label="Target pos (mean)")
    ax.bar(xm - 0.5 * w, y_s4, w, color=OI["vermilion"], hatch="//", edgecolor="white", label="S4 max (10s)")
    ax.bar(xm + 0.5 * w, y_s6, w, color=OI["orange"], hatch="..", edgecolor="white", label="S6 max (10s)")
    ax.bar(xm + 1.5 * w, y_sl, w, color=OI["purple"], label="Sloane max (10s)")
    ax.set_xticks(xm)
    ax.set_xticklabels(modes, rotation=22, ha="right", fontsize=7.5)
    ax.set_ylabel("Held-out len≥4 content-word hit rate")
    ax.set_ylim(0, max(y_pos + [0.45]) * 1.18)
    ax.set_title("B. Positives vs Negative Ceilings (N=6k, Celsus V)")
    ax.legend(loc="upper right", fontsize=6.8, frameon=True, framealpha=0.9)

    # Panel C: Guard B — Single-bifolio (1-key N=1200) vs Pooled (5-key N=6000) key-switched S3 + shuffle Δbpc
    ax = axes[2]
    b_modes = ["B1", "B2a", "B2b", "B3"]
    xb = np.arange(len(b_modes))
    ks = e4_3["key_switched_s3_contrast"]
    v12 = [_fval(ks[m]["single_key_N1200_char_acc"], 0.0) for m in b_modes]
    v6 = [_fval(ks[m]["pooled_5key_N6000_char_acc"], 0.0) for m in b_modes]
    ax.bar(xb - 0.18, v12, 0.34, color=OI["blue"], label="1-key N=1,200 (single bifolio)")
    ax.bar(xb + 0.18, v6, 0.34, color=OI["vermilion"], hatch="//", edgecolor="white", label="5-key N=6,000 (pooled)")
    ax.axhline(SOLVER_POS_RECOVERY_GATE, color=OI["black"], ls="--", lw=1.1, label="0.50 power gate")
    for i in range(len(b_modes)):
        ax.text(i - 0.18, v12[i] + 0.02, f"{v12[i]:.2f}", ha="center", fontsize=7.2)
        ax.text(i + 0.18, v6[i] + 0.02, f"{v6[i]:.2f}", ha="center", fontsize=7.2)
    ax.set_xticks(xb)
    ax.set_xticklabels(b_modes)
    ax.set_ylim(0, 1.15)
    ax.set_ylabel("Ground-truth char accuracy (10-seed mean)")
    ax.set_title("C. Key-Switched S3: Single-Bifolio vs Pooled")
    ax.legend(loc="upper right", fontsize=7.0, frameon=True, framealpha=0.9)

    fig.suptitle("Experiment E4 — Track E4.3: 10-Seed Active Solver v3 Calibration & Anti-Hallucination Gate", fontsize=11.5, fontweight="bold")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    return out_path


def make_fig_e4_4(e4_3: dict[str, Any], e4_4: dict[str, Any], out_path: Path) -> Path:
    """Figure E4.4: Blind Voynich targets vs positive controls & negative-control ceilings."""
    q_modes = [m for m in e4_4["config"]["qualified_modes_executed"] if m in {"ModeA_mdl", "B1", "B2a", "B2b", "B3"}]
    if not q_modes:
        q_modes = list(e4_4["config"]["qualified_modes_executed"])
    n_p = max(1, len(q_modes))
    fig, axes = plt.subplots(1, n_p, figsize=(4.5 * n_p, 4.8), layout="constrained", squeeze=False)
    tr_all = e4_4["target_results"]
    st43 = e4_3["summary_table"]
    lm_colors = {"latin_celsus_v": OI["blue"], "it14_tail": OI["green"], "de_enhg_1490": OI["purple"]}
    lm_markers = {"latin_celsus_v": "o", "it14_tail": "^", "de_enhg_1490": "s"}
    lm_short = {"latin_celsus_v": "Latin (Celsus V)", "it14_tail": "Italian 14c", "de_enhg_1490": "ENHG 1490"}

    for idx, mode in enumerate(q_modes):
        ax = axes[0, idx]
        # Plot negative controls (Latin N=6000 & N=1200)
        for nsch, mk in (("S4_cardan_slot_table", "X"), ("S6_markov_affix_drift", "D"), ("Sloane_MS3188", "P")):
            k6 = f"{mode}|N6000|latin_celsus_v|{nsch}"
            if k6 in st43:
                en = st43[k6]
                xv = _fval(en["delta_bpc_cross_boundary_vs_shuffle"]["mean"] if mode.startswith("B") else en["delta_bpc_vs_perm_key"]["mean"])
                yv = _fval(en["content_word_hit_rate_ge4"]["mean"])
                if math.isfinite(xv) and math.isfinite(yv):
                    ax.scatter([xv], [yv], color=OI["vermilion"], marker=mk, s=75, edgecolor=OI["black"], lw=0.7, zorder=4,
                               label=f"Neg {nsch.split('_')[0]} (6k)" if idx == 0 else None)

        # Plot positive control reference (Latin N=6000)
        psch = "S2_verbose_homophonic" if mode.startswith("ModeA") else "S3_naibbe_2025_official"
        kp = f"{mode}|N6000|latin_celsus_v|{psch}"
        if kp in st43:
            en = st43[kp]
            xv = _fval(en["delta_bpc_cross_boundary_vs_shuffle"]["mean"] if mode.startswith("B") else en["delta_bpc_vs_perm_key"]["mean"])
            yv = _fval(en["content_word_hit_rate_ge4"]["mean"])
            if math.isfinite(xv) and math.isfinite(yv):
                ax.scatter([xv], [yv], color=OI["orange"], marker="*", s=190, edgecolor=OI["black"], lw=0.8, zorder=6,
                           label=f"Pos {psch.split('_')[0]} (6k)")

        # Plot shaded negative-control ceiling box (Latin N=6000 max)
        nc6 = e4_3["negative_control_ceilings"].get(f"{mode}|N6000|latin_celsus_v", {})
        if nc6:
            xmax_n = _fval(nc6["pooled_delta_bpc_cross_boundary_vs_shuffle" if mode.startswith("B") else "pooled_delta_bpc_vs_perm_key"]["max"])
            ymax_n = _fval(nc6["pooled_content_word_hit_rate_ge4"]["max"])
            if math.isfinite(xmax_n):
                ax.axvline(xmax_n, color=OI["vermilion"], ls="--", lw=1.0, alpha=0.75, label="Neg 6k Lat max" if idx == 0 else None)
            if math.isfinite(ymax_n):
                ax.axhline(ymax_n, color=OI["vermilion"], ls="--", lw=1.0, alpha=0.75)

        # Plot all Voynich targets for this mode
        seen_lm: set[str] = set()
        for key, tr in tr_all.items():
            if tr["mode"] != mode or tr["insufficient_parse_coverage"]:
                continue
            lmn = tr["lm_name"]
            xv = _fval(tr["delta_bpc_cross_boundary_vs_shuffle" if mode.startswith("B") else "delta_bpc_vs_perm_key"]["voy_mean"])
            yv = _fval(tr["content_word_hit_rate_ge4"]["voy_mean"])
            if not (math.isfinite(xv) and math.isfinite(yv)):
                continue
            lbl = lm_short.get(lmn, lmn) if lmn not in seen_lm else None
            seen_lm.add(lmn)
            sz = 55 if tr["unit_type"] == "pooled_currier" else 34
            ax.scatter([xv], [yv], color=lm_colors.get(lmn, OI["sky"]), marker=lm_markers.get(lmn, "o"),
                       s=sz, alpha=0.85, edgecolor="white", lw=0.4, zorder=5, label=lbl)

        ax.axhline(0.15, color=OI["gray"], ls=":", lw=0.9, label="Min hit4 = 0.15" if idx == 0 else None)
        ax.set_xlabel("Cross-boundary Δbpc (vs shuffle)" if mode.startswith("B") else "Held-out Δbpc (vs perm key)")
        ax.set_ylabel("Held-out len≥4 content-word hit rate")
        ax.set_ylim(-0.02, 0.56)
        ax.set_title(f"{mode} (n={sum(1 for t in tr_all.values() if t['mode']==mode and not t['insufficient_parse_coverage'])} targets)")
        ax.legend(loc="upper left", fontsize=6.5, frameon=True, framealpha=0.88)

    n_prom = len(e4_4["promoted_strict_guard_c"])
    fig.suptitle(f"Experiment E4 — Track E4.4: Blind Voynich Attack vs Positive & Negative Controls (Promoted: {n_prom})", fontsize=11.5, fontweight="bold")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    return out_path


def generate_all_e4_figures(payload: dict[str, Any], *, out_dir: Path = FIGURES_E4_DIR) -> dict[str, str]:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    p1 = make_fig_e4_1(payload["e4_1"], out_dir / "e4_1_fair_bifolio_and_zodiac.png")
    p2 = make_fig_e4_2(payload["e4_2"], out_dir / "e4_2_latin_ctrl_and_unified_cv.png")
    p3 = make_fig_e4_3(payload["e4_3"], out_dir / "e4_3_solver_v3_calibration.png")
    p4 = make_fig_e4_4(payload["e4_3"], payload["e4_4"], out_dir / "e4_4_voynich_decryption_audit.png")
    return {
        "e4_1": str(p1),
        "e4_2": str(p2),
        "e4_3": str(p3),
        "e4_4": str(p4),
    }
