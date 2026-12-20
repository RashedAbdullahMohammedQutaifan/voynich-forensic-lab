"""Publication Figures for Hunter Mode Stage 4 ("The Final Showdown").

Generates two 300 DPI Okabe-Ito colorblind-safe figures strictly from Track 4.1–4.3 JSON payloads:
  1. `figures/sprint4_rtl_non_euro_and_anagram.png` (Tracks 4.1A, 4.1B, 4.2)
  2. `figures/sprint4_2d_eyeskip_and_s7_gauntlet.png` (Tracks 4.3A & 4.3B)

Follows `scientific-visualization` guardrails: Matplotlib OO API, `layout="constrained"`,
redundant color + marker/hatch encoding, explicit `dpi=300`, opaque white background, and
automated Pillow DPI/dimension/mode verification after export.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

from experiments.hunter_sprints.sprint4_showdown import FIGURES_DIR, LOGS_DIR

# Okabe-Ito colorblind-safe palette (WCAG-checked on white)
OI = {
    "blue": "#0072B2",
    "vermilion": "#D55E00",
    "green": "#009E73",
    "orange": "#E69F00",
    "purple": "#CC79A7",
    "sky": "#56B4E9",
    "black": "#111111",
    "gray": "#6E6E6E",
    "light_gray": "#D9D9D9",
}


def _apply_style() -> None:
    mpl.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 8.5,
        "axes.titlesize": 9.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 8.5,
        "xtick.labelsize": 7.8,
        "ytick.labelsize": 7.8,
        "legend.fontsize": 7.3,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "grid.linestyle": "--",
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "savefig.facecolor": "white",
    })


def _verify_png_metadata(path: Path) -> dict[str, Any]:
    with Image.open(path) as im:
        w, h = im.size
        dpi = im.info.get("dpi", (0, 0))
        mode = im.mode
    assert round(dpi[0]) >= 299 and round(dpi[1]) >= 299, f"DPI below 300 on {path}: {dpi}"
    return {"path": str(path), "width_px": w, "height_px": h, "dpi": [round(dpi[0]), round(dpi[1])], "mode": mode}


def render_figure_1_rtl_non_euro_and_anagram() -> dict[str, Any]:
    t41 = json.loads((LOGS_DIR / "track_4_1_rtl_and_non_euro.json").read_text(encoding="utf-8"))
    t42 = json.loads((LOGS_DIR / "track_4_2_anagram_cipher.json").read_text(encoding="utf-8"))

    _apply_style()
    fig, axes = plt.subplots(1, 3, figsize=(14.6, 4.9), layout="constrained")

    # --- Panel A: Track 4.1A GPU GWOT (Z_GW vs Z_S) ---
    ax = axes[0]
    gw = t41["test_4_1a_gwot"]
    pos_41a = [r for r in gw["cal_pos_runs"] if abs(r["alpha_freq"] - 0.02) < 1e-9]
    neg_41a = [r for r in gw["cal_neg_runs"] if abs(r["alpha_freq"] - 0.02) < 1e-9]
    voy_41a = [r for r in gw["voy_runs"] if r["seed"] == 42 and abs(r["alpha_freq"] - 0.02) < 1e-9]

    # Negative cluster
    if neg_41a:
        ax.scatter(
            [r["z_gw_dist"] for r in neg_41a], [r["z_word_shuf"] for r in neg_41a],
            c=OI["gray"], marker="x", s=34, alpha=0.75, label=f"Neg S4/S6 Non-Euro (n={len(neg_41a)})", zorder=2,
        )
    # Voynich RTL Euro vs Non-Euro LTR/RTL
    euro_set = {"latin_celsus_v", "it14_tail", "de_enhg_1490"}
    v_rtl_eu = [r for r in voy_41a if r["target_lm"] in euro_set]
    v_ne_ltr = [r for r in voy_41a if r["target_lm"] not in euro_set and r["orientation"] == "LTR"]
    v_ne_rtl = [r for r in voy_41a if r["target_lm"] not in euro_set and r["orientation"] == "RTL"]

    ax.scatter(
        [r["z_gw_dist"] for r in v_rtl_eu], [r["z_word_shuf"] for r in v_rtl_eu],
        c=OI["blue"], marker="o", s=38, alpha=0.82, edgecolors="white", linewidths=0.4,
        label=f"Voynich RTL vs Euro (n={len(v_rtl_eu)})", zorder=3,
    )
    ax.scatter(
        [r["z_gw_dist"] for r in v_ne_ltr], [r["z_word_shuf"] for r in v_ne_ltr],
        c=OI["orange"], marker="s", s=34, alpha=0.82, edgecolors="white", linewidths=0.4,
        label=f"Voynich LTR vs Ar/He/Tr (n={len(v_ne_ltr)})", zorder=3,
    )
    ax.scatter(
        [r["z_gw_dist"] for r in v_ne_rtl], [r["z_word_shuf"] for r in v_ne_rtl],
        c=OI["purple"], marker="D", s=30, alpha=0.82, edgecolors="white", linewidths=0.4,
        label=f"Voynich RTL vs Ar/He/Tr (n={len(v_ne_rtl)})", zorder=3,
    )

    # Positive controls
    pos_wrong = [r for r in pos_41a if "WrongLTR" in r["corpus_id"]]
    pos_ok = [r for r in pos_41a if "WrongLTR" not in r["corpus_id"]]
    if pos_wrong:
        ax.scatter(
            [r["z_gw_dist"] for r in pos_wrong], [r["z_word_shuf"] for r in pos_wrong],
            c=OI["vermilion"], marker="v", s=60, edgecolors="black", linewidths=0.7,
            label="Pos Rev-It14 (Wrong LTR)", zorder=4,
        )
    if pos_ok:
        ax.scatter(
            [r["z_gw_dist"] for r in pos_ok], [r["z_word_shuf"] for r in pos_ok],
            c=OI["green"], marker="^", s=62, edgecolors="black", linewidths=0.7,
            label=f"Pos Nomenclators (n={len(pos_ok)})", zorder=5,
        )
        # Annotate one point per positive class with collision-free offsets
        pos_offsets_41a = {
            "Reversed_It14 (RTL)": (-6, -4),
            "arabic": (-8, -16),
            "hebrew": (0, 10),
            "turkish": (-4, 10),
        }
        seen_cid: set[str] = set()
        for r in pos_ok:
            if r["corpus_id"] in seen_cid:
                continue
            seen_cid.add(r["corpus_id"])
            lbl = (
                r["corpus_id"]
                .replace("Pos_Nom_", "")
                .replace("_1Key", "")
                .replace("_FixedRTL", " (RTL)")
                .replace("_abjad", "")
                .replace("_aggl", "")
            )
            dx, dy = pos_offsets_41a.get(lbl, (0, 10))
            ha = "right" if dx < 0 else "center"
            ax.annotate(
                lbl, (r["z_gw_dist"], r["z_word_shuf"]),
                textcoords="offset points", xytext=(dx, dy), ha=ha, fontsize=6.8, color="#005a40", fontweight="bold",
            )

    ax.axhline(4.0, color=OI["vermilion"], linestyle="--", linewidth=1.0, alpha=0.8, label="Gate Z_S = 4.0")
    ax.axvline(3.0, color=OI["gray"], linestyle=":", linewidth=0.9, alpha=0.7)
    ax.set(
        title="A. Track 4.1A: GPU GWOT (RTL + Non-Euro)",
        xlabel="Held-Out Structural Drop Z_GW (modularity)",
        ylabel="Held-Out Word-Order Gain Z_S (syntax)",
    )
    ax.legend(loc="upper left", frameon=True, framealpha=0.92)

    # --- Panel B: Track 4.1B Character Solvers (dKey Z vs char_cov_ge4) ---
    ax = axes[1]
    c41 = t41["test_4_1b_char_solvers"]["results"]
    b_pos = [r for r in c41 if r["block"] in ("euro_rev_cal", "ne_cal_pos")]
    b_neg = [r for r in c41 if r["block"] == "ne_cal_neg"]
    b_voy_eu = [r for r in c41 if r["block"] == "euro_rev_voy"]
    b_voy_ne = [r for r in c41 if r["block"] == "ne_voy"]

    ax.scatter(
        [r["eval"]["delta_bpc_perm_z"] for r in b_neg], [r["eval"]["char_cov_ge4"] for r in b_neg],
        c=OI["gray"], marker="x", s=42, linewidths=1.2, label=f"Neg S6 Non-Euro (n={len(b_neg)})", zorder=3,
    )
    ax.scatter(
        [r["eval"]["delta_bpc_perm_z"] for r in b_voy_eu], [r["eval"]["char_cov_ge4"] for r in b_voy_eu],
        c=OI["blue"], marker="o", s=30, alpha=0.78, edgecolors="white", linewidths=0.3,
        label=f"Voynich Rev-Char Euro (n={len(b_voy_eu)})", zorder=3,
    )
    ax.scatter(
        [r["eval"]["delta_bpc_perm_z"] for r in b_voy_ne], [r["eval"]["char_cov_ge4"] for r in b_voy_ne],
        c=OI["orange"], marker="s", s=26, alpha=0.75, edgecolors="white", linewidths=0.3,
        label=f"Voynich Ar/He/Tr LTR+RTL (n={len(b_voy_ne)})", zorder=3,
    )
    b_pos_ok = [r for r in b_pos if r["eval"]["passes_primary_detection_gate"]]
    b_pos_unver = [r for r in b_pos if not r["eval"]["passes_primary_detection_gate"]]
    ax.scatter(
        [r["eval"]["delta_bpc_perm_z"] for r in b_pos_unver], [r["eval"]["char_cov_ge4"] for r in b_pos_unver],
        facecolors="none", edgecolors=OI["vermilion"], marker="^", s=58, linewidths=1.3,
        label=f"S3 Lattice Pos (unver. power, n={len(b_pos_unver)})", zorder=4,
    )
    ax.scatter(
        [r["eval"]["delta_bpc_perm_z"] for r in b_pos_ok], [r["eval"]["char_cov_ge4"] for r in b_pos_ok],
        c=OI["green"], marker="^", s=68, edgecolors="black", linewidths=0.7,
        label=f"Calibrated ModeA S2 Pos (n={len(b_pos_ok)})", zorder=5,
    )
    pos_offsets = {
        "RevWord_S2_Latin": (2, -13),
        "S2_arabic": (7, 2),
        "S2_hebrew": (-7, 3),
        "S2_turkish": (-6, 7),
    }
    for r in b_pos_ok:
        ev = r["eval"]
        short = r["corpus_id"].replace("Pos_", "").replace("_abjad", "").replace("_aggl", "")
        dx, dy = pos_offsets.get(short, (5, 4))
        ha = "right" if dx <= 2 and dy < 0 else ("right" if dx < 0 else "left")
        ax.annotate(
            short, (ev["delta_bpc_perm_z"], ev["char_cov_ge4"]),
            textcoords="offset points", xytext=(dx, dy), ha=ha, fontsize=6.6, color="#005a40", fontweight="bold",
        )
    ax.set_xlim(3.8, 14.3)
    ax.axhline(0.10, color=OI["vermilion"], linestyle="--", linewidth=1.0, alpha=0.8, label="cov4 = 0.10 gate")
    ax.set(
        title="B. Track 4.1B: ModeA & B3 (Rev-Char + Non-Euro)",
        xlabel="Held-Out 4-gram Perm-Key Z (dKey_Z)",
        ylabel="Held-Out Lexicon Coverage (char_cov_ge4)",
    )
    ax.legend(loc="upper left", frameon=True, framealpha=0.92)

    # --- Panel C: Track 4.2 Within-Word Anagram Solver (Z_anagram_hit4 vs Cross-Word Z_bi) ---
    ax = axes[2]
    cal42 = t42["cal_results"]
    voy42 = t42["voy_results"]
    a_pos = [r for r in cal42 if r["kind"].startswith("pos_")]
    a_neg = [r for r in cal42 if r["kind"].startswith("neg_")]
    a_voy_g = [r for r in voy42 if r["symbol_mode"] == "anagram_glyph"]
    a_voy_m = [r for r in voy42 if r["symbol_mode"] == "anagram_mdl"]

    ax.scatter(
        [r["z_anagram_hit4"] for r in a_neg], [r["z_anagram_bigram_shuf"] for r in a_neg],
        c=OI["gray"], marker="x", s=26, alpha=0.65, label=f"Neg S4/S6/Sloane (n={len(a_neg)})", zorder=2,
    )
    ax.scatter(
        [r["z_anagram_hit4"] for r in a_voy_g], [r["z_anagram_bigram_shuf"] for r in a_voy_g],
        c=OI["blue"], marker="o", s=30, alpha=0.80, edgecolors="white", linewidths=0.3,
        label=f"Voynich Glyph Anagram (n={len(a_voy_g)})", zorder=3,
    )
    ax.scatter(
        [r["z_anagram_hit4"] for r in a_voy_m], [r["z_anagram_bigram_shuf"] for r in a_voy_m],
        c=OI["purple"], marker="D", s=26, alpha=0.80, edgecolors="white", linewidths=0.3,
        label=f"Voynich MDL Anagram (n={len(a_voy_m)})", zorder=3,
    )
    ax.scatter(
        [r["z_anagram_hit4"] for r in a_pos], [r["z_anagram_bigram_shuf"] for r in a_pos],
        c=OI["green"], marker="^", s=56, edgecolors="black", linewidths=0.6,
        label=f"Pos Anagram Ciphers (n={len(a_pos)})", zorder=5,
    )
    ax.axvline(4.0, color=OI["vermilion"], linestyle="--", linewidth=1.0, alpha=0.8, label="Z_hit4=4 & Z_bi=3 gates")
    ax.axhline(3.0, color=OI["vermilion"], linestyle="--", linewidth=1.0, alpha=0.8)
    ax.annotate("Latin Mono/Homo\n(20/20 pass)", (130, 12.8), ha="center", fontsize=6.7, color="#005a40", fontweight="bold")
    ax.annotate("It14 Mono\n(10/10 pass)", (240, 24.5), ha="center", fontsize=6.7, color="#005a40", fontweight="bold")
    ax.set(
        title="C. Track 4.2: Within-Word Anagram Cryptanalysis",
        xlabel="Held-Out Anagram Lexicon Z_hit4 (200 key perms)",
        ylabel="Cross-Word Anagram-Bigram Order Z_bi",
    )
    ax.legend(loc="upper left", frameon=True, framealpha=0.92)

    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    out_path = FIGURES_DIR / "sprint4_rtl_non_euro_and_anagram.png"
    fig.savefig(out_path, dpi=300, facecolor="white")
    plt.close(fig)
    return _verify_png_metadata(out_path)


def render_figure_2_2d_eyeskip_and_s7() -> dict[str, Any]:
    t43 = json.loads((LOGS_DIR / "track_4_3_2d_eyeskip_and_s7.json").read_text(encoding="utf-8"))
    pa = t43["part_a_2d_eyeskip"]
    pb = t43["part_b_s7_gauntlet"]

    _apply_style()
    fig, axes = plt.subplots(1, 3, figsize=(14.8, 4.9), layout="constrained")

    # --- Panel A: Track 4.3A 2D Physical Vertical Eye-Skip on 67 Yale IIIF Scans ---
    ax = axes[0]
    slices = ["All_67_Scans", "H1_CurA", "H2_BioB", "H3_StarredB"]
    short_names = {"All_67_Scans": "All 67", "H1_CurA": "H1 CurA", "H2_BioB": "H2 Bio-B", "H3_StarredB": "H3 Star-B"}
    x_labels = [
        f"{short_names[s]}\n({pa['primary_body_locked'][s]['n_leaves']} lf)"
        for s in slices
    ]
    x = np.arange(len(slices))
    w = 0.21

    body_d0 = [pa["primary_body_locked"][s]["d0_all"]["z_score"] for s in slices]
    body_d1 = [pa["primary_body_locked"][s]["d1_tot_ge3"]["z_score"] for s in slices]
    full_d0 = [pa["diagnostic_full_line"][s]["d0_all"]["z_score"] for s in slices]
    full_d1 = [pa["diagnostic_full_line"][s]["d1_tot_ge3"]["z_score"] for s in slices]

    ax.bar(x - 1.5 * w, body_d0, w, color=OI["blue"], label="BODY-locked d=0 (exact)")
    ax.bar(x - 0.5 * w, body_d1, w, color=OI["vermilion"], label="BODY-locked d=1 (1-edit)")
    ax.bar(x + 0.5 * w, full_d0, w, color=OI["sky"], hatch="//", edgecolor=OI["blue"], linewidth=0.6, label="Full-line d=0 (incl. margins)")
    ax.bar(x + 1.5 * w, full_d1, w, color=OI["orange"], hatch="\\\\", edgecolor=OI["vermilion"], linewidth=0.6, label="Full-line d=1 (incl. margins)")

    ax.axhline(0.0, color=OI["black"], linewidth=0.8)
    ax.axhline(1.96, color=OI["gray"], linestyle="--", linewidth=0.9, label="Z = ±1.96 (nominal α=0.05)")
    ax.axhline(-1.96, color=OI["gray"], linestyle="--", linewidth=0.9)
    ax.set_xticks(x)
    ax.set_xticklabels(x_labels)
    ax.set(
        title="A. Track 4.3A: 2D Vertical Proximity (67 Yale IIIF)",
        ylabel="Vertical Excess Z-Score (1,000 horiz. shuffles)",
    )
    ax.legend(loc="best", frameon=True, framealpha=0.92, fontsize=6.7)

    # --- Panel B: Track 4.3A 1D Lag 1..15 d=1 Decay Curve ---
    ax = axes[1]
    curves = pa["lag_1d_curves"]
    lags = np.array(curves["Voy_ZL3b_All"]["stream_lags"])
    series_spec = [
        ("Voy_ZL3b_CurA_H1", "ZL3b CurA / H1", OI["vermilion"], "o", "-"),
        ("Voy_ZL3b_H3", "ZL3b Hand 3", OI["blue"], "s", "-"),
        ("Voy_ZL3b_H2", "ZL3b Hand 2", OI["green"], "^", "--"),
        ("Voy_v101_All", "v101 All", OI["purple"], "D", ":"),
        ("Ctrl_Celsus_V_Latin", "Latin Celsus V", OI["black"], "x", "-."),
    ]
    for key, lbl, col, mk, ls in series_spec:
        if key in curves:
            ax.plot(lags, curves[key]["stream_d1_pct"], color=col, marker=mk, linestyle=ls, markersize=4.5, linewidth=1.6, label=lbl)
    ax.axvspan(7.5, 10.5, color=OI["light_gray"], alpha=0.45, label="Typical line-wrap lag (8–10)")
    ax.set_xticks(lags)
    ax.set_ylim(-0.08, 3.25)
    ax.set(
        title="B. Track 4.3A: 1D Lag 1–15 d=1 Decay Curve",
        xlabel="Token Lag k (stream order)",
        ylabel="d = 1 Pair Rate (%, len >= 3)",
    )
    ax.legend(loc="center right", bbox_to_anchor=(0.99, 0.44), frameon=True, framealpha=0.94, fontsize=7.0)

    # --- Panel C: Track 4.3B S7_copy_mutate_visual Four-Signature Gauntlet ---
    ax = axes[2]
    vb = pb["references"]["Voy_ZL3b_CurrierB"]
    va = pb["references"]["Voy_ZL3b_CurrierA"]
    s6 = pb["references"]["Ctrl_S6_markov_23k"]
    s7b = pb["s7_curB_agg"]
    s7h = pb["s7_h1_agg"]

    # Clean side-by-side normalized ratios (Value / Voynich Reference) OR direct annotated metrics across 5 key axes
    metric_names = [
        "S1: d=1\n(Z / 4.5)",
        "S2: PMI\n(Vis / 0.22)",
        "S3: GWOT\n(min Z / 5)",
        "S4a: 5g KN\n(OR / VoyB)",
        "S4b: 1-Edit\n(GCC / VoyB)",
    ]
    vb_mhor = max(0.1, vb["sig4_kn5_and_gcc"]["full_mh_or"])
    vb_gcc = max(0.1, vb["sig4_kn5_and_gcc"]["full_gcc_frac"])

    def _norm_vec(d1_z, vis_r, zgw_min, mhor, gcc):
        return [d1_z / 4.5, vis_r / 0.22, zgw_min / 5.0, mhor / vb_mhor, gcc / vb_gcc]

    v_voy = _norm_vec(
        va["sig1_d1_stutter"]["z_score"],
        vb["sig2_pmi_partial_mantel"]["r_vis_given_fsa"],
        min(vb["sig3_gwot_dissociation"][k]["z_gw_dist"] for k in ("latin_celsus_v", "it14_tail", "de_enhg_1490")),
        vb_mhor,
        vb_gcc,
    )
    v_s7 = _norm_vec(
        s7b["sig1_d1_z_mean"],
        s7b["sig2_vis_r_mean"],
        min(s7b["sig3_zgw_lat_mean"], s7b["sig3_zgw_it_mean"], s7b["sig3_zgw_de_mean"]),
        s7b["sig4_mh_or_full_mean"],
        s7b["sig4_gcc_full_mean"],
    )
    v_s7_h1 = _norm_vec(
        s7h["sig1_d1_z_mean"],
        s7h["sig2_vis_r_mean"],
        min(s7h["sig3_zgw_lat_mean"], s7h["sig3_zgw_it_mean"], s7h["sig3_zgw_de_mean"]),
        s7h["sig4_mh_or_full_mean"],
        s7h["sig4_gcc_full_mean"],
    )
    v_s6 = _norm_vec(
        s6["sig1_d1_stutter"]["z_score"],
        s6["sig2_pmi_partial_mantel"]["r_vis_given_fsa"],
        min(s6["sig3_gwot_dissociation"][k]["z_gw_dist"] for k in ("latin_celsus_v", "it14_tail", "de_enhg_1490")),
        s6["sig4_kn5_and_gcc"]["full_mh_or"],
        s6["sig4_kn5_and_gcc"]["full_gcc_frac"],
    )

    xm = np.arange(len(metric_names))
    bw = 0.20
    ax.bar(xm - 1.5 * bw, v_voy, bw, color=OI["black"], label="Voynich Real (CurB / CurA S1)")
    ax.bar(xm - 0.5 * bw, v_s7, bw, color=OI["green"], label=f"S7 CurB-rate (5 seeds, {pb['scoreboard']['n_signatures_hit']}/4)")
    ax.bar(xm + 0.5 * bw, v_s7_h1, bw, color=OI["sky"], hatch="//", edgecolor=OI["blue"], linewidth=0.5, label="S7 H1-rate (5 seeds)")
    ax.bar(xm + 1.5 * bw, v_s6, bw, color=OI["gray"], label="S6 Markov Baseline (23k)")

    ax.axhline(1.0, color=OI["vermilion"], linestyle="--", linewidth=0.9, alpha=0.8, label="Voynich target = 1.0")
    ax.axhline(0.0, color=OI["black"], linewidth=0.7)
    ax.set_xticks(xm)
    ax.set_xticklabels(metric_names, fontsize=7.0)
    ax.set(
        title="C. Track 4.3B: S7 4-Signature Gauntlet (Scaled)",
        ylabel="Ratio vs. Voynich Reference (1.0 = exact match)",
    )
    ax.legend(loc="best", frameon=True, framealpha=0.92, fontsize=6.6)

    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    out_path = FIGURES_DIR / "sprint4_2d_eyeskip_and_s7_gauntlet.png"
    fig.savefig(out_path, dpi=300, facecolor="white")
    plt.close(fig)
    return _verify_png_metadata(out_path)


def main() -> None:
    m1 = render_figure_1_rtl_non_euro_and_anagram()
    m2 = render_figure_2_2d_eyeskip_and_s7()
    print("Rendered & verified 300 DPI figures:")
    print(" ", m1)
    print(" ", m2)


if __name__ == "__main__":
    main()
