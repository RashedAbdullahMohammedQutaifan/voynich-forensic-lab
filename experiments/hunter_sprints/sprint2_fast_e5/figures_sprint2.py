"""Publication-grade 300 DPI figures for Hunter Sprint 2 (`Fast E5 Turbo`).

Follows `scientific-visualization` best practices:
  - Okabe-Ito colorblind-safe palette with redundant markers, linestyles, and hatching
  - `layout="constrained"` (no post-hoc `tight_layout()`)
  - Explicit units, sample sizes (`n = 10` pos, `n = 30` neg), exact 1-sided 95% Clopper-Pearson
    upper bounds (`1s_Up95`), and honest zero baselines on bar charts
  - Saved strictly inside `experiments/hunter_sprints/sprint2_fast_e5/figures/` (isolated from E1-E4)
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from experiments.hunter_sprints.sprint2_fast_e5 import (
    CHAR_COV_GE4_GATE,
    FIGURES_DIR,
    FP_UPPER95_GATE,
    LOGS_DIR,
    POS_POWER_GATE,
)

# Okabe-Ito colorblind-safe palette (verified contrast on white)
OI = {
    "blue": "#0072B2",
    "orange": "#E69F00",
    "vermilion": "#D55E00",
    "green": "#009E73",
    "sky": "#56B4E9",
    "purple": "#CC79A7",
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
    "legend.fontsize": 7.4,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.dpi": 150,
    "savefig.dpi": 300,
    "savefig.facecolor": "white",
})


def _f(val: Any, default: float = float("nan")) -> float:
    try:
        v = float(val)
        return v if math.isfinite(v) else default
    except (TypeError, ValueError):
        return default


def make_fig_calibration(cal_full: dict[str, Any], smoke: dict[str, Any] | None, out_path: Path) -> Path:
    """Figure 1: 10-seed positive recovery power & chAcc, 30-seed CP 1s_Up95 FP bounds, & spectral purity."""
    fig, axes = plt.subplots(1, 3, figsize=(14.4, 4.9), layout="constrained")
    st = cal_full["summary_table"]
    n_large = int(cal_full["config"]["n_large"])

    # --- Panel A: Positive Recovery Power (10 seeds) & Ground-Truth chAcc ---
    ax = axes[0]
    bars_spec = [
        ("ModeA\nS1 6k", f"ModeA_mdl_v4|N6000|latin_celsus_v|S1_monoalphabetic", OI["blue"], ""),
        ("ModeA\nS2 6k", f"ModeA_mdl_v4|N6000|latin_celsus_v|S2_verbose_homophonic", OI["blue"], "//"),
        ("ModeA\nS2 Abb", f"ModeA_mdl_v4|N6000|latin_abbrev_cons|S2_latin_abbrev_cons", OI["sky"], ""),
        ("ModeA\nS2 1.2k", f"ModeA_mdl_v4|N1200|latin_celsus_v|S2_verbose_homophonic", OI["sky"], "//"),
        ("B2b\nLat 15k", f"B2b_v4|N{n_large}|latin_celsus_v|S3_naibbe_2025_official", OI["green"], ""),
        ("B2b\nIt14 15k", f"B2b_v4|N{n_large}|it14_tail|S3_naibbe_2025_official_it14", OI["green"], "//"),
        ("B2b\nAbb 15k", f"B2b_v4|N{n_large}|latin_abbrev_cons|S3_latin_abbrev_cons", OI["green"], ".."),
        ("B3\nLat 15k", f"B3_v4|N{n_large}|latin_celsus_v|S3_naibbe_2025_official", OI["purple"], ""),
        ("B3\nIt14 15k", f"B3_v4|N{n_large}|it14_tail|S3_naibbe_2025_official_it14", OI["purple"], "//"),
        ("B3\nAbb 15k", f"B3_v4|N{n_large}|latin_abbrev_cons|S3_latin_abbrev_cons", OI["purple"], ".."),
    ]
    x = np.arange(len(bars_spec))
    pwrs, chs, cols, hats, lbls = [], [], [], [], []
    for lbl, key, col, hat in bars_spec:
        lbls.append(lbl)
        cols.append(col)
        hats.append(hat)
        if key in st:
            pwrs.append(_f(st[key]["recovery_power"], 0.0))
            chs.append(_f(st[key]["gt_char_acc_mean"], 0.0))
        else:
            pwrs.append(0.0)
            chs.append(0.0)

    b_objs = ax.bar(x, pwrs, width=0.66, color=cols, edgecolor=OI["black"], lw=0.6)
    for bo, ht in zip(b_objs, hats):
        if ht:
            bo.set_hatch(ht)
    ax.scatter(x, chs, color=OI["orange"], marker="D", s=38, edgecolor=OI["black"], lw=0.6, zorder=5, label="Mean chAcc (10s)")
    for xi, pv, cv in zip(x, pwrs, chs):
        ax.text(xi, max(pv, cv) + 0.03, f"{pv:.1f}", ha="center", va="bottom", fontsize=6.6, fontweight="bold")
    ax.axhline(POS_POWER_GATE, color=OI["vermilion"], ls="--", lw=1.2, label=f"Qualification gate ({POS_POWER_GATE:.2f})")
    ax.set_xticks(x)
    ax.set_xticklabels(lbls, fontsize=6.5, rotation=24, ha="right")
    ax.set_ylabel("Recovery power (bars) & chAcc (diamonds)")
    ax.set_ylim(0.0, 1.18)
    ax.set_title("A. Positive-Control Recovery (n = 10 seeds)")
    ax.legend(loc="lower right", frameon=True, framealpha=0.92)

    # --- Panel B: 30-Seed Negative Gate (Exact 1-Sided 95% Clopper-Pearson Upper Bound) ---
    ax = axes[1]
    modes_present = [m for m in ("ModeA_mdl_v4", "B2b_v4", "B3_v4") if any(en["mode"] == m and en["is_negative"] for en in st.values())]
    neg_schemes = [("S4_cardan_slot_table", "S4", OI["blue"], ""), ("S6_markov_affix_drift", "S6", OI["vermilion"], "//"), ("Sloane_MS3188", "Sloane", OI["purple"], "..")]
    xm = np.arange(len(modes_present))
    w = 0.24
    for ni, (nsch, nlbl, col, ht) in enumerate(neg_schemes):
        ups = []
        fps_txt = []
        for m in modes_present:
            cells = [en for en in st.values() if en["mode"] == m and en["scheme"] == nsch]
            if cells:
                worst = max(cells, key=lambda c: c["fp_1s_up95"])
                ups.append(float(worst["fp_1s_up95"]))
                fps_txt.append(f"{int(worst['fp_count'])}/{int(worst['n_seeds'])}")
            else:
                ups.append(0.0)
                fps_txt.append("NA")
        bs = ax.bar(xm + (ni - 1) * w, ups, width=w, color=col, edgecolor=OI["black"], lw=0.6, label=f"{nlbl} worst-LM 1s_Up95")
        if ht:
            for b in bs:
                b.set_hatch(ht)
        for bi, (uv, ft) in enumerate(zip(ups, fps_txt)):
            y_txt = max(uv + 0.005, FP_UPPER95_GATE + 0.004) if uv < FP_UPPER95_GATE else uv + 0.005
            ax.text(xm[bi] + (ni - 1) * w, y_txt, ft, ha="center", va="bottom", fontsize=6.7, fontweight="bold")
    ax.axhline(FP_UPPER95_GATE, color=OI["vermilion"], ls="--", lw=1.3, label=f"Hard gate 1s_Up95 <= {FP_UPPER95_GATE:.2f}")
    ax.set_xticks(xm)
    ax.set_xticklabels(modes_present, fontsize=8.0)
    ax.set_ylabel("Worst-case 1-sided 95% CP upper bound (4 LMs)")
    ax.set_ylim(0.0, max(0.16, max([en["fp_1s_up95"] for en in st.values() if en["is_negative"]], default=0.10) * 1.25))
    ax.set_title("B. Anti-Hallucination Gate (n = 30 seeds/cell)")
    ax.legend(loc="upper right", frameon=True, framealpha=0.92)

    # --- Panel C: Spectral Homophone Cluster Purity (U / P / S at N=6k vs N=15k, seed=42) ---
    ax = axes[2]
    pur_items = []
    for lbl, key in (
        ("B2b Lat 6k", "B2b_v4|N6000|latin_celsus_v|S3_naibbe_2025_official"),
        ("B2b Lat 15k", f"B2b_v4|N{n_large}|latin_celsus_v|S3_naibbe_2025_official"),
        ("B2b It14 15k", f"B2b_v4|N{n_large}|it14_tail|S3_naibbe_2025_official_it14"),
        ("B3 Lat 15k", f"B3_v4|N{n_large}|latin_celsus_v|S3_naibbe_2025_official"),
        ("B3 It14 15k", f"B3_v4|N{n_large}|it14_tail|S3_naibbe_2025_official_it14"),
    ):
        pur = None
        if key in st and st[key].get("spectral_cluster_purity"):
            pur = st[key]["spectral_cluster_purity"]
        elif smoke is not None:
            for r in smoke.get("results", []):
                rk = f"{r['mode']}|N{r['scale']}|{r['lm_name']}|{r['scheme']}"
                if rk == key and (r.get("opt_info") or {}).get("spectral_cluster_purity"):
                    pur = r["opt_info"]["spectral_cluster_purity"]
                    break
        if pur:
            pur_items.append((lbl, pur))

    if pur_items:
        xp = np.arange(len(pur_items))
        wp = 0.25
        u_p = [_f(p[1].get("U", {}).get("weighted_purity"), 0.0) for p in pur_items]
        p_p = [_f(p[1].get("P", {}).get("weighted_purity"), 0.0) for p in pur_items]
        s_p = [_f(p[1].get("S", {}).get("weighted_purity"), 0.0) for p in pur_items]
        ax.bar(xp - wp, u_p, wp, color=OI["blue"], edgecolor=OI["black"], lw=0.5, label="U namespace")
        b_p = ax.bar(xp, p_p, wp, color=OI["green"], edgecolor=OI["black"], lw=0.5, label="P namespace")
        for b in b_p:
            b.set_hatch("//")
        b_s = ax.bar(xp + wp, s_p, wp, color=OI["orange"], edgecolor=OI["black"], lw=0.5, label="S namespace")
        for b in b_s:
            b.set_hatch("..")
        ax.set_xticks(xp)
        ax.set_xticklabels([p[0] for p in pur_items], fontsize=7.0, rotation=20, ha="right")
        ax.set_ylabel("Token-weighted homophone cluster purity")
        ax.set_ylim(0.0, 1.08)
        ax.set_title("C. Spectral PPMI Cluster Purity (seed = 42)")
        ax.legend(loc="lower right", frameon=True, framealpha=0.92)
    else:
        ax.text(0.5, 0.5, "No Mode B cluster purity data", ha="center", va="center")
        ax.set_title("C. Spectral PPMI Cluster Purity")

    fig.suptitle("Hunter Sprint 2 (Fast E5 Turbo) — Calibration Power, 30-Seed Anti-Hallucination & Spectral Purity", fontsize=11.5, fontweight="bold")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    return out_path


def make_fig_voynich_strike(cal_full: dict[str, Any], voy: dict[str, Any], out_path: Path) -> Path:
    """Figure 2: Full-scale Voynich strike (ZL3b-n & v101 x 4 LMs) vs positive anchors & negative ceilings."""
    q_modes = list(voy["config"]["qualified_modes_executed"])
    if not q_modes:
        q_modes = ["ModeA_mdl_v4"]
    n_p = len(q_modes)
    fig, axes = plt.subplots(1, n_p, figsize=(5.2 * n_p, 5.1), layout="constrained", squeeze=False)
    tr_all = voy["target_results"]
    st = cal_full["summary_table"]
    n_large = int(cal_full["config"]["n_large"])

    lm_colors = {
        "latin_celsus_v": OI["blue"],
        "it14_tail": OI["green"],
        "de_enhg_1490": OI["purple"],
        "latin_abbrev_cons": OI["sky"],
    }
    lm_short = {
        "latin_celsus_v": "Latin (Celsus V)",
        "it14_tail": "Italian 14c",
        "de_enhg_1490": "ENHG 1490",
        "latin_abbrev_cons": "Latin Abbrev",
    }

    for idx, mode in enumerate(q_modes):
        ax = axes[0, idx]
        is_mb = mode in {"B2b_v4", "B3_v4"}
        ref_sc = n_large if is_mb else 6000
        x_fld_cal = "dShf_mean" if is_mb else "dKey_mean"
        x_fld_max = "dShf_max" if is_mb else "dKey_max"

        # 1. Negative controls (Latin reference scale + worst ceiling across all 4 LMs)
        for nsch, mk in (("S4_cardan_slot_table", "X"), ("S6_markov_affix_drift", "D"), ("Sloane_MS3188", "P")):
            n_sc = 4079 if nsch == "Sloane_MS3188" else ref_sc
            k = f"{mode}|N{n_sc}|latin_celsus_v|{nsch}"
            if k in st:
                xv = _f(st[k][x_fld_cal])
                yv = _f(st[k]["char_cov_ge4_mean"])
                if math.isfinite(xv) and math.isfinite(yv):
                    ax.scatter([xv], [yv], color=OI["vermilion"], marker=mk, s=70, edgecolor=OI["black"], lw=0.7, zorder=4,
                               label=f"Neg {nsch.split('_')[0]} (mean)" if idx == 0 else None)

        # Shaded global 30-seed negative ceiling across full-parsed S4/S6 (all 4 LMs) + Guard C dShf>=0.50 floor
        neg_cells_parsed = [
            en for en in st.values()
            if en["mode"] == mode and en["is_negative"] and float(en.get("parse_cov_test_mean", 0.0)) >= 0.30
        ]
        if neg_cells_parsed:
            xmax_neg = max(_f(en[x_fld_max], -1e9) for en in neg_cells_parsed)
            ymax_neg = max(_f(en["char_cov_ge4_max"], 0.0) for en in neg_cells_parsed)
            if math.isfinite(xmax_neg):
                ax.axvline(xmax_neg, color=OI["vermilion"], ls="--", lw=1.1, alpha=0.8, label="30-seed S4/S6 neg max" if idx == 0 else None)
            if math.isfinite(ymax_neg):
                ax.axhline(ymax_neg, color=OI["vermilion"], ls="--", lw=1.1, alpha=0.8)
        if is_mb:
            ax.axvline(0.50, color=OI["gray"], ls=":", lw=1.1, label="Guard C Δbpc_shf = 0.50" if idx == 0 else None)

        # 2. Positive control anchors (incl. Latin, It14, and Abbreviated Latin)
        pos_anchors = (
            [
                ("Pos S2 Lat", f"{mode}|N6000|latin_celsus_v|S2_verbose_homophonic", "*"),
                ("Pos S2 Abb", f"{mode}|N6000|latin_abbrev_cons|S2_latin_abbrev_cons", "p"),
            ]
            if not is_mb
            else [
                ("Pos S3 Lat 15k", f"{mode}|N{n_large}|latin_celsus_v|S3_naibbe_2025_official", "*"),
                ("Pos S3 It14 15k", f"{mode}|N{n_large}|it14_tail|S3_naibbe_2025_official_it14", "p"),
                ("Pos S3 Abb 15k", f"{mode}|N{n_large}|latin_abbrev_cons|S3_latin_abbrev_cons", "h"),
            ]
        )
        for plbl, pk, pmk in pos_anchors:
            if pk in st:
                xv = _f(st[pk][x_fld_cal])
                yv = _f(st[pk]["char_cov_ge4_mean"])
                if math.isfinite(xv) and math.isfinite(yv):
                    ax.scatter([xv], [yv], color=OI["orange"], marker=pmk, s=175 if pmk == "*" else 95,
                               edgecolor=OI["black"], lw=0.8, zorder=7, label=plbl)

        # 3. Voynich targets (ZL3b = filled circles, v101 = hollow triangles!)
        seen_lbls: set[str] = set()
        for key, tr in tr_all.items():
            if tr["mode"] != mode or tr["insufficient_parse_coverage"]:
                continue
            lmn = tr["lm_name"]
            alpha = tr["alphabet"]
            xv = _f(tr["dShf_vs_neg" if is_mb else "dKey_vs_neg"]["voy_mean"])
            yv = _f(tr["char_cov_ge4_vs_neg"]["voy_mean"])
            if not (math.isfinite(xv) and math.isfinite(yv)):
                continue
            mk = "o" if alpha == "ZL3b" else "^"
            lbl = f"{lm_short.get(lmn, lmn)} ({alpha})"
            use_lbl = lbl if lbl not in seen_lbls else None
            seen_lbls.add(lbl)
            sz = 54 if tr["unit_type"] == "full_currier" else (38 if tr["unit_type"] == "single_scribe_currier" else 26)
            ax.scatter(
                [xv], [yv],
                color=lm_colors.get(lmn, OI["gray"]),
                marker=mk, s=sz, alpha=0.86,
                edgecolor=OI["black"] if alpha == "v101" else "white",
                lw=0.7 if alpha == "v101" else 0.4,
                zorder=5, label=use_lbl,
            )

        ax.axhline(CHAR_COV_GE4_GATE, color=OI["gray"], ls=":", lw=1.0, label=f"Min char_cov_ge4 = {CHAR_COV_GE4_GATE:.2f}" if idx == 0 else None)
        ax.set_xlabel("Held-out cross-boundary Δbpc (vs shuffle)" if is_mb else "Held-out Δbpc (vs perm key)")
        ax.set_ylabel("Held-out len≥4 char coverage (char_cov_ge4)")
        ax.set_ylim(-0.02, 0.56)
        n_m = sum(1 for t in tr_all.values() if t["mode"] == mode and not t["insufficient_parse_coverage"])
        ax.set_title(f"{mode} (n = {n_m} Voynich targets)")
        ax.legend(loc="upper left", fontsize=6.4, frameon=True, framealpha=0.90)

    n_esc = len(voy["escalated_strict_guard_c"])
    dec = voy["stage3_decision"]
    fig.suptitle(f"Hunter Sprint 2 (Fast E5 Turbo) — Blind Voynich Strike vs Controls (Escalated: {n_esc} | {dec})", fontsize=11.2, fontweight="bold")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    return out_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate 300 DPI Sprint 2 figures")
    parser.add_argument("--cal-json", type=Path, default=LOGS_DIR / "cal_sprint2_full.json")
    parser.add_argument("--smoke-json", type=Path, default=LOGS_DIR / "cal_sprint2_smoke.json")
    parser.add_argument("--voy-json", type=Path, default=LOGS_DIR / "attack_voynich_sprint2.json")
    args = parser.parse_args()

    cal_full = json.loads(args.cal_json.read_text(encoding="utf-8"))
    smoke = json.loads(args.smoke_json.read_text(encoding="utf-8")) if args.smoke_json.exists() else None
    voy = json.loads(args.voy_json.read_text(encoding="utf-8"))

    p1 = make_fig_calibration(cal_full, smoke, FIGURES_DIR / "sprint2_calibration_power_and_fp.png")
    p2 = make_fig_voynich_strike(cal_full, voy, FIGURES_DIR / "sprint2_voynich_strike_audit.png")
    print(f"Saved 300 DPI calibration figure -> {p1}")
    print(f"Saved 300 DPI Voynich strike figure -> {p2}")


if __name__ == "__main__":
    main()
