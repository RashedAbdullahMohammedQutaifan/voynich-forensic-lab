"""Track E4.1 — Fair 1-Page-vs-1-Page Bifolio LOPO (ZL3b-n & v101 + Alternate Binding),
Strictly Orthogonal Within-H1 & Within-H4 RZ Replication, and Published Zandbergen Zodiac
Iconography Re-Evaluation (including Decisive Within-Page f72r1 Test).

Validity fixes over E3.0 / E3.1:
  1. Replaces E3.0b's asymmetric 2-page conjugate average with a strictly fair 1-page-vs-1-page
     LOPO test (1 deterministic random conjugate page vs 1 deterministic random same-leaf opposite
     page vs 1 adjacent non-conjugate page vs 1 other-bifolio same-quire page vs 1 same-hand page),
     averaged across 50 seeds (42..91) AND cross-checked against exact analytical expected 1-page
     MSE, on BOTH ZL3b-n and native v101 atomic glyphs, plus within-hand (H1/H2/H3) stratification.
  2. Separates physical bifolio coupling from adjacent-folio proximity via:
       - Centerfold exclusion (|folio_num_1 - folio_num_2| == 1 removed so conjugate distance >= 3)
       - Singulion / foldout-quire exclusion (QB_B4, QL_B1, Q8/Q9-Q12)
       - Adjacent-pair alternate binding (L1-L2, L3-L4, ...)
       - Within-quire & within-(quire, hand) random 2-leaf re-pairing permutation (N=1,000)
       - Progressive singulion/re-pairing corruption (10%, 25%, 50% across 50 seeds)
  3. Tests strictly orthogonal features excluding ALL tokens containing 'ed', 'eo', 'ol', 'al',
     or starting with 'q' (chsh_prefix, in_suffix, mean_len, V_OA -> BRIDGE) across H1 (54 leaves)
     AND replicates within-hand RZ variation across H4 (7 leaves / 26 pages, Ae-, Ce-, A, C-).
  4. Replaces E3.1's blind-CV zodiac labels with published Zandbergen iconography
     (corpus/zandbergen_zodiac_iconography.csv: f72r1='mixed', f72r3='yes', f72r2 rz='A'),
     runs the decisive within-page f72r1 test (inner ring tubs [5 nymphs] vs outer ring no tubs
     [10 nymphs], exact Fisher + exact C(15,5)=3,003 nymph-locus permutation), and re-evaluates
     E3.1 accounting for Aries/Taurus half-sign non-independence, crowns, rings, and RZ(page).
"""

from __future__ import annotations

import csv
import itertools
import math
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd
import polars as pl
import statsmodels.formula.api as smf
from scipy.stats import fisher_exact, kruskal, pearsonr

from experiments.e2_decisive_controls.common import (
    CANONICAL_V101_PATH,
    CANONICAL_ZL_PATH,
    TenStateSlotFSA,
    load_canonical,
    tokenize_glyphs,
)
from experiments.e2_decisive_controls.track_e2_1_hands import compute_ed_ratio
from experiments.e4_cryptanalysis import (
    E4_N_PERMS,
    E4_SEEDS_50,
    RZ_TABLE_PATH,
    ZL_RAW_PATH,
    ZODIAC_ZAND_PATH,
)
from voynich_lab.corpus import physical_leaf_id
from voynich_lab.ledger import format_exact_p, perm_p_bound

# ---------------------------------------------------------------------------
# Strictly orthogonal token filters (excluding ed, eo, q-, ol, al)
# ---------------------------------------------------------------------------
def filter_strict_orthogonal_eva(words: Sequence[str]) -> list[str]:
    """Exclude tokens containing 'ed', 'eo', 'ol', 'al', or starting with 'q' (RZ/ed_ratio definition)."""
    return [
        w
        for w in words
        if w
        and ("ed" not in w)
        and ("eo" not in w)
        and ("ol" not in w)
        and ("al" not in w)
        and (not w.startswith("q"))
    ]


def filter_strict_orthogonal_v101(words: Sequence[str]) -> list[str]:
    """Native v101 orthogonal filter excluding EVA-equivalent ed (c8/C8/c7/C7), eo (co/Co), ol (oe), al (ae), q- (4-)."""
    return [
        w
        for w in words
        if w
        and ("c8" not in w)
        and ("C8" not in w)
        and ("c7" not in w)
        and ("C7" not in w)
        and ("co" not in w)
        and ("Co" not in w)
        and ("oe" not in w)
        and ("ae" not in w)
        and (not w.startswith("4"))
    ]


def _folio_num(folio: str) -> int:
    m = re.match(r"^f(\d+)", str(folio).replace("leaf_", ""))
    return int(m.group(1)) if m else -1


def _build_page_feature_table(
    zl_data: dict[str, Any],
    v101_data: dict[str, Any],
    rz_df: pl.DataFrame,
    *,
    running_text_only: bool = True,
    min_tokens: int = 15,
) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Build ZL3b-n and v101 page-level feature tables joined 1:1 with rz_dialect_table.csv."""
    zl_toks = [
        t for t in zl_data["tokens"]
        if (t["is_running_text"] if running_text_only else True) and not t["has_illegible"] and t["token"]
    ]
    v1_toks = [
        t for t in v101_data["tokens"]
        if (t["is_running_text"] if running_text_only else True) and not t["has_illegible"] and t["token"]
    ]

    # Fit shared universal 10-State Slot-FSA once on clean ZL tokens (and separate FSA on strict orth tokens)
    all_zl_words = [str(t["token"]) for t in zl_toks]
    fsa_full = TenStateSlotFSA(alpha=0.5, em_iters=10).fit(all_zl_words)
    orth_zl_words = filter_strict_orthogonal_eva(all_zl_words)
    fsa_orth = TenStateSlotFSA(alpha=0.5, em_iters=10).fit(orth_zl_words)

    by_pg_zl: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for t in zl_toks:
        by_pg_zl[str(t["folio"])].append(t)

    by_pg_v1: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for t in v1_toks:
        by_pg_v1[str(t["folio"])].append(t)

    rz_cols = [
        "folio", "quire_bifolio_id", "rz_page", "rz_page_lang", "rz_page_dialect",
        "rz_folio", "rz_folio_lang", "rz_folio_dialect", "rz_bifolio",
    ]

    def _safe_float(v: float) -> float | None:
        return float(v) if math.isfinite(v) else None

    zl_rows: list[dict[str, Any]] = []
    for fol, toks in sorted(by_pg_zl.items()):
        words = [str(t["token"]) for t in toks]
        if len(words) < min_tokens:
            continue
        ed_d = compute_ed_ratio(words, alphabet="eva")
        eo_rate = sum(1 for w in words if "eo" in w) / len(words)
        q_init = sum(1 for w in words if w.startswith("q")) / len(words)
        arc_full = fsa_full.dialect_arc_weights(words)

        ow = filter_strict_orthogonal_eva(words)
        n_ow = len(ow)
        if n_ow >= 5:
            orth_chsh = sum(1 for w in ow if w.startswith(("ch", "sh"))) / n_ow
            orth_in = sum(1 for w in ow if w.endswith("in")) / n_ow
            orth_len = float(np.mean([len(w) for w in ow]))
            orth_voa = float(fsa_orth.dialect_arc_weights(ow)["voa_to_bridge_pct"])
        else:
            orth_chsh = orth_in = orth_len = orth_voa = float("nan")

        zl_rows.append({
            "folio": fol,
            "folio_num": _folio_num(fol),
            "physical_leaf_id": physical_leaf_id(fol),
            "quire": str(toks[0]["quire"] or ""),
            "hand": str(toks[0]["hand"]),
            "currier": str(toks[0]["currier"]),
            "n_tokens": len(words),
            "n_orth_tokens": n_ow,
            "c_ed": int(ed_d["c_ed"]),
            "c_al": int(ed_d["c_al"]),
            "ed_ratio": _safe_float(ed_d["ed_ratio"]),
            "eo_rate": float(eo_rate),
            "q_init_rate": float(q_init),
            "fsa_ve_to_dy_pct": _safe_float(arc_full["ve_to_coda_dy_pct"]),
            "fsa_voa_to_bridge_full_pct": _safe_float(arc_full["voa_to_bridge_pct"]),
            "orth_chsh_prefix": _safe_float(orth_chsh),
            "orth_in_suffix": _safe_float(orth_in),
            "orth_mean_len": _safe_float(orth_len),
            "orth_voa_to_bridge_pct": _safe_float(orth_voa),
        })

    v1_rows: list[dict[str, Any]] = []
    for fol, toks in sorted(by_pg_v1.items()):
        words = [str(t["token"]) for t in toks]
        if len(words) < min_tokens:
            continue
        ed_v = compute_ed_ratio(words, alphabet="v101")
        co_rate = sum(1 for w in words if ("co" in w or "Co" in w)) / len(words)
        g4_init = sum(1 for w in words if w.startswith("4")) / len(words)
        gws = [tokenize_glyphs(w, "v101") for w in words]
        ca = sum(gw.count("a") for gw in gws)
        cc = sum(gw.count("c") + gw.count("C") for gw in gws)
        c_over_ac = cc / (ca + cc) if (ca + cc) > 0 else float("nan")
        y9_end = sum(1 for gw in gws if gw and gw[-1] == "9") / len(words)

        ow = filter_strict_orthogonal_v101(words)
        n_ow = len(ow)
        if n_ow >= 5:
            ow_g = [tokenize_glyphs(w, "v101") for w in ow]
            orth_12 = sum(1 for gw in ow_g if gw and gw[0] in {"1", "2"}) / n_ow
            orth_mn = sum(1 for gw in ow_g if gw and gw[-1] in {"m", "n", "N"}) / n_ow
            orth_len = float(np.mean([len(gw) for gw in ow_g]))
        else:
            orth_12 = orth_mn = orth_len = float("nan")

        v1_rows.append({
            "folio": fol,
            "folio_num": _folio_num(fol),
            "physical_leaf_id": physical_leaf_id(fol),
            "quire": str(toks[0]["quire"] or ""),
            "hand": str(toks[0]["hand"]),
            "currier": str(toks[0]["currier"]),
            "n_tokens": len(words),
            "n_orth_tokens": n_ow,
            "ed_ratio_v101": _safe_float(ed_v["ed_ratio"]),
            "co_rate_v101": float(co_rate),
            "g4_init_rate_v101": float(g4_init),
            "c_over_ac_v101": _safe_float(c_over_ac),
            "y9_end_rate_v101": float(y9_end),
            "orth_12_prefix_v101": _safe_float(orth_12),
            "orth_mn_suffix_v101": _safe_float(orth_mn),
            "orth_mean_len_v101": _safe_float(orth_len),
        })

    zl_df = pl.DataFrame(zl_rows).join(rz_df.select(rz_cols), on="folio", how="inner", validate="1:1")
    v1_df = pl.DataFrame(v1_rows).join(rz_df.select(rz_cols), on="folio", how="inner", validate="1:1")
    return zl_df, v1_df


# ---------------------------------------------------------------------------
# Part 1: Fair 1-Page-vs-1-Page LOPO + Alternate Binding / Singulion Perturbations
# ---------------------------------------------------------------------------
def nested_anova_icc(records: Sequence[dict[str, Any]], target_col: str, bif_key: str = "quire_bifolio_id") -> dict[str, float]:
    """Exact unbalanced nested ANOVA variance components (Bifolio / Leaf|Bifolio / Page|Leaf)."""
    df = pd.DataFrame([
        {
            "bif": str(r[bif_key]),
            "leaf": str(r["physical_leaf_id"]),
            "y": float(r[target_col]),
        }
        for r in records
    ])
    if len(df) < 6 or df["bif"].nunique() < 2:
        return {"icc_bif": float("nan"), "icc_leaf_inc": float("nan"), "icc_page": float("nan"), "n_pages": len(df)}
    y = df["y"].to_numpy(dtype=np.float64)
    n_tot = len(y)
    grand = float(np.mean(y))
    b_means = df.groupby("bif")["y"].transform("mean").to_numpy(dtype=np.float64)
    l_means = df.groupby("leaf")["y"].transform("mean").to_numpy(dtype=np.float64)
    n_b = int(df["bif"].nunique())
    n_l = int(df["leaf"].nunique())
    ss_b = float(np.sum((b_means - grand) ** 2))
    ss_l = float(np.sum((l_means - b_means) ** 2))
    ss_p = float(np.sum((y - l_means) ** 2))
    ss_t = float(np.sum((y - grand) ** 2))
    assert abs(ss_t - (ss_b + ss_l + ss_p)) < 1e-6 * max(1.0, ss_t)
    df_b = max(1, n_b - 1)
    df_l = max(1, n_l - n_b)
    df_p = max(1, n_tot - n_l)
    ms_b, ms_l, ms_p = ss_b / df_b, ss_l / df_l, ss_p / df_p
    n_per_l = df.groupby("leaf").size().to_numpy(dtype=np.float64)
    n_per_b = df.groupby("bif").size().to_numpy(dtype=np.float64)
    # Sokal & Rohlf exact unbalanced coefficients for 2-level nested ANOVA
    sum_l_sq_over_b = float(df.groupby(["bif", "leaf"]).size().groupby(level=0).apply(lambda s: np.sum(s.to_numpy(dtype=np.float64) ** 2) / np.sum(s.to_numpy(dtype=np.float64))).sum())
    n0_l = (n_tot - sum_l_sq_over_b) / df_l if n_l > n_b else 2.0
    n0_l_prime = (sum_l_sq_over_b - float(np.sum(n_per_l ** 2)) / n_tot) / df_b if n_b > 1 else 2.0
    n0_b = (n_tot - float(np.sum(n_per_b ** 2)) / n_tot) / df_b if n_b > 1 else 4.0
    v_p = max(0.0, ms_p)
    v_l = max(0.0, (ms_l - ms_p) / max(1e-6, n0_l)) if n_l > n_b else 0.0
    v_b = max(0.0, (ms_b - ms_p - n0_l_prime * v_l) / max(1e-6, n0_b))
    v_sum = max(1e-12, v_b + v_l + v_p)
    return {
        "n_pages": n_tot,
        "n_leaves": n_l,
        "n_bifolios": n_b,
        "icc_bif": float(v_b / v_sum),
        "icc_leaf_inc": float(v_l / v_sum),
        "icc_page": float(v_p / v_sum),
    }


def fair_1v1_lopo_eval(
    records: Sequence[dict[str, Any]],
    target_col: str,
    *,
    bif_key: str = "quire_bifolio_id",
    seeds: Sequence[int] = E4_SEEDS_50,
    n_perms: int = E4_N_PERMS,
    require_adjacent_nonconj: bool = False,
) -> dict[str, Any]:
    """Strictly fair 1-page-vs-1-page LOPO predictor averaged across 50 seeds + exact analytical expected MSE.

    For every page i in the exact common set having all required neighbor pools, draws EXACTLY 1
    deterministic random neighbor page from each pool (same-leaf opposite side, same-bifolio
    conjugate leaf, other-bifolio same-quire, optional adjacent non-conjugate leaf, same-hand).
    Also checks exact expected 1-page MSE = mean_j (y_i - y_j)^2 to verify Monte Carlo convergence.
    """
    n_all = len(records)
    pools: list[dict[str, Any]] = []
    for i, r in enumerate(records):
        yi = float(r[target_col])
        same_leaf = [float(o[target_col]) for j, o in enumerate(records) if j != i and o["physical_leaf_id"] == r["physical_leaf_id"]]
        conj_bif = [float(o[target_col]) for j, o in enumerate(records) if o[bif_key] == r[bif_key] and o["physical_leaf_id"] != r["physical_leaf_id"]]
        other_q = [float(o[target_col]) for j, o in enumerate(records) if o["quire"] == r["quire"] and o[bif_key] != r[bif_key]]
        adj_nc = [
            float(o[target_col]) for j, o in enumerate(records)
            if o["quire"] == r["quire"]
            and o[bif_key] != r[bif_key]
            and abs(int(o["folio_num"]) - int(r["folio_num"])) == 1
        ]
        same_h = [float(o[target_col]) for j, o in enumerate(records) if o["hand"] == r["hand"] and o["physical_leaf_id"] != r["physical_leaf_id"]]
        if not (same_leaf and conj_bif and other_q and same_h):
            continue
        if require_adjacent_nonconj and not adj_nc:
            continue
        pools.append({
            "folio": r["folio"],
            "leaf": r["physical_leaf_id"],
            "bif": r[bif_key],
            "y": yi,
            "same_leaf": np.asarray(same_leaf, dtype=np.float64),
            "conj_1pg": np.asarray(conj_bif, dtype=np.float64),
            "other_q_1pg": np.asarray(other_q, dtype=np.float64),
            "adj_nc_1pg": np.asarray(adj_nc, dtype=np.float64) if adj_nc else None,
            "same_h_1pg": np.asarray(same_h, dtype=np.float64),
        })

    if len(pools) < 6:
        return {"n_common_pages": len(pools), "status": "insufficient_pages"}

    y = np.array([p["y"] for p in pools], dtype=np.float64)
    ss_tot = float(np.sum((y - np.mean(y)) ** 2))
    m_names = ["same_leaf", "conj_1pg", "other_q_1pg", "same_h_1pg"]
    if require_adjacent_nonconj:
        m_names.append("adj_nc_1pg")

    # Also compute asymmetric E3 2-page-mean conjugate baseline for direct before/after comparison
    p_conj_mean = np.array([float(np.mean(p["conj_1pg"])) for p in pools], dtype=np.float64)
    r2_conj_asym = float(1.0 - np.sum((y - p_conj_mean) ** 2) / max(1e-12, ss_tot))

    n_s = len(seeds)
    n_c = len(pools)
    se_mat: dict[str, np.ndarray] = {m: np.empty((n_s, n_c), dtype=np.float64) for m in m_names}
    r2_mat: dict[str, np.ndarray] = {m: np.empty(n_s, dtype=np.float64) for m in m_names}
    r_mat: dict[str, np.ndarray] = {m: np.empty(n_s, dtype=np.float64) for m in m_names}
    for si, s in enumerate(seeds):
        rng = np.random.default_rng(s + 17_000)
        for m in m_names:
            preds = np.array([p[m][int(rng.integers(0, len(p[m])))] for p in pools], dtype=np.float64)
            se = (y - preds) ** 2
            se_mat[m][si] = se
            r2_mat[m][si] = 1.0 - float(np.sum(se)) / max(1e-12, ss_tot)
            r_mat[m][si] = float(pearsonr(y, preds).statistic) if np.std(preds) > 1e-12 else 0.0

    # Exact analytical expected 1-page MSE: E[(y_i - Y_j)^2] = mean_j (y_i - y_j)^2
    models_out: dict[str, dict[str, float]] = {}
    exact_se: dict[str, np.ndarray] = {}
    for m in m_names:
        ese = np.array([float(np.mean((p["y"] - p[m]) ** 2)) for p in pools], dtype=np.float64)
        exact_se[m] = ese
        models_out[m] = {
            "r2_mean_50s": float(np.mean(r2_mat[m])),
            "r2_sd_50s": float(np.std(r2_mat[m], ddof=1)) if n_s > 1 else 0.0,
            "mse_mean_50s": float(np.mean(se_mat[m])),
            "mse_exact_expected": float(np.mean(ese)),
            "r2_exact_expected": float(1.0 - np.sum(ese) / max(1e-12, ss_tot)),
            "pearson_r_mean_50s": float(np.mean(r_mat[m])),
            "pearson_r_sd_50s": float(np.std(r_mat[m], ddof=1)) if n_s > 1 else 0.0,
            "mc_vs_exact_r2_diff": float(abs(np.mean(r2_mat[m]) - (1.0 - np.sum(ese) / max(1e-12, ss_tot)))),
        }

    # Paired cluster sign-flip permutation on exact expected 1-page SE differences (both leaf and bifolio clusters!)
    def _paired_cluster_perm(m1: str, m2: str, cluster_key: str, s_off: int) -> dict[str, Any]:
        # positive delta => m1 has LOWER expected MSE (better than m2)
        by_c: dict[str, list[float]] = defaultdict(list)
        for idx_p, p in enumerate(pools):
            by_c[str(p[cluster_key])].append(float(exact_se[m2][idx_p] - exact_se[m1][idx_p]))
        diffs = np.array([float(np.mean(v)) for v in by_c.values()], dtype=np.float64)
        obs = float(np.mean(diffs))
        rng = np.random.default_rng(int(seeds[0]) + s_off)
        ge = 0
        for _ in range(n_perms):
            signs = rng.choice([-1.0, 1.0], size=len(diffs))
            if abs(float(np.mean(signs * diffs))) >= abs(obs) - 1e-12:
                ge += 1
        pv, ps = perm_p_bound(ge, n_perms)
        # Also one-sided m1 > m2 (positive gain)
        ge_1s = sum(1 for _ in range(n_perms) if float(np.mean(rng.choice([-1.0, 1.0], size=len(diffs)) * diffs)) >= obs - 1e-12)
        pv1, ps1 = perm_p_bound(ge_1s, n_perms)
        return {
            "cluster_unit": cluster_key,
            "n_clusters": int(len(diffs)),
            "mse_gain_m1_over_m2": obs,
            "r2_gain_m1_over_m2": float(models_out[m1]["r2_exact_expected"] - models_out[m2]["r2_exact_expected"]),
            "perm_p_twosided": pv,
            "perm_p_twosided_str": ps,
            "perm_p_onesided_m1_better": pv1,
            "perm_p_onesided_str": ps1,
        }

    pairs_out = {
        "same_leaf_vs_conj_1pg_leaf_clus": _paired_cluster_perm("same_leaf", "conj_1pg", "leaf", 501),
        "same_leaf_vs_conj_1pg_bif_clus": _paired_cluster_perm("same_leaf", "conj_1pg", "bif", 502),
        "conj_1pg_vs_other_q_1pg_bif_clus": _paired_cluster_perm("conj_1pg", "other_q_1pg", "bif", 503),
        "conj_1pg_vs_same_h_1pg_bif_clus": _paired_cluster_perm("conj_1pg", "same_h_1pg", "bif", 504),
    }
    if require_adjacent_nonconj:
        pairs_out["conj_1pg_vs_adj_nc_1pg_bif_clus"] = _paired_cluster_perm("conj_1pg", "adj_nc_1pg", "bif", 505)

    return {
        "status": "ok",
        "n_common_pages": n_c,
        "n_common_leaves": len({p["leaf"] for p in pools}),
        "n_common_bifolios": len({p["bif"] for p in pools}),
        "asym_e3_conj_mean_r2": r2_conj_asym,
        "models": models_out,
        "paired_tests": pairs_out,
        "nested_icc": nested_anova_icc(records, target_col, bif_key=bif_key),
    }


def run_alternate_binding_sensitivity(
    records: Sequence[dict[str, Any]],
    target_col: str,
    *,
    seed: int = 42,
    n_perms: int = E4_N_PERMS,
) -> dict[str, Any]:
    """Separate true physical bifolio conjugacy from adjacent-folio proximity & singulion errors."""
    # Map each bifolio to its distinct physical leaves and folio-number gap
    bif_leaves: dict[str, list[str]] = defaultdict(list)
    leaf_fnum: dict[str, int] = {}
    leaf_quire: dict[str, str] = {}
    leaf_hand: dict[str, str] = {}
    for r in records:
        lf = str(r["physical_leaf_id"])
        bf = str(r["quire_bifolio_id"])
        if lf not in bif_leaves[bf]:
            bif_leaves[bf].append(lf)
        leaf_fnum[lf] = int(r["folio_num"])
        leaf_quire[lf] = str(r["quire"])
        leaf_hand[lf] = str(r["hand"])

    centerfold_bifs = {
        bf for bf, lfs in bif_leaves.items()
        if len(lfs) == 2 and abs(leaf_fnum[lfs[0]] - leaf_fnum[lfs[1]]) == 1
    }
    singulion_bifs = {bf for bf, lfs in bif_leaves.items() if len(lfs) == 1}

    # 1. Exclude centerfolds (conjugate leaf distance >= 3)
    no_cf = [r for r in records if r["quire_bifolio_id"] not in centerfold_bifs]
    res_no_cf = fair_1v1_lopo_eval(no_cf, target_col, require_adjacent_nonconj=True)

    # 2. Exclude singulions & foldout/disrupted quires (H=Q8, I=Q9, J=Q10, K=Q11, L=Q12)
    clean_q = [r for r in records if r["quire_bifolio_id"] not in singulion_bifs and r["quire"] not in {"H", "I", "J", "K", "L"}]
    res_clean_q = fair_1v1_lopo_eval(clean_q, target_col)

    # 3. Adjacent-pair alternate binding (L1-L2, L3-L4, ... within each quire)
    by_q_leaves: dict[str, list[str]] = defaultdict(list)
    for lf in sorted(leaf_quire.keys(), key=lambda x: leaf_fnum[x]):
        by_q_leaves[leaf_quire[lf]].append(lf)
    adj_map: dict[str, str] = {}
    for q, lfs in by_q_leaves.items():
        for k in range(0, len(lfs), 2):
            bid = f"ADJ_{q}_{k // 2 + 1}"
            adj_map[lfs[k]] = bid
            if k + 1 < len(lfs):
                adj_map[lfs[k + 1]] = bid
    adj_recs = [{**r, "alt_bif": adj_map[r["physical_leaf_id"]]} for r in records]
    res_adj_bind = fair_1v1_lopo_eval(adj_recs, target_col, bif_key="alt_bif")

    # 4. Exact expected 1-page conjugate MSE for fast 1,000-perm random leaf re-pairing within quire (and within quire+hand)
    def _mean_conj_r2(leaf_to_bif: dict[str, str], sub_recs: Sequence[dict[str, Any]]) -> float:
        by_b: dict[str, list[tuple[str, float]]] = defaultdict(list)
        for r in sub_recs:
            by_b[leaf_to_bif[r["physical_leaf_id"]]].append((r["physical_leaf_id"], float(r[target_col])))
        ys, eses = [], []
        for r in sub_recs:
            yi = float(r[target_col])
            lf = r["physical_leaf_id"]
            others = [yv for olv, yv in by_b[leaf_to_bif[lf]] if olv != lf]
            if others:
                ys.append(yi)
                eses.append(float(np.mean([(yi - o) ** 2 for o in others])))
        if len(ys) < 6:
            return float("nan")
        ya = np.asarray(ys, dtype=np.float64)
        return float(1.0 - np.sum(eses) / max(1e-12, float(np.sum((ya - np.mean(ya)) ** 2))))

    true_map = {r["physical_leaf_id"]: r["quire_bifolio_id"] for r in records}
    obs_r2_all = _mean_conj_r2(true_map, records)

    # Pre-group 2-leaf bifolio leaves per quire and per (quire, hand)
    two_leaf_recs = [r for r in records if len(bif_leaves[r["quire_bifolio_id"]]) == 2]
    obs_r2_2l = _mean_conj_r2(true_map, two_leaf_recs)
    q_2l: dict[str, list[str]] = defaultdict(list)
    qh_2l: dict[tuple[str, str], list[str]] = defaultdict(list)
    for bf, lfs in bif_leaves.items():
        if len(lfs) == 2:
            q_2l[leaf_quire[lfs[0]]].extend(lfs)
            if leaf_hand[lfs[0]] == leaf_hand[lfs[1]]:
                qh_2l[(leaf_quire[lfs[0]], leaf_hand[lfs[0]])].extend(lfs)

    rng = np.random.default_rng(seed + 88_000)
    ge_q = 0
    null_q_r2 = []
    for _ in range(n_perms):
        pmap = dict(true_map)
        for q, lfs in q_2l.items():
            if len(lfs) < 4:
                continue
            sh = list(rng.permutation(lfs))
            for k in range(0, len(sh), 2):
                bid = f"PQ_{q}_{k // 2}"
                pmap[sh[k]] = bid
                pmap[sh[k + 1]] = bid
        r2p = _mean_conj_r2(pmap, two_leaf_recs)
        null_q_r2.append(r2p)
        if r2p >= obs_r2_2l - 1e-12:
            ge_q += 1
    p_rq, p_rq_s = perm_p_bound(ge_q, n_perms)

    # Within-(quire, hand) pairing permutation
    qh_leaf_set = {lf for lfs in qh_2l.values() for lf in lfs}
    qh_recs = [r for r in two_leaf_recs if r["physical_leaf_id"] in qh_leaf_set]
    obs_r2_qh = _mean_conj_r2(true_map, qh_recs)
    ge_qh = 0
    null_qh_r2 = []
    for _ in range(n_perms):
        pmap = dict(true_map)
        for (q, h), lfs in qh_2l.items():
            if len(lfs) < 4:
                continue
            sh = list(rng.permutation(lfs))
            for k in range(0, len(sh), 2):
                bid = f"PQH_{q}_{h}_{k // 2}"
                pmap[sh[k]] = bid
                pmap[sh[k + 1]] = bid
        r2p = _mean_conj_r2(pmap, qh_recs)
        null_qh_r2.append(r2p)
        if r2p >= obs_r2_qh - 1e-12:
            ge_qh += 1
    p_rqh, p_rqh_s = perm_p_bound(ge_qh, n_perms)

    # 5. Progressive singulion/re-pairing corruption (0%, 10%, 25%, 50%, 100% across 50 seeds)
    decay: dict[str, dict[str, float]] = {}
    multi_b_quires = {q: [bf for bf, lfs in bif_leaves.items() if len(lfs) == 2 and leaf_quire[lfs[0]] == q] for q in q_2l if len(q_2l[q]) >= 4}
    all_two_bifs = [bf for bfs in multi_b_quires.values() for bf in bfs]
    for frac in (0.0, 0.10, 0.25, 0.50, 1.0):
        vals = []
        for s in E4_SEEDS_50:
            rr = np.random.default_rng(s + int(frac * 1000) + 9900)
            pmap = dict(true_map)
            if frac > 0.0:
                for q, bfs in multi_b_quires.items():
                    k_drop = max(2 if (frac >= 0.5 and len(bfs) >= 2) else 0, int(round(frac * len(bfs))))
                    if k_drop < 2 and frac > 0 and len(bfs) >= 2 and rr.random() < frac * len(bfs) / 2.0:
                        k_drop = 2
                    k_drop = min(len(bfs), k_drop)
                    if k_drop >= 2:
                        chosen = list(rr.choice(bfs, size=k_drop, replace=False))
                        pool_l = [lf for bf in chosen for lf in bif_leaves[bf]]
                        sh = list(rr.permutation(pool_l))
                        for ki in range(0, len(sh), 2):
                            bid = f"CORR_{q}_{ki // 2}"
                            pmap[sh[ki]] = bid
                            pmap[sh[ki + 1]] = bid
            vals.append(_mean_conj_r2(pmap, two_leaf_recs))
        decay[f"{int(frac * 100)}pct"] = {
            "r2_mean": float(np.mean(vals)),
            "r2_sd": float(np.std(vals, ddof=1)),
        }

    return {
        "n_centerfold_bifolios_excluded": len(centerfold_bifs),
        "centerfold_bifolios": sorted(centerfold_bifs),
        "n_singulions": len(singulion_bifs),
        "singulions": sorted(singulion_bifs),
        "no_centerfold_with_adj_control": res_no_cf,
        "clean_regular_quires_no_singulion_foldout": res_clean_q,
        "adjacent_pair_alternate_binding": res_adj_bind,
        "within_quire_repair_perm": {
            "obs_conj_1pg_r2": obs_r2_2l,
            "null_mean_r2": float(np.mean(null_q_r2)),
            "null_sd_r2": float(np.std(null_q_r2, ddof=1)),
            "perm_p": p_rq,
            "perm_p_str": p_rq_s,
        },
        "within_quire_hand_repair_perm": {
            "n_pages": len(qh_recs),
            "obs_conj_1pg_r2": obs_r2_qh,
            "null_mean_r2": float(np.mean(null_qh_r2)),
            "null_sd_r2": float(np.std(null_qh_r2, ddof=1)),
            "perm_p": p_rqh,
            "perm_p_str": p_rqh_s,
        },
        "progressive_corruption_decay": decay,
    }


# ---------------------------------------------------------------------------
# Part 2: Strictly Orthogonal Within-H1 & Within-H4 RZ Replication
# ---------------------------------------------------------------------------
def _assign_h1_rz(code: str) -> str:
    c = str(code).strip().replace("*", "")
    if c.startswith("Ae"):
        return "Ae"
    if c in {"A", "A+", "A-"}:
        return c
    return "Other"


def _assign_h4_rz(code: str) -> str:
    c = str(code).strip().replace("*", "")
    if c in {"Ce-", "Ae-", "A", "C-"}:
        return c
    if c == "Ce":
        return "Ce-"  # note: collapsed sensitivity also reported alongside exact
    if c == "Ae":
        return "Ae-"
    if c == "A-":
        return "A"
    return "Other"


def _perm_kw(vals: Sequence[float], groups: Sequence[str], *, seed: int, n_perms: int = E4_N_PERMS) -> dict[str, Any]:
    va = np.asarray(vals, dtype=np.float64)
    ga = np.asarray(groups)
    uniq = sorted({g for g in ga if np.sum(ga == g) >= 2})
    keep = np.isin(ga, uniq)
    va, ga = va[keep], ga[keep]
    if len(uniq) < 2 or len(va) < 4:
        return {"H": float("nan"), "perm_p": 1.0, "perm_p_str": "p = 1.0000", "n": int(len(va)), "k_groups": len(uniq)}
    obs = float(kruskal(*[va[ga == g] for g in uniq]).statistic)
    rng = np.random.default_rng(seed)
    ge = 0
    for _ in range(n_perms):
        pg = rng.permutation(ga)
        if float(kruskal(*[va[pg == g] for g in uniq]).statistic) >= obs - 1e-12:
            ge += 1
    pv, ps = perm_p_bound(ge, n_perms)
    return {
        "H": obs,
        "perm_p": pv,
        "perm_p_str": ps,
        "n": int(len(va)),
        "k_groups": len(uniq),
        "groups": {str(g): int(np.sum(ga == g)) for g in uniq},
        "group_means": {str(g): round(float(np.mean(va[ga == g])), 4) for g in uniq},
    }


def run_strict_orthogonal_h1_and_h4(
    zl_df: pl.DataFrame,
    v1_df: pl.DataFrame,
    *,
    label: str = "running_only",
    seed: int = 42,
    n_perms: int = E4_N_PERMS,
) -> dict[str, Any]:
    """Test strictly orthogonal (no ed/eo/q-/ol/al) features in H1 (leaf-level) and H4 (page + leaf-clustered + within-leaf)."""
    orth_cols = ["orth_chsh_prefix", "orth_in_suffix", "orth_mean_len", "orth_voa_to_bridge_pct"]
    ref_cols = ["ed_ratio", "fsa_ve_to_dy_pct"]
    v1_orth_cols = ["orth_12_prefix_v101", "orth_mn_suffix_v101", "orth_mean_len_v101"]

    # --- H1 (54 physical leaves) ---
    h1 = zl_df.filter(pl.col("hand") == "H1").with_columns(
        pl.col("rz_folio").map_elements(_assign_h1_rz, return_dtype=pl.String).alias("grp_leaf"),
        pl.col("rz_page").map_elements(_assign_h1_rz, return_dtype=pl.String).alias("grp_page"),
    )
    h1_leaf = (
        h1.group_by("physical_leaf_id")
        .agg(
            pl.col("grp_leaf").first(),
            *[pl.col(c).mean() for c in orth_cols + ref_cols],
            pl.col("n_orth_tokens").sum(),
            pl.len().alias("n_pages"),
        )
        .filter(pl.col("grp_leaf").is_in(["A", "Ae", "A-"]))
        .sort("physical_leaf_id")
    )
    h1_res: dict[str, Any] = {
        "n_pages": int(h1.height),
        "n_leaves_total": int(h1["physical_leaf_id"].n_unique()),
        "n_leaves_active": int(h1_leaf.height),
        "mean_orth_tokens_per_leaf": float(h1_leaf["n_orth_tokens"].mean()),
        "orthogonal_metrics": {},
        "reference_non_orthogonal": {},
    }
    for i, c in enumerate(orth_cols + ref_cols):
        sub = h1_leaf.filter(pl.col(c).is_not_null() & pl.col(c).is_not_nan())
        kw = _perm_kw(sub[c].to_list(), sub["grp_leaf"].to_list(), seed=seed + 100 + i, n_perms=n_perms)
        # Pairwise Ae vs A leaf permutation
        va = sub.filter(pl.col("grp_leaf") == "A")[c].to_numpy()
        ve = sub.filter(pl.col("grp_leaf") == "Ae")[c].to_numpy()
        diff_ae = float(np.mean(ve) - np.mean(va)) if (len(va) and len(ve)) else float("nan")
        pooled = np.concatenate([va, ve])
        rng = np.random.default_rng(seed + 200 + i)
        ge = sum(
            1 for _ in range(n_perms)
            if abs(float(np.mean((p := rng.permutation(pooled))[len(va) :]) - np.mean(p[: len(va)]))) >= abs(diff_ae) - 1e-12
        ) if (len(va) and len(ve)) else n_perms
        p_ae, p_ae_s = perm_p_bound(ge, n_perms)
        # Page-level leaf-clustered OLS
        h1p = h1.filter(pl.col("grp_page").is_in(["A", "Ae", "A-", "A+"]) & pl.col(c).is_not_null())
        pdf = pd.DataFrame(h1p.select(["physical_leaf_id", "grp_page", c]).to_dict(as_series=False))
        fit = smf.ols(f"{c} ~ C(grp_page, Treatment(reference='A'))", data=pdf, missing="raise").fit(
            cov_type="cluster", cov_kwds={"groups": pdf["physical_leaf_id"]}
        )
        fp, fps = format_exact_p(float(fit.f_pvalue), floor_n=n_perms)
        entry = {
            "leaf_perm_kw": kw,
            "ae_minus_a_leaf": {"diff": diff_ae, "perm_p": p_ae, "perm_p_str": p_ae_s},
            "page_ols_leaf_clustered": {"n_pages": len(pdf), "r2": float(fit.rsquared), "f_p": fp, "f_p_str": fps},
        }
        if c in orth_cols:
            h1_res["orthogonal_metrics"][c] = entry
        else:
            h1_res["reference_non_orthogonal"][c] = entry

    # --- H4 (7 physical leaves / 26 pages, Ae-, Ce-, A, C-) ---
    h4 = zl_df.filter(pl.col("hand") == "H4").with_columns(
        pl.col("rz_page").str.replace(r"\*", "").alias("rz_page_exact"),
        pl.col("rz_page").map_elements(_assign_h4_rz, return_dtype=pl.String).alias("rz_page_4grp"),
        pl.col("rz_page_lang").alias("rz_page_base"),
    )
    h4_res: dict[str, Any] = {
        "n_pages": int(h4.height),
        "n_leaves": int(h4["physical_leaf_id"].n_unique()),
        "rz_page_exact_counts": dict(Counter(h4["rz_page_exact"].to_list())),
        "rz_page_4grp_counts": dict(Counter(h4["rz_page_4grp"].to_list())),
        "rz_folio_counts": dict(Counter(h4.group_by("physical_leaf_id").agg(pl.col("rz_folio").first())["rz_folio"].to_list())),
        "orthogonal_metrics": {},
        "reference_non_orthogonal": {},
        "note_small_leaf_n": "H4 has only 7 physical leaves (f67..f73); page-level KW ignores within-leaf clustering, so leaf-clustered OLS, within-leaf fixed-effect F-test, and within-leaf paired A-vs-C checks are reported alongside.",
    }
    for i, c in enumerate(orth_cols + ref_cols):
        sub_4 = h4.filter(pl.col("rz_page_exact").is_in(["Ae-", "Ce-", "A", "C-"]) & pl.col(c).is_not_null())
        kw_exact4 = _perm_kw(sub_4[c].to_list(), sub_4["rz_page_exact"].to_list(), seed=seed + 300 + i, n_perms=n_perms)
        sub_grp = h4.filter(pl.col("rz_page_4grp").is_in(["Ae-", "Ce-", "A", "C-"]) & pl.col(c).is_not_null())
        kw_grp4 = _perm_kw(sub_grp[c].to_list(), sub_grp["rz_page_4grp"].to_list(), seed=seed + 350 + i, n_perms=n_perms)

        # Within-leaf fixed-effect OLS (controls 100% for physical leaf across f67, f68, f70, f72!)
        pdf_g = pd.DataFrame(sub_grp.select(["physical_leaf_id", "rz_page_4grp", "rz_page_base", c]).to_dict(as_series=False))
        fe_info: dict[str, Any] = {}
        try:
            fit_fe = smf.ols(f"{c} ~ C(rz_page_4grp) + C(physical_leaf_id)", data=pdf_g, missing="raise").fit()
            fit_l = smf.ols(f"{c} ~ C(physical_leaf_id)", data=pdf_g, missing="raise").fit()
            f_val, f_p_raw, df_diff = fit_fe.compare_f_test(fit_l)
            fp, fps = format_exact_p(float(f_p_raw), floor_n=n_perms)
            fe_info = {
                "n_pages": len(pdf_g),
                "r2_leaf_only": float(fit_l.rsquared),
                "r2_leaf_plus_rz": float(fit_fe.rsquared),
                "delta_r2": float(fit_fe.rsquared - fit_l.rsquared),
                "nested_f": float(f_val),
                "nested_f_p": fp,
                "nested_f_p_str": fps,
                "df_diff": float(df_diff),
            }
        except Exception as exc:  # noqa: BLE001
            fe_info = {"error": str(exc)}

        # Within-leaf permutation of RZ labels strictly inside each physical leaf (exact control for leaf!)
        rng_wl = np.random.default_rng(seed + 420 + i)
        obs_h_g = kw_grp4["H"]
        if math.isfinite(obs_h_g):
            by_l_idx = [np.nonzero((pdf_g["physical_leaf_id"] == lf).to_numpy())[0] for lf in sorted(pdf_g["physical_leaf_id"].unique())]
            y_g = pdf_g[c].to_numpy(dtype=np.float64)
            g_arr = pdf_g["rz_page_4grp"].to_numpy()
            uniq_g = sorted(set(g_arr))
            ge_wl = 0
            for _ in range(n_perms):
                gp = g_arr.copy()
                for idxs in by_l_idx:
                    if len(idxs) > 1:
                        gp[idxs] = rng_wl.permutation(gp[idxs])
                grps_v = [y_g[gp == g] for g in uniq_g if np.any(gp == g)]
                if len(grps_v) >= 2 and float(kruskal(*grps_v).statistic) >= obs_h_g - 1e-12:
                    ge_wl += 1
            p_wl, p_wl_s = perm_p_bound(ge_wl, n_perms)
        else:
            p_wl, p_wl_s = 1.0, "p = 1.0000"

        entry = {
            "page_perm_kw_exact_4": kw_exact4,
            "page_perm_kw_collapsed_4": kw_grp4,
            "within_leaf_perm_kw_p": p_wl,
            "within_leaf_perm_kw_p_str": p_wl_s,
            "within_leaf_fe_ols": fe_info,
        }
        if c in orth_cols:
            h4_res["orthogonal_metrics"][c] = entry
        else:
            h4_res["reference_non_orthogonal"][c] = entry

    # v101 quick H1 & H4 orthogonal cross-check
    v1_h1 = v1_df.filter(pl.col("hand") == "H1").with_columns(
        pl.col("rz_folio").map_elements(_assign_h1_rz, return_dtype=pl.String).alias("grp_leaf")
    ).group_by("physical_leaf_id").agg(
        pl.col("grp_leaf").first(), *[pl.col(c).mean() for c in v1_orth_cols + ["ed_ratio_v101"]]
    ).filter(pl.col("grp_leaf").is_in(["A", "Ae", "A-"]))
    v1_h4 = v1_df.filter(pl.col("hand") == "H4").with_columns(
        pl.col("rz_page").map_elements(_assign_h4_rz, return_dtype=pl.String).alias("grp_page")
    ).filter(pl.col("grp_page").is_in(["Ae-", "Ce-", "A", "C-"]))

    v1_check = {"H1_leaf": {}, "H4_page": {}}
    for i, c in enumerate(v1_orth_cols + ["ed_ratio_v101"]):
        s1 = v1_h1.filter(pl.col(c).is_not_null())
        v1_check["H1_leaf"][c] = _perm_kw(s1[c].to_list(), s1["grp_leaf"].to_list(), seed=seed + 500 + i, n_perms=n_perms)
        s4 = v1_h4.filter(pl.col(c).is_not_null())
        v1_check["H4_page"][c] = _perm_kw(s4[c].to_list(), s4["grp_page"].to_list(), seed=seed + 550 + i, n_perms=n_perms)

    return {"slice": label, "H1": h1_res, "H4": h4_res, "v101_cross_check": v1_check}


# ---------------------------------------------------------------------------
# Part 3: Published Zandbergen Zodiac Re-Evaluation & Decisive f72r1 Test
# ---------------------------------------------------------------------------
def _parse_f72r1_ring_line_ids(zl_raw_path: Path = ZL_RAW_PATH) -> dict[str, str]:
    """Parse exact inner/outer ring assignment for f72r1 @Lz line IDs directly from ZL3b-n comments."""
    mapping: dict[str, str] = {}
    cur_ring = ""
    in_f72r1 = False
    for raw in zl_raw_path.read_text(encoding="utf-8", errors="replace").splitlines():
        ln = raw.strip()
        if ln.startswith("<f72r1>"):
            in_f72r1 = True
            continue
        if in_f72r1 and re.match(r"^<f\d+[rv]\d*>", ln):
            break
        if not in_f72r1:
            continue
        low = ln.lower()
        if low.startswith("#") and "nymph labels" in low and "outer ring" in low:
            cur_ring = "outer_no_tubs"
        elif low.startswith("#") and "nymph labels" in low and "inner ring" in low:
            cur_ring = "inner_tubs"
        m = re.match(r"^<f72r1\.(\d+),[@&+]Lz>", ln)
        if m and cur_ring:
            mapping[m.group(1)] = cur_ring
    assert sum(1 for v in mapping.values() if v == "outer_no_tubs") == 10
    assert sum(1 for v in mapping.values() if v == "inner_tubs") == 5
    return mapping


def _morph_counts_and_rates(words: Sequence[str], *, alphabet: str) -> dict[str, Any]:
    if not words:
        return {"n": 0, "c_ot": 0, "c_ok": 0, "c_a": 0, "c_e": 0, "c_ed": 0, "c_al": 0, "ot_over_otok": float("nan"), "ot_rate": float("nan"), "a_over_ae": float("nan"), "ed_ratio": float("nan"), "mean_len": float("nan")}
    ed = compute_ed_ratio(words, alphabet=alphabet)
    if alphabet == "eva":
        c_ot = sum(1 for w in words if w.startswith("ot"))
        c_ok = sum(1 for w in words if w.startswith("ok"))
        c_a = sum(w.count("a") for w in words)
        c_e = sum(w.count("e") for w in words)
        mlen = float(np.mean([len(w) for w in words]))
    else:
        gws = [tokenize_glyphs(w, "v101") for w in words]
        c_ot = sum(1 for w in words if w.startswith("ok"))  # EVA ot- -> v101 ok-
        c_ok = sum(1 for w in words if w.startswith(("oh", "oW")))  # EVA ok- -> v101 oh- (and ligature oW-)
        c_a = sum(gw.count("a") for gw in gws)
        c_e = sum(gw.count("c") + gw.count("C") for gw in gws)
        mlen = float(np.mean([len(gw) for gw in gws]))
    return {
        "n": len(words),
        "c_ot": int(c_ot),
        "c_ok": int(c_ok),
        "c_a": int(c_a),
        "c_e": int(c_e),
        "c_ed": int(ed["c_ed"]),
        "c_al": int(ed["c_al"]),
        "ot_over_otok": float(c_ot / (c_ot + c_ok)) if (c_ot + c_ok) > 0 else float("nan"),
        "ot_rate": float(c_ot / len(words)),
        "a_over_ae": float(c_a / (c_a + c_e)) if (c_a + c_e) > 0 else float("nan"),
        "ed_ratio": float(ed["ed_ratio"]),
        "mean_len": mlen,
    }


def run_f72r1_within_page_test(zl_data: dict[str, Any], v1_data: dict[str, Any]) -> dict[str, Any]:
    """Decisive within-page f72r1 test: inner ring (tubs, 5 nymphs) vs outer ring (no tubs, 10 nymphs)."""
    ring_map = _parse_f72r1_ring_line_ids()
    out: dict[str, Any] = {
        "ring_line_id_map": ring_map,
        "exact_nymph_combinations": math.comb(15, 5),
        "min_achievable_exact_p_twosided": 2.0 / math.comb(15, 5),
    }

    for alpha_name, canon, alpha in (("ZL3b", zl_data, "eva"), ("v101", v1_data, "v101")):
        by_lid: dict[str, list[str]] = defaultdict(list)
        cc_by_lid: dict[str, list[str]] = defaultdict(list)
        for t in canon["tokens"]:
            if str(t["folio"]) != "f72r1" or t["has_illegible"] or not t["token"]:
                continue
            lid = str(t["line_id"])
            if str(t["locus_type"]) == "Lz" and lid in ring_map:
                by_lid[lid].append(str(t["token"]))
            elif str(t["locus_type"]) == "Cc":
                cc_by_lid[lid].append(str(t["token"]))

        inner_lids = sorted([k for k, v in ring_map.items() if v == "inner_tubs"], key=int)
        outer_lids = sorted([k for k, v in ring_map.items() if v == "outer_no_tubs"], key=int)
        inner_words = [w for lid in inner_lids for w in by_lid.get(lid, [])]
        outer_words = [w for lid in outer_lids for w in by_lid.get(lid, [])]
        r_in = _morph_counts_and_rates(inner_words, alphabet=alpha)
        r_out = _morph_counts_and_rates(outer_words, alphabet=alpha)

        # Exact Fisher's exact tests on counts (ot vs ok, ot vs non-ot, a vs e, ed vs al)
        def _fisher(a1: int, b1: int, a2: int, b2: int) -> dict[str, Any]:
            if (a1 + b1) == 0 or (a2 + b2) == 0 or (a1 + a2) == 0 or (b1 + b2) == 0:
                return {"table": [[a1, b1], [a2, b2]], "p_twosided": 1.0, "p_onesided_in_gt_out": 1.0, "p_str": "p = 1.0000"}
            r2 = fisher_exact([[a1, b1], [a2, b2]], alternative="two-sided")
            r1 = fisher_exact([[a1, b1], [a2, b2]], alternative="greater")
            pv2, ps2 = format_exact_p(float(r2.pvalue), floor_n=10000)
            return {
                "table": [[a1, b1], [a2, b2]],
                "odds_ratio": float(r2.statistic) if math.isfinite(float(r2.statistic)) else None,
                "p_twosided": pv2,
                "p_onesided_in_gt_out": float(r1.pvalue),
                "p_str": ps2,
            }

        # Exact nymph-locus-level permutation test over ALL C(15, 5) = 3,003 subsets!
        all_lids = inner_lids + outer_lids
        nymph_rates = [_morph_counts_and_rates(by_lid.get(lid, []), alphabet=alpha) for lid in all_lids]
        n_in_l = len(inner_lids)
        combos = list(itertools.combinations(range(len(all_lids)), n_in_l))
        nymph_perm: dict[str, Any] = {}
        for mk in ("ot_rate", "a_over_ae", "mean_len"):
            vals = [nr[mk] for nr in nymph_rates]
            obs_in = [vals[i] for i in range(n_in_l) if math.isfinite(vals[i])]
            obs_out = [vals[i] for i in range(n_in_l, len(all_lids)) if math.isfinite(vals[i])]
            if not obs_in or not obs_out:
                nymph_perm[mk] = {"diff": float("nan"), "exact_p_twosided": 1.0, "exact_p_str": "p = 1.0000"}
                continue
            obs_d = float(np.mean(obs_in) - np.mean(obs_out))
            ge2 = 0
            ge1 = 0
            valid_c = 0
            for comb in combos:
                cset = set(comb)
                vi = [vals[i] for i in comb if math.isfinite(vals[i])]
                vo = [vals[i] for i in range(len(all_lids)) if i not in cset and math.isfinite(vals[i])]
                if not vi or not vo:
                    continue
                valid_c += 1
                dp = float(np.mean(vi) - np.mean(vo))
                if abs(dp) >= abs(obs_d) - 1e-12:
                    ge2 += 1
                if dp >= obs_d - 1e-12:
                    ge1 += 1
            p2 = ge2 / max(1, valid_c)
            p1 = ge1 / max(1, valid_c)
            nymph_perm[mk] = {
                "mean_inner_tubs": float(np.mean(obs_in)),
                "mean_outer_no_tubs": float(np.mean(obs_out)),
                "diff_inner_minus_outer": obs_d,
                "ge_twosided": ge2,
                "n_combos": valid_c,
                "exact_p_twosided": p2,
                "exact_p_onesided_in_gt_out": p1,
                "exact_p_str": f"p = {p2:.4f} (exact {ge2}/{valid_c} nymph combos)",
            }

        # Descriptive @Cc rings (line 1 outer, 12 middle, 18 inner)
        cc_desc = {
            lid: _morph_counts_and_rates(cc_by_lid.get(lid, []), alphabet=alpha)
            for lid in sorted(cc_by_lid.keys(), key=int)
        }

        out[alpha_name] = {
            "inner_tubs_tokens": inner_words,
            "outer_no_tubs_tokens": outer_words,
            "inner_tubs_rates": r_in,
            "outer_no_tubs_rates": r_out,
            "fisher_ot_vs_ok": _fisher(r_in["c_ot"], r_in["c_ok"], r_out["c_ot"], r_out["c_ok"]),
            "fisher_ot_vs_nonot": _fisher(r_in["c_ot"], r_in["n"] - r_in["c_ot"], r_out["c_ot"], r_out["n"] - r_out["c_ot"]),
            "fisher_a_vs_e": _fisher(r_in["c_a"], r_in["c_e"], r_out["c_a"], r_out["c_e"]),
            "fisher_ed_vs_al": _fisher(r_in["c_ed"], r_in["c_al"], r_out["c_ed"], r_out["c_al"]),
            "exact_nymph_perm": nymph_perm,
            "cc_rings_descriptive": cc_desc,
        }
    return out


def run_zandbergen_zodiac_reeval(
    zl_data: dict[str, Any],
    v1_data: dict[str, Any],
    *,
    zand_csv: Path = ZODIAC_ZAND_PATH,
    seed: int = 42,
    n_perms: int = E4_N_PERMS,
) -> dict[str, Any]:
    """Re-evaluate E3.1 zodiac grounding on published Zandbergen iconography with full sensitivity suite."""
    z_rows = list(csv.DictReader(zand_csv.open("r", encoding="utf-8", newline="")))
    z_by_f = {r["folio"]: r for r in z_rows}
    ring_map_72r1 = _parse_f72r1_ring_line_ids()

    def _exact_two_group_perm(v_yes: Sequence[float], v_no: Sequence[float], s_off: int) -> dict[str, Any]:
        vy = [float(x) for x in v_yes if math.isfinite(x)]
        vn = [float(x) for x in v_no if math.isfinite(x)]
        if len(vy) < 1 or len(vn) < 1:
            return {"n_yes": len(vy), "n_no": len(vn), "diff": float("nan"), "p": 1.0, "p_str": "p = 1.0000"}
        obs = float(np.mean(vy) - np.mean(vn))
        all_v = vy + vn
        ny = len(vy)
        n_tot = len(all_v)
        n_comb = math.comb(n_tot, ny)
        if n_comb <= 20000:
            ge = 0
            for c in itertools.combinations(range(n_tot), ny):
                cs = set(c)
                dp = float(np.mean([all_v[i] for i in c]) - np.mean([all_v[i] for i in range(n_tot) if i not in cs]))
                if abs(dp) >= abs(obs) - 1e-12:
                    ge += 1
            pv = ge / n_comb
            return {
                "n_yes": ny, "n_no": len(vn),
                "mean_yes": float(np.mean(vy)), "mean_no": float(np.mean(vn)),
                "diff_yes_minus_no": obs,
                "p": pv,
                "p_str": f"p = {pv:.4f} (exact {ge}/{n_comb})",
                "min_achievable_p": 2.0 / n_comb if ny != len(vn) or n_comb >= 2 else 1.0,
            }
        rng = np.random.default_rng(seed + s_off)
        arr = np.asarray(all_v, dtype=np.float64)
        ge = sum(1 for _ in range(n_perms) if abs(float(np.mean((p := rng.permutation(arr))[:ny]) - np.mean(p[ny:]))) >= abs(obs) - 1e-12)
        pv, ps = perm_p_bound(ge, n_perms)
        return {"n_yes": ny, "n_no": len(vn), "mean_yes": float(np.mean(vy)), "mean_no": float(np.mean(vn)), "diff_yes_minus_no": obs, "p": pv, "p_str": ps}

    results: dict[str, Any] = {
        "n_folios": len(z_rows),
        "discrepancies_vs_e3_blind": {r["folio"]: r["e3_discrepancy_flag"] for r in z_rows if r["e3_discrepancy_flag"] != "MATCH"},
        "by_slice": {},
    }

    for slice_name, canon, alpha, ltype in (
        ("ZL_Lz", zl_data, "eva", "Lz"),
        ("ZL_Cc_ctrl", zl_data, "eva", "Cc"),
        ("v101_Lz", v1_data, "v101", "Lz"),
        ("v101_Cc_ctrl", v1_data, "v101", "Cc"),
    ):
        by_f: dict[str, list[str]] = defaultdict(list)
        f72r1_in: list[str] = []
        f72r1_out: list[str] = []
        for t in canon["tokens"]:
            fol = str(t["folio"])
            if fol not in z_by_f or t["has_illegible"] or not t["token"] or str(t["locus_type"]) != ltype:
                continue
            w = str(t["token"])
            by_f[fol].append(w)
            if fol == "f72r1" and ltype == "Lz":
                rg = ring_map_72r1.get(str(t["line_id"]), "")
                if rg == "inner_tubs":
                    f72r1_in.append(w)
                elif rg == "outer_no_tubs":
                    f72r1_out.append(w)

        panels = []
        for r in z_rows:
            fol = r["folio"]
            rt = _morph_counts_and_rates(by_f[fol], alphabet=alpha)
            panels.append({**r, **rt})

        # Build half-sign-collapsed whole signs (n = 10: Aries = f70v1+f71r, Taurus = f71v+f72r1 [mixed])
        by_sign_words: dict[str, list[str]] = defaultdict(list)
        by_sign_tubs: dict[str, set[str]] = defaultdict(set)
        for r in z_rows:
            by_sign_words[r["half_sign_group"]].extend(by_f[r["folio"]])
            by_sign_tubs[r["half_sign_group"]].add(r["tubs"])
        sign_recs = []
        for sg, ws in sorted(by_sign_words.items()):
            tset = by_sign_tubs[sg]
            tb = "mixed" if ("mixed" in tset or len(tset) > 1) else next(iter(tset))
            sign_recs.append({"sign": sg, "tubs": tb, **_morph_counts_and_rates(ws, alphabet=alpha)})

        # Build ring-split units (n = 13) for Lz (f72r1 split into inner_tubs & outer_no_tubs)
        ring13 = [p for p in panels if p["folio"] != "f72r1"]
        if ltype == "Lz":
            ring13.append({"folio": "f72r1_inner", "tubs": "yes", **_morph_counts_and_rates(f72r1_in, alphabet=alpha)})
            ring13.append({"folio": "f72r1_outer", "tubs": "no", **_morph_counts_and_rates(f72r1_out, alphabet=alpha)})

        # Build physical-leaf-level aggregation (n = 4 leaves: leaf_f70..leaf_f73)
        # Note: leaf_f70 (2 yes), leaf_f71 (2 yes), leaf_f72 (1 yes, 1 mixed, 4 no -> no), leaf_f73 (2 no)
        leaf_recs = []
        for lf in sorted({r["physical_leaf_id"] for r in z_rows}):
            sub = [p for p in panels if p["physical_leaf_id"] == lf]
            ws = [w for p in sub for w in by_f[p["folio"]]]
            n_y = sum(1 for p in sub if p["tubs"] == "yes")
            n_n = sum(1 for p in sub if p["tubs"] == "no")
            leaf_recs.append({"leaf": lf, "tubs_maj": "yes" if n_y > n_n else "no", **_morph_counts_and_rates(ws, alphabet=alpha)})

        s_metrics: dict[str, Any] = {}
        for mk_i, mk in enumerate(("ot_over_otok", "a_over_ae", "ed_ratio")):
            strict_y = [p[mk] for p in panels if p["tubs"] == "yes"]
            strict_n = [p[mk] for p in panels if p["tubs"] == "no"]
            f72_as_y = [p[mk] for p in panels if p["tubs"] in {"yes", "mixed"}]
            f72_as_n = [p[mk] for p in panels if p["tubs"] in {"no", "mixed"}]
            f73v_mix_n = [p[mk] for p in panels if p["tubs"] == "no" and p["folio"] != "f73v"]
            excl_f72r2_n = [p[mk] for p in panels if p["tubs"] == "no" and p["folio"] != "f72r2"]
            sign_y = [s[mk] for s in sign_recs if s["tubs"] == "yes"]
            sign_n = [s[mk] for s in sign_recs if s["tubs"] == "no"]
            r13_y = [p[mk] for p in ring13 if p["tubs"] == "yes"]
            r13_n = [p[mk] for p in ring13 if p["tubs"] == "no"]
            crown_y = [p[mk] for p in panels if p["crown"] == "yes"]
            crown_n = [p[mk] for p in panels if p["crown"] == "no"]
            lf_y = [l[mk] for l in leaf_recs if l["tubs_maj"] == "yes"]
            lf_n = [l[mk] for l in leaf_recs if l["tubs_maj"] == "no"]

            # 3-class Kruskal-Wallis (yes / mixed / no)
            g_y = [x for x in strict_y if math.isfinite(x)]
            g_m = [p[mk] for p in panels if p["tubs"] == "mixed" and math.isfinite(p[mk])]
            g_n = [x for x in strict_n if math.isfinite(x)]
            if g_y and g_m and g_n:
                h3 = float(kruskal(g_y, g_m, g_n).statistic)
                all3 = np.array(g_y + g_m + g_n)
                rng3 = np.random.default_rng(seed + 7000 + mk_i)
                ge3 = 0
                for _ in range(n_perms):
                    pp = rng3.permutation(all3)
                    hp = float(kruskal(pp[: len(g_y)], pp[len(g_y) : len(g_y) + len(g_m)], pp[len(g_y) + len(g_m) :]).statistic)
                    if hp >= h3 - 1e-12:
                        ge3 += 1
                p3, p3s = perm_p_bound(ge3, n_perms)
                kw3 = {"H": h3, "mean_yes": float(np.mean(g_y)), "mean_mixed": float(np.mean(g_m)), "mean_no": float(np.mean(g_n)), "perm_p": p3, "perm_p_str": p3s}
            else:
                kw3 = {"H": float("nan"), "perm_p": 1.0, "perm_p_str": "p = 1.0000"}

            # RZ(page)-adjusted OLS on strict binary (yes vs no)
            ols_rz = {}
            sub_ols = pd.DataFrame([
                {"y": float(p[mk]), "tubs_yes": 1 if p["tubs"] == "yes" else 0, "rz_lang": str(p["rz_page"])[0]}
                for p in panels if p["tubs"] in {"yes", "no"} and math.isfinite(p[mk])
            ])
            if len(sub_ols) >= 6:
                fit = smf.ols("y ~ tubs_yes + C(rz_lang)", data=sub_ols, missing="raise").fit()
                pv_t, ps_t = format_exact_p(float(fit.pvalues["tubs_yes"]), floor_n=n_perms)
                ols_rz = {
                    "n": len(sub_ols),
                    "beta_tubs_yes": float(fit.params["tubs_yes"]),
                    "se": float(fit.bse["tubs_yes"]),
                    "p_tubs_yes": pv_t,
                    "p_str": ps_t,
                    "r2": float(fit.rsquared),
                }

            s_metrics[mk] = {
                "strict_yes5_vs_no6": _exact_two_group_perm(strict_y, strict_n, 10 + mk_i),
                "kw_3class_yes_mixed_no": kw3,
                "sens_f72r1_as_yes": _exact_two_group_perm(f72_as_y, strict_n, 20 + mk_i),
                "sens_f72r1_as_no": _exact_two_group_perm(strict_y, f72_as_n, 30 + mk_i),
                "sens_f73v_excluded_as_mixed": _exact_two_group_perm(strict_y, f73v_mix_n, 40 + mk_i),
                "sens_excl_f72r2_rzA": _exact_two_group_perm(strict_y, excl_f72r2_n, 50 + mk_i),
                "whole_sign_collapsed_n10": _exact_two_group_perm(sign_y, sign_n, 60 + mk_i),
                "ring_split_n13": _exact_two_group_perm(r13_y, r13_n, 70 + mk_i) if ltype == "Lz" else None,
                "crown_yes3_vs_no9": _exact_two_group_perm(crown_y, crown_n, 80 + mk_i),
                "exact_4leaf_ceiling": _exact_two_group_perm(lf_y, lf_n, 90 + mk_i),
                "ols_adjusted_for_rz_lang": ols_rz,
            }

        results["by_slice"][slice_name] = {
            "metrics": s_metrics,
            "panel_table": [
                {
                    "folio": p["folio"], "sign": p["sign"], "tubs": p["tubs"], "crown": p["crown"],
                    "rz_page": p["rz_page"], "n": p["n"], "ot_over_otok": p["ot_over_otok"],
                    "a_over_ae": p["a_over_ae"], "ed_ratio": p["ed_ratio"],
                }
                for p in panels
            ],
        }
    return results


# ---------------------------------------------------------------------------
# Main Runner for Track E4.1
# ---------------------------------------------------------------------------
def run_track_e4_1(
    *,
    seed: int = 42,
    n_perms: int = E4_N_PERMS,
    zl_path: Path = CANONICAL_ZL_PATH,
    v101_path: Path = CANONICAL_V101_PATH,
    rz_path: Path = RZ_TABLE_PATH,
    zand_csv: Path = ZODIAC_ZAND_PATH,
) -> tuple[dict[str, Any], str]:
    zl_data = load_canonical(zl_path)
    v1_data = load_canonical(v101_path)
    rz_df = pl.read_csv(rz_path)

    zl_run_df, v1_run_df = _build_page_feature_table(zl_data, v1_data, rz_df, running_text_only=True, min_tokens=15)
    zl_all_df, v1_all_df = _build_page_feature_table(zl_data, v1_data, rz_df, running_text_only=False, min_tokens=15)

    def _clean_recs(df: pl.DataFrame, col: str, hand: str | None = None) -> list[dict[str, Any]]:
        sub = df.filter(
            pl.col(col).is_not_null() & pl.col(col).is_not_nan()
            & (pl.col("quire_bifolio_id") != "") & (pl.col("quire") != "")
        )
        if hand is not None:
            sub = sub.filter(pl.col("hand") == hand)
        return sub.select(["folio", "folio_num", "physical_leaf_id", "quire_bifolio_id", "quire", "hand", col]).to_dicts()

    zl_feats = ["ed_ratio", "fsa_ve_to_dy_pct", "eo_rate", "q_init_rate", "orth_chsh_prefix", "orth_in_suffix", "orth_mean_len", "orth_voa_to_bridge_pct"]
    v1_feats = ["ed_ratio_v101", "co_rate_v101", "g4_init_rate_v101", "c_over_ac_v101", "orth_12_prefix_v101", "orth_mn_suffix_v101", "orth_mean_len_v101"]

    lopo_zl = {f: fair_1v1_lopo_eval(_clean_recs(zl_run_df, f), f, n_perms=n_perms) for f in zl_feats}
    lopo_v1 = {f: fair_1v1_lopo_eval(_clean_recs(v1_run_df, f), f, n_perms=n_perms) for f in v1_feats}

    # Within-hand fair 1-vs-1 LOPO (controls cross-hand A/B variance!)
    within_hand_lopo: dict[str, Any] = {}
    for h in ("H1", "H2", "H3"):
        within_hand_lopo[h] = {
            f: fair_1v1_lopo_eval(_clean_recs(zl_run_df, f, hand=h), f, n_perms=n_perms)
            for f in ("ed_ratio", "fsa_ve_to_dy_pct", "eo_rate", "orth_chsh_prefix", "orth_in_suffix")
        }

    # Alternate binding & singulion perturbation sensitivity on headline features (ZL & v101)
    alt_binding = {
        "ZL_ed_ratio": run_alternate_binding_sensitivity(_clean_recs(zl_run_df, "ed_ratio"), "ed_ratio", seed=seed, n_perms=n_perms),
        "ZL_fsa_ve_to_dy_pct": run_alternate_binding_sensitivity(_clean_recs(zl_run_df, "fsa_ve_to_dy_pct"), "fsa_ve_to_dy_pct", seed=seed + 1, n_perms=n_perms),
        "ZL_orth_chsh_prefix": run_alternate_binding_sensitivity(_clean_recs(zl_run_df, "orth_chsh_prefix"), "orth_chsh_prefix", seed=seed + 2, n_perms=n_perms),
        "v101_ed_ratio_v101": run_alternate_binding_sensitivity(_clean_recs(v1_run_df, "ed_ratio_v101"), "ed_ratio_v101", seed=seed + 3, n_perms=n_perms),
    }

    # Strictly orthogonal H1 & H4 RZ replication (running-only and all-tokens)
    orth_running = run_strict_orthogonal_h1_and_h4(zl_run_df, v1_run_df, label="running_only", seed=seed, n_perms=n_perms)
    orth_all = run_strict_orthogonal_h1_and_h4(zl_all_df, v1_all_df, label="all_tokens_incl_labels", seed=seed + 1000, n_perms=n_perms)

    # Published Zandbergen zodiac re-evaluation & decisive f72r1 within-page test
    f72r1_test = run_f72r1_within_page_test(zl_data, v1_data)
    zodiac_reeval = run_zandbergen_zodiac_reeval(zl_data, v1_data, zand_csv=zand_csv, seed=seed, n_perms=n_perms)

    payload = {
        "track": "E4.1",
        "fair_1v1_lopo_zl": lopo_zl,
        "fair_1v1_lopo_v101": lopo_v1,
        "fair_1v1_lopo_within_hand_zl": within_hand_lopo,
        "alternate_binding_sensitivity": alt_binding,
        "strict_orthogonal_h1_h4_running": orth_running,
        "strict_orthogonal_h1_h4_all": orth_all,
        "f72r1_within_page_test": f72r1_test,
        "zandbergen_zodiac_reeval": zodiac_reeval,
    }

    # Format concise audit-grade stdout report
    lines = [
        "====================================================================================================",
        "EXPERIMENT E4 — TRACK E4.1: FAIR 1v1 BIFOLIO LOPO, ORTHOGONAL H1/H4 RZ & ZANDBERGEN ZODIAC",
        f"Seeds (1v1 LOPO) = 42..91 (50) | N_perms = {n_perms}",
        "====================================================================================================",
        "",
        "--- 1. FAIR 1-PAGE-VS-1-PAGE LOPO (ZL3b-n) ---",
        f"  {'Feature':<24} | {'N_pg':>4} | {'Leaf_1pg R2':>11} | {'Conj_1pg R2':>11} | {'E3_2pg R2':>9} | {'Quire_1pg':>9} | {'Bif/Lf/Pg ICC':<14} | {'Leaf vs Conj p (bif)'}",
        "  " + "-" * 116,
    ]
    for f in zl_feats:
        d = lopo_zl[f]
        if d["status"] != "ok":
            continue
        m = d["models"]
        ic = d["nested_icc"]
        p_lc = d["paired_tests"]["same_leaf_vs_conj_1pg_bif_clus"]["perm_p_twosided_str"]
        lines.append(
            f"  {f:<24} | {d['n_common_pages']:>4} | {m['same_leaf']['r2_mean_50s']:+11.4f} | "
            f"{m['conj_1pg']['r2_mean_50s']:+11.4f} | {d['asym_e3_conj_mean_r2']:+9.4f} | "
            f"{m['other_q_1pg']['r2_mean_50s']:+9.4f} | {ic['icc_bif']:.2f}/{ic['icc_leaf_inc']:.2f}/{ic['icc_page']:.2f} | {p_lc}"
        )

    lines.extend([
        "",
        "--- 2. FAIR 1-PAGE-VS-1-PAGE LOPO (v101 NATIVE ATOMIC GLYPHS) ---",
        f"  {'Feature':<24} | {'N_pg':>4} | {'Leaf_1pg R2':>11} | {'Conj_1pg R2':>11} | {'E3_2pg R2':>9} | {'Quire_1pg':>9} | {'Bif/Lf/Pg ICC':<14} | {'Conj vs Quire p'}",
        "  " + "-" * 116,
    ])
    for f in v1_feats:
        d = lopo_v1[f]
        if d["status"] != "ok":
            continue
        m = d["models"]
        ic = d["nested_icc"]
        p_cq = d["paired_tests"]["conj_1pg_vs_other_q_1pg_bif_clus"]["perm_p_twosided_str"]
        lines.append(
            f"  {f:<24} | {d['n_common_pages']:>4} | {m['same_leaf']['r2_mean_50s']:+11.4f} | "
            f"{m['conj_1pg']['r2_mean_50s']:+11.4f} | {d['asym_e3_conj_mean_r2']:+9.4f} | "
            f"{m['other_q_1pg']['r2_mean_50s']:+9.4f} | {ic['icc_bif']:.2f}/{ic['icc_leaf_inc']:.2f}/{ic['icc_page']:.2f} | {p_cq}"
        )

    lines.append("")
    lines.append("--- 3. ALTERNATE BINDING, CENTERFOLD EXCLUSION & SINGULION PERTURBATION ---")
    for k, ab in alt_binding.items():
        ncf = ab["no_centerfold_with_adj_control"]
        adj_b = ab["adjacent_pair_alternate_binding"]
        wq = ab["within_quire_repair_perm"]
        wqh = ab["within_quire_hand_repair_perm"]
        dec = ab["progressive_corruption_decay"]
        ncf_str = (
            f"Conj={ncf['models']['conj_1pg']['r2_exact_expected']:+.4f} vs AdjNC={ncf['models']['adj_nc_1pg']['r2_exact_expected']:+.4f} "
            f"({ncf['paired_tests']['conj_1pg_vs_adj_nc_1pg_bif_clus']['perm_p_twosided_str']})"
            if ncf.get("status") == "ok" else "NA"
        )
        lines.append(
            f"  [{k}] NoCF({ab['n_centerfold_bifolios_excluded']} excl): {ncf_str} | "
            f"AdjPairBind R2={adj_b['models']['conj_1pg']['r2_exact_expected']:+.4f} | "
            f"WithinQ repair obs={wq['obs_conj_1pg_r2']:+.4f} vs null={wq['null_mean_r2']:+.4f} ({wq['perm_p_str']}) | "
            f"WithinQH {wqh['perm_p_str']} | Decay 0/25/50/100%: {dec['0pct']['r2_mean']:+.3f}/{dec['25pct']['r2_mean']:+.3f}/{dec['50pct']['r2_mean']:+.3f}/{dec['100pct']['r2_mean']:+.3f}"
        )

    lines.append("")
    lines.append("--- 4. STRICT ORTHOGONAL FEATURES (EXCLUDING ed, eo, q-, ol, al) IN H1 & H4 (RUNNING) ---")
    for grp_name, block in (("H1_leaf", orth_running["H1"]), ("H4_page", orth_running["H4"])):
        for c, info in block["orthogonal_metrics"].items():
            if grp_name == "H1_leaf":
                kw = info["leaf_perm_kw"]
                ae = info["ae_minus_a_leaf"]
                lines.append(f"  H1 {c:<24} (n={kw['n']}L): KW H={kw['H']:.3f} ({kw['perm_p_str']}) | Ae-A={ae['diff']:+.4f} ({ae['perm_p_str']}) | means={kw['group_means']}")
            else:
                kw4 = info["page_perm_kw_exact_4"]
                kwg = info["page_perm_kw_collapsed_4"]
                fe = info["within_leaf_fe_ols"]
                lines.append(
                    f"  H4 {c:<24} (exact4 n={kw4['n']}p): H={kw4['H']:.3f} ({kw4['perm_p_str']}) | "
                    f"coll4 n={kwg['n']}p H={kwg['H']:.3f} ({kwg['perm_p_str']}) | within-leaf perm {info['within_leaf_perm_kw_p_str']} | "
                    f"FE dR2={fe.get('delta_r2', float('nan')):+.4f} ({fe.get('nested_f_p_str', 'NA')})"
                )

    lines.append("")
    lines.append("--- 5. DECISIVE WITHIN-PAGE f72r1 TEST (INNER RING TUBS [5] VS OUTER RING NO TUBS [10]) ---")
    for an in ("ZL3b", "v101"):
        ft = f72r1_test[an]
        ri, ro = ft["inner_tubs_rates"], ft["outer_no_tubs_rates"]
        lines.append(
            f"  {an}: Inner(n={ri['n']} toks) ot/(ot+ok)={ri['ot_over_otok']:.3f} ({ri['c_ot']}/{ri['c_ot']+ri['c_ok']}), a/(a+e)={ri['a_over_ae']:.3f} | "
            f"Outer(n={ro['n']} toks) ot/(ot+ok)={ro['ot_over_otok']:.3f} ({ro['c_ot']}/{ro['c_ot']+ro['c_ok']}), a/(a+e)={ro['a_over_ae']:.3f} | "
            f"Fisher ot/ok {ft['fisher_ot_vs_ok']['p_str']} | Fisher ot/non {ft['fisher_ot_vs_nonot']['p_str']} | "
            f"NymphPerm ot_rate {ft['exact_nymph_perm']['ot_rate']['exact_p_str']}"
        )

    lines.append("")
    lines.append("--- 6. PUBLISHED ZANDBERGEN ZODIAC RE-EVALUATION (f72r1=mixed, f72r3=yes, f72r2 rz=A) ---")
    lines.append(f"  Discrepancies vs E3 blind CSV: {zodiac_reeval['discrepancies_vs_e3_blind']}")
    for sname in ("ZL_Lz", "ZL_Cc_ctrl", "v101_Lz", "v101_Cc_ctrl"):
        sm = zodiac_reeval["by_slice"][sname]["metrics"]["ot_over_otok"]
        st = sm["strict_yes5_vs_no6"]
        ws = sm["whole_sign_collapsed_n10"]
        ex2 = sm["sens_excl_f72r2_rzA"]
        r13 = sm["ring_split_n13"]
        lf4 = sm["exact_4leaf_ceiling"]
        r13_s = f" | ring13 {r13['p_str']}" if r13 else ""
        lines.append(
            f"  {sname:<13} ot/(ot+ok): Yes(5)={st['mean_yes']:.3f} vs No(6)={st['mean_no']:.3f} ({st['p_str']}) | "
            f"WholeSign10 Yes={ws['mean_yes']:.3f}/No={ws['mean_no']:.3f} ({ws['p_str']}) | "
            f"Excl_f72r2_A {ex2['p_str']}{r13_s} | 4-Leaf {lf4['p_str']}"
        )

    return payload, "\n".join(lines) + "\n"


if __name__ == "__main__":
    p, txt = run_track_e4_1()
    print(txt)
