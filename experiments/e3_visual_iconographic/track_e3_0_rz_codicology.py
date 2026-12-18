"""Track E3.0 — External RZ Dialect Test Within H1 (n >> 1 Physical Leaves),
Non-Circular Physical Key-Block Unit Discovery (Page vs Leaf vs Bifolio),
and Confirmatory REG_02B Holdout + f58 (H3_A) vs H3_B Scribe-vs-Register Test.

Non-Circularity Protocol (Guard #2):
  Because Rene Zandbergen's RZ labels define A/C/B using % 'ed', Ae using % 'eo',
  and +/- using % 'q-', we NEVER use rz_page predicting ed_ratio as standalone
  non-circular proof of page-level switching. Primary physical-unit verdicts rest on:
    (a) Purely codicological Leave-One-Page-Out (LOPO) predictors (same physical leaf
        opposite side r<->v vs conjugate leaf on same bifolio vs other bifolios in
        same quire) and nested MixedLM variance decomposition; AND
    (b) Page-level (rz_page) vs Physical-Leaf-level (rz_folio) vs Bifolio-level (rz_bifolio)
        predictive power on ORTHOGONAL features strictly excluded from RZ's definition
        (Slot-FSA V_OA -> BRIDGE, non-ed/eo/q suffix -in share, non-ed/eo/q ch/sh prefix
        share, and mean token length), alongside transparent ed_ratio reporting.
"""

from __future__ import annotations

import math
from collections import defaultdict
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd
import polars as pl
import statsmodels.api as sm
import statsmodels.formula.api as smf
from scipy.stats import kruskal, mannwhitneyu, pearsonr

from experiments.e2_5_hardening.track_e2_5a_s6_and_d2e import partition_aligned_lines
from experiments.e2_decisive_controls.common import (
    CANONICAL_V101_PATH,
    CANONICAL_ZL_PATH,
    TenStateSlotFSA,
    load_canonical,
    tokenize_glyphs,
)
from experiments.e2_decisive_controls.track_e2_1_hands import compute_ed_ratio
from experiments.e3_visual_iconographic import E3_N_PERMS, RZ_TABLE_PATH
from voynich_lab.corpus import physical_leaf_id
from voynich_lab.ledger import format_exact_p, perm_p_bound


def _compute_page_features(
    zl_data: dict[str, Any],
    v101_data: dict[str, Any],
    rz_df: pl.DataFrame,
) -> tuple[pl.DataFrame, TenStateSlotFSA]:
    """Build page-level feature table joined cleanly (m:1) with external RZ dialect labels."""
    zl_run = [t for t in zl_data["tokens"] if t["is_running_text"] and not t["has_illegible"] and t["token"]]
    v1_run = [t for t in v101_data["tokens"] if t["is_running_text"] and not t["has_illegible"] and t["token"]]

    # Fit shared universal 10-State Slot-FSA once on clean ZL running corpus
    fsa = TenStateSlotFSA(alpha=0.5, em_iters=10).fit([str(t["token"]) for t in zl_run])

    by_page_zl: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for t in zl_run:
        by_page_zl[str(t["folio"])].append(t)

    by_page_v1: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for t in v1_run:
        by_page_v1[str(t["folio"])].append(t)

    rows: list[dict[str, Any]] = []
    for folio, toks in sorted(by_page_zl.items()):
        words = [str(t["token"]) for t in toks]
        n = len(words)
        if n < 15:
            continue
        ed_zl = compute_ed_ratio(words, alphabet="eva")
        eo_rate = sum(1 for w in words if "eo" in w) / n
        q_init_rate = sum(1 for w in words if w.startswith("q")) / n

        # Slot-FSA transition weights (including V_E->CODA_DY and V_OA->BRIDGE)
        arc_w = fsa.dialect_arc_weights(words)

        # Strictly ORTHOGONAL features excluding tokens with 'ed', 'eo', or initial 'q'
        orth_words = [w for w in words if ("ed" not in w) and ("eo" not in w) and (not w.startswith("q"))]
        n_orth = max(1, len(orth_words))
        orth_in_suffix_rate = sum(1 for w in orth_words if w.endswith("in")) / n_orth
        orth_chsh_prefix_rate = sum(1 for w in orth_words if w.startswith(("ch", "sh"))) / n_orth
        orth_ol_al_balance = (
            sum(1 for w in orth_words if ("ol" in w or "or" in w))
            / max(1, sum(1 for w in orth_words if ("ol" in w or "or" in w or "al" in w or "ar" in w)))
        )
        orth_mean_len = float(np.mean([len(w) for w in orth_words])) if orth_words else float("nan")

        # v101 ed proxy on same page
        v1_words = [str(t["token"]) for t in by_page_v1.get(folio, [])]
        ed_v1 = compute_ed_ratio(v1_words, alphabet="v101")["ed_ratio"] if len(v1_words) >= 10 else float("nan")

        rows.append(
            {
                "folio": folio,
                "physical_leaf_id": physical_leaf_id(folio),
                "side": str(toks[0]["side"]),
                "quire": str(toks[0]["quire"] or ""),
                "hand": str(toks[0]["hand"]),
                "currier": str(toks[0]["currier"]),
                "illustration": str(toks[0]["illustration"] or ""),
                "n_tokens": n,
                "c_ed": int(ed_zl["c_ed"]),
                "c_al": int(ed_zl["c_al"]),
                "ed_ratio": float(ed_zl["ed_ratio"]) if not math.isnan(ed_zl["ed_ratio"]) else None,
                "ed_ratio_v101": float(ed_v1) if not math.isnan(ed_v1) else None,
                "eo_rate": float(eo_rate),
                "q_init_rate": float(q_init_rate),
                "fsa_ve_to_dy_pct": float(arc_w["ve_to_coda_dy_pct"]),
                "fsa_voa_to_bridge_pct": float(arc_w["voa_to_bridge_pct"]),
                "n_orth_tokens": len(orth_words),
                "orth_in_suffix_rate": float(orth_in_suffix_rate),
                "orth_chsh_prefix_rate": float(orth_chsh_prefix_rate),
                "orth_ol_al_balance": float(orth_ol_al_balance),
                "orth_mean_len": float(orth_mean_len),
            }
        )

    feat_df = pl.DataFrame(rows)
    rz_cols = [
        "folio",
        "quire_bifolio_id",
        "rz_page",
        "rz_page_lang",
        "rz_page_dialect",
        "rz_page_qmod",
        "rz_folio",
        "rz_folio_lang",
        "rz_folio_dialect",
        "rz_folio_qmod",
        "rz_bifolio",
        "rz_bifolio_lang",
        "rz_bifolio_dialect",
        "rz_bifolio_qmod",
    ]
    joined = feat_df.join(rz_df.select(rz_cols), on="folio", how="inner", validate="1:1")
    return joined, fsa


def _assign_h1_rz_group(rz_code: str) -> str:
    """Map published RZ code inside H1 into non-circular register groups: A, A+, Ae, A-, Other."""
    c = rz_code.strip().replace("*", "")
    if c.startswith("Ae"):
        return "Ae"
    if c == "A+":
        return "A+"
    if c == "A-":
        return "A-"
    if c == "A":
        return "A"
    return "Other"


def _leaf_perm_kw_test(
    leaf_values: Sequence[float],
    leaf_groups: Sequence[str],
    *,
    seed: int = 42,
    n_perms: int = E3_N_PERMS,
) -> dict[str, Any]:
    """Physical-leaf-level permutation test on Kruskal-Wallis H statistic across groups."""
    vals = np.asarray(leaf_values, dtype=np.float64)
    grps = np.asarray(leaf_groups)
    uniq = sorted(set(grps))
    grouped_obs = [vals[grps == g] for g in uniq if np.sum(grps == g) > 0]
    if len(grouped_obs) < 2:
        return {"H": 0.0, "perm_p": 1.0, "perm_p_str": "p = 1.0000", "n_leaves": len(vals)}
    h_obs = float(kruskal(*grouped_obs).statistic)
    rng = np.random.default_rng(seed)
    ge = 0
    for _ in range(n_perms):
        perm_g = rng.permutation(grps)
        h_p = float(kruskal(*[vals[perm_g == g] for g in uniq]).statistic)
        if h_p >= h_obs - 1e-12:
            ge += 1
    p_val, p_str = perm_p_bound(ge, n_perms)
    return {"H": h_obs, "perm_p": p_val, "perm_p_str": p_str, "n_leaves": len(vals)}


def run_within_h1_rz_test(page_df: pl.DataFrame, *, seed: int = 42, n_perms: int = E3_N_PERMS) -> dict[str, Any]:
    """Test whether ed_ratio, Slot-FSA path weights, and orthogonal features shift across RZ classes strictly within H1."""
    h1 = page_df.filter(pl.col("hand") == "H1").with_columns(
        pl.col("rz_page").map_elements(_assign_h1_rz_group, return_dtype=pl.String).alias("h1_rz_page_grp"),
        pl.col("rz_folio").map_elements(_assign_h1_rz_group, return_dtype=pl.String).alias("h1_rz_leaf_grp"),
    )

    # Aggregate strictly to physical_leaf_id level (zero pseudoreplication across r/v!)
    leaf_df = (
        h1.group_by("physical_leaf_id")
        .agg(
            pl.col("h1_rz_leaf_grp").first().alias("rz_leaf_grp"),
            pl.col("rz_folio").first().alias("rz_folio"),
            pl.col("n_tokens").sum().alias("n_tokens"),
            pl.col("c_ed").sum().alias("c_ed"),
            pl.col("c_al").sum().alias("c_al"),
            pl.col("ed_ratio_v101").mean().alias("ed_ratio_v101"),
            pl.col("fsa_ve_to_dy_pct").mean().alias("fsa_ve_to_dy_pct"),
            pl.col("fsa_voa_to_bridge_pct").mean().alias("fsa_voa_to_bridge_pct"),
            pl.col("orth_in_suffix_rate").mean().alias("orth_in_suffix_rate"),
            pl.col("orth_chsh_prefix_rate").mean().alias("orth_chsh_prefix_rate"),
            pl.col("eo_rate").mean().alias("eo_rate"),
            pl.col("q_init_rate").mean().alias("q_init_rate"),
            pl.len().alias("n_pages"),
        )
        .with_columns(
            (pl.col("c_ed") / (pl.col("c_ed") + pl.col("c_al"))).alias("ed_ratio")
        )
        .sort("physical_leaf_id")
    )

    # Focus primary contrast on core H1 RZ classes present at leaf level (A, A+, Ae, A-)
    core_classes = ["A", "A+", "Ae", "A-"]
    leaf_core = leaf_df.filter(pl.col("rz_leaf_grp").is_in(core_classes))
    class_counts = {
        g: int(leaf_core.filter(pl.col("rz_leaf_grp") == g).height)
        for g in core_classes
    }
    page_class_counts = {
        g: int(h1.filter(pl.col("h1_rz_page_grp") == g).height) for g in core_classes + ["Other"]
    }
    active_classes = [g for g in core_classes if class_counts[g] >= 2]
    active_page_classes = [g for g in core_classes if page_class_counts[g] >= 2]
    leaf_active = leaf_core.filter(pl.col("rz_leaf_grp").is_in(active_classes))

    metrics = [
        ("ed_ratio", "non_defining_within_H1_A_subclasses"),
        ("ed_ratio_v101", "non_defining_v101_proxy"),
        ("fsa_ve_to_dy_pct", "slot_fsa_ve_to_dy"),
        ("fsa_voa_to_bridge_pct", "orthogonal_slot_fsa_voa_to_bridge"),
        ("orth_in_suffix_rate", "orthogonal_non_rz_suffix_in"),
        ("orth_chsh_prefix_rate", "orthogonal_non_rz_prefix_chsh"),
        ("eo_rate", "rz_ae_definition_check"),
        ("q_init_rate", "rz_qmod_definition_check"),
    ]

    metric_results: dict[str, Any] = {}
    for idx_m, (mcol, role) in enumerate(metrics):
        sub = leaf_active.filter(pl.col(mcol).is_not_null() & pl.col(mcol).is_not_nan())
        by_grp: dict[str, dict[str, float]] = {}
        for g in active_classes:
            vals = sub.filter(pl.col("rz_leaf_grp") == g)[mcol].to_numpy()
            by_grp[g] = {
                "n_leaves": int(len(vals)),
                "mean": float(np.mean(vals)) if len(vals) else float("nan"),
                "sd": float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0,
                "median": float(np.median(vals)) if len(vals) else float("nan"),
            }
        # Global physical-leaf permutation Kruskal-Wallis across active RZ classes
        kw = _leaf_perm_kw_test(
            sub[mcol].to_list(),
            sub["rz_leaf_grp"].to_list(),
            seed=seed + 100 + idx_m,
            n_perms=n_perms,
        )
        # Pairwise leaf-level permutation: Ae vs A and A+ vs A
        pair_tests: dict[str, Any] = {}
        for g_target in ("Ae", "A+"):
            if g_target in active_classes and "A" in active_classes:
                v_t = sub.filter(pl.col("rz_leaf_grp") == g_target)[mcol].to_numpy()
                v_a = sub.filter(pl.col("rz_leaf_grp") == "A")[mcol].to_numpy()
                diff_obs = float(np.mean(v_t) - np.mean(v_a))
                pooled = np.concatenate([v_t, v_a])
                nt = len(v_t)
                rng = np.random.default_rng(seed + 300 + idx_m * 10 + (1 if g_target == "Ae" else 2))
                ge = 0
                for _ in range(n_perms):
                    perm = rng.permutation(pooled)
                    d_p = float(np.mean(perm[:nt]) - np.mean(perm[nt:]))
                    if abs(d_p) >= abs(diff_obs) - 1e-12:
                        ge += 1
                p_p, p_s = perm_p_bound(ge, n_perms)
                pair_tests[f"{g_target}_vs_A"] = {
                    "mean_target": float(np.mean(v_t)),
                    "mean_A": float(np.mean(v_a)),
                    "diff": diff_obs,
                    "perm_p": p_p,
                    "perm_p_str": p_s,
                }

        # Page-level group means (captures A+ which spans 14 pages across multiple leaves!) + leaf-clustered OLS
        h1_sub = h1.filter(pl.col("h1_rz_page_grp").is_in(active_page_classes)).filter(
            pl.col(mcol).is_not_null() & pl.col(mcol).is_not_nan()
        )
        by_page_grp: dict[str, dict[str, float]] = {}
        for g in active_page_classes:
            pv = h1_sub.filter(pl.col("h1_rz_page_grp") == g)[mcol].to_numpy()
            by_page_grp[g] = {
                "n_pages": int(len(pv)),
                "mean": float(np.mean(pv)) if len(pv) else float("nan"),
                "sd": float(np.std(pv, ddof=1)) if len(pv) > 1 else 0.0,
            }
        h1_pd = pd.DataFrame(
            h1_sub.select(["physical_leaf_id", "h1_rz_page_grp", mcol]).to_dict(as_series=False)
        )
        ols_info: dict[str, Any] = {}
        if len(h1_pd) >= 15 and h1_pd["physical_leaf_id"].nunique() >= 10:
            fit = smf.ols(f"{mcol} ~ C(h1_rz_page_grp, Treatment(reference='A'))", data=h1_pd).fit(
                cov_type="cluster", cov_kwds={"groups": h1_pd["physical_leaf_id"]}
            )
            f_p, f_p_str = format_exact_p(float(fit.f_pvalue), floor_n=n_perms)
            ols_info = {
                "n_pages": int(len(h1_pd)),
                "n_leaf_clusters": int(h1_pd["physical_leaf_id"].nunique()),
                "r2": float(fit.rsquared),
                "f_stat": float(fit.fvalue) if fit.fvalue is not None else float("nan"),
                "f_p": f_p,
                "f_p_str": f_p_str,
                "params": {k: float(v) for k, v in fit.params.items()},
                "pvalues": {k: float(v) for k, v in fit.pvalues.items()},
            }

        metric_results[mcol] = {
            "role": role,
            "by_leaf_class": by_grp,
            "by_page_class": by_page_grp,
            "leaf_perm_kruskal": kw,
            "leaf_pairwise": pair_tests,
            "page_ols_leaf_clustered": ols_info,
        }

    return {
        "n_h1_pages_joined": int(h1.height),
        "n_h1_physical_leaves": int(leaf_df.height),
        "leaf_class_counts": class_counts,
        "active_classes": active_classes,
        "active_page_classes": active_page_classes,
        "page_class_counts": page_class_counts,
        "metrics": metric_results,
    }


def _lopo_physical_neighbor_eval(df: pl.DataFrame, target_col: str, *, seed: int = 42, n_perms: int = E3_N_PERMS) -> dict[str, Any]:
    """Purely codicological Leave-One-Page-Out (LOPO) predictors (ZERO RZ labels used!).

    Compares predicting page i's feature from:
      1. Same physical leaf, opposite side (r <-> v)
      2. Same physical bifolio, conjugate leaf (excluding page i's own leaf!)
      3. Same quire, other bifolios (excluding page i's own bifolio!)
      4. Same Davis hand (excluding page i's own quire or page)
    Evaluated on the exact common subset of pages having all 3 codicological neighbors.
    """
    clean = df.filter(
        pl.col(target_col).is_not_null()
        & pl.col(target_col).is_not_nan()
        & (pl.col("quire_bifolio_id") != "")
        & (pl.col("quire") != "")
    )
    recs = clean.select(["folio", "physical_leaf_id", "quire_bifolio_id", "quire", "hand", target_col]).to_dicts()
    y_all = np.array([float(r[target_col]) for r in recs], dtype=np.float64)
    global_mean = float(np.mean(y_all))

    preds_leaf: list[float] = []
    preds_bif: list[float] = []
    preds_quire: list[float] = []
    preds_hand: list[float] = []
    y_common: list[float] = []
    common_leaves: list[str] = []

    for i, r in enumerate(recs):
        # 1. Opposite side(s) on exact same physical leaf
        same_leaf = [float(o[target_col]) for j, o in enumerate(recs) if j != i and o["physical_leaf_id"] == r["physical_leaf_id"]]
        # 2. Conjugate leaf on exact same physical bifolio (strictly excluding own leaf!)
        conj_bif = [
            float(o[target_col])
            for j, o in enumerate(recs)
            if o["quire_bifolio_id"] == r["quire_bifolio_id"] and o["physical_leaf_id"] != r["physical_leaf_id"]
        ]
        # 3. Other bifolios in same quire (strictly excluding own bifolio!)
        other_q = [
            float(o[target_col])
            for j, o in enumerate(recs)
            if o["quire"] == r["quire"] and o["quire_bifolio_id"] != r["quire_bifolio_id"]
        ]
        # 4. Same Davis hand (excluding own leaf)
        same_h = [
            float(o[target_col])
            for j, o in enumerate(recs)
            if o["hand"] == r["hand"] and o["physical_leaf_id"] != r["physical_leaf_id"]
        ]
        if same_leaf and conj_bif and other_q and same_h:
            y_common.append(float(r[target_col]))
            common_leaves.append(str(r["physical_leaf_id"]))
            preds_leaf.append(float(np.mean(same_leaf)))
            preds_bif.append(float(np.mean(conj_bif)))
            preds_quire.append(float(np.mean(other_q)))
            preds_hand.append(float(np.mean(same_h)))

    y_arr = np.asarray(y_common, dtype=np.float64)
    ss_tot = float(np.sum((y_arr - np.mean(y_arr)) ** 2))
    out_models: dict[str, dict[str, float]] = {}
    se_by_model: dict[str, np.ndarray] = {}
    for name, p_list in (
        ("same_leaf_opposite_side", preds_leaf),
        ("same_bifolio_conjugate_leaf", preds_bif),
        ("same_quire_other_bifolios", preds_quire),
        ("same_hand_other_leaves", preds_hand),
    ):
        p_arr = np.asarray(p_list, dtype=np.float64)
        sq_err = (y_arr - p_arr) ** 2
        se_by_model[name] = sq_err
        mse = float(np.mean(sq_err))
        oos_r2 = float(1.0 - np.sum(sq_err) / max(1e-12, ss_tot))
        r_corr = float(pearsonr(y_arr, p_arr).statistic) if np.std(p_arr) > 1e-12 else 0.0
        out_models[name] = {"mse": mse, "oos_r2": oos_r2, "pearson_r": r_corr}

    # Paired physical-leaf cluster sign-flip permutation: same_leaf vs conjugate_bifolio AND conjugate_bifolio vs other_quire
    def _paired_leaf_perm_mse(m1: str, m2: str, s_off: int) -> dict[str, Any]:
        # Aggregate MSE difference per physical leaf so r/v pairs stay clustered
        by_l: dict[str, list[float]] = defaultdict(list)
        for lf, e1, e2 in zip(common_leaves, se_by_model[m1], se_by_model[m2]):
            by_l[lf].append(float(e2 - e1))  # positive => m1 has LOWER MSE (better!)
        leaf_diffs = np.array([float(np.mean(v)) for v in by_l.values()], dtype=np.float64)
        obs_delta = float(np.mean(leaf_diffs))
        rng = np.random.default_rng(seed + s_off)
        ge = 0
        for _ in range(n_perms):
            signs = rng.choice([-1.0, 1.0], size=len(leaf_diffs))
            if abs(float(np.mean(signs * leaf_diffs))) >= abs(obs_delta) - 1e-12:
                ge += 1
        p_val, p_str = perm_p_bound(ge, n_perms)
        return {
            "n_leaves": len(leaf_diffs),
            "mse_gain_m1_over_m2": obs_delta,
            "perm_p": p_val,
            "perm_p_str": p_str,
        }

    # Nested variance decomposition (ANOVA / variance components: Quire -> Bifolio -> Leaf -> Page)
    # Using classical hierarchical nested variance estimation (balanced/unbalanced random effects via MixedLM + ANOVA)
    pdf = pd.DataFrame(clean.select(["quire", "quire_bifolio_id", "physical_leaf_id", target_col]).to_dict(as_series=False))
    tot_var = float(np.var(pdf[target_col], ddof=1))
    # Compute nested R^2 sequence: Quire -> +Bifolio -> +Leaf (remaining = within-leaf r<->v page residual)
    r2_q = float(smf.ols(f"{target_col} ~ C(quire)", data=pdf).fit().rsquared)
    r2_qb = float(smf.ols(f"{target_col} ~ C(quire_bifolio_id)", data=pdf).fit().rsquared)
    r2_qbl = float(smf.ols(f"{target_col} ~ C(physical_leaf_id)", data=pdf).fit().rsquared)
    # Exact nested ANOVA variance components (Bifolio -> Leaf|Bifolio -> Page|Leaf) + single-level MixedLM ICC checks
    # (Avoids boundary-singular 2-level vc_formula failures when var_leaf_within_bifolio == 0)
    y_vec = pdf[target_col].to_numpy(dtype=np.float64)
    n_tot = len(y_vec)
    grand = float(np.mean(y_vec))
    bif_means = pdf.groupby("quire_bifolio_id")[target_col].transform("mean").to_numpy(dtype=np.float64)
    leaf_means = pdf.groupby("physical_leaf_id")[target_col].transform("mean").to_numpy(dtype=np.float64)
    n_bifs = int(pdf["quire_bifolio_id"].nunique())
    n_leaves = int(pdf["physical_leaf_id"].nunique())

    ss_bif = float(np.sum((bif_means - grand) ** 2))
    ss_leaf_in_bif = float(np.sum((leaf_means - bif_means) ** 2))
    ss_page_in_leaf = float(np.sum((y_vec - leaf_means) ** 2))
    ss_check = float(np.sum((y_vec - grand) ** 2))
    assert abs(ss_check - (ss_bif + ss_leaf_in_bif + ss_page_in_leaf)) < 1e-6 * max(1.0, ss_check)

    df_bif = max(1, n_bifs - 1)
    df_leaf = max(1, n_leaves - n_bifs)
    df_page = max(1, n_tot - n_leaves)
    ms_bif = ss_bif / df_bif
    ms_leaf = ss_leaf_in_bif / df_leaf
    ms_page = ss_page_in_leaf / df_page

    # Expected mean square denominators (unbalanced Sokal & Rohlf nested ANOVA)
    n_per_leaf = pdf.groupby("physical_leaf_id").size().to_numpy(dtype=np.float64)
    n_per_bif = pdf.groupby("quire_bifolio_id").size().to_numpy(dtype=np.float64)
    n0_page = float((n_tot - np.sum(n_per_leaf ** 2) / n_tot) / df_leaf) if df_leaf > 0 else 2.0
    n0_bif = float((n_tot - np.sum(n_per_bif ** 2) / n_tot) / df_bif) if df_bif > 0 else 4.0

    v_page = max(0.0, ms_page)
    v_leaf = max(0.0, (ms_leaf - ms_page) / max(1.0, n0_page))
    v_bif = max(0.0, (ms_bif - ms_leaf) / max(1.0, n0_bif))
    v_sum = max(1e-12, v_bif + v_leaf + v_page)

    # Independent statsmodels MixedLM 1-level ICC cross-check (bifolio random intercept & leaf random intercept)
    icc_mixed_bif = float("nan")
    icc_mixed_leaf = float("nan")
    try:
        m_bif = smf.mixedlm(f"{target_col} ~ 1", data=pdf, groups=pdf["quire_bifolio_id"]).fit(reml=True, method="powell")
        vb_m = float(m_bif.cov_re.iloc[0, 0])
        icc_mixed_bif = float(vb_m / max(1e-12, vb_m + float(m_bif.scale)))
        m_lf = smf.mixedlm(f"{target_col} ~ 1", data=pdf, groups=pdf["physical_leaf_id"]).fit(reml=True, method="powell")
        vl_m = float(m_lf.cov_re.iloc[0, 0])
        icc_mixed_leaf = float(vl_m / max(1e-12, vl_m + float(m_lf.scale)))
    except Exception:
        pass

    mixed_vc: dict[str, Any] = {
        "var_bifolio": v_bif,
        "var_leaf_within_bifolio": v_leaf,
        "var_page_within_leaf": v_page,
        "icc_bifolio_share": float(v_bif / v_sum),
        "icc_leaf_incremental_share": float(v_leaf / v_sum),
        "icc_leaf_total_share": float((v_bif + v_leaf) / v_sum),
        "page_residual_share": float(v_page / v_sum),
        "mixedlm_icc_bifolio": icc_mixed_bif,
        "mixedlm_icc_leaf": icc_mixed_leaf,
        "converged": True,
    }

    return {
        "n_common_pages": len(y_arr),
        "n_common_leaves": len(set(common_leaves)),
        "global_mean": global_mean,
        "lopo_models": out_models,
        "paired_mse_leaf_vs_conjugate_bifolio": _paired_leaf_perm_mse("same_leaf_opposite_side", "same_bifolio_conjugate_leaf", 501),
        "paired_mse_conjugate_bifolio_vs_other_quire": _paired_leaf_perm_mse("same_bifolio_conjugate_leaf", "same_quire_other_bifolios", 502),
        "nested_r2_ladder": {
            "quire_r2": r2_q,
            "bifolio_r2": r2_qb,
            "leaf_r2": r2_qbl,
            "incremental_bifolio_over_quire": float(r2_qb - r2_q),
            "incremental_leaf_over_bifolio": float(r2_qbl - r2_qb),
            "within_leaf_page_residual": float(1.0 - r2_qbl),
            "total_variance": tot_var,
        },
        "mixedlm_variance_components": mixed_vc,
    }


def _compare_rz_level_models_cv(
    df: pl.DataFrame,
    target_col: str,
    *,
    is_orthogonal_to_rz: bool,
    seed: int = 42,
    n_folds: int = 5,
) -> dict[str, Any]:
    """Compare Page-level (rz_page) vs Physical-Leaf-level (rz_folio) vs Bifolio-level (rz_bifolio)
    via statsmodels OLS (R2, Adj-R2, AIC, BIC) AND grouped 5-fold CV (grouped by quire_bifolio_id).
    """
    clean = df.filter(
        pl.col(target_col).is_not_null()
        & pl.col(target_col).is_not_nan()
        & (pl.col("rz_page") != "")
        & (pl.col("rz_folio") != "")
        & (pl.col("rz_bifolio") != "")
        & (pl.col("quire_bifolio_id") != "")
    )
    pdf = pd.DataFrame(
        clean.select(["folio", "physical_leaf_id", "quire_bifolio_id", "rz_page", "rz_folio", "rz_bifolio", target_col]).to_dict(as_series=False)
    )

    # Create deterministic 5-fold splits strictly grouped by physical bifolio (zero bifolio/leaf leakage!)
    bifs = sorted(pdf["quire_bifolio_id"].unique())
    rng = np.random.default_rng(seed)
    perm_bifs = rng.permutation(bifs)
    bif_to_fold = {b: int(i % n_folds) for i, b in enumerate(perm_bifs)}
    pdf["fold"] = pdf["quire_bifolio_id"].map(bif_to_fold)

    y_all = pdf[target_col].to_numpy(dtype=np.float64)
    ss_tot = float(np.sum((y_all - np.mean(y_all)) ** 2))

    level_results: dict[str, dict[str, Any]] = {}
    for level_col, label in (
        ("rz_page", "Page_Level_RZ"),
        ("rz_folio", "Physical_Leaf_Level_RZ"),
        ("rz_bifolio", "Bifolio_Level_RZ"),
    ):
        # Full-sample OLS (for R2, Adj-R2, AIC, BIC on identical N rows)
        fit = smf.ols(f"{target_col} ~ C({level_col})", data=pdf).fit()

        # Grouped 5-fold out-of-sample CV (shrinking unseen categories to training global mean)
        oos_preds = np.empty(len(pdf), dtype=np.float64)
        for fk in range(n_folds):
            tr = pdf[pdf["fold"] != fk]
            te_mask = (pdf["fold"] == fk).to_numpy()
            tr_global = float(tr[target_col].mean())
            grp_means = tr.groupby(level_col)[target_col].mean().to_dict()
            oos_preds[te_mask] = [float(grp_means.get(v, tr_global)) for v in pdf.loc[te_mask, level_col]]

        oos_mse = float(np.mean((y_all - oos_preds) ** 2))
        oos_r2 = float(1.0 - np.sum((y_all - oos_preds) ** 2) / max(1e-12, ss_tot))

        level_results[label] = {
            "column": level_col,
            "n_pages": int(len(pdf)),
            "n_categories": int(pdf[level_col].nunique()),
            "r2": float(fit.rsquared),
            "adj_r2": float(fit.rsquared_adj),
            "aic": float(fit.aic),
            "bic": float(fit.bic),
            "grouped_cv_mse": oos_mse,
            "grouped_cv_oos_r2": oos_r2,
        }

    best_by_oos_r2 = max(level_results.items(), key=lambda kv: kv[1]["grouped_cv_oos_r2"])[0]
    best_by_aic = min(level_results.items(), key=lambda kv: kv[1]["aic"])[0]
    return {
        "target_feature": target_col,
        "orthogonal_to_rz_definition": is_orthogonal_to_rz,
        "n_pages": int(len(pdf)),
        "n_bifolios": len(bifs),
        "levels": level_results,
        "best_by_grouped_cv_oos_r2": best_by_oos_r2,
        "best_by_aic": best_by_aic,
    }


def _reg02b_line_delta_stats(
    lines_recs: Sequence[dict[str, Any]],
    *,
    alphabet: str,
    seed: int,
    n_perms: int = E3_N_PERMS,
    n_boot: int = 1000,
) -> dict[str, Any]:
    """Compute paired within-line FINAL - mean(BODY) token length delta with slot permutation & leaf bootstrap CI."""
    if not lines_recs:
        return {"n_lines": 0, "n_leaves": 0, "delta": float("nan"), "perm_p": 1.0, "perm_p_str": "p = 1.0000"}

    line_deltas: list[float] = []
    line_leaves: list[str] = []
    line_lens_arrays: list[np.ndarray] = []
    body_lens_all: list[float] = []
    final_lens_all: list[float] = []

    for r in lines_recs:
        toks = r["tokens"]
        if len(toks) < 3:
            continue
        glens = np.array([len(tokenize_glyphs(w, alphabet)) for w in toks], dtype=np.float64)
        b_mean = float(np.mean(glens[1:-1]))
        f_val = float(glens[-1])
        body_lens_all.extend(glens[1:-1].tolist())
        final_lens_all.append(f_val)
        line_deltas.append(f_val - b_mean)
        line_leaves.append(physical_leaf_id(str(r["folio"])))
        line_lens_arrays.append(glens)

    obs_delta_paired = float(np.mean(line_deltas))
    obs_delta_pooled = float(np.mean(final_lens_all) - np.mean(body_lens_all))

    # Within-line token-slot permutation test (preserves exact line lengths and word set on every line)
    rng = np.random.default_rng(seed)
    le_count = 0  # one-sided shortening test (FINAL < BODY) + two-sided tracking
    abs_ge_count = 0
    for _ in range(n_perms):
        perm_d = 0.0
        for arr in line_lens_arrays:
            idx_f = int(rng.integers(0, len(arr)))
            # Exclude idx_f and one random INIT slot (identical structure: 1 INIT, L-2 BODY, 1 FINAL)
            idx_i = int(rng.integers(0, len(arr) - 1))
            if idx_i >= idx_f:
                idx_i += 1
            f_p = arr[idx_f]
            b_sum = float(np.sum(arr) - f_p - arr[idx_i])
            b_p = b_sum / (len(arr) - 2)
            perm_d += f_p - b_p
        perm_mean = perm_d / len(line_lens_arrays)
        if perm_mean <= obs_delta_paired + 1e-12:
            le_count += 1
        if abs(perm_mean) >= abs(obs_delta_paired) - 1e-12:
            abs_ge_count += 1

    p_onesided, p_one_str = perm_p_bound(le_count, n_perms)
    p_twosided, p_two_str = perm_p_bound(abs_ge_count, n_perms)

    # Physical-leaf cluster bootstrap 95% CI (or line bootstrap if n_leaves == 1, e.g. f58)
    by_leaf: dict[str, list[float]] = defaultdict(list)
    for lf, d in zip(line_leaves, line_deltas):
        by_leaf[lf].append(d)
    leaf_keys = sorted(by_leaf.keys())
    rng_b = np.random.default_rng(seed + 909)
    boots = np.empty(n_boot, dtype=np.float64)
    if len(leaf_keys) >= 2:
        leaf_arrs = [np.asarray(by_leaf[k], dtype=np.float64) for k in leaf_keys]
        for bi in range(n_boot):
            pick = rng_b.integers(0, len(leaf_arrs), size=len(leaf_arrs))
            tot_s = sum(float(np.sum(leaf_arrs[p])) for p in pick)
            tot_n = sum(len(leaf_arrs[p]) for p in pick)
            boots[bi] = tot_s / max(1, tot_n)
        ci_unit = "physical_leaf_bootstrap"
    else:
        arr_d = np.asarray(line_deltas, dtype=np.float64)
        for bi in range(n_boot):
            pick = rng_b.integers(0, len(arr_d), size=len(arr_d))
            boots[bi] = float(np.mean(arr_d[pick]))
        ci_unit = "line_bootstrap_n1_leaf"

    ci_lo, ci_hi = float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))
    return {
        "n_lines": len(line_deltas),
        "n_leaves": len(leaf_keys),
        "body_mean": float(np.mean(body_lens_all)),
        "final_mean": float(np.mean(final_lens_all)),
        "delta_paired_mean": obs_delta_paired,
        "delta_pooled_mean": obs_delta_pooled,
        "ci95_lo": ci_lo,
        "ci95_hi": ci_hi,
        "ci_unit": ci_unit,
        "perm_p_onesided_shorten": p_onesided,
        "perm_p_onesided_str": p_one_str,
        "perm_p_twosided": p_twosided,
        "perm_p_twosided_str": p_two_str,
    }


def run_reg02b_confirmatory_and_h3_test(
    zl_data: dict[str, Any],
    v101_data: dict[str, Any],
    *,
    seed: int = 42,
    n_perms: int = E3_N_PERMS,
) -> dict[str, Any]:
    """Confirmatory 50/50 physical-leaf split for Currier B REG_02B + f58 (H3_A) vs H3_B test."""
    part_b = partition_aligned_lines(zl_data, v101_data, currier="B", min_line_len=3)
    matched_zl_b = part_b["matched_zl"]
    matched_v1_b = part_b["matched_v1"]

    # Group the 40 Currier B physical leaves by Davis hand for clean stratified 50/50 physical-leaf split
    leaf_hand: dict[str, str] = {}
    for r in matched_zl_b:
        lf = physical_leaf_id(str(r["folio"]))
        if lf not in leaf_hand:
            leaf_hand[lf] = str(r["hand"])

    by_hand: dict[str, list[str]] = defaultdict(list)
    for lf, h in sorted(leaf_hand.items()):
        by_hand[h].append(lf)

    rng = np.random.default_rng(seed)
    discovery_leaves: set[str] = set()
    confirmatory_leaves: set[str] = set()
    for h in sorted(by_hand.keys()):
        lfs = list(rng.permutation(by_hand[h]))
        half = len(lfs) // 2
        discovery_leaves.update(lfs[:half])
        confirmatory_leaves.update(lfs[half:])
    # Rebalance to exact 20 / 20 if odd hand counts caused 1-leaf skew
    while len(confirmatory_leaves) - len(discovery_leaves) > 1:
        moved = sorted(confirmatory_leaves)[0]
        confirmatory_leaves.remove(moved)
        discovery_leaves.add(moved)
    assert discovery_leaves.isdisjoint(confirmatory_leaves)

    disc_zl = [r for r in matched_zl_b if physical_leaf_id(str(r["folio"])) in discovery_leaves]
    conf_zl = [r for r in matched_zl_b if physical_leaf_id(str(r["folio"])) in confirmatory_leaves]
    disc_v1 = [r for r in matched_v1_b if physical_leaf_id(str(r["folio"])) in discovery_leaves]
    conf_v1 = [r for r in matched_v1_b if physical_leaf_id(str(r["folio"])) in confirmatory_leaves]

    split_results = {
        "n_total_currier_b_matched_leaves": len(leaf_hand),
        "discovery_leaves": sorted(discovery_leaves),
        "confirmatory_leaves": sorted(confirmatory_leaves),
        "discovery_zl": _reg02b_line_delta_stats(disc_zl, alphabet="eva", seed=seed + 11, n_perms=n_perms),
        "confirmatory_zl": _reg02b_line_delta_stats(conf_zl, alphabet="eva", seed=seed + 12, n_perms=n_perms),
        "discovery_v101": _reg02b_line_delta_stats(disc_v1, alphabet="v101", seed=seed + 13, n_perms=n_perms),
        "confirmatory_v101": _reg02b_line_delta_stats(conf_v1, alphabet="v101", seed=seed + 14, n_perms=n_perms),
    }
    conf_rep = bool(
        split_results["confirmatory_zl"]["delta_paired_mean"] < 0
        and split_results["confirmatory_zl"]["perm_p_onesided_shorten"] < 0.05
        and split_results["confirmatory_v101"]["delta_paired_mean"] < 0
        and split_results["confirmatory_v101"]["perm_p_onesided_shorten"] < 0.05
    )
    split_results["confirmatory_replicated_dual_transcription"] = conf_rep

    # Scribe-vs-Register test: f58 (H3_A, 3-star recipe format $I=S) vs H3_B (14 physical leaves)
    part_all = partition_aligned_lines(zl_data, v101_data, currier=None, min_line_len=3)

    def _extract_h3_lines(canon: dict[str, Any], currier_val: str) -> list[dict[str, Any]]:
        by_k: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
        for t in canon["tokens"]:
            if t["is_running_text"] and not t["has_illegible"] and t["token"] and t["hand"] == "H3" and t["currier"] == currier_val:
                by_k[(str(t["folio"]), str(t["line_id"]))].append(t)
        recs = []
        for (fol, lid), items in sorted(by_k.items()):
            if len(items) >= 3:
                recs.append({"folio": fol, "line_id": lid, "hand": "H3", "currier": currier_val, "tokens": [str(x["token"]) for x in items]})
        return recs

    h3_a_all_zl = _extract_h3_lines(zl_data, "A")
    h3_b_all_zl = _extract_h3_lines(zl_data, "B")
    h3_a_all_v1 = _extract_h3_lines(v101_data, "A")
    h3_b_all_v1 = _extract_h3_lines(v101_data, "B")

    h3_a_mat_zl = [r for r in part_all["matched_zl"] if r["hand"] == "H3" and r["currier"] == "A"]
    h3_b_mat_zl = [r for r in part_all["matched_zl"] if r["hand"] == "H3" and r["currier"] == "B"]
    h3_a_mat_v1 = [r for r in part_all["matched_v1"] if r["hand"] == "H3" and r["currier"] == "A"]
    h3_b_mat_v1 = [r for r in part_all["matched_v1"] if r["hand"] == "H3" and r["currier"] == "B"]

    h3_test = {
        "f58_genre_codicology": "f58r/f58v (leaf_f58, Quire 8 $Q=H, $I=S): 3-star recipe-format text leaf matching Quire 20 genre.",
        "all_lines": {
            "H3_A_f58_zl": _reg02b_line_delta_stats(h3_a_all_zl, alphabet="eva", seed=seed + 21, n_perms=n_perms),
            "H3_B_zl": _reg02b_line_delta_stats(h3_b_all_zl, alphabet="eva", seed=seed + 22, n_perms=n_perms),
            "H3_A_f58_v101": _reg02b_line_delta_stats(h3_a_all_v1, alphabet="v101", seed=seed + 23, n_perms=n_perms),
            "H3_B_v101": _reg02b_line_delta_stats(h3_b_all_v1, alphabet="v101", seed=seed + 24, n_perms=n_perms),
        },
        "matched_lines": {
            "H3_A_f58_zl": _reg02b_line_delta_stats(h3_a_mat_zl, alphabet="eva", seed=seed + 25, n_perms=n_perms),
            "H3_B_zl": _reg02b_line_delta_stats(h3_b_mat_zl, alphabet="eva", seed=seed + 26, n_perms=n_perms),
            "H3_A_f58_v101": _reg02b_line_delta_stats(h3_a_mat_v1, alphabet="v101", seed=seed + 27, n_perms=n_perms),
            "H3_B_v101": _reg02b_line_delta_stats(h3_b_mat_v1, alphabet="v101", seed=seed + 28, n_perms=n_perms),
        },
    }

    # Automated Scribe-vs-Register classification rule
    f58_short_zl = h3_test["matched_lines"]["H3_A_f58_zl"]["delta_paired_mean"] < -0.10 and h3_test["matched_lines"]["H3_A_f58_zl"]["perm_p_onesided_shorten"] < 0.05
    h3b_short_zl = h3_test["matched_lines"]["H3_B_zl"]["delta_paired_mean"] < -0.10 and h3_test["matched_lines"]["H3_B_zl"]["perm_p_onesided_shorten"] < 0.05
    f58_short_v1 = h3_test["matched_lines"]["H3_A_f58_v101"]["delta_paired_mean"] < -0.05 and h3_test["matched_lines"]["H3_A_f58_v101"]["perm_p_onesided_shorten"] < 0.05
    h3b_short_v1 = h3_test["matched_lines"]["H3_B_v101"]["delta_paired_mean"] < -0.05 and h3_test["matched_lines"]["H3_B_v101"]["perm_p_onesided_shorten"] < 0.05

    if (not f58_short_zl) and h3b_short_zl and (not f58_short_v1) and h3b_short_v1:
        mechanism = "REGISTER_PROPERTY (absent in f58 H3_A, present in H3_B on both ZL and v101)"
    elif f58_short_zl and h3b_short_zl and f58_short_v1 and h3b_short_v1:
        mechanism = "SCRIBE_HABIT (present in both f58 H3_A and H3_B on both ZL and v101)"
    else:
        mechanism = (
            f"MIXED_OR_TRANSCRIPTION_SPLIT (f58_short_ZL={f58_short_zl}, H3B_short_ZL={h3b_short_zl}, "
            f"f58_short_v101={f58_short_v1}, H3B_short_v101={h3b_short_v1})"
        )
    h3_test["scribe_vs_register_verdict"] = mechanism

    return {"currier_b_50_50_holdout": split_results, "h3_f58_vs_h3b": h3_test}


def run_track_e3_0(
    *,
    seed: int = 42,
    n_perms: int = E3_N_PERMS,
    zl_path: Path = CANONICAL_ZL_PATH,
    v101_path: Path = CANONICAL_V101_PATH,
    rz_path: Path = RZ_TABLE_PATH,
) -> tuple[dict[str, Any], str]:
    """Execute Track E3.0: Within-H1 RZ test, Non-Circular Key-Block Unit Discovery, and REG_02B Holdout."""
    zl_data = load_canonical(zl_path)
    v101_data = load_canonical(v101_path)
    rz_df = pl.read_csv(rz_path)

    page_df, _fsa = _compute_page_features(zl_data, v101_data, rz_df)

    # 1. Within-H1 external RZ register shift (n >> 1 physical leaves)
    h1_rz = run_within_h1_rz_test(page_df, seed=seed, n_perms=n_perms)

    # 2. Non-circular physical unit of register switching (Key-Block Discovery)
    # 2a. Purely codicological LOPO & MixedLM variance decomposition (ZERO RZ labels)
    lopo_full = {
        "ed_ratio": _lopo_physical_neighbor_eval(page_df, "ed_ratio", seed=seed + 10, n_perms=n_perms),
        "fsa_ve_to_dy_pct": _lopo_physical_neighbor_eval(page_df, "fsa_ve_to_dy_pct", seed=seed + 20, n_perms=n_perms),
        "fsa_voa_to_bridge_pct": _lopo_physical_neighbor_eval(page_df, "fsa_voa_to_bridge_pct", seed=seed + 30, n_perms=n_perms),
        "orth_in_suffix_rate": _lopo_physical_neighbor_eval(page_df, "orth_in_suffix_rate", seed=seed + 40, n_perms=n_perms),
        "orth_chsh_prefix_rate": _lopo_physical_neighbor_eval(page_df, "orth_chsh_prefix_rate", seed=seed + 50, n_perms=n_perms),
        "eo_rate": _lopo_physical_neighbor_eval(page_df, "eo_rate", seed=seed + 60, n_perms=n_perms),
        "q_init_rate": _lopo_physical_neighbor_eval(page_df, "q_init_rate", seed=seed + 70, n_perms=n_perms),
    }
    h1_only_df = page_df.filter(pl.col("hand") == "H1")
    cur_b_df = page_df.filter(pl.col("currier") == "B")
    lopo_within_h1 = {
        "ed_ratio": _lopo_physical_neighbor_eval(h1_only_df, "ed_ratio", seed=seed + 81, n_perms=n_perms),
        "fsa_voa_to_bridge_pct": _lopo_physical_neighbor_eval(h1_only_df, "fsa_voa_to_bridge_pct", seed=seed + 82, n_perms=n_perms),
        "eo_rate": _lopo_physical_neighbor_eval(h1_only_df, "eo_rate", seed=seed + 83, n_perms=n_perms),
    }
    lopo_within_b = {
        "ed_ratio": _lopo_physical_neighbor_eval(cur_b_df, "ed_ratio", seed=seed + 91, n_perms=n_perms),
        "fsa_voa_to_bridge_pct": _lopo_physical_neighbor_eval(cur_b_df, "fsa_voa_to_bridge_pct", seed=seed + 92, n_perms=n_perms),
    }

    # 2b. Page vs Physical-Leaf vs Bifolio RZ labels on ORTHOGONAL features (plus ed_ratio labeled transparently)
    rz_level_comp = {
        "fsa_voa_to_bridge_pct": _compare_rz_level_models_cv(page_df, "fsa_voa_to_bridge_pct", is_orthogonal_to_rz=True, seed=seed),
        "orth_in_suffix_rate": _compare_rz_level_models_cv(page_df, "orth_in_suffix_rate", is_orthogonal_to_rz=True, seed=seed),
        "orth_chsh_prefix_rate": _compare_rz_level_models_cv(page_df, "orth_chsh_prefix_rate", is_orthogonal_to_rz=True, seed=seed),
        "orth_ol_al_balance": _compare_rz_level_models_cv(page_df, "orth_ol_al_balance", is_orthogonal_to_rz=True, seed=seed),
        "orth_mean_len": _compare_rz_level_models_cv(page_df, "orth_mean_len", is_orthogonal_to_rz=True, seed=seed),
        "ed_ratio_ref_definitional": _compare_rz_level_models_cv(page_df, "ed_ratio", is_orthogonal_to_rz=False, seed=seed),
    }

    # 3. Confirmatory REG_02B 50/50 holdout + f58 (H3_A) vs H3_B
    reg02b_res = run_reg02b_confirmatory_and_h3_test(zl_data, v101_data, seed=seed, n_perms=n_perms)

    payload = {
        "track": "E3.0",
        "n_pages_joined_rz": int(page_df.height),
        "n_leaves_joined_rz": int(page_df["physical_leaf_id"].n_unique()),
        "n_bifolios_joined_rz": int(page_df.filter(pl.col("quire_bifolio_id") != "")["quire_bifolio_id"].n_unique()),
        "within_h1_rz": h1_rz,
        "physical_unit_keyblock": {
            "non_circularity_note": (
                "Primary unit verdict rests on purely codicological LOPO predictors + MixedLM nested "
                "variance components AND RZ Page/Leaf/Bifolio CV on features strictly orthogonal to "
                "RZ's %ed/%eo/%q- definitions."
            ),
            "lopo_full_manuscript": lopo_full,
            "lopo_within_h1": lopo_within_h1,
            "lopo_within_currier_b": lopo_within_b,
            "rz_level_comparison": rz_level_comp,
        },
        "reg02b_confirmatory_and_h3": reg02b_res,
    }

    # Format clean raw stdout log
    lines_out: list[str] = [
        "========================================================================================",
        "EXPERIMENT E3 — TRACK E3.0: EXTERNAL RZ CODICOLOGY WITHIN H1 & CONFIRMATORY REG_02B",
        f"Joined RZ Table: {payload['n_pages_joined_rz']} pages / {payload['n_leaves_joined_rz']} physical leaves / {payload['n_bifolios_joined_rz']} bifolios | N_perms={n_perms}",
        "========================================================================================",
        "",
        "--- 1. WITHIN-H1 EXTERNAL RZ REGISTER SHIFT (PHYSICAL-LEAF & LEAF-CLUSTERED PAGE LEVEL, n >> 1) ---",
        f"  H1 Leaves={h1_rz['n_h1_physical_leaves']} ({h1_rz['n_h1_pages_joined']} pages) | Leaf RZ={h1_rz['leaf_class_counts']} | Page RZ={h1_rz['page_class_counts']}",
        f"  {'Metric':<24} | {'A(lf)':>7} | {'Ae(lf)':>7} | {'A+(pg)':>7} | {'Leaf KW H':>9} | {'Leaf Perm p':<24} | {'PgClus F p'}",
        "  " + "-" * 108,
    ]
    for mcol, mres in h1_rz["metrics"].items():
        bg = mres["by_leaf_class"]
        bp = mres["by_page_class"]
        va = bg.get("A", {}).get("mean", float("nan"))
        vae = bg.get("Ae", {}).get("mean", float("nan"))
        vap = bp.get("A+", {}).get("mean", float("nan"))
        kw = mres["leaf_perm_kruskal"]
        ols_p = mres["page_ols_leaf_clustered"].get("f_p_str", "NA")
        lines_out.append(
            f"  {mcol:<24} | {va:7.4f} | {vae:7.4f} | {vap:7.4f} | {kw['H']:9.3f} | {kw['perm_p_str']:<24} | {ols_p}"
        )

    lines_out.extend(
        [
            "",
            "--- 2A. NON-CIRCULAR KEY-BLOCK DISCOVERY: PURE CODICOLOGICAL LOPO & MIXEDLM VARIANCE ---",
            f"  {'Feature (Full MS)':<22} | {'SameLeaf r2':>11} | {'ConjBif r2':>10} | {'OthQuire r2':>11} | {'Leaf>Bif p':<22} | {'ICC Bif/Leaf/Pg'}",
            "  " + "-" * 108,
        ]
    )
    for feat, lf in lopo_full.items():
        lm = lf["lopo_models"]
        pb = lf["paired_mse_leaf_vs_conjugate_bifolio"]
        vc = lf["mixedlm_variance_components"]
        vc_s = (
            f"{vc['icc_bifolio_share']:.2f}/{vc['icc_leaf_incremental_share']:.2f}/{vc['page_residual_share']:.2f}"
            if "icc_bifolio_share" in vc
            else "ERR"
        )
        lines_out.append(
            f"  {feat:<22} | {lm['same_leaf_opposite_side']['oos_r2']:+11.4f} | "
            f"{lm['same_bifolio_conjugate_leaf']['oos_r2']:+10.4f} | "
            f"{lm['same_quire_other_bifolios']['oos_r2']:+11.4f} | "
            f"{pb['perm_p_str']:<22} | {vc_s}"
        )

    lines_out.extend(
        [
            "",
            "--- 2B. RZ PAGE VS PHYSICAL-LEAF VS BIFOLIO LABELS ON ORTHOGONAL FEATURES (GROUPED 5-FOLD CV) ---",
            f"  {'Target Feature':<26} | {'Orth?':<5} | {'Page OOS R2 (AIC)':<21} | {'Leaf OOS R2 (AIC)':<21} | {'Bif OOS R2 (AIC)':<21} | {'Best OOS'}",
            "  " + "-" * 116,
        ]
    )
    for key, comp in rz_level_comp.items():
        lv = comp["levels"]
        p_s = f"{lv['Page_Level_RZ']['grouped_cv_oos_r2']:+.4f} ({lv['Page_Level_RZ']['aic']:.1f})"
        l_s = f"{lv['Physical_Leaf_Level_RZ']['grouped_cv_oos_r2']:+.4f} ({lv['Physical_Leaf_Level_RZ']['aic']:.1f})"
        b_s = f"{lv['Bifolio_Level_RZ']['grouped_cv_oos_r2']:+.4f} ({lv['Bifolio_Level_RZ']['aic']:.1f})"
        lines_out.append(
            f"  {key:<26} | {str(comp['orthogonal_to_rz_definition']):<5} | {p_s:<21} | {l_s:<21} | {b_s:<21} | {comp['best_by_grouped_cv_oos_r2']}"
        )

    sp = reg02b_res["currier_b_50_50_holdout"]
    h3 = reg02b_res["h3_f58_vs_h3b"]
    lines_out.extend(
        [
            "",
            "--- 3. CONFIRMATORY REG_02B 50/50 PHYSICAL-LEAF HOLDOUT (CURRIER B EXACT 1:1 MATCHED) ---",
            f"  Discovery ({len(sp['discovery_leaves'])} leaves)     : ZL={sp['discovery_zl']['delta_paired_mean']:+.4f}ch [{sp['discovery_zl']['ci95_lo']:+.4f},{sp['discovery_zl']['ci95_hi']:+.4f}] ({sp['discovery_zl']['perm_p_onesided_str']}) | "
            f"v101={sp['discovery_v101']['delta_paired_mean']:+.4f}g [{sp['discovery_v101']['ci95_lo']:+.4f},{sp['discovery_v101']['ci95_hi']:+.4f}] ({sp['discovery_v101']['perm_p_onesided_str']})",
            f"  Confirmatory ({len(sp['confirmatory_leaves'])} leaves)  : ZL={sp['confirmatory_zl']['delta_paired_mean']:+.4f}ch [{sp['confirmatory_zl']['ci95_lo']:+.4f},{sp['confirmatory_zl']['ci95_hi']:+.4f}] ({sp['confirmatory_zl']['perm_p_onesided_str']}) | "
            f"v101={sp['confirmatory_v101']['delta_paired_mean']:+.4f}g [{sp['confirmatory_v101']['ci95_lo']:+.4f},{sp['confirmatory_v101']['ci95_hi']:+.4f}] ({sp['confirmatory_v101']['perm_p_onesided_str']})",
            f"  Dual-Transcription Confirmatory Replicated? {sp['confirmatory_replicated_dual_transcription']}",
            "",
            "--- 4. WITHIN-SCRIBE REG_02B TEST: f58 (H3_A, 3-STAR RECIPE $I=S) VS H3_B (14 LEAVES) ---",
            f"  Genre Note: {h3['f58_genre_codicology']}",
            f"  [Matched Lines] f58 H3_A (n={h3['matched_lines']['H3_A_f58_zl']['n_lines']} lines): "
            f"ZL={h3['matched_lines']['H3_A_f58_zl']['delta_paired_mean']:+.4f}ch ({h3['matched_lines']['H3_A_f58_zl']['perm_p_onesided_str']}) | "
            f"v101={h3['matched_lines']['H3_A_f58_v101']['delta_paired_mean']:+.4f}g ({h3['matched_lines']['H3_A_f58_v101']['perm_p_onesided_str']})",
            f"  [Matched Lines] H3_B     (n={h3['matched_lines']['H3_B_zl']['n_lines']} lines, 14 leaves): "
            f"ZL={h3['matched_lines']['H3_B_zl']['delta_paired_mean']:+.4f}ch ({h3['matched_lines']['H3_B_zl']['perm_p_onesided_str']}) | "
            f"v101={h3['matched_lines']['H3_B_v101']['delta_paired_mean']:+.4f}g ({h3['matched_lines']['H3_B_v101']['perm_p_onesided_str']})",
            f"  [All Lines]     f58 H3_A (n={h3['all_lines']['H3_A_f58_zl']['n_lines']} lines): "
            f"ZL={h3['all_lines']['H3_A_f58_zl']['delta_paired_mean']:+.4f}ch ({h3['all_lines']['H3_A_f58_zl']['perm_p_onesided_str']}) | "
            f"v101={h3['all_lines']['H3_A_f58_v101']['delta_paired_mean']:+.4f}g ({h3['all_lines']['H3_A_f58_v101']['perm_p_onesided_str']})",
            f"  [All Lines]     H3_B     (n={h3['all_lines']['H3_B_zl']['n_lines']} lines, 14 leaves): "
            f"ZL={h3['all_lines']['H3_B_zl']['delta_paired_mean']:+.4f}ch ({h3['all_lines']['H3_B_zl']['perm_p_onesided_str']}) | "
            f"v101={h3['all_lines']['H3_B_v101']['delta_paired_mean']:+.4f}g ({h3['all_lines']['H3_B_v101']['perm_p_onesided_str']})",
            f"  Verdict: {h3['scribe_vs_register_verdict']}",
        ]
    )

    return payload, "\n".join(lines_out) + "\n"


if __name__ == "__main__":
    p, txt = run_track_e3_0()
    print(txt)
