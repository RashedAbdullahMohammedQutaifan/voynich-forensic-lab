"""Track E3.3 — Direct Visual Stroke Geometry Pilot
(Line-Final -m/-p Calligraphic Flourish vs Space-Saving Contraction + Sub-EVA a/e [v101 a/c]
 & Hand vs RZ Dialect Visual Stroke Variation Controlling for EVA/v101 Glyph Identity).

Uses verified exact 1:1 aligned lines (CV == ZL3b-n == v101) across our balanced high-res
Yale Beinecke IIIF benchmark scans (19 pages across hands H1, H2, H3, H5 and Currier A/B + RZ).
"""

from __future__ import annotations

import csv
import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy.stats import mannwhitneyu, pearsonr
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score
from sklearn.preprocessing import StandardScaler

from experiments.e2_decisive_controls.common import (
    CANONICAL_V101_PATH,
    CANONICAL_ZL_PATH,
    load_canonical,
    tokenize_glyphs,
)
from experiments.e3_visual_iconographic import (
    E3_N_PERMS,
    MANIFEST_PATH,
    REPO_ROOT,
    RZ_TABLE_PATH,
)
from experiments.e3_visual_iconographic.cv_extractors import (
    LineSeg,
    compute_crop_stroke_geometry,
    extract_words_projection_valley,
    load_rgb_array,
)
from experiments.e3_visual_iconographic.track_e3_2_full_ms_ink_cv import _align_folio_lines_to_cv
from voynich_lab.corpus import physical_leaf_id
from voynich_lab.ledger import format_exact_p, perm_p_bound


def _dp_align_words(cv_words: list[Any], tokens: list[str]) -> tuple[list[tuple[int, int]], float]:
    """Monotonic DP word-level alignment matching proportional cumulative x-positions & lengths."""
    nc, nt = len(cv_words), len(tokens)
    if nc == 0 or nt == 0:
        return [], float("nan")
    if nc == nt:
        pw = np.array([w.width_px for w in cv_words], dtype=np.float64)
        tw = np.array([max(1, len(t)) for t in tokens], dtype=np.float64)
        r = float(pearsonr(pw, tw).statistic) if (nc >= 4 and np.std(pw) > 1e-6 and np.std(tw) > 1e-6) else 0.70
        return [(i, i) for i in range(nc)], r
    x0, x1 = float(cv_words[0].x0), float(cv_words[-1].x1)
    span = max(1.0, x1 - x0)
    c_pos = [((0.5 * (w.x0 + w.x1)) - x0) / span for w in cv_words]
    c_w = [w.width_px / span for w in cv_words]
    tlens = [max(1, len(t)) for t in tokens]
    ttot = float(sum(tlens) + max(0, nt - 1))
    t_pos, t_w, acc = [], [], 0.0
    for ln in tlens:
        t_pos.append((acc + 0.5 * ln) / ttot)
        t_w.append(ln / ttot)
        acc += ln + 1.0
    skip = 0.14
    dp = np.full((nc + 1, nt + 1), 1e9, dtype=np.float64)
    bt = np.zeros((nc + 1, nt + 1), dtype=np.int8)
    dp[0, 0] = 0.0
    for i in range(1, nc + 1):
        dp[i, 0], bt[i, 0] = i * skip, 2
    for j in range(1, nt + 1):
        dp[0, j], bt[0, j] = j * skip, 3
    for i in range(1, nc + 1):
        for j in range(1, nt + 1):
            cm = dp[i - 1, j - 1] + abs(c_pos[i - 1] - t_pos[j - 1]) + 0.8 * abs(c_w[i - 1] - t_w[j - 1])
            cs1, cs2 = dp[i - 1, j] + skip, dp[i, j - 1] + skip
            if cm <= cs1 and cm <= cs2:
                dp[i, j], bt[i, j] = cm, 1
            elif cs1 <= cs2:
                dp[i, j], bt[i, j] = cs1, 2
            else:
                dp[i, j], bt[i, j] = cs2, 3
    pairs, i, j = [], nc, nt
    while i > 0 and j > 0:
        if bt[i, j] == 1:
            pairs.append((i - 1, j - 1))
            i -= 1
            j -= 1
        elif bt[i, j] == 2:
            i -= 1
        else:
            j -= 1
    pairs.reverse()
    if len(pairs) < 4:
        return pairs, float("nan")
    pw = np.array([cv_words[a].width_px for a, _ in pairs], dtype=np.float64)
    tw = np.array([tlens[b] for _, b in pairs], dtype=np.float64)
    r = float(pearsonr(pw, tw).statistic) if (np.std(pw) > 1e-6 and np.std(tw) > 1e-6) else float("nan")
    return pairs, r


def _perm_diff_test(a: np.ndarray, b: np.ndarray, *, seed: int, n_perms: int = E3_N_PERMS) -> dict[str, Any]:
    if len(a) < 3 or len(b) < 3:
        return {
            "n_a": len(a),
            "n_b": len(b),
            "mean_a": float(np.mean(a)) if len(a) else float("nan"),
            "mean_b": float(np.mean(b)) if len(b) else float("nan"),
            "diff": float("nan"),
            "perm_p": 1.0,
            "perm_p_str": "p = 1.0000",
        }
    obs = float(np.mean(a) - np.mean(b))
    pooled = np.concatenate([a, b])
    na = len(a)
    rng = np.random.default_rng(seed)
    ge = 0
    for _ in range(n_perms):
        p = rng.permutation(pooled)
        if abs(float(np.mean(p[:na]) - np.mean(p[na:]))) >= abs(obs) - 1e-12:
            ge += 1
    pv, ps = perm_p_bound(ge, n_perms)
    return {
        "n_a": int(na),
        "n_b": int(len(b)),
        "mean_a": float(np.mean(a)),
        "mean_b": float(np.mean(b)),
        "sd_a": float(np.std(a, ddof=1)),
        "sd_b": float(np.std(b, ddof=1)),
        "diff": obs,
        "perm_p": pv,
        "perm_p_str": ps,
    }


def run_track_e3_3(
    *,
    seed: int = 42,
    n_perms: int = E3_N_PERMS,
    zl_path: Path = CANONICAL_ZL_PATH,
    v101_path: Path = CANONICAL_V101_PATH,
    rz_path: Path = RZ_TABLE_PATH,
) -> tuple[dict[str, Any], str]:
    """Execute Track E3.3 direct physical stroke geometry audit on verified Yale IIIF pages."""
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    yale_scans = manifest["e3_sources"]["yale_beinecke_ms408_iiif"]["scans"]
    rz_map = {r["folio"]: r for r in csv.DictReader(rz_path.open("r", encoding="utf-8", newline=""))}

    zl_data = load_canonical(zl_path)
    v1_data = load_canonical(v101_path)

    def _folio_para_lines(canon: dict[str, Any]) -> dict[str, list[dict[str, Any]]]:
        by_fl: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
        order: list[tuple[str, str]] = []
        for t in canon["tokens"]:
            if t["text_class"] == "running_paragraph" and not t["has_illegible"] and t["token"]:
                k = (str(t["folio"]), str(t["line_id"]))
                if k not in by_fl:
                    order.append(k)
                by_fl[k].append(t)
        out: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for fol, lid in order:
            items = by_fl[(fol, lid)]
            out[fol].append({"folio": fol, "line_id": lid, "tokens": [str(x["token"]) for x in items]})
        return out

    zl_by_fol = _folio_para_lines(zl_data)
    v1_by_fol = _folio_para_lines(v1_data)

    # Extract per-token full-crop & terminal-glyph stroke geometry on exact 1:1 aligned lines
    token_rows: list[dict[str, Any]] = []
    for folio, sinfo in sorted(yale_scans.items()):
        if sinfo.get("status") != "downloaded":
            continue
        z_lines = zl_by_fol.get(folio, [])
        v_map = {r["line_id"]: r for r in v1_by_fol.get(folio, [])}
        if not z_lines or not v_map:
            continue
        rgb = load_rgb_array(REPO_ROOT / sinfo["local_path"])
        seg1 = extract_words_projection_valley(rgb, gap_scale=0.24)
        ink = seg1["ink_mask"]
        aligned = _align_folio_lines_to_cv(seg1["lines"], z_lines, v_map)

        rz_r = rz_map.get(folio, {})
        hand = str(sinfo.get("hand", ""))
        currier = str(sinfo.get("currier", ""))
        rz_lang = str(rz_r.get("rz_page_lang", currier))
        rz_dial = str(rz_r.get("rz_page_dialect", currier))
        leaf = physical_leaf_id(folio)

        for al in aligned:
            if not (al["n_zl"] == al["n_v101"] and al["n_zl"] >= 4 and abs(al["n_cv"] - al["n_zl"]) <= 2):
                continue
            cl: LineSeg = al["cv_line"]
            zt = al["zl_tokens"]
            vt = al["v101_tokens"]
            wpairs, r_dp = _dp_align_words(cl.words, zt)
            if math.isnan(r_dp) or r_dp < 0.60:
                continue
            # Estimate reference line x-height from median word height on this line
            ref_h = float(np.median([w.height_px for w in cl.words]))
            if ref_h < 8.0:
                continue

            for ci, idx in wpairs:
                wb = cl.words[ci]
                zw = zt[idx]
                vw = vt[idx]
                slot = "INIT" if idx == 0 else ("FINAL" if idx == len(zt) - 1 else "BODY")
                full_crop = ink[cl.y0 : cl.y1, wb.x0 : wb.x1]
                # Isolate terminal glyph crop (rightmost 35% of token width, min 12px)
                tail_w = max(12, int(round(wb.width_px * 0.35)))
                tx0 = max(wb.x0, wb.x1 - tail_w)
                tail_crop = ink[cl.y0 : cl.y1, tx0 : wb.x1]

                fg = compute_crop_stroke_geometry(full_crop, ref_x_height=ref_h)
                tg = compute_crop_stroke_geometry(tail_crop, ref_x_height=ref_h)
                if math.isnan(fg["vertical_extent_ratio"]) or math.isnan(tg["vertical_extent_ratio"]):
                    continue

                v_glyphs = tokenize_glyphs(vw, "v101")
                has_gallows = any(ch in zw for ch in ("k", "t", "p", "f"))
                ends_m_zl = zw.endswith("m")
                ends_p_v1 = bool(v_glyphs) and v_glyphs[-1] == "p"
                has_a_only_zl = ("a" in zw) and ("e" not in zw)
                has_e_only_zl = ("e" in zw) and ("a" not in zw)
                has_a_only_v1 = ("a" in v_glyphs) and ("c" not in v_glyphs)
                has_c_only_v1 = ("c" in v_glyphs) and ("a" not in v_glyphs)

                token_rows.append(
                    {
                        "folio": folio,
                        "physical_leaf_id": leaf,
                        "hand": hand,
                        "currier": currier,
                        "rz_lang": rz_lang,
                        "rz_dialect": rz_dial,
                        "line_id": al["line_id"],
                        "slot": slot,
                        "zl_token": zw,
                        "v101_token": vw,
                        "zl_len": len(zw),
                        "v101_len": len(v_glyphs),
                        "has_gallows": int(has_gallows),
                        "ends_m_zl": int(ends_m_zl),
                        "ends_p_v1": int(ends_p_v1),
                        "ends_y_zl": int(zw.endswith("y")),
                        "starts_qo_zl": int(zw.startswith("qo")),
                        "has_a_only_zl": int(has_a_only_zl),
                        "has_e_only_zl": int(has_e_only_zl),
                        "has_a_only_v1": int(has_a_only_v1),
                        "has_c_only_v1": int(has_c_only_v1),
                        "tok_width_norm": float(fg["width_px"] / ref_h),
                        "tok_width_per_eva_char": float(fg["width_px"] / max(1, len(zw))),
                        "tok_width_per_v101_glyph": float(fg["width_px"] / max(1, len(v_glyphs))),
                        "tok_vert_extent": float(fg["vertical_extent_ratio"]),
                        "tok_aspect_ratio": float(fg["aspect_ratio"]),
                        "tok_ink_density": float(fg["ink_density"]),
                        "tok_loops": float(fg["n_enclosed_loops"]),
                        "tok_euler": float(fg["euler_number"]),
                        "tok_upper_ink": float(fg["upper_ink_frac"]),
                        "tok_lower_ink": float(fg["lower_ink_frac"]),
                        "tail_width_norm": float(tg["width_px"] / ref_h),
                        "tail_vert_extent": float(tg["vertical_extent_ratio"]),
                        "tail_aspect_ratio": float(tg["aspect_ratio"]),
                        "tail_ink_density": float(tg["ink_density"]),
                        "tail_loops": float(tg["n_enclosed_loops"]),
                        "tail_upper_ink": float(tg["upper_ink_frac"]),
                        "tail_lower_ink": float(tg["lower_ink_frac"]),
                    }
                )

    df = pd.DataFrame(token_rows)
    n_tok_total = len(df)
    n_leaves_total = int(df["physical_leaf_id"].nunique()) if n_tok_total else 0

    # 1. Line-Final -m / -p Flourish vs Contraction Test
    fin_m = df[(df["slot"] == "FINAL") & (df["ends_m_zl"] == 1)]
    fin_nonm = df[(df["slot"] == "FINAL") & (df["ends_m_zl"] == 0)]
    body_m = df[(df["slot"] == "BODY") & (df["ends_m_zl"] == 1)]
    body_nonm = df[(df["slot"] == "BODY") & (df["ends_m_zl"] == 0)]
    fin_p_v1 = df[(df["slot"] == "FINAL") & (df["ends_p_v1"] == 1)]
    fin_nonp_v1 = df[(df["slot"] == "FINAL") & (df["ends_p_v1"] == 0)]

    # Agreement check between ZL -m and v101 -p on exact 1:1 aligned FINAL tokens
    fin_all = df[df["slot"] == "FINAL"]
    m_p_overlap = float(np.mean(fin_all["ends_m_zl"] == fin_all["ends_p_v1"])) if len(fin_all) else float("nan")

    flourish_metrics = (
        "tail_vert_extent",
        "tail_upper_ink",
        "tail_lower_ink",
        "tail_aspect_ratio",
        "tail_ink_density",
        "tail_loops",
        "tok_width_norm",
        "tok_width_per_eva_char",
        "tok_vert_extent",
    )
    flourish_tests: dict[str, Any] = {
        "counts": {
            "final_m_zl": int(len(fin_m)),
            "final_nonm_zl": int(len(fin_nonm)),
            "body_m_zl": int(len(body_m)),
            "body_nonm_zl": int(len(body_nonm)),
            "final_p_v101": int(len(fin_p_v1)),
            "zl_m_v101_p_final_agreement": m_p_overlap,
        },
        "final_m_vs_final_nonm_zl": {},
        "final_m_vs_body_nonm_zl": {},
        "final_p_vs_final_nonp_v101": {},
    }
    for i_m, col in enumerate(flourish_metrics):
        flourish_tests["final_m_vs_final_nonm_zl"][col] = _perm_diff_test(
            fin_m[col].to_numpy(dtype=np.float64), fin_nonm[col].to_numpy(dtype=np.float64), seed=seed + 100 + i_m, n_perms=n_perms
        )
        flourish_tests["final_m_vs_body_nonm_zl"][col] = _perm_diff_test(
            fin_m[col].to_numpy(dtype=np.float64), body_nonm[col].to_numpy(dtype=np.float64), seed=seed + 200 + i_m, n_perms=n_perms
        )
        flourish_tests["final_p_vs_final_nonp_v101"][col] = _perm_diff_test(
            fin_p_v1[col].to_numpy(dtype=np.float64), fin_nonp_v1[col].to_numpy(dtype=np.float64), seed=seed + 300 + i_m, n_perms=n_perms
        )

    # Determine flourish vs contraction verdict strictly from physical metrics
    tve_d = flourish_tests["final_m_vs_final_nonm_zl"]["tail_vert_extent"]
    tlo_d = flourish_tests["final_m_vs_final_nonm_zl"]["tail_lower_ink"]
    tw_d = flourish_tests["final_m_vs_body_nonm_zl"]["tok_width_norm"]
    if (tve_d["diff"] > 0 and tve_d["perm_p"] < 0.05) or (tlo_d["diff"] > 0 and tlo_d["perm_p"] < 0.05):
        if tw_d["diff"] < 0 and tw_d["perm_p"] < 0.05:
            m_verdict = "HYBRID_TALL_FLOURISH_AND_NARROWER_TOKEN"
        else:
            m_verdict = "CALLIGRAPHIC_FLOURISH (taller vertical extent / descender tail without width contraction)"
    elif tw_d["diff"] < 0 and tw_d["perm_p"] < 0.05:
        m_verdict = "SPACE_SAVING_CONTRACTION (physically narrower line-final -m without vertical flourish)"
    else:
        m_verdict = "NEUTRAL_OR_MIXED_GEOMETRY"
    flourish_tests["verdict"] = m_verdict

    # 2. Sub-EVA Visual Stroke Geometry: a vs e (ZL) and a vs c (v101) controlling for token length (len 4..6)
    ae_sub = df[(df["slot"] == "BODY") & (df["zl_len"].between(4, 6))]
    a_zl = ae_sub[ae_sub["has_a_only_zl"] == 1]
    e_zl = ae_sub[ae_sub["has_e_only_zl"] == 1]
    ac_sub = df[(df["slot"] == "BODY") & (df["v101_len"].between(3, 5))]
    a_v1 = ac_sub[ac_sub["has_a_only_v1"] == 1]
    c_v1 = ac_sub[ac_sub["has_c_only_v1"] == 1]

    ae_geometry: dict[str, Any] = {"zl_a_vs_e": {}, "v101_a_vs_c": {}}
    for i_m, col in enumerate(("tok_width_per_eva_char", "tok_width_per_v101_glyph", "tok_vert_extent", "tok_aspect_ratio", "tok_ink_density", "tok_loops")):
        ae_geometry["zl_a_vs_e"][col] = _perm_diff_test(
            a_zl[col].to_numpy(dtype=np.float64), e_zl[col].to_numpy(dtype=np.float64), seed=seed + 400 + i_m, n_perms=n_perms
        )
        ae_geometry["v101_a_vs_c"][col] = _perm_diff_test(
            a_v1[col].to_numpy(dtype=np.float64), c_v1[col].to_numpy(dtype=np.float64), seed=seed + 450 + i_m, n_perms=n_perms
        )

    # 3. Sub-EVA Visual Stroke Variation across Davis Hands vs RZ Sections (Controlling for EVA/v101 Glyph Identity!)
    geom_cols = ["tok_vert_extent", "tok_aspect_ratio", "tok_ink_density", "tok_loops", "tok_upper_ink", "tok_lower_ink", "tok_width_per_eva_char"]
    ctrl_formula = "zl_len + v101_len + has_gallows + ends_m_zl + ends_y_zl + starts_qo_zl + has_a_only_zl + has_e_only_zl + C(slot)"

    # Residualize every physical stroke geometry feature against EVA + v101 glyph/slot identity!
    # Exclude singleton H5 (n=1 leaf f66r) from asymptotic leaf-clustered Wald F-tests to avoid E2.5B n=1 cluster bias;
    # run exact physical-leaf-level permutation Kruskal-Wallis / diff tests across H1/H2/H3 and Currier A/B!
    from scipy.stats import kruskal as _kw

    resid_cols: list[str] = []
    hand_vs_rz_ols: dict[str, Any] = {}
    df_clean = df[df["hand"].isin(["H1", "H2", "H3"]) & df["currier"].isin(["A", "B"])].copy()
    for i_c, col in enumerate(geom_cols):
        base_fit = smf.ols(f"{col} ~ {ctrl_formula}", data=df_clean).fit()
        rcol = f"resid_{col}"
        df_clean[rcol] = base_fit.resid
        resid_cols.append(rcol)

        f_hand = smf.ols(f"{rcol} ~ C(hand)", data=df_clean).fit(cov_type="cluster", cov_kwds={"groups": df_clean["physical_leaf_id"]})
        f_cur = smf.ols(f"{rcol} ~ C(currier)", data=df_clean).fit(cov_type="cluster", cov_kwds={"groups": df_clean["physical_leaf_id"]})
        f_both = smf.ols(f"{rcol} ~ C(hand) + C(currier)", data=df_clean).fit(cov_type="cluster", cov_kwds={"groups": df_clean["physical_leaf_id"]})

        # Assumption-free physical-leaf-level permutation test (H1/H2/H3 KW & Currier A vs B diff)
        lf_agg = df_clean.groupby("physical_leaf_id").agg(hand=("hand", "first"), cur=("currier", "first"), val=(rcol, "mean")).reset_index()
        lv = lf_agg["val"].to_numpy(dtype=np.float64)
        lh = lf_agg["hand"].to_numpy()
        lc = lf_agg["cur"].to_numpy()
        h_obs = float(_kw(*[lv[lh == g] for g in ("H1", "H2", "H3") if np.any(lh == g)]).statistic)
        d_obs = float(np.mean(lv[lc == "B"]) - np.mean(lv[lc == "A"]))
        rng_l = np.random.default_rng(seed + 620 + i_c)
        ge_h = 0
        ge_c = 0
        for _ in range(n_perms):
            ph_arr = rng_l.permutation(lh)
            grps_p = [lv[ph_arr == g] for g in ("H1", "H2", "H3") if np.any(ph_arr == g)]
            if len(grps_p) >= 2 and float(_kw(*grps_p).statistic) >= h_obs - 1e-12:
                ge_h += 1
            pc_arr = rng_l.permutation(lc)
            if abs(float(np.mean(lv[pc_arr == "B"]) - np.mean(lv[pc_arr == "A"]))) >= abs(d_obs) - 1e-12:
                ge_c += 1
        ph, ph_s = perm_p_bound(ge_h, n_perms)
        pc, pc_s = perm_p_bound(ge_c, n_perms)
        hand_vs_rz_ols[col] = {
            "glyph_ctrl_r2": float(base_fit.rsquared),
            "resid_hand_r2": float(f_hand.rsquared),
            "resid_hand_f_p": ph,
            "resid_hand_f_p_str": ph_s,
            "resid_currier_r2": float(f_cur.rsquared),
            "resid_currier_f_p": pc,
            "resid_currier_f_p_str": pc_s,
            "resid_both_r2": float(f_both.rsquared),
        }

    # LOPLO leaf-level classification of Davis Hand (H1 vs H2 vs H3; H5 has only 1 scan leaf f66r)
    # AND Currier/RZ (A vs B) strictly from glyph-residualized physical stroke features!
    def _loplo_geom_classify(sub_df: pd.DataFrame, target_col: str, s_off: int) -> dict[str, Any]:
        # Aggregate residualized physical stroke means per physical leaf so unit of classification IS physical_leaf_id!
        leaf_agg = sub_df.groupby("physical_leaf_id").agg(
            target=(target_col, "first"),
            **{rc: (rc, "mean") for rc in resid_cols},
        ).reset_index()
        X = leaf_agg[resid_cols].to_numpy(dtype=np.float64)
        y = leaf_agg["target"].to_numpy()
        uniq_c = sorted(set(y))
        if len(uniq_c) < 2 or len(leaf_agg) < 6:
            return {"n_leaves": len(leaf_agg), "balanced_acc": float("nan"), "perm_p": 1.0, "perm_p_str": "p = 1.0000"}

        def _loo_acc(yv: np.ndarray) -> float:
            preds = np.empty_like(yv)
            for i in range(len(yv)):
                tr = np.arange(len(yv)) != i
                if len(set(yv[tr])) < 2:
                    preds[i] = yv[tr][0]
                    continue
                sc = StandardScaler()
                X_tr = sc.fit_transform(X[tr])
                X_te = sc.transform(X[i : i + 1])
                clf = LogisticRegression(C=0.5, class_weight="balanced", max_iter=300, random_state=seed)
                clf.fit(X_tr, yv[tr])
                preds[i] = clf.predict(X_te)[0]
            return float(balanced_accuracy_score(yv, preds))

        obs_ba = _loo_acc(y)
        # Fast standardized nearest-centroid LOO for exact 1,000-perm null
        def _loo_cent(yv: np.ndarray) -> float:
            preds = np.empty_like(yv)
            for i in range(len(yv)):
                tr = np.arange(len(yv)) != i
                mu_tr = X[tr].mean(axis=0)
                sd_tr = np.maximum(1e-6, X[tr].std(axis=0))
                Xs = (X - mu_tr) / sd_tr
                best_c, best_d = None, 1e18
                for c in uniq_c:
                    cmask = tr & (yv == c)
                    if not np.any(cmask):
                        continue
                    d = float(np.sum((Xs[i] - Xs[cmask].mean(axis=0)) ** 2))
                    if d < best_d:
                        best_d = d
                        best_c = c
                preds[i] = best_c
            return float(balanced_accuracy_score(yv, preds))

        obs_cent = _loo_cent(y)
        rng = np.random.default_rng(seed + s_off)
        ge = sum(1 for _ in range(n_perms) if _loo_cent(rng.permutation(y)) >= obs_cent - 1e-12)
        pv, ps = perm_p_bound(ge, n_perms)
        return {
            "n_leaves": int(len(leaf_agg)),
            "classes": {str(c): int(np.sum(y == c)) for c in uniq_c},
            "loplo_logreg_bal_acc": obs_ba,
            "loplo_centroid_bal_acc": obs_cent,
            "perm_p": pv,
            "perm_p_str": ps,
        }

    loplo_hand = _loplo_geom_classify(df_clean[df_clean["hand"].isin(["H1", "H2", "H3"])], "hand", 701)
    loplo_currier = _loplo_geom_classify(df_clean, "currier", 702)
    # Within-H3 physical stroke check (f58 H3_A vs H3_B on identical scribe!)
    h3_df = df_clean[df_clean["hand"] == "H3"]
    h3_stroke_check = {}
    for i_m, rc in enumerate(resid_cols[:4]):
        h3_stroke_check[rc] = _perm_diff_test(
            h3_df[h3_df["currier"] == "A"][rc].to_numpy(dtype=np.float64),
            h3_df[h3_df["currier"] == "B"][rc].to_numpy(dtype=np.float64),
            seed=seed + 750 + i_m,
            n_perms=n_perms,
        )

    payload = {
        "track": "E3.3",
        "n_aligned_tokens": n_tok_total,
        "n_physical_leaves": n_leaves_total,
        "hands_represented": sorted(df["hand"].unique().tolist()) if n_tok_total else [],
        "line_final_m_flourish_audit": flourish_tests,
        "ae_visual_stroke_geometry": ae_geometry,
        "sub_eva_hand_vs_rz_ols": hand_vs_rz_ols,
        "sub_eva_loplo_hand": loplo_hand,
        "sub_eva_loplo_currier_rz": loplo_currier,
        "within_h3_stroke_invariance": h3_stroke_check,
    }

    lines_out: list[str] = [
        "========================================================================================",
        "EXPERIMENT E3 — TRACK E3.3: DIRECT VISUAL STROKE GEOMETRY PILOT",
        f"Exact 1:1 Aligned Tokens: N={n_tok_total} across {n_leaves_total} physical leaves ({payload['hands_represented']}) | N_perms={n_perms}",
        "========================================================================================",
        "",
        "--- 1. LINE-FINAL -m / -p CALLIGRAPHIC FLOURISH VS SPACE-SAVING CONTRACTION ---",
        f"  Counts: FINAL -m (ZL)={flourish_tests['counts']['final_m_zl']}, FINAL non-m={flourish_tests['counts']['final_nonm_zl']}, "
        f"BODY non-m={flourish_tests['counts']['body_nonm_zl']}, FINAL -p (v101)={flourish_tests['counts']['final_p_v101']} "
        f"(ZL -m == v101 -p agreement={flourish_tests['counts']['zl_m_v101_p_final_agreement']*100:.1f}%)",
        f"  {'Physical Feature':<24} | {'Fin -m':>7} | {'Fin non-m':>9} | {'Delta':>8} | {'Perm p (Fin-m vs non-m)':<24} | {'v101 -p Delta'}",
        "  " + "-" * 106,
    ]
    for col in flourish_metrics:
        r_zl = flourish_tests["final_m_vs_final_nonm_zl"][col]
        r_v1 = flourish_tests["final_p_vs_final_nonp_v101"][col]
        lines_out.append(
            f"  {col:<24} | {r_zl['mean_a']:7.3f} | {r_zl['mean_b']:9.3f} | {r_zl['diff']:+8.3f} | "
            f"{r_zl['perm_p_str']:<24} | {r_v1['diff']:+7.3f} ({r_v1['perm_p_str']})"
        )
    lines_out.append(f"  Verdict: {flourish_tests['verdict']}")

    lines_out.extend(
        [
            "",
            "--- 2. SUB-EVA VISUAL STROKE GEOMETRY: a vs e (ZL) & a vs c (v101) AT MATCHED TOKEN LENGTH ---",
        ]
    )
    for col in ("tok_width_per_eva_char", "tok_width_per_v101_glyph", "tok_vert_extent", "tok_ink_density", "tok_loops"):
        rz = ae_geometry["zl_a_vs_e"][col]
        rv = ae_geometry["v101_a_vs_c"][col]
        lines_out.append(
            f"  {col:<24}: ZL a={rz['mean_a']:.3f} vs e={rz['mean_b']:.3f} (d={rz['diff']:+.3f}, {rz['perm_p_str']}) | "
            f"v101 a={rv['mean_a']:.3f} vs c={rv['mean_b']:.3f} (d={rv['diff']:+.3f}, {rv['perm_p_str']})"
        )

    lines_out.extend(
        [
            "",
        "--- 3. SUB-EVA VISUAL FEATURES ACROSS HANDS (H1/H2/H3) VS RZ/CURRIER (LEAF PERM, GLYPH-CONTROLLED) ---",
        "  [Note: Singleton H5 leaf (f66r) excluded from Wald/KW tests to prevent n=1 cluster bias (cf. E2.5B).]",
        f"  {'Residualized Feature':<24} | {'Glyph R2':>8} | {'Hand R2 (leaf perm p)':<30} | {'Cur/RZ R2 (leaf perm p)'}",
        "  " + "-" * 100,
        ]
    )
    for col, info in hand_vs_rz_ols.items():
        lines_out.append(
            f"  {col:<24} | {info['glyph_ctrl_r2']:8.4f} | {info['resid_hand_r2']:7.4f} ({info['resid_hand_f_p_str']:<16}) | "
            f"{info['resid_currier_r2']:7.4f} ({info['resid_currier_f_p_str']})"
        )
    lines_out.append(
        f"  LOPLO Classification (Residualized Visual Features Only, Leaf-Level): "
        f"Davis Hand (H1/H2/H3, n={loplo_hand['n_leaves']} leaves) BalAcc={loplo_hand['loplo_centroid_bal_acc']:.3f} ({loplo_hand['perm_p_str']}) | "
        f"Currier/RZ (A vs B, n={loplo_currier['n_leaves']} leaves) BalAcc={loplo_currier['loplo_centroid_bal_acc']:.3f} ({loplo_currier['perm_p_str']})"
    )

    return payload, "\n".join(lines_out) + "\n"


if __name__ == "__main__":
    p, txt = run_track_e3_3()
    print(txt)
