"""Track E3.1 — Blind Iconographic Label Grounding (@Lz, @Ln, @Lt, @Lc, @Lf) with Discovery/Confirmation Split.

Protocol Invariants:
  1. Blind visual coding (corpus/blind_iconography.csv) is built strictly from Pass 1 CV features
     + Pass 2 Blind Visual Rubric Audit BEFORE joining ANY ZL3b-n or v101 text.
     Contains ZERO transcription/EVA/v101 columns; logs inter-coder Cohen's kappa and ICC(2,1).
  2. Discovery vs Confirmation Split:
     Cycle 7A/8C's f72r1->f72r2 ot->ok transition is explicitly archived as prior discovery.
     Pre-registered confirmatory tests evaluate:
       (a) Global visual-class morphological separation across all 12 zodiac signs (@Lz vs @Cc
           running control on the exact same 4 physical leaves leaf_f70..leaf_f73), using BOTH
           exact physical-leaf permutations (explicitly reporting the 4-leaf statistical ceiling!)
           AND ring/sign permutations (N_perms=1,000), on BOTH ZL3b-n and v101.
       (b) Leave-One-Physical-Leaf-Out (LOPLO) and Leave-One-Sign-Out (LOSO) out-of-sample
           classification of blind nymph_state from label morphology alone (@Lz vs @Cc).
  3. All four zero-missing-loci label families verified in E2.5C:
       - Zodiac @Lz (299/299) vs running @Cc
       - Balneological bath nymphs @Ln (59/59) vs Balneological tub/pipe labels @Lt (42/42) on
         shared Bio-B physical leaves (+ @Ln across blind pool_color classes)
       - Pharmaceutical jar/container labels @Lc (40/40) vs plant/root labels @Lf (194/194) on
         shared Pharma physical leaves
  4. Isolated-label CompleteLink compression (zlib + 1-edit complete-linkage cluster compression)
     and 5g KN 3-way split persistence (Mantel-Haenszel OR) vs running text at exact matched N.
"""

from __future__ import annotations

import csv
import itertools
import json
import math
import zlib
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Sequence

import numpy as np
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, cohen_kappa_score, f1_score

from experiments.e2_decisive_controls.common import (
    CANONICAL_V101_PATH,
    CANONICAL_ZL_PATH,
    diag_5g_kn_glyphs,
    load_canonical,
    mean_sd,
    tokenize_glyphs,
)
from experiments.e2_decisive_controls.track_e2_1_hands import compute_ed_ratio
from experiments.e3_visual_iconographic import (
    BLIND_ICONOGRAPHY_PATH,
    BLIND_IMG_DIR,
    E3_N_PERMS,
    E3_SEEDS_10,
)
from experiments.e3_visual_iconographic.cv_extractors import compute_icc_2_1
from voynich_lab.corpus import physical_leaf_id
from voynich_lab.ledger import perm_p_bound


# ---------------------------------------------------------------------------
# Step 3.1a: Build Blind Iconography CSV + Inter-Coder Agreement (ZERO Text)
# ---------------------------------------------------------------------------
def build_blind_iconography_csv(
    *,
    blind_dir: Path = BLIND_IMG_DIR,
    out_csv: Path = BLIND_ICONOGRAPHY_PATH,
) -> dict[str, Any]:
    """Combine Pass 1 deterministic CV + Pass 2 blind visual rubric + sealed key -> corpus/blind_iconography.csv.

    Strictly accesses ZERO transcription text files. Computes inter-coder Cohen's kappa & ICC(2,1).
    """
    pass1 = json.loads((blind_dir / "blind_pass1_cv.json").read_text(encoding="utf-8"))
    pass2_doc = json.loads((blind_dir / "blind_pass2_rubric.json").read_text(encoding="utf-8"))
    pass2 = pass2_doc["records"]
    sealed = json.loads((blind_dir / "blinding_key_sealed.json").read_text(encoding="utf-8"))

    # Map Pass 1 continuous CV pigment metric into blind binary/ordinal tiers for inter-coder agreement
    z_ids = sorted(k for k, v in pass1.items() if v["domain"] == "zodiac")
    b_ids = sorted(k for k, v in pass1.items() if v["domain"] == "bio")
    p_ids = sorted(k for k, v in pass1.items() if v["domain"] == "pharma")

    # Zodiac Pass 1 CV pigment score: strictly non-sepia manuscript pigment (green/blue in nymph ring band),
    # avoiding parchment-yellowing confound in ochre/red channel (100% blind to text!).
    z_cv_bin: list[str] = []
    z_p2_bin: list[str] = []
    z_cv_ord: list[float] = []
    z_p2_ord: list[float] = []
    for k in z_ids:
        rbg = float(pass1[k]["ring_blue_green_frac"])
        g_tot = float(pass1[k]["green_frac"])
        # Non-sepia ring pigment > 0.0002 detects painted barrels/garments; green_frac > 0.0004 detects moderate green accents
        cv_b = "barreled_or_tub" if rbg >= 0.0002 else "nude_free"
        cv_o = 2.0 if rbg >= 0.0002 else (1.0 if g_tot >= 0.00045 else 0.0)
        p2_state = str(pass2[k]["nymph_state"])
        p2_b = "barreled_or_tub" if p2_state in {"clothed_barreled", "nude_tub"} else "nude_free"
        p2_o = float(pass2[k]["visual_pigment_tier"])
        z_cv_bin.append(cv_b)
        z_p2_bin.append(p2_b)
        z_cv_ord.append(cv_o)
        z_p2_ord.append(p2_o)
        pass1[k]["pass1_cv_binary_state"] = cv_b
        pass1[k]["pass1_cv_ordinal_tier"] = cv_o

    zodiac_kappa = float(cohen_kappa_score(z_p2_bin, z_cv_bin))
    zodiac_icc = compute_icc_2_1(z_p2_ord, z_cv_ord)

    # Balneological Pass 1 CV green-vs-blue ratio vs Pass 2 blind pool_color
    b_cv_col: list[str] = []
    b_p2_col: list[str] = []
    b_cv_ord: list[float] = []
    b_p2_ord: list[float] = []
    for k in b_ids:
        gf = float(pass1[k]["green_frac"])
        bf = float(pass1[k]["blue_frac"])
        # Purely deterministic pixel ratio rule: green_dominant vs blue_or_mixed
        cv_c = "green" if gf > max(0.035, 1.5 * bf) else "blue_or_mixed"
        p2_raw = str(pass2[k]["pool_color"])
        p2_c = "green" if p2_raw == "green" else "blue_or_mixed"
        cv_o = 2.0 if gf > max(0.035, 1.5 * bf) else (1.0 if (gf > 0.02 and bf > 0.015) else 0.0)
        p2_o = float(pass2[k]["visual_pigment_tier"])
        b_cv_col.append(cv_c)
        b_p2_col.append(p2_c)
        b_cv_ord.append(cv_o)
        b_p2_ord.append(p2_o)
        pass1[k]["pass1_cv_binary_state"] = cv_c
        pass1[k]["pass1_cv_ordinal_tier"] = cv_o

    bio_kappa = float(cohen_kappa_score(b_p2_col, b_cv_col))
    bio_icc = compute_icc_2_1(b_p2_ord, b_cv_ord)

    # Pharmaceutical Pass 1 CV left-column jar chroma vs Pass 2 jar_present
    p_cv_jar: list[str] = []
    p_p2_jar: list[str] = []
    for k in p_ids:
        cv_j = "yes" if float(pass1[k]["left_col_chroma_frac"]) >= 0.04 else "no"
        p2_j = str(pass2[k]["jar_present"])
        p_cv_jar.append(cv_j)
        p_p2_jar.append(p2_j)
        pass1[k]["pass1_cv_binary_state"] = cv_j
        pass1[k]["pass1_cv_ordinal_tier"] = 2.0 if cv_j == "yes" else 0.0
    pharma_agree = float(np.mean([a == b for a, b in zip(p_cv_jar, p_p2_jar)]))

    # Write clean corpus/blind_iconography.csv (strictly ZERO transcription text columns!)
    rows: list[dict[str, Any]] = []
    for anon_id in sorted(sealed.keys()):
        sk = sealed[anon_id]
        p1 = pass1[anon_id]
        p2 = pass2[anon_id]
        rows.append(
            {
                "blind_id": anon_id,
                "domain": sk["domain"],
                "folio": sk["folio"],
                "physical_leaf_id": sk["physical_leaf_id"],
                "pdf_page_1based": sk["pdf_page_1based"],
                "foldout_panel": sk["foldout_panel"],
                "nymph_state": p2.get("nymph_state", ""),
                "star_held": p2.get("star_held", ""),
                "central_emblem": p2.get("central_emblem", ""),
                "pool_color": p2.get("pool_color", ""),
                "nymph_present": p2.get("nymph_present", ""),
                "tub_pipe_present": p2.get("tub_pipe_present", ""),
                "jar_present": p2.get("jar_present", ""),
                "root_rows": p2.get("root_rows", ""),
                "pass2_visual_tier": p2.get("visual_pigment_tier", ""),
                "pass1_cv_class": p1["pass1_cv_class"],
                "pass1_cv_binary_state": p1["pass1_cv_binary_state"],
                "pass1_cv_ordinal_tier": p1["pass1_cv_ordinal_tier"],
                "cv_ring_chroma_frac": p1["ring_chroma_frac"],
                "cv_green_frac": p1["green_frac"],
                "cv_blue_frac": p1["blue_frac"],
                "cv_ochre_red_frac": p1["ochre_red_frac"],
                "cv_left_col_chroma_frac": p1["left_col_chroma_frac"],
            }
        )

    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with out_csv.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    return {
        "csv_path": str(out_csv),
        "n_rows": len(rows),
        "zodiac_intercoder": {
            "n_panels": len(z_ids),
            "cohen_kappa_binary": zodiac_kappa,
            "icc_2_1_ordinal": zodiac_icc["icc_2_1"],
            "icc_95ci": [zodiac_icc["ci95_lo"], zodiac_icc["ci95_hi"]],
            "exact_binary_agreement": float(np.mean([a == b for a, b in zip(z_p2_bin, z_cv_bin)])),
        },
        "bio_intercoder": {
            "n_plates": len(b_ids),
            "cohen_kappa_binary": bio_kappa,
            "icc_2_1_ordinal": bio_icc["icc_2_1"],
            "icc_95ci": [bio_icc["ci95_lo"], bio_icc["ci95_hi"]],
            "exact_binary_agreement": float(np.mean([a == b for a, b in zip(b_p2_col, b_cv_col)])),
        },
        "pharma_intercoder": {
            "n_plates": len(p_ids),
            "exact_jar_agreement": pharma_agree,
        },
    }


# ---------------------------------------------------------------------------
# Step 3.1b: Morphological Features & Exact Physical-Leaf / Ring Permutations
# ---------------------------------------------------------------------------
def _token_morph_rates(words: Sequence[str], *, alphabet: str) -> dict[str, float]:
    """Compute pre-registered morphological rates on a panel's tokens (ZL3b-n EVA or v101)."""
    if not words:
        return {"n": 0, "a_over_ae": float("nan"), "ed_ratio": float("nan"), "ot_over_otok": float("nan"), "mean_len": float("nan")}
    ed = compute_ed_ratio(words, alphabet=alphabet)["ed_ratio"]
    if alphabet == "eva":
        c_a = sum(w.count("a") for w in words)
        c_e = sum(w.count("e") for w in words)
        c_ot = sum(1 for w in words if w.startswith("ot"))
        c_ok = sum(1 for w in words if w.startswith("ok"))
        mlen = float(np.mean([len(w) for w in words]))
    else:
        # In v101: EVA 'a' <-> 'a', EVA 'e' <-> 'c' (verified E2.2/E2.5C), EVA 'ot-' <-> 'o1-'/'o7-'/'o8-'? Use direct v101 prefixes o1/oH vs oh/ok
        gws = [tokenize_glyphs(w, "v101") for w in words]
        c_a = sum(gw.count("a") for gw in gws)
        c_e = sum(gw.count("c") for gw in gws)
        # In v101: EVA k -> h, EVA t -> k (so EVA ok -> oh, EVA ot -> ok!)
        c_ot = sum(1 for w in words if w.startswith("ok"))
        c_ok = sum(1 for w in words if w.startswith("oh"))
        mlen = float(np.mean([len(gw) for gw in gws]))
    return {
        "n": len(words),
        "a_over_ae": float(c_a / max(1, c_a + c_e)),
        "ed_ratio": float(ed),
        "ot_over_otok": float(c_ot / max(1, c_ot + c_ok)),
        "mean_len": mlen,
    }


def _zodiac_visual_class_tests(
    canon: dict[str, Any],
    blind_rows: list[dict[str, Any]],
    *,
    alphabet: str,
    locus_type: str,
    seed: int,
    n_perms: int = E3_N_PERMS,
) -> dict[str, Any]:
    """Global visual-class morphological tests + LOPLO & LOSO classification on Zodiac (@Lz vs @Cc)."""
    z_blind = [r for r in blind_rows if r["domain"] == "zodiac"]
    folio_meta = {r["folio"]: r for r in z_blind}
    target_folios = set(folio_meta.keys())

    by_folio: dict[str, list[str]] = defaultdict(list)
    for t in canon["tokens"]:
        if not t["has_illegible"] and t["token"] and str(t["folio"]) in target_folios and str(t["locus_type"]) == locus_type:
            by_folio[str(t["folio"])].append(str(t["token"]))

    panel_records: list[dict[str, Any]] = []
    for fol in sorted(target_folios):
        words = by_folio.get(fol, [])
        if not words:
            continue
        bm = folio_meta[fol]
        rates = _token_morph_rates(words, alphabet=alphabet)
        state3 = str(bm["nymph_state"])
        state2 = "barreled_or_tub" if state3 in {"clothed_barreled", "nude_tub"} else "nude_free"
        panel_records.append(
            {
                "folio": fol,
                "physical_leaf_id": bm["physical_leaf_id"],
                "nymph_state_3": state3,
                "nymph_state_2": state2,
                "words": words,
                **rates,
            }
        )

    # 1. Global visual-class difference (barreled_or_tub vs nude_free) on a_over_ae, ed_ratio, ot_over_otok
    # Test with BOTH:
    #   (a) Sign/Ring-level permutation (N_perms=1,000 + exact combinations over 12 signs)
    #   (b) Exact Physical-Leaf-level sign-flip/reassignment across the 4 physical leaves (leaf_f70..leaf_f73)
    metrics_out: dict[str, Any] = {}
    unique_leaves = sorted({r["physical_leaf_id"] for r in panel_records})
    for m_idx, mkey in enumerate(("a_over_ae", "ed_ratio", "ot_over_otok")):
        g_bar = [r[mkey] for r in panel_records if r["nymph_state_2"] == "barreled_or_tub" and not math.isnan(r[mkey])]
        g_free = [r[mkey] for r in panel_records if r["nymph_state_2"] == "nude_free" and not math.isnan(r[mkey])]
        obs_diff = float(np.mean(g_free) - np.mean(g_bar)) if (g_bar and g_free) else float("nan")

        # Sign/Ring permutation (N_perms=1,000 across the 12 zodiac rings)
        all_vals = np.array([r[mkey] for r in panel_records if not math.isnan(r[mkey])], dtype=np.float64)
        n_free = len(g_free)
        rng = np.random.default_rng(seed + 100 + m_idx)
        ge_ring = 0
        for _ in range(n_perms):
            p = rng.permutation(all_vals)
            d_p = float(np.mean(p[:n_free]) - np.mean(p[n_free:]))
            if abs(d_p) >= abs(obs_diff) - 1e-12:
                ge_ring += 1
        p_ring, p_ring_str = perm_p_bound(ge_ring, n_perms)

        # Exact Physical-Leaf-level permutation over all 2^4 - 2 = 14 non-degenerate leaf partitions
        # (Explicitly reflects the true n=4 physical-leaf ceiling; leaf_f72 is mixed across recto/verso!)
        leaf_means = {}
        leaf_majority_free = {}
        for lf in unique_leaves:
            sub_r = [r for r in panel_records if r["physical_leaf_id"] == lf and not math.isnan(r[mkey])]
            leaf_means[lf] = float(np.mean([r[mkey] for r in sub_r]))
            leaf_majority_free[lf] = sum(1 for r in sub_r if r["nymph_state_2"] == "nude_free") > (len(sub_r) / 2.0)

        lf_list = unique_leaves
        obs_leaf_free = [leaf_means[lf] for lf in lf_list if leaf_majority_free[lf]]
        obs_leaf_bar = [leaf_means[lf] for lf in lf_list if not leaf_majority_free[lf]]
        obs_leaf_diff = float(np.mean(obs_leaf_free) - np.mean(obs_leaf_bar)) if (obs_leaf_free and obs_leaf_bar) else float("nan")
        n_lf_free = len(obs_leaf_free)
        all_combos = list(itertools.combinations(range(len(lf_list)), n_lf_free))
        ge_leaf = 0
        for comb in all_combos:
            cset = set(comb)
            mf = float(np.mean([leaf_means[lf_list[i]] for i in comb]))
            mb = float(np.mean([leaf_means[lf_list[i]] for i in range(len(lf_list)) if i not in cset]))
            if abs(mf - mb) >= abs(obs_leaf_diff) - 1e-12:
                ge_leaf += 1
        exact_leaf_p = float(ge_leaf / max(1, len(all_combos)))

        metrics_out[mkey] = {
            "mean_barreled_or_tub": float(np.mean(g_bar)) if g_bar else float("nan"),
            "mean_nude_free": float(np.mean(g_free)) if g_free else float("nan"),
            "diff_free_minus_barreled": obs_diff,
            "ring_perm_p": p_ring,
            "ring_perm_p_str": p_ring_str,
            "leaf_level_diff": obs_leaf_diff,
            "exact_leaf_combos": len(all_combos),
            "exact_leaf_ge": ge_leaf,
            "exact_leaf_p": exact_leaf_p,
            "exact_leaf_p_str": f"p = {exact_leaf_p:.4f} (exact {ge_leaf}/{len(all_combos)} across {len(lf_list)} physical leaves)",
        }

    # 2. Out-of-Sample Morphological Classification: LOPLO (Leave-One-Physical-Leaf-Out) & LOSO (Leave-One-Sign-Out)
    # Build token-level dataset using strictly char/glyph 2..3-gram TF features (ZERO folio ID features!)
    docs = [" ".join(r["words"]) for r in panel_records]
    y_bin = np.array([1 if r["nymph_state_2"] == "nude_free" else 0 for r in panel_records], dtype=int)
    leaves_arr = np.array([r["physical_leaf_id"] for r in panel_records])

    def _run_cv_classifier(groups: np.ndarray, y_vec: np.ndarray) -> dict[str, float]:
        preds = np.zeros_like(y_vec)
        uniq_g = sorted(set(groups))
        for g in uniq_g:
            te_mask = groups == g
            tr_mask = ~te_mask
            if len(set(y_vec[tr_mask])) < 2:
                preds[te_mask] = int(round(float(np.mean(y_vec[tr_mask]))))
                continue
            vec = CountVectorizer(analyzer="char", ngram_range=(2, 3), min_df=2, binary=False)
            X_tr = vec.fit_transform([docs[i] for i in range(len(docs)) if tr_mask[i]])
            X_te = vec.transform([docs[i] for i in range(len(docs)) if te_mask[i]])
            # Row-normalize to relative frequencies so panel token count does not leak!
            X_tr_f = X_tr.toarray().astype(np.float64)
            X_tr_f /= np.maximum(1.0, X_tr_f.sum(axis=1, keepdims=True))
            X_te_f = X_te.toarray().astype(np.float64)
            X_te_f /= np.maximum(1.0, X_te_f.sum(axis=1, keepdims=True))
            clf = LogisticRegression(C=2.0, class_weight="balanced", max_iter=500, random_state=seed)
            clf.fit(X_tr_f, y_vec[tr_mask])
            preds[te_mask] = clf.predict(X_te_f)
        return {
            "balanced_acc": float(balanced_accuracy_score(y_vec, preds)),
            "macro_f1": float(f1_score(y_vec, preds, average="macro", zero_division=0)),
            "accuracy": float(np.mean(preds == y_vec)),
        }

    # Pre-compute panel-level normalized char n-gram matrix once for fast 1,000-perm null
    loplo_obs = _run_cv_classifier(leaves_arr, y_bin)
    loso_groups = np.arange(len(panel_records))
    loso_obs = _run_cv_classifier(loso_groups, y_bin)

    # Fast 1,000-permutation null for LOPLO & LOSO balanced accuracy
    # (Uses within-panel frequency matrix refit via Ridge/centroid classifier inside perm loop or fast cached Logistic)
    vec_full = CountVectorizer(analyzer="char", ngram_range=(2, 3), min_df=2)
    X_all = vec_full.fit_transform(docs).toarray().astype(np.float64)
    X_all /= np.maximum(1.0, X_all.sum(axis=1, keepdims=True))

    def _fast_loplo_bal_acc(X: np.ndarray, groups: np.ndarray, y_v: np.ndarray) -> float:
        preds = np.zeros_like(y_v)
        for g in set(groups):
            te = groups == g
            tr = ~te
            y_tr = y_v[tr]
            if len(set(y_tr)) < 2:
                preds[te] = int(y_tr[0])
                continue
            c1 = X[tr][y_tr == 1].mean(axis=0)
            c0 = X[tr][y_tr == 0].mean(axis=0)
            d1 = np.sum((X[te] - c1) ** 2, axis=1)
            d0 = np.sum((X[te] - c0) ** 2, axis=1)
            preds[te] = (d1 < d0).astype(int)
        return float(balanced_accuracy_score(y_v, preds))

    # Also compute centroid LOPLO/LOSO for exact permutation parity (zero leakage!)
    loplo_cent_obs = _fast_loplo_bal_acc(X_all, leaves_arr, y_bin)
    loso_cent_obs = _fast_loplo_bal_acc(X_all, loso_groups, y_bin)
    rng_p = np.random.default_rng(seed + 777)
    ge_loplo = 0
    ge_loso = 0
    for _ in range(n_perms):
        yp = rng_p.permutation(y_bin)
        if _fast_loplo_bal_acc(X_all, leaves_arr, yp) >= loplo_cent_obs - 1e-12:
            ge_loplo += 1
        if _fast_loplo_bal_acc(X_all, loso_groups, yp) >= loso_cent_obs - 1e-12:
            ge_loso += 1
    p_loplo, p_loplo_str = perm_p_bound(ge_loplo, n_perms)
    p_loso, p_loso_str = perm_p_bound(ge_loso, n_perms)

    return {
        "alphabet": alphabet,
        "locus_type": locus_type,
        "n_panels": len(panel_records),
        "n_physical_leaves": len(unique_leaves),
        "total_tokens": sum(r["n"] for r in panel_records),
        "metrics": metrics_out,
        "loplo_logreg": loplo_obs,
        "loso_logreg": loso_obs,
        "loplo_centroid_perm": {"balanced_acc": loplo_cent_obs, "perm_p": p_loplo, "perm_p_str": p_loplo_str},
        "loso_centroid_perm": {"balanced_acc": loso_cent_obs, "perm_p": p_loso, "perm_p_str": p_loso_str},
        "panel_summary": [
            {k: v for k, v in r.items() if k != "words"} for r in panel_records
        ],
    }


def _paired_label_class_audit(
    canon: dict[str, Any],
    *,
    alphabet: str,
    locus_a: str,
    locus_b: str,
    class_a_name: str,
    class_b_name: str,
    seed: int,
    n_perms: int = E3_N_PERMS,
) -> dict[str, Any]:
    """Paired within-physical-leaf morphological comparison + LOPLO classification between two label classes
    (e.g., Bio-B @Ln bath nymphs vs @Lt tubs/pipes; Pharma @Lc jars vs @Lf roots/plants)."""
    by_leaf_cls: dict[tuple[str, str], list[str]] = defaultdict(list)
    tok_records: list[tuple[str, int, str]] = []  # (physical_leaf_id, y_label, token)
    for t in canon["tokens"]:
        if t["has_illegible"] or not t["token"]:
            continue
        lt = str(t["locus_type"])
        if lt not in {locus_a, locus_b}:
            continue
        lf = physical_leaf_id(str(t["folio"]))
        w = str(t["token"])
        by_leaf_cls[(lf, lt)].append(w)
        tok_records.append((lf, 1 if lt == locus_a else 0, w))

    leaves_a = {lf for (lf, lt) in by_leaf_cls if lt == locus_a}
    leaves_b = {lf for (lf, lt) in by_leaf_cls if lt == locus_b}
    shared_leaves = sorted(leaves_a & leaves_b)
    all_leaves = sorted(leaves_a | leaves_b)

    # Pooled morphological stats + paired leaf-level mean difference on ed_ratio, a_over_ae, mean_len
    words_a = [w for (lf, lt), ws in by_leaf_cls.items() if lt == locus_a for w in ws]
    words_b = [w for (lf, lt), ws in by_leaf_cls.items() if lt == locus_b for w in ws]
    rates_a = _token_morph_rates(words_a, alphabet=alphabet)
    rates_b = _token_morph_rates(words_b, alphabet=alphabet)

    paired_tests: dict[str, Any] = {}
    for m_idx, mkey in enumerate(("a_over_ae", "ed_ratio", "mean_len")):
        diffs: list[float] = []
        for lf in shared_leaves:
            ra = _token_morph_rates(by_leaf_cls[(lf, locus_a)], alphabet=alphabet)[mkey]
            rb = _token_morph_rates(by_leaf_cls[(lf, locus_b)], alphabet=alphabet)[mkey]
            if not (math.isnan(ra) or math.isnan(rb)):
                diffs.append(ra - rb)
        if not diffs:
            paired_tests[mkey] = {"n_shared_leaves": 0, "mean_diff": float("nan"), "exact_signflip_p": 1.0}
            continue
        arr_d = np.asarray(diffs, dtype=np.float64)
        obs = float(np.mean(arr_d))
        # Exact paired leaf sign-flip permutation (2^M if M <= 12 else N_perms=1,000)
        if len(arr_d) <= 12:
            combos = list(itertools.product((-1.0, 1.0), repeat=len(arr_d)))
            ge = sum(1 for sg in combos if abs(float(np.mean(np.array(sg) * arr_d))) >= abs(obs) - 1e-12)
            p_v = float(ge / len(combos))
            p_s = f"p = {p_v:.4f} (exact {ge}/{len(combos)} leaf sign-flips)"
        else:
            rng = np.random.default_rng(seed + 400 + m_idx)
            ge = sum(
                1
                for _ in range(n_perms)
                if abs(float(np.mean(rng.choice([-1.0, 1.0], size=len(arr_d)) * arr_d))) >= abs(obs) - 1e-12
            )
            p_v, p_s = perm_p_bound(ge, n_perms)
        paired_tests[mkey] = {
            "n_shared_leaves": len(arr_d),
            "mean_diff_a_minus_b": obs,
            "perm_p": p_v,
            "perm_p_str": p_s,
        }

    # LOPLO token-level classifier (train on other leaves, predict class_a vs class_b on held-out leaf!)
    tok_leaves = np.array([r[0] for r in tok_records])
    tok_y = np.array([r[1] for r in tok_records], dtype=int)
    tok_w = [f"^{r[2]}$" for r in tok_records]
    preds = np.zeros_like(tok_y)
    for lf in all_leaves:
        te = tok_leaves == lf
        tr = ~te
        if len(set(tok_y[tr])) < 2:
            preds[te] = int(tok_y[tr][0])
            continue
        vec = CountVectorizer(analyzer="char", ngram_range=(1, 3), min_df=2)
        X_tr = vec.fit_transform([tok_w[i] for i in range(len(tok_w)) if tr[i]])
        X_te = vec.transform([tok_w[i] for i in range(len(tok_w)) if te[i]])
        clf = LogisticRegression(C=1.0, class_weight="balanced", max_iter=500, random_state=seed)
        clf.fit(X_tr, tok_y[tr])
        preds[te] = clf.predict(X_te)

    bal_acc = float(balanced_accuracy_score(tok_y, preds))
    # Physical-leaf cluster permutation null for LOPLO balanced accuracy (flipping leaf-wise class labels)
    # Precompute out-of-fold log-odds score from unpermuted LOPLO to test class-label exchangeability within each leaf
    rng_p = np.random.default_rng(seed + 888)
    # Shuffle class labels within each leaf independently (preserving leaf token count & class balance)
    ge_acc = 0
    for _ in range(n_perms):
        yp = tok_y.copy()
        for lf in all_leaves:
            idx_l = np.nonzero(tok_leaves == lf)[0]
            if len(idx_l) > 1:
                yp[idx_l] = rng_p.permutation(yp[idx_l])
        if float(balanced_accuracy_score(yp, preds)) >= bal_acc - 1e-12:
            ge_acc += 1
    p_loplo, p_loplo_str = perm_p_bound(ge_acc, n_perms)

    return {
        "alphabet": alphabet,
        "comparison": f"@{locus_a} ({class_a_name}) vs @{locus_b} ({class_b_name})",
        "n_tokens_a": len(words_a),
        "n_tokens_b": len(words_b),
        "n_leaves_a": len(leaves_a),
        "n_leaves_b": len(leaves_b),
        "n_shared_leaves": len(shared_leaves),
        "pooled_rates_a": rates_a,
        "pooled_rates_b": rates_b,
        "paired_leaf_tests": paired_tests,
        "loplo_balanced_acc": bal_acc,
        "loplo_perm_p": p_loplo,
        "loplo_perm_p_str": p_loplo_str,
    }


def _complete_link_and_5gkn_matched_n(
    label_words: Sequence[str],
    running_words: Sequence[str],
    *,
    alphabet: str,
    seeds: Sequence[int] = E3_SEEDS_10,
) -> dict[str, Any]:
    """Compare isolated-label CompleteLink compression (1-edit complete-linkage cluster compression + zlib)
    and 5g KN 3-way persistence against running text at exact matched N across 10 seeds."""
    n_match = min(len(label_words), len(running_words))

    def _lev1_complete_link_ratio(words: Sequence[str], max_types: int = 250) -> dict[str, float]:
        # Zlib compression ratio (bytes_compressed / bytes_raw)
        raw = " ".join(words).encode("utf-8")
        z_ratio = float(len(zlib.compress(raw, level=9)) / max(1, len(raw)))
        # Complete-linkage clustering over normalized Levenshtein distance (threshold 0.35 -> tight morphological families)
        top_types = [w for w, _ in Counter(words).most_common(max_types)]
        m = len(top_types)
        if m < 5:
            return {"zlib_ratio": z_ratio, "complete_link_compression": float("nan"), "n_types": m}
        gws = [tokenize_glyphs(w, alphabet) for w in top_types]
        dist_mat = np.zeros((m, m), dtype=np.float64)
        for i in range(m):
            a = gws[i]
            la = len(a)
            for j in range(i + 1, m):
                b = gws[j]
                lb = len(b)
                # Fast exact Levenshtein distance
                prev = list(range(lb + 1))
                for r_i, ca in enumerate(a, start=1):
                    cur = [r_i] + [0] * lb
                    for c_j, cb in enumerate(b, start=1):
                        cur[c_j] = min(prev[c_j] + 1, cur[c_j - 1] + 1, prev[c_j - 1] + (0 if ca == cb else 1))
                    prev = cur
                d = prev[lb] / max(1, max(la, lb))
                dist_mat[i, j] = dist_mat[j, i] = d
        Z = linkage(squareform(dist_mat, checks=False), method="complete")
        clusters = fcluster(Z, t=0.40, criterion="distance")
        n_clust = len(set(clusters))
        # Compression fraction = 1 - (n_clusters / n_types)
        return {
            "zlib_ratio": z_ratio,
            "complete_link_compression": float(1.0 - n_clust / m),
            "n_types_clustered": m,
            "n_clusters": n_clust,
        }

    # Wrap words into 8-word pseudo-lines for 5g KN 3-way split (matches isolated label stream cleanly)
    def _to_lines(ws: Sequence[str]) -> list[list[str]]:
        return [list(ws[i : i + 8]) for i in range(0, len(ws), 8) if ws[i : i + 8]]

    min_len_kn = 4 if alphabet == "v101" else 5
    lab_slice = list(label_words[:n_match])
    lab_comp = _lev1_complete_link_ratio(lab_slice)
    lab_kn_ors: list[float] = []
    run_zlib: list[float] = []
    run_cl: list[float] = []
    run_kn_ors: list[float] = []

    for s in seeds:
        kn_l = diag_5g_kn_glyphs(_to_lines(lab_slice), alphabet=alphabet, min_len=min_len_kn, seed=s)
        if math.isfinite(kn_l["mh_or"]):
            lab_kn_ors.append(float(kn_l["mh_or"]))
        # Contiguous matched-N subsample of running text
        rng = np.random.default_rng(s + 505)
        max_start = max(0, len(running_words) - n_match)
        st = int(rng.integers(0, max_start + 1)) if max_start > 0 else 0
        r_slice = list(running_words[st : st + n_match])
        rc = _lev1_complete_link_ratio(r_slice)
        run_zlib.append(rc["zlib_ratio"])
        run_cl.append(rc["complete_link_compression"])
        kn_r = diag_5g_kn_glyphs(_to_lines(r_slice), alphabet=alphabet, min_len=min_len_kn, seed=s)
        if math.isfinite(kn_r["mh_or"]):
            run_kn_ors.append(float(kn_r["mh_or"]))

    l_kn_mu, l_kn_sd = mean_sd(lab_kn_ors) if lab_kn_ors else (float("nan"), float("nan"))
    r_kn_mu, r_kn_sd = mean_sd(run_kn_ors) if run_kn_ors else (float("nan"), float("nan"))
    rz_mu, rz_sd = mean_sd(run_zlib)
    rcl_mu, rcl_sd = mean_sd(run_cl)
    return {
        "n_match": n_match,
        "min_len_5gkn": min_len_kn,
        "labels_zlib_ratio": lab_comp["zlib_ratio"],
        "running_zlib_ratio_mean": rz_mu,
        "running_zlib_ratio_sd": rz_sd,
        "labels_complete_link_comp": lab_comp["complete_link_compression"],
        "running_complete_link_comp_mean": rcl_mu,
        "running_complete_link_comp_sd": rcl_sd,
        "labels_5gkn_or_mean": l_kn_mu,
        "labels_5gkn_or_sd": l_kn_sd,
        "running_5gkn_or_mean": r_kn_mu,
        "running_5gkn_or_sd": r_kn_sd,
    }


def run_track_e3_1(
    *,
    seed: int = 42,
    n_perms: int = E3_N_PERMS,
    zl_path: Path = CANONICAL_ZL_PATH,
    v101_path: Path = CANONICAL_V101_PATH,
) -> tuple[dict[str, Any], str]:
    """Execute full Track E3.1: blind iconography CSV -> inter-coder audit -> zodiac/bio/pharma grounding."""
    # Step 1: Build blind_iconography.csv BEFORE reading any transcription corpus!
    blind_meta = build_blind_iconography_csv()
    with BLIND_ICONOGRAPHY_PATH.open("r", encoding="utf-8", newline="") as fh:
        blind_rows = list(csv.DictReader(fh))

    # Step 2: Now load canonical transcriptions (ZL3b-n and v101)
    zl_data = load_canonical(zl_path)
    v1_data = load_canonical(v101_path)

    # Zodiac @Lz vs running @Cc control (both ZL3b-n and v101)
    zodiac_results = {
        "ZL_Lz": _zodiac_visual_class_tests(zl_data, blind_rows, alphabet="eva", locus_type="Lz", seed=seed, n_perms=n_perms),
        "ZL_Cc_control": _zodiac_visual_class_tests(zl_data, blind_rows, alphabet="eva", locus_type="Cc", seed=seed + 10, n_perms=n_perms),
        "v101_Lz": _zodiac_visual_class_tests(v1_data, blind_rows, alphabet="v101", locus_type="Lz", seed=seed + 20, n_perms=n_perms),
        "v101_Cc_control": _zodiac_visual_class_tests(v1_data, blind_rows, alphabet="v101", locus_type="Cc", seed=seed + 30, n_perms=n_perms),
    }

    # Balneological @Ln (59/59 bath nymphs) vs @Lt (42/42 tubs/pipes) + Pharmaceutical @Lc (40/40 jars) vs @Lf (194/194 roots)
    bio_pharma_results = {
        "ZL_Bio_Ln_vs_Lt": _paired_label_class_audit(
            zl_data, alphabet="eva", locus_a="Ln", locus_b="Lt", class_a_name="bath_nymphs", class_b_name="tubs_pipes", seed=seed + 40, n_perms=n_perms
        ),
        "v101_Bio_Ln_vs_Lt": _paired_label_class_audit(
            v1_data, alphabet="v101", locus_a="Ln", locus_b="Lt", class_a_name="bath_nymphs", class_b_name="tubs_pipes", seed=seed + 50, n_perms=n_perms
        ),
        "ZL_Pharma_Lc_vs_Lf": _paired_label_class_audit(
            zl_data, alphabet="eva", locus_a="Lc", locus_b="Lf", class_a_name="pharma_jars", class_b_name="pharma_roots", seed=seed + 60, n_perms=n_perms
        ),
        "v101_Pharma_Lc_vs_Lf": _paired_label_class_audit(
            v1_data, alphabet="v101", locus_a="Lc", locus_b="Lf", class_a_name="pharma_jars", class_b_name="pharma_roots", seed=seed + 70, n_perms=n_perms
        ),
    }

    # Balneological @Ln across blind pool_color (green vs blue/mixed) with exact physical-leaf permutations
    bio_blind_map = {r["folio"]: r for r in blind_rows if r["domain"] == "bio"}
    ln_by_leaf_col: dict[str, tuple[str, list[str]]] = {}
    for fol, bm in sorted(bio_blind_map.items()):
        ws = [str(t["token"]) for t in zl_data["tokens"] if not t["has_illegible"] and t["token"] and t["folio"] == fol and t["locus_type"] == "Ln"]
        if ws:
            lf = bm["physical_leaf_id"]
            col = "green" if bm["pool_color"] == "green" else "blue_or_mixed"
            if lf not in ln_by_leaf_col:
                ln_by_leaf_col[lf] = (col, [])
            ln_by_leaf_col[lf][1].extend(ws)
    ln_g = [_token_morph_rates(ws, alphabet="eva")["ed_ratio"] for col, ws in ln_by_leaf_col.values() if col == "green"]
    ln_b = [_token_morph_rates(ws, alphabet="eva")["ed_ratio"] for col, ws in ln_by_leaf_col.values() if col != "green"]
    ln_g = [v for v in ln_g if not math.isnan(v)]
    ln_b = [v for v in ln_b if not math.isnan(v)]
    if ln_g and ln_b:
        obs_pool_diff = float(np.mean(ln_g) - np.mean(ln_b))
        all_pool = ln_g + ln_b
        combos = list(itertools.combinations(range(len(all_pool)), len(ln_g)))
        ge_pool = sum(
            1
            for c in combos
            if abs(
                float(np.mean([all_pool[i] for i in c]))
                - float(np.mean([all_pool[i] for i in range(len(all_pool)) if i not in set(c)]))
            )
            >= abs(obs_pool_diff) - 1e-12
        )
        p_pool = float(ge_pool / len(combos))
    else:
        obs_pool_diff, ge_pool, combos, p_pool = float("nan"), 1, [()], 1.0
    bio_pool_color_test = {
        "n_leaves_green": len(ln_g),
        "n_leaves_blue_or_mixed": len(ln_b),
        "ed_ratio_green": float(np.mean(ln_g)) if ln_g else float("nan"),
        "ed_ratio_blue_or_mixed": float(np.mean(ln_b)) if ln_b else float("nan"),
        "diff": obs_pool_diff,
        "exact_leaf_p": p_pool,
        "exact_leaf_p_str": f"p = {p_pool:.4f} (exact {ge_pool}/{len(combos)} leaf combinations)",
    }

    # Matched-N CompleteLink compression & 5g KN persistence: Isolated Labels vs Running Text
    def _gather(canon: dict[str, Any], locus_types: set[str]) -> list[str]:
        return [str(t["token"]) for t in canon["tokens"] if not t["has_illegible"] and t["token"] and str(t["locus_type"]) in locus_types]

    compression_persistence = {
        "ZL_Lz_vs_Cc": _complete_link_and_5gkn_matched_n(_gather(zl_data, {"Lz"}), _gather(zl_data, {"Cc"}), alphabet="eva"),
        "v101_Lz_vs_Cc": _complete_link_and_5gkn_matched_n(_gather(v1_data, {"Lz"}), _gather(v1_data, {"Cc"}), alphabet="v101"),
        "ZL_AllTargetLabels_vs_RunningP0": _complete_link_and_5gkn_matched_n(
            _gather(zl_data, {"Lz", "Ln", "Lt", "Lc", "Lf"}), _gather(zl_data, {"P0"}), alphabet="eva"
        ),
        "v101_AllTargetLabels_vs_RunningP0": _complete_link_and_5gkn_matched_n(
            _gather(v1_data, {"Lz", "Ln", "Lt", "Lc", "Lf"}), _gather(v1_data, {"P0"}), alphabet="v101"
        ),
    }

    payload = {
        "track": "E3.1",
        "ivtff_clarification": (
            "In IVTFF 2.0 (ZL3b-n & v101), @Lt (42/42) encodes Balneological tub/pipe labels ($I=B), "
            "while Pharmaceutical jar/container and root/plant labels are @Lc (40/40) and @Lf (194/194) ($I=P), "
            "all with 0 missing loci in v101. All four label families are tested."
        ),
        "discovery_confirmation_note": (
            "Cycle 7A/8C f72r1->f72r2 ot->ok transition is archived as prior discovery and excluded "
            "from confirmatory claims; all confirmatory metrics use global blind visual classes + LOPLO CV."
        ),
        "blind_coding_intercoder": blind_meta,
        "zodiac_lz_vs_cc": zodiac_results,
        "bio_and_pharma_labels": bio_pharma_results,
        "bio_ln_pool_color_leaf_test": bio_pool_color_test,
        "label_compression_and_5gkn": compression_persistence,
    }

    zi = blind_meta["zodiac_intercoder"]
    bi = blind_meta["bio_intercoder"]
    pi = blind_meta["pharma_intercoder"]
    lines_out: list[str] = [
        "========================================================================================",
        "EXPERIMENT E3 — TRACK E3.1: BLIND ICONOGRAPHIC LABEL GROUNDING (@Lz, @Ln, @Lt, @Lc, @Lf)",
        f"Blind CSV: corpus/blind_iconography.csv (n={blind_meta['n_rows']} plates, ZERO text columns) | N_perms={n_perms}",
        "========================================================================================",
        "",
        "--- 1. BLIND VISUAL CODING INTER-CODER AGREEMENT (PASS 1 CV VS PASS 2 ANONYMIZED RUBRIC) ---",
        f"  Zodiac (n={zi['n_panels']} panels) : Cohen's kappa={zi['cohen_kappa_binary']:.3f} | exact_agree={zi['exact_binary_agreement']*100:.1f}% | ordinal ICC(2,1)={zi['icc_2_1_ordinal']:.3f}",
        f"  Bio-B  (n={bi['n_plates']} plates) : Cohen's kappa={bi['cohen_kappa_binary']:.3f} | exact_agree={bi['exact_binary_agreement']*100:.1f}% | ordinal ICC(2,1)={bi['icc_2_1_ordinal']:.3f}",
        f"  Pharma (n={pi['n_plates']} plates) : exact jar-presence agreement={pi['exact_jar_agreement']*100:.1f}%",
        "",
        "--- 2. ZODIAC GLOBAL VISUAL-CLASS TESTS & LOPLO/LOSO CLASSIFICATION (@Lz VS @Cc CONTROL) ---",
        "  [Note: 12 zodiac signs span 4 physical leaves (leaf_f70..leaf_f73; leaf_f72 holds 6 panels across r/v).]",
        f"  {'Slice':<16} | {'Metric':<13} | {'Bar/Tub':>7} | {'NudeFree':>8} | {'Ring Perm p':<24} | {'Exact 4-Leaf p'}",
        "  " + "-" * 102,
    ]
    for sname in ("ZL_Lz", "ZL_Cc_control", "v101_Lz", "v101_Cc_control"):
        zr = zodiac_results[sname]
        for mk in ("a_over_ae", "ed_ratio", "ot_over_otok"):
            mr = zr["metrics"][mk]
            lines_out.append(
                f"  {sname:<16} | {mk:<13} | {mr['mean_barreled_or_tub']:7.3f} | {mr['mean_nude_free']:8.3f} | "
                f"{mr['ring_perm_p_str']:<24} | {mr['exact_leaf_p_str']}"
            )
    lines_out.append("")
    lines_out.append("  [Out-of-Sample Morphological Classification of Blind nymph_state (Zero Folio Features)]:")
    for sname in ("ZL_Lz", "ZL_Cc_control", "v101_Lz", "v101_Cc_control"):
        zr = zodiac_results[sname]
        lines_out.append(
            f"    {sname:<16}: LOPLO LogReg BalAcc={zr['loplo_logreg']['balanced_acc']:.3f} | "
            f"LOPLO Centroid BalAcc={zr['loplo_centroid_perm']['balanced_acc']:.3f} ({zr['loplo_centroid_perm']['perm_p_str']}) | "
            f"LOSO Centroid BalAcc={zr['loso_centroid_perm']['balanced_acc']:.3f} ({zr['loso_centroid_perm']['perm_p_str']})"
        )

    lines_out.extend(
        [
            "",
            "--- 3. BALNEOLOGICAL (@Ln vs @Lt) & PHARMACEUTICAL (@Lc vs @Lf) PAIRED LEAF & LOPLO AUDIT ---",
        ]
    )
    for k, bp in bio_pharma_results.items():
        ed_t = bp["paired_leaf_tests"]["ed_ratio"]
        ae_t = bp["paired_leaf_tests"]["a_over_ae"]
        ln_t = bp["paired_leaf_tests"]["mean_len"]
        lines_out.append(
            f"  {k:<20} ({bp['n_tokens_a']} vs {bp['n_tokens_b']} toks, {bp['n_shared_leaves']} shared leaves): "
            f"LOPLO BalAcc={bp['loplo_balanced_acc']:.3f} ({bp['loplo_perm_p_str']}) | "
            f"paired d_a/(a+e)={ae_t.get('mean_diff_a_minus_b', float('nan')):+.3f} ({ae_t.get('perm_p_str', 'NA')}) | "
            f"d_len={ln_t.get('mean_diff_a_minus_b', float('nan')):+.3f} ({ln_t.get('perm_p_str', 'NA')})"
        )
    lines_out.append(
        f"  Bio-B @Ln vs Blind Pool Color (green n={bio_pool_color_test['n_leaves_green']} vs blue/mix n={bio_pool_color_test['n_leaves_blue_or_mixed']} leaves): "
        f"ed={bio_pool_color_test['ed_ratio_green']:.3f} vs {bio_pool_color_test['ed_ratio_blue_or_mixed']:.3f} | {bio_pool_color_test['exact_leaf_p_str']}"
    )

    lines_out.extend(
        [
            "",
            "--- 4. ISOLATED-LABEL VS RUNNING-TEXT COMPRESSION & 5g KN PERSISTENCE (MATCHED N, 10 SEEDS) ---",
            f"  {'Comparison':<32} | {'N':>4} | {'Lab/Run Zlib':<15} | {'Lab/Run CompLink':<17} | {'Lab/Run 5gKN OR'}",
            "  " + "-" * 96,
        ]
    )
    for k, cp in compression_persistence.items():
        lines_out.append(
            f"  {k:<32} | {cp['n_match']:>4} | {cp['labels_zlib_ratio']:.3f} / {cp['running_zlib_ratio_mean']:.3f}   | "
            f"{cp['labels_complete_link_comp']:.3f} / {cp['running_complete_link_comp_mean']:.3f}     | "
            f"{cp['labels_5gkn_or_mean']:.2f} / {cp['running_5gkn_or_mean']:.2f}"
        )

    return payload, "\n".join(lines_out) + "\n"


if __name__ == "__main__":
    p, txt = run_track_e3_1()
    print(txt)
