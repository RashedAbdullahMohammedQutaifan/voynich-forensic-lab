"""Probe H1 — Alberti-Style Gallows Key-Indicator Demultiplexing (Hunter Sprint 1).

Tests whether ornate paragraph-initial gallows (p, f, k, t in ZL3b-n; empirically aligned
atomic glyphs in v101) act as Alberti-style key/table indicators governing the substitution
table of the paragraph body.

Strict Anti-Mirage & Anti-Leakage Architecture:
  1. Two stripping variants:
       - strip_line1 (primary): label by first gallows in Line 1, then STRICTLY STRIP ALL OF LINE 1.
       - strip_tok1 (secondary): label by first gallows in Token 1, then STRICTLY STRIP TOKEN 1
         (isolates Voynich's known Line-1 calligraphic top-line effect from whole-paragraph keying).
  2. Homogeneous target units across BOTH ZL3b-n and v101:
       (a) Q20_H3_B (Quire 20 Starred-B, H3)
       (b) Q13_H2_B (Quire 13 Bio-B, H2)
       (c) H1_A     (Hand 1 Currier A)
       (d) QT_B6    (single largest Q20 bifolio: f108r/v, f111r/v)
       (e) QM_B2    (single large Q13 bifolio: f76r/v, f83r/v)
  3. Paragraph-level exchangeability (N_perms = 1,000, exact (k+1)/(N+1) bounds, zero p = 0.0000),
     with BOTH unstratified AND within-folio stratified permutations on multi-folio units to
     separate folio-level drift from genuine within-folio Alberti key switching.
  4. Fast calibration controls (seed = 42) on exact Q20_H3_B paragraph skeleton:
       - Positive Control 1: Alberti-Naibbe (4 random Naibbe key permutations of Pliny NH XX Latin)
       - Positive Control 2: Alberti-Mono   (4 random monoalphabetic keys of Pliny NH XX Latin)
       - Negative Control  : S6_markov_affix_drift (AR(1) folio drift + random gallows tags)
"""

from __future__ import annotations

import csv
import json
import math
import random
import time
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np
import polars as pl
from scipy.stats import chi2_contingency
from sklearn.feature_extraction.text import TfidfTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score

from experiments.e1_calibration.control_texts import load_control_corpus
from experiments.e1_calibration.schemes import (
    MEDIEVAL_ALPHABET_23,
    OFFICIAL_NAIBBE_CSV,
    _normalize_medieval_23,
    load_official_naibbe_map,
)
from experiments.e2_5_hardening.s6_generator import generate_s6_markov_affix_drift
from experiments.e2_decisive_controls.common import (
    BOS_SYM,
    CANONICAL_V101_PATH,
    CANONICAL_ZL_PATH,
    EOS_SYM,
    SLOT_FSA_STATES,
    TenStateSlotFSA,
    _IDX_END,
    tokenize_glyphs,
)
from experiments.e2_decisive_controls.track_e2_1_hands import compute_ed_ratio
from experiments.e4_cryptanalysis import RZ_TABLE_PATH
from experiments.e4_cryptanalysis.controls_e4 import (
    ALPHA_23,
    generate_s3_labeled,
    permute_naibbe_glyph_map,
)
from experiments.hunter_sprints.sprint1 import LOGS_DIR, REPO_ROOT
from voynich_lab.corpus import load_canonical_polars
from voynich_lab.ledger import apply_bh_fdr, perm_p_bound

N_PERMS = 1000
SEED = 42
GALLOWS_ORDER: tuple[str, ...] = ("p", "f", "k", "t")

# Empirically verified EVA -> v101 gallows map (plain + benched gallows across 278 matched @P0/*P0 lines):
#   p / cph -> g, j, G, J
#   f / cfh -> f, u, w, F, U
#   k / ckh -> h, W, H
#   t / cth -> k, K
V101_GALLOWS_MAP: dict[str, str] = {
    "g": "p", "j": "p", "G": "p", "J": "p",
    "f": "f", "u": "f", "w": "f", "F": "f", "U": "f",
    "h": "k", "W": "k", "H": "k",
    "k": "t", "K": "t",
}


@dataclass
class ParagraphRec:
    folio: str
    paragraph_index: int
    first_line_id: str
    gallows: str
    line1_tokens: list[str]
    body_tokens: list[str]
    n_lines_total: int


def detect_first_gallows(tokens: Sequence[str], *, alphabet: str) -> str:
    """Return the first gallows glyph ('p', 'f', 'k', 't') in tokens, or 'none'."""
    for w in tokens:
        if alphabet == "eva":
            for ch in w:
                if ch in ("p", "f", "k", "t"):
                    return ch
        elif alphabet == "v101":
            for g in tokenize_glyphs(w, "v101"):
                mapped = V101_GALLOWS_MAP.get(g)
                if mapped is not None:
                    return mapped
        else:
            raise ValueError(f"Unsupported alphabet: {alphabet!r}")
    return "none"


def load_corpus_with_bifolio(canonical_path: Path) -> pl.DataFrame:
    """Load canonical.json / canonical_v101.json into Polars joined with quire_bifolio_id."""
    df = load_canonical_polars(canonical_path)
    rz_rows = list(csv.DictReader(RZ_TABLE_PATH.open("r", encoding="utf-8", newline="")))
    rz_df = pl.DataFrame(
        {
            "folio": [str(r["folio"]) for r in rz_rows],
            "quire_bifolio_id": [str(r.get("quire_bifolio_id", "")) for r in rz_rows],
        },
        schema={"folio": pl.String, "quire_bifolio_id": pl.String},
    )
    return df.join(rz_df, on="folio", how="left", validate="m:1").with_columns(
        pl.col("quire_bifolio_id").fill_null("")
    )


def extract_paragraphs(
    df: pl.DataFrame,
    *,
    unit_filter: pl.Expr,
    alphabet: str,
    strip_mode: str = "strip_line1",
    min_body_tokens: int = 5,
) -> tuple[list[ParagraphRec], dict[str, int]]:
    """Extract paragraph records with strict anti-leakage Line-1 or Token-1 stripping."""
    sub = (
        df.filter(
            (pl.col("text_class") == "running_paragraph")
            & (~pl.col("has_illegible"))
            & (pl.col("token").str.len_chars() > 0)
            & unit_filter
        )
        .sort(["token_id"])
    )

    # Group sequentially by (folio, paragraph_index) -> ordered line_seq
    by_para: dict[tuple[str, int], dict[int, tuple[str, list[str]]]] = {}
    para_order: list[tuple[str, int]] = []
    for row in sub.select(["folio", "paragraph_index", "line_seq", "line_id", "token"]).iter_rows():
        fol, pidx, lseq, lid, tok = str(row[0]), int(row[1]), int(row[2]), str(row[3]), str(row[4])
        pk = (fol, pidx)
        if pk not in by_para:
            by_para[pk] = {}
            para_order.append(pk)
        if lseq not in by_para[pk]:
            by_para[pk][lseq] = (lid, [])
        by_para[pk][lseq][1].append(tok)

    raw_counts: Counter[str] = Counter()
    kept: list[ParagraphRec] = []
    for pk in para_order:
        fol, pidx = pk
        lmap = by_para[pk]
        lseqs = sorted(lmap.keys())
        first_lid, line1 = lmap[lseqs[0]]
        if strip_mode == "strip_line1":
            g = detect_first_gallows(line1, alphabet=alphabet)
            body = [w for ls in lseqs[1:] for w in lmap[ls][1]]
            # Anti-leakage invariant: body comes strictly from lines[1:]
            assert len(body) == sum(len(lmap[ls][1]) for ls in lseqs[1:])
        elif strip_mode == "strip_tok1":
            g = detect_first_gallows(line1[:1], alphabet=alphabet)
            body = list(line1[1:]) + [w for ls in lseqs[1:] for w in lmap[ls][1]]
            assert len(body) == (len(line1) - 1) + sum(len(lmap[ls][1]) for ls in lseqs[1:])
        else:
            raise ValueError(f"Unknown strip_mode: {strip_mode!r}")

        raw_counts[g] += 1
        if g in GALLOWS_ORDER and len(body) >= min_body_tokens:
            kept.append(
                ParagraphRec(
                    folio=fol,
                    paragraph_index=pidx,
                    first_line_id=first_lid,
                    gallows=g,
                    line1_tokens=list(line1),
                    body_tokens=body,
                    n_lines_total=len(lseqs),
                )
            )

    return kept, dict(raw_counts)


# ---------------------------------------------------------------------------
# Fast Vectorized Statistical Primitives (Exact Multi-Class JSD, Chi2, ed_ratio, FSA, LOPO)
# ---------------------------------------------------------------------------
def _weighted_multiclass_jsd_bits(class_counts: np.ndarray) -> float:
    """Weighted multi-class Jensen-Shannon divergence (bits) == I(feature; class) >= 0."""
    totals = class_counts.sum(axis=1)
    n_tot = float(totals.sum())
    if n_tot <= 0.0:
        return 0.0
    col_sums = class_counts.sum(axis=0)
    mask_c = col_sums > 0.0
    if not np.any(mask_c):
        return 0.0
    p_pool = col_sums[mask_c] / n_tot
    h_pool = float(-np.sum(p_pool * np.log2(p_pool)))

    h_cond = 0.0
    for r in range(class_counts.shape[0]):
        nr = float(totals[r])
        if nr <= 0.0:
            continue
        row = class_counts[r, mask_c]
        nz = row > 0.0
        pr = row[nz] / nr
        h_cond += (nr / n_tot) * float(-np.sum(pr * np.log2(pr)))
    jsd = max(0.0, h_pool - h_cond)
    return float(jsd)


def _pearson_chi2_stat(class_counts: np.ndarray) -> float:
    """Exact Pearson chi-square statistic across active non-zero rows and columns."""
    r_sums = class_counts.sum(axis=1)
    c_sums = class_counts.sum(axis=0)
    rm = r_sums > 0.0
    cm = c_sums > 0.0
    if int(rm.sum()) < 2 or int(cm.sum()) < 2:
        return 0.0
    sub = class_counts[np.ix_(rm, cm)]
    rs = sub.sum(axis=1, keepdims=True)
    cs = sub.sum(axis=0, keepdims=True)
    tot = float(rs.sum())
    exp = (rs @ cs) / tot
    return float(np.sum((sub - exp) ** 2 / exp))


def _weighted_ed_var(ed_al_by_class: np.ndarray) -> tuple[float, np.ndarray]:
    """Weighted between-class variance of ed_ratio across classes."""
    den = ed_al_by_class[:, 0] + ed_al_by_class[:, 1]
    tot_den = float(den.sum())
    if tot_den <= 0.0:
        return 0.0, np.full(ed_al_by_class.shape[0], float("nan"))
    r_bar = float(ed_al_by_class[:, 0].sum()) / tot_den
    ratios = np.where(den > 0.0, ed_al_by_class[:, 0] / np.maximum(1.0, den), r_bar)
    w = den / tot_den
    var_w = float(np.sum(w * (ratios - r_bar) ** 2))
    return var_w, ratios


def _aggregate_by_class(X: np.ndarray, y: np.ndarray, n_classes: int) -> np.ndarray:
    """Fast aggregation: out[c] = sum_{i: y[i]==c} X[i]."""
    out = np.zeros((n_classes, X.shape[1]), dtype=np.float64)
    for c in range(n_classes):
        mask = y == c
        if np.any(mask):
            out[c] = X[mask].sum(axis=0)
    return out


def _lopo_mnb_bal_acc(X: np.ndarray, y: np.ndarray, n_classes: int, alpha: float = 1.0) -> float:
    """Exact Leave-One-Paragraph-Out Balanced Multinomial Naive Bayes (uniform class prior).

    Leaves paragraph i strictly out of class sum S[y[i]] before computing log-likelihoods.
    Balanced accuracy = mean per-class recall across the n_classes classes (chance = 1 / n_classes).
    """
    m_rows, n_feat = X.shape
    class_sums = _aggregate_by_class(X, y, n_classes)  # (C, F)
    class_totals = class_sums.sum(axis=1)  # (C,)
    denom_base = class_totals + alpha * n_feat

    # Precompute full log-probs (C, F) — only the single row c == y[i] changes when leaving i out!
    log_p_full = np.log((class_sums + alpha) / denom_base[:, None])  # (C, F)
    # Full score matrix (M, C) = X @ log_p_full.T
    scores = X @ log_p_full.T  # (M, C)

    # Exact leave-one-out correction on column y[i] for every paragraph i
    row_sums = X.sum(axis=1)
    row_idx = np.arange(m_rows)
    loo_counts = class_sums[y] - X  # (M, F)
    loo_denoms = np.maximum(1e-12, denom_base[y] - row_sums)  # (M,)
    loo_log_p = np.log((loo_counts + alpha) / loo_denoms[:, None])
    scores[row_idx, y] = np.sum(X * loo_log_p, axis=1)

    preds = np.argmax(scores, axis=1)
    recalls = np.empty(n_classes, dtype=np.float64)
    for c in range(n_classes):
        mask = y == c
        n_c = int(mask.sum())
        recalls[c] = float(np.sum(preds[mask] == c) / n_c) if n_c > 0 else 0.0
    return float(np.mean(recalls))


def _lopo_logreg_bal_acc(X: np.ndarray, y: np.ndarray, n_classes: int) -> float:
    """Independent scikit-learn TF-IDF + L2 balanced LogisticRegression exact LOPO check."""
    m_rows = X.shape[0]
    preds = np.empty(m_rows, dtype=np.int32)
    for i in range(m_rows):
        mask = np.ones(m_rows, dtype=bool)
        mask[i] = False
        tf = TfidfTransformer(norm="l2", use_idf=True, sublinear_tf=True)
        X_tr = tf.fit_transform(X[mask])
        X_te = tf.transform(X[i : i + 1])
        clf = LogisticRegression(
            C=1.0,
            class_weight="balanced",
            max_iter=600,
            solver="lbfgs",
            random_state=SEED,
        )
        clf.fit(X_tr, y[mask])
        preds[i] = int(clf.predict(X_te)[0])
    return float(balanced_accuracy_score(y, preds))


def _precompute_fsa_arc_matrix(
    paragraphs: Sequence[ParagraphRec],
    fsa: TenStateSlotFSA,
) -> tuple[np.ndarray, list[str]]:
    """Precompute exact expected 10-State Slot-FSA arc count matrix (M, n_arcs) per paragraph."""
    arc_list: list[tuple[int, int]] = []
    arc_names: list[str] = []
    for u, vs in fsa.allowed_next.items():
        for v in vs:
            arc_list.append((u, v))
            arc_names.append(f"{SLOT_FSA_STATES[u]}->{SLOT_FSA_STATES[v]}")
    arc_to_idx = {a: i for i, a in enumerate(arc_list)}
    n_arcs = len(arc_list)

    unique_words = {w for p in paragraphs for w in p.body_tokens}
    word_vec: dict[str, np.ndarray] = {}
    for w in unique_words:
        vec = np.zeros(n_arcs, dtype=np.float64)
        p_w, fwd, bwd, m_at = fsa._forward_backward_word(w)
        if p_w > 0.0:
            inv_p = 1.0 / p_w
            lw = len(w)
            for pos in range(lw):
                cur = fwd[pos]
                if not cur:
                    continue
                for s_v, ci, end_pos, _chunk in m_at[pos]:
                    b_v = bwd[end_pos].get(s_v, 0.0)
                    if b_v <= 0.0:
                        continue
                    e_p = fsa.emit_mat[s_v][ci]
                    for s_u, f_u in cur.items():
                        t_p = fsa.trans_mat[s_u][s_v]
                        if t_p > 0.0:
                            vec[arc_to_idx[(s_u, s_v)]] += inv_p * f_u * t_p * e_p * b_v
            for s_u, f_u in fwd[lw].items():
                t_end = fsa.trans_mat[s_u][_IDX_END]
                if t_end > 0.0:
                    vec[arc_to_idx[(s_u, _IDX_END)]] += inv_p * f_u * t_end
        word_vec[w] = vec

    X_fsa = np.zeros((len(paragraphs), n_arcs), dtype=np.float64)
    for i, p in enumerate(paragraphs):
        for w in p.body_tokens:
            X_fsa[i] += word_vec[w]
    return X_fsa, arc_names


def _precompute_glyph_bigram_matrix(
    paragraphs: Sequence[ParagraphRec],
    *,
    alphabet: str,
    top_k: int = 120,
) -> np.ndarray:
    """Build atomic-glyph bigram count matrix (M, K+1) for v101 structural profile."""
    bg_cnt: Counter[tuple[str, str]] = Counter()
    para_bgs: list[Counter[tuple[str, str]]] = []
    for p in paragraphs:
        c: Counter[tuple[str, str]] = Counter()
        for w in p.body_tokens:
            seq = (BOS_SYM,) + tokenize_glyphs(w, alphabet) + (EOS_SYM,)
            for j in range(len(seq) - 1):
                bg = (seq[j], seq[j + 1])
                c[bg] += 1
                bg_cnt[bg] += 1
        para_bgs.append(c)
    top_bgs = [bg for bg, _ in bg_cnt.most_common(top_k)]
    bg2i = {bg: i for i, bg in enumerate(top_bgs)}
    other_idx = len(top_bgs)
    X = np.zeros((len(paragraphs), other_idx + 1), dtype=np.float64)
    for i, c in enumerate(para_bgs):
        for bg, cnt in c.items():
            X[i, bg2i.get(bg, other_idx)] += cnt
    return X


def _build_lopo_feature_matrix(
    paragraphs: Sequence[ParagraphRec],
    *,
    alphabet: str,
    top_words: int = 200,
    top_ngrams: int = 400,
) -> np.ndarray:
    """Unsupervised stripped-body bag-of-words + atomic-glyph 2/3-gram features (zero label leakage)."""
    w_cnt: Counter[str] = Counter()
    ng_cnt: Counter[tuple[str, ...]] = Counter()
    para_w: list[Counter[str]] = []
    para_ng: list[Counter[tuple[str, ...]]] = []

    for p in paragraphs:
        cw: Counter[str] = Counter(p.body_tokens)
        cng: Counter[tuple[str, ...]] = Counter()
        w_cnt.update(cw)
        for w, cnt in cw.items():
            seq = (BOS_SYM,) + tokenize_glyphs(w, alphabet) + (EOS_SYM,)
            L = len(seq)
            for j in range(L - 1):
                cng[seq[j : j + 2]] += cnt
            for j in range(L - 2):
                cng[seq[j : j + 3]] += cnt
        ng_cnt.update(cng)
        para_w.append(cw)
        para_ng.append(cng)

    vocab_w = [w for w, _ in w_cnt.most_common(top_words)]
    vocab_ng = [ng for ng, _ in ng_cnt.most_common(top_ngrams)]
    w2i = {w: i for i, w in enumerate(vocab_w)}
    off = len(vocab_w)
    ng2i = {ng: off + i for i, ng in enumerate(vocab_ng)}
    X = np.zeros((len(paragraphs), off + len(vocab_ng)), dtype=np.float64)
    for i, (cw, cng) in enumerate(zip(para_w, para_ng)):
        for w, cnt in cw.items():
            idx = w2i.get(w)
            if idx is not None:
                X[i, idx] += cnt
        for ng, cnt in cng.items():
            idx = ng2i.get(ng)
            if idx is not None:
                X[i, idx] += cnt
    return X


def _generate_perm_labels(
    y: np.ndarray,
    folios: Sequence[str],
    *,
    stratify_by_folio: bool,
    n_perms: int,
    rng: np.random.Generator,
) -> tuple[np.ndarray, dict[str, int]]:
    """Generate (n_perms, M) permuted paragraph label arrays (unstratified or within-folio)."""
    m = len(y)
    perms = np.empty((n_perms, m), dtype=np.int32)
    if not stratify_by_folio:
        for p in range(n_perms):
            perms[p] = rng.permutation(y)
        return perms, {"n_folios_total": len(set(folios)), "n_folios_permutable": len(set(folios)), "n_paras_permutable": m}

    by_f: dict[str, list[int]] = defaultdict(list)
    for i, f in enumerate(folios):
        by_f[f].append(i)
    groups = [np.array(idxs, dtype=np.int32) for idxs in by_f.values()]
    n_perm_fol = sum(1 for g in groups if len(g) >= 2 and len(set(y[g].tolist())) >= 2)
    n_perm_paras = sum(len(g) for g in groups if len(g) >= 2 and len(set(y[g].tolist())) >= 2)

    for p in range(n_perms):
        yp = y.copy()
        for g in groups:
            if len(g) >= 2:
                yp[g] = rng.permutation(y[g])
        perms[p] = yp
    return perms, {
        "n_folios_total": len(groups),
        "n_folios_permutable": n_perm_fol,
        "n_paras_permutable": n_perm_paras,
    }


def evaluate_gallows_unit(
    unit_name: str,
    paragraphs_all: Sequence[ParagraphRec],
    raw_gallows_counts: dict[str, int],
    *,
    alphabet: str,
    strip_mode: str,
    n_perms: int = N_PERMS,
    seed: int = SEED,
    run_folio_stratified: bool = True,
    run_fsa: bool = True,
    run_logreg_check: bool = True,
) -> dict[str, Any]:
    """Run all Probe H1 tests on a single homogeneous unit (or calibration control)."""
    # Filter strictly to active gallows classes with >= 2 paragraphs
    cnt_g = Counter(p.gallows for p in paragraphs_all if p.gallows in GALLOWS_ORDER)
    active_classes = [g for g in GALLOWS_ORDER if cnt_g[g] >= 2]
    paras = [p for p in paragraphs_all if p.gallows in active_classes]
    if len(active_classes) < 2 or len(paras) < 6:
        return {
            "unit": unit_name,
            "alphabet": alphabet,
            "strip_mode": strip_mode,
            "status": "INSUFFICIENT_CLASSES",
            "raw_gallows_counts": raw_gallows_counts,
            "active_classes": active_classes,
            "n_paragraphs": len(paras),
        }

    g2c = {g: i for i, g in enumerate(active_classes)}
    n_classes = len(active_classes)
    y = np.array([g2c[p.gallows] for p in paras], dtype=np.int32)
    folios = [p.folio for p in paras]
    n_paras = len(paras)
    total_body_tokens = sum(len(p.body_tokens) for p in paras)

    # 1. Top-100 word distribution matrix (M, K_w <= 101)
    all_body_words = [w for p in paras for w in p.body_tokens]
    top100 = [w for w, _ in Counter(all_body_words).most_common(100)]
    w2i = {w: i for i, w in enumerate(top100)}
    oth_w = len(top100)
    X_w = np.zeros((n_paras, oth_w + 1), dtype=np.float64)
    for i, p in enumerate(paras):
        for w in p.body_tokens:
            X_w[i, w2i.get(w, oth_w)] += 1.0

    # 2. Per-paragraph (c_ed, c_al)
    X_ed = np.zeros((n_paras, 2), dtype=np.float64)
    for i, p in enumerate(paras):
        ed_r = compute_ed_ratio(p.body_tokens, alphabet=alphabet)
        X_ed[i, 0] = float(ed_r["c_ed"])
        X_ed[i, 1] = float(ed_r["c_al"])

    # 3. Structural transition matrix (10-State Slot-FSA on EVA, atomic-glyph bigrams on v101)
    arc_names: list[str] = []
    fsa_coverage = float("nan")
    if alphabet == "eva" and run_fsa:
        fsa = TenStateSlotFSA(alpha=0.5, em_iters=10).fit(all_body_words)
        fsa_coverage = float(fsa.train_coverage_frac)
        X_struct, arc_names = _precompute_fsa_arc_matrix(paras, fsa)
        struct_label = "fsa_10state_arcs"
    else:
        X_struct = _precompute_glyph_bigram_matrix(paras, alphabet=alphabet, top_k=120)
        struct_label = "v101_glyph_bigrams"

    # 4. Unsupervised LOPO feature matrix (top-200 words + top-400 glyph 2/3-grams)
    X_lopo = _build_lopo_feature_matrix(paras, alphabet=alphabet, top_words=200, top_ngrams=400)

    # Observed statistics
    agg_w = _aggregate_by_class(X_w, y, n_classes)
    obs_jsd_w = _weighted_multiclass_jsd_bits(agg_w)
    obs_chi2_w = _pearson_chi2_stat(agg_w)
    # Cross-check chi2 against scipy.stats.chi2_contingency (engineering-calc-verification invariant)
    nz_cols = agg_w.sum(axis=0) > 0
    if int(nz_cols.sum()) >= 2:
        sci_chi2 = float(chi2_contingency(agg_w[:, nz_cols], correction=False)[0])
        assert abs(obs_chi2_w - sci_chi2) < 1e-8, f"Chi2 mismatch: {obs_chi2_w} vs {sci_chi2}"
    # Information-theoretic bound invariant: 0 <= JSD <= log2(n_classes)
    assert -1e-12 <= obs_jsd_w <= math.log2(n_classes) + 1e-9

    agg_ed = _aggregate_by_class(X_ed, y, n_classes)
    obs_ed_var, obs_ed_ratios = _weighted_ed_var(agg_ed)
    obs_ed_range = float(np.nanmax(obs_ed_ratios) - np.nanmin(obs_ed_ratios))

    agg_st = _aggregate_by_class(X_struct, y, n_classes)
    obs_jsd_st = _weighted_multiclass_jsd_bits(agg_st)

    obs_lopo_mnb = _lopo_mnb_bal_acc(X_lopo, y, n_classes, alpha=1.0)
    obs_lopo_lr = _lopo_logreg_bal_acc(X_lopo, y, n_classes) if run_logreg_check else float("nan")
    chance_acc = 1.0 / n_classes

    # Key FSA arc breakdown per gallows class (EVA only)
    class_profile: dict[str, dict[str, Any]] = {}
    ve_idx = arc_names.index("V_E->CODA_DY") if "V_E->CODA_DY" in arc_names else -1
    on_idx = arc_names.index("ONSET->V_E") if "ONSET->V_E" in arc_names else -1
    voa_idx = arc_names.index("V_OA->BRIDGE") if "V_OA->BRIDGE" in arc_names else -1
    for ci, g in enumerate(active_classes):
        n_p_g = int(np.sum(y == ci))
        n_tok_g = int(X_w[y == ci].sum())
        prof: dict[str, Any] = {
            "n_paras": n_p_g,
            "n_body_tokens": n_tok_g,
            "ed_ratio": round(float(obs_ed_ratios[ci]), 4),
            "c_ed": int(agg_ed[ci, 0]),
            "c_al": int(agg_ed[ci, 1]),
        }
        if ve_idx >= 0:
            st_tot = max(1e-12, float(agg_st[ci].sum()))
            prof["ve_to_coda_dy_pct"] = round(100.0 * float(agg_st[ci, ve_idx]) / st_tot, 2)
            prof["onset_to_ve_pct"] = round(100.0 * float(agg_st[ci, on_idx]) / st_tot, 2)
            prof["voa_to_bridge_pct"] = round(100.0 * float(agg_st[ci, voa_idx]) / st_tot, 2)
        class_profile[g] = prof

    def _run_perm_block(stratified: bool, s_off: int) -> dict[str, Any]:
        rng = np.random.default_rng(seed + s_off)
        perm_ys, meta = _generate_perm_labels(
            y, folios, stratify_by_folio=stratified, n_perms=n_perms, rng=rng
        )
        null_jsd_w = np.empty(n_perms, dtype=np.float64)
        null_chi2_w = np.empty(n_perms, dtype=np.float64)
        null_ed_var = np.empty(n_perms, dtype=np.float64)
        null_jsd_st = np.empty(n_perms, dtype=np.float64)
        null_lopo = np.empty(n_perms, dtype=np.float64)

        for pi in range(n_perms):
            yp = perm_ys[pi]
            aw = _aggregate_by_class(X_w, yp, n_classes)
            null_jsd_w[pi] = _weighted_multiclass_jsd_bits(aw)
            null_chi2_w[pi] = _pearson_chi2_stat(aw)
            ae = _aggregate_by_class(X_ed, yp, n_classes)
            null_ed_var[pi], _ = _weighted_ed_var(ae)
            ast = _aggregate_by_class(X_struct, yp, n_classes)
            null_jsd_st[pi] = _weighted_multiclass_jsd_bits(ast)
            null_lopo[pi] = _lopo_mnb_bal_acc(X_lopo, yp, n_classes, alpha=1.0)

        def _summ(obs: float, arr: np.ndarray) -> dict[str, Any]:
            k_ge = int(np.sum(arr >= obs - 1e-12))
            p_val, p_str = perm_p_bound(k_ge, n_perms)
            mu = float(np.mean(arr))
            sd = float(np.std(arr, ddof=1)) if n_perms > 1 else 0.0
            z = float((obs - mu) / sd) if sd > 1e-12 else 0.0
            return {
                "obs": float(obs),
                "null_mean": mu,
                "null_sd": sd,
                "z_score": z,
                "k_ge": k_ge,
                "p_val": p_val,
                "p_str": p_str,
            }

        return {
            "stratified_by_folio": stratified,
            "perm_meta": meta,
            "word_top100_jsd_bits": _summ(obs_jsd_w, null_jsd_w),
            "word_top100_chi2": _summ(obs_chi2_w, null_chi2_w),
            "ed_ratio_weighted_var": _summ(obs_ed_var, null_ed_var),
            "struct_profile_jsd_bits": _summ(obs_jsd_st, null_jsd_st),
            "lopo_mnb_bal_acc": _summ(obs_lopo_mnb, null_lopo),
        }

    unstrat = _run_perm_block(stratified=False, s_off=100)
    folio_strat = None
    if run_folio_stratified and len(set(folios)) >= 2:
        folio_strat = _run_perm_block(stratified=True, s_off=200)

    return {
        "unit": unit_name,
        "alphabet": alphabet,
        "strip_mode": strip_mode,
        "status": "OK",
        "struct_metric_type": struct_label,
        "fsa_coverage_frac": fsa_coverage,
        "raw_gallows_counts": raw_gallows_counts,
        "active_classes": active_classes,
        "n_classes": n_classes,
        "chance_bal_acc": chance_acc,
        "n_paragraphs": n_paras,
        "n_folios": len(set(folios)),
        "total_body_tokens": total_body_tokens,
        "ed_ratio_range": obs_ed_range,
        "lopo_logreg_bal_acc": obs_lopo_lr,
        "class_profile": class_profile,
        "perm_unstratified": unstrat,
        "perm_within_folio": folio_strat,
    }


# ---------------------------------------------------------------------------
# Fast Calibration Controls (Exact Q20_H3_B Paragraph Skeleton, seed = 42)
# ---------------------------------------------------------------------------
def build_calibration_controls(
    q20_paras: Sequence[ParagraphRec],
    *,
    seed: int = SEED,
) -> dict[str, tuple[list[ParagraphRec], dict[str, int]]]:
    """Build Alberti-Naibbe (+), Alberti-Mono (+), and S6-Markov (-) controls on exact Q20_H3_B skeleton."""
    pliny = load_control_corpus("latin_herbal_pliny_nh20").tokens
    base_naibbe = load_official_naibbe_map(OFFICIAL_NAIBBE_CSV)
    assert base_naibbe is not None

    # Count total tokens needed per gallows key
    need_by_g: Counter[str] = Counter()
    for p in q20_paras:
        need_by_g[p.gallows] += len(p.body_tokens)
    total_need = sum(need_by_g.values())

    # 1. Positive Control A: Alberti-Naibbe (4 independent random Naibbe keys keyed by p/f/k/t)
    naibbe_streams: dict[str, list[str]] = {}
    tok_offset = 0
    for gi, g in enumerate(GALLOWS_ORDER):
        n_g = max(200, need_by_g[g] + 80)
        krng = random.Random(seed * 100 + gi + 11)
        slots = list(ALPHA_23)
        krng.shuffle(slots)
        p_map = dict(zip(ALPHA_23, slots))
        g_map = permute_naibbe_glyph_map(base_naibbe, p_map)
        corp = generate_s3_labeled(
            pliny,
            n_match=n_g,
            seed=seed * 10 + gi + 1,
            glyph_map_override=g_map,
            start_token_offset=tok_offset,
        )
        naibbe_streams[g] = corp.flat_tokens
        tok_offset = (int(corp.metadata["max_token_index_consumed"]) + 20) % max(1, len(pliny) - 2500)

    naibbe_cursors = {g: 0 for g in GALLOWS_ORDER}
    pos_naibbe: list[ParagraphRec] = []
    for p in q20_paras:
        g = p.gallows
        nb = len(p.body_tokens)
        c0 = naibbe_cursors[g]
        body = naibbe_streams[g][c0 : c0 + nb]
        naibbe_cursors[g] = c0 + nb
        # Dummy Line 1 starting with gallows g (already stripped in ParagraphRec.body_tokens!)
        pos_naibbe.append(
            ParagraphRec(
                folio=p.folio,
                paragraph_index=p.paragraph_index,
                first_line_id=p.first_line_id,
                gallows=g,
                line1_tokens=[f"{g}chedy", "qokeedy", "shedy"],
                body_tokens=body,
                n_lines_total=p.n_lines_total,
            )
        )

    # 2. Positive Control B: Alberti-Mono (4 independent random 23-letter monoalphabetic keys)
    pliny_norm = [_normalize_medieval_23(w) for w in pliny]
    pliny_norm = [w for w in pliny_norm if w]
    mono_keys: dict[str, dict[str, str]] = {}
    for gi, g in enumerate(GALLOWS_ORDER):
        krng = random.Random(seed * 200 + gi + 37)
        c_alpha = list(MEDIEVAL_ALPHABET_23)
        krng.shuffle(c_alpha)
        mono_keys[g] = dict(zip(MEDIEVAL_ALPHABET_23, c_alpha))

    pos_mono: list[ParagraphRec] = []
    p_cursor = 0
    for p in q20_paras:
        g = p.gallows
        enc = mono_keys[g]
        nb = len(p.body_tokens)
        body = []
        for _ in range(nb):
            w = pliny_norm[p_cursor % len(pliny_norm)]
            p_cursor += 1
            body.append("".join(enc[ch] for ch in w))
        pos_mono.append(
            ParagraphRec(
                folio=p.folio,
                paragraph_index=p.paragraph_index,
                first_line_id=p.first_line_id,
                gallows=g,
                line1_tokens=[f"{g}chedy", "qokeedy", "shedy"],
                body_tokens=body,
                n_lines_total=p.n_lines_total,
            )
        )

    # 3. Negative Control: S6_markov_affix_drift (contiguous AR(1) folio drift + random gallows tags)
    s6_out = generate_s6_markov_affix_drift(n_match=total_need + 200, seed=seed)
    s6_toks = s6_out.flat_tokens
    rng_tags = random.Random(seed + 909)
    shuf_tags = [p.gallows for p in q20_paras]
    rng_tags.shuffle(shuf_tags)

    neg_s6: list[ParagraphRec] = []
    s6_cursor = 0
    for p, g_rand in zip(q20_paras, shuf_tags):
        nb = len(p.body_tokens)
        body = s6_toks[s6_cursor : s6_cursor + nb]
        s6_cursor += nb
        neg_s6.append(
            ParagraphRec(
                folio=p.folio,
                paragraph_index=p.paragraph_index,
                first_line_id=p.first_line_id,
                gallows=g_rand,
                line1_tokens=[f"{g_rand}chedy", "qokeedy", "shedy"],
                body_tokens=body,
                n_lines_total=p.n_lines_total,
            )
        )

    raw_cnt = dict(Counter(p.gallows for p in q20_paras))
    return {
        "H1_POS_ALBERTI_NAIBBE": (pos_naibbe, raw_cnt),
        "H1_POS_ALBERTI_MONO": (pos_mono, raw_cnt),
        "H1_NEG_S6_MARKOV": (neg_s6, raw_cnt),
    }


def compute_eva_v101_gallows_concordance(
    zl_df: pl.DataFrame,
    v1_df: pl.DataFrame,
    unit_filters: dict[str, pl.Expr],
) -> dict[str, dict[str, Any]]:
    """Measure exact EVA vs v101 Line-1 gallows concordance on matched (folio, first_line_id) paragraphs."""
    out: dict[str, dict[str, Any]] = {}
    for uname, expr in unit_filters.items():
        zp, _ = extract_paragraphs(zl_df, unit_filter=expr, alphabet="eva", strip_mode="strip_line1", min_body_tokens=1)
        vp, _ = extract_paragraphs(v1_df, unit_filter=expr, alphabet="v101", strip_mode="strip_line1", min_body_tokens=1)
        zm = {(p.folio, p.first_line_id): p.gallows for p in zp}
        vm = {(p.folio, p.first_line_id): p.gallows for p in vp}
        common = sorted(set(zm.keys()) & set(vm.keys()))
        n_match = sum(1 for k in common if zm[k] == vm[k])
        out[uname] = {
            "n_zl_paras": len(zm),
            "n_v101_paras": len(vm),
            "n_matched_start_lines": len(common),
            "n_gallows_agree": n_match,
            "concordance_pct": round(100.0 * n_match / max(1, len(common)), 2),
        }
    return out


def run_probe_h1() -> dict[str, Any]:
    t0 = time.perf_counter()
    zl_df = load_corpus_with_bifolio(CANONICAL_ZL_PATH)
    v1_df = load_corpus_with_bifolio(CANONICAL_V101_PATH)

    unit_filters: dict[str, pl.Expr] = {
        "Q20_H3_B": (pl.col("quire") == "T") & (pl.col("hand") == "H3") & (pl.col("currier") == "B"),
        "Q13_H2_B": (pl.col("quire") == "M") & (pl.col("hand") == "H2") & (pl.col("currier") == "B"),
        "H1_A": (pl.col("hand") == "H1") & (pl.col("currier") == "A"),
        "QT_B6": pl.col("quire_bifolio_id") == "QT_B6",
        "QM_B2": pl.col("quire_bifolio_id") == "QM_B2",
    }

    concordance = compute_eva_v101_gallows_concordance(zl_df, v1_df, unit_filters)

    # Extract Q20_H3_B ZL3b skeleton for calibration controls
    q20_zl_paras, _ = extract_paragraphs(
        zl_df, unit_filter=unit_filters["Q20_H3_B"], alphabet="eva", strip_mode="strip_line1", min_body_tokens=5
    )
    controls = build_calibration_controls(q20_zl_paras, seed=SEED)

    control_results: dict[str, Any] = {}
    for cname, (cparas, craw) in controls.items():
        # Monoalphabetic positive control isn't EVA morphology so FSA coverage is low; still run full pipeline cleanly
        control_results[cname] = evaluate_gallows_unit(
            cname,
            cparas,
            craw,
            alphabet="eva",
            strip_mode="strip_line1",
            n_perms=N_PERMS,
            seed=SEED,
            run_folio_stratified=True,
            run_fsa=(cname != "H1_POS_ALBERTI_MONO"),
            run_logreg_check=True,
        )

    voynich_results: dict[str, Any] = {}
    for strip_mode in ("strip_line1", "strip_tok1"):
        voynich_results[strip_mode] = {}
        for trans_name, df_use, alph in (("ZL3b", zl_df, "eva"), ("v101", v1_df, "v101")):
            voynich_results[strip_mode][trans_name] = {}
            for uname, uexpr in unit_filters.items():
                paras, rcnt = extract_paragraphs(
                    df_use,
                    unit_filter=uexpr,
                    alphabet=alph,
                    strip_mode=strip_mode,
                    min_body_tokens=5,
                )
                voynich_results[strip_mode][trans_name][uname] = evaluate_gallows_unit(
                    f"{uname}_{trans_name}_{strip_mode}",
                    paras,
                    rcnt,
                    alphabet=alph,
                    strip_mode=strip_mode,
                    n_perms=N_PERMS,
                    seed=SEED,
                    run_folio_stratified=uname in ("Q20_H3_B", "Q13_H2_B", "H1_A"),
                    run_fsa=(alph == "eva"),
                    run_logreg_check=(strip_mode == "strip_line1"),
                )

    # Apply unified BH-FDR across all Voynich primary (strip_line1) tests (both unstratified & within-folio)
    fdr_entries: list[dict[str, Any]] = []
    for trans_name in ("ZL3b", "v101"):
        for uname in unit_filters:
            rec = voynich_results["strip_line1"][trans_name][uname]
            if rec.get("status") != "OK":
                continue
            for block_key in ("perm_unstratified", "perm_within_folio"):
                blk = rec.get(block_key)
                if blk is None:
                    continue
                for mkey in (
                    "word_top100_jsd_bits",
                    "word_top100_chi2",
                    "ed_ratio_weighted_var",
                    "struct_profile_jsd_bits",
                    "lopo_mnb_bal_acc",
                ):
                    fdr_entries.append(
                        {
                            "test_id": f"H1_{trans_name}_{uname}_{block_key}_{mkey}",
                            "p_val": float(blk[mkey]["p_val"]),
                            "obs": float(blk[mkey]["obs"]),
                            "z": float(blk[mkey]["z_score"]),
                            "p_str": str(blk[mkey]["p_str"]),
                        }
                    )

    rejects, q_vals = apply_bh_fdr([e["p_val"] for e in fdr_entries], alpha=0.05)
    for e, rj, qv in zip(fdr_entries, rejects, q_vals):
        e["q_bh_fdr"] = round(qv, 6)
        e["reject_005"] = bool(rj)

    # Verdict logic
    pos_naibbe = control_results["H1_POS_ALBERTI_NAIBBE"]["perm_unstratified"]
    neg_s6 = control_results["H1_NEG_S6_MARKOV"]["perm_unstratified"]
    cal_passed = (
        pos_naibbe["word_top100_jsd_bits"]["p_val"] < 0.002
        and pos_naibbe["lopo_mnb_bal_acc"]["p_val"] < 0.002
        and pos_naibbe["lopo_mnb_bal_acc"]["obs"] >= 0.70
        and neg_s6["word_top100_jsd_bits"]["p_val"] > 0.05
        and neg_s6["lopo_mnb_bal_acc"]["p_val"] > 0.05
    )

    n_sig_voy_unstrat = sum(1 for e in fdr_entries if "perm_unstratified" in e["test_id"] and e["reject_005"])
    n_tot_voy_unstrat = sum(1 for e in fdr_entries if "perm_unstratified" in e["test_id"])
    n_sig_voy_folio = sum(1 for e in fdr_entries if "perm_within_folio" in e["test_id"] and e["reject_005"])
    n_tot_voy_folio = sum(1 for e in fdr_entries if "perm_within_folio" in e["test_id"])
    n_sig_bifolio = sum(
        1 for e in fdr_entries
        if ("_QT_B6_" in e["test_id"] or "_QM_B2_" in e["test_id"]) and e["reject_005"]
    )
    n_tot_bifolio = sum(
        1 for e in fdr_entries
        if ("_QT_B6_" in e["test_id"] or "_QM_B2_" in e["test_id"])
    )

    payload = {
        "probe": "H1_gallows_key_demultiplexing",
        "seed": SEED,
        "n_perms": N_PERMS,
        "runtime_sec": round(time.perf_counter() - t0, 2),
        "calibration_passed": cal_passed,
        "eva_v101_concordance": concordance,
        "controls": control_results,
        "voynich": voynich_results,
        "bh_fdr_summary": {
            "m_total_strip_line1": len(fdr_entries),
            "n_rejected_total": int(sum(rejects)),
            "n_rejected_unstratified": f"{n_sig_voy_unstrat}/{n_tot_voy_unstrat}",
            "n_rejected_within_folio": f"{n_sig_voy_folio}/{n_tot_voy_folio}",
            "n_rejected_single_bifolio": f"{n_sig_bifolio}/{n_tot_bifolio}",
        },
        "bh_fdr_entries": fdr_entries,
    }
    return payload


def format_report_stdout(payload: dict[str, Any]) -> str:
    lines: list[str] = [
        "==========================================================================================================",
        "HUNTER SPRINT 1 — PROBE H1: ALBERTI-STYLE GALLOWS KEY-INDICATOR DEMULTIPLEXING",
        f"Seed: {payload['seed']} | N_perms: {payload['n_perms']} | Runtime: {payload['runtime_sec']:.2f}s | Calibration PASSED: {payload['calibration_passed']}",
        "==========================================================================================================",
        "",
        "--- 1. EVA (ZL3b-n) vs v101 PARAGRAPH-START GALLOWS CONCORDANCE ---",
    ]
    for u, c in payload["eva_v101_concordance"].items():
        lines.append(
            f"  {u:<10}: ZL={c['n_zl_paras']:>3} paras | v101={c['n_v101_paras']:>3} paras | "
            f"matched start lines={c['n_matched_start_lines']:>3} | agree={c['n_gallows_agree']}/{c['n_matched_start_lines']} ({c['concordance_pct']:.1f}%)"
        )

    def _row_str(label: str, rec: dict[str, Any], block_key: str) -> str:
        if rec.get("status") != "OK":
            return f"  {label:<26} | STATUS={rec.get('status')} (N={rec.get('n_paragraphs')})"
        blk = rec.get(block_key)
        if blk is None:
            return f"  {label:<26} | N/A"
        jw = blk["word_top100_jsd_bits"]
        cw = blk["word_top100_chi2"]
        ev = blk["ed_ratio_weighted_var"]
        js = blk["struct_profile_jsd_bits"]
        lp = blk["lopo_mnb_bal_acc"]
        lr = rec.get("lopo_logreg_bal_acc", float("nan"))
        lr_s = f"{lr:.3f}" if not math.isnan(lr) else "  N/A"
        cls_s = "/".join(f"{g}:{rec['class_profile'][g]['n_paras']}" for g in rec["active_classes"])
        return (
            f"  {label:<26} | N={rec['n_paragraphs']:>3} ({cls_s:<20}) | "
            f"W-JSD={jw['obs']:.4f} ({jw['p_str']:<23}) | "
            f"Chi2={cw['obs']:>6.1f} ({cw['p_str']:<23}) | "
            f"edVar={ev['obs']:.5f} ({ev['p_str']:<23}) | "
            f"FSA/BG={js['obs']:.5f} ({js['p_str']:<23}) | "
            f"LOPO={lp['obs']:.3f} [ch={rec['chance_bal_acc']:.2f}, LR={lr_s}] ({lp['p_str']})"
        )

    lines.extend(["", "--- 2. FAST CALIBRATION CONTROLS (Q20_H3_B PARAGRAPH SKELETON, STRIP LINE 1) ---"])
    for cname, rec in payload["controls"].items():
        lines.append(_row_str(cname + " [unstrat]", rec, "perm_unstratified"))
        lines.append(_row_str(cname + " [w/folio]", rec, "perm_within_folio"))

    for strip_mode, title in (
        ("strip_line1", "3. VOYNICH PRIMARY TEST — STRICTLY STRIP ALL OF LINE 1 (UNSTRATIFIED & WITHIN-FOLIO)"),
        ("strip_tok1", "4. VOYNICH SENSITIVITY CHECK — STRIP ONLY TOKEN 1 (KEEPS LINE 1 BODY TOKENS)"),
    ):
        lines.extend(["", f"--- {title} ---"])
        for trans in ("ZL3b", "v101"):
            lines.append(f"  [{trans}]")
            for uname in ("Q20_H3_B", "Q13_H2_B", "H1_A", "QT_B6", "QM_B2"):
                rec = payload["voynich"][strip_mode][trans][uname]
                lines.append(_row_str(f"{uname} [unstrat]", rec, "perm_unstratified"))
                if rec.get("perm_within_folio") is not None:
                    lines.append(_row_str(f"{uname} [w/folio]", rec, "perm_within_folio"))

    lines.extend(["", "--- 5. PER-GALLOWS CLASS BREAKDOWN (PRIMARY strip_line1, ZL3b-n) ---"])
    for uname in ("Q20_H3_B", "Q13_H2_B", "H1_A", "QT_B6", "QM_B2"):
        rec = payload["voynich"]["strip_line1"]["ZL3b"][uname]
        if rec.get("status") != "OK":
            continue
        lines.append(f"  {uname} (N_paras={rec['n_paragraphs']}, body_toks={rec['total_body_tokens']}, FSA_cov={rec['fsa_coverage_frac']*100:.1f}%):")
        for g in rec["active_classes"]:
            cp = rec["class_profile"][g]
            lines.append(
                f"    gallows={g}: paras={cp['n_paras']:>3}, body_toks={cp['n_body_tokens']:>5}, "
                f"ed_ratio={cp['ed_ratio']:.4f} ({cp['c_ed']}/{cp['c_ed']+cp['c_al']}), "
                f"VE->DY={cp.get('ve_to_coda_dy_pct', float('nan')):>5.2f}%, "
                f"ON->VE={cp.get('onset_to_ve_pct', float('nan')):>5.2f}%, "
                f"VOA->BR={cp.get('voa_to_bridge_pct', float('nan')):>5.2f}%"
            )

    fdr = payload["bh_fdr_summary"]
    lines.extend([
        "",
        "--- 6. UNIFIED BH-FDR SUMMARY (ALL VOYNICH strip_line1 TESTS, alpha = 0.05) ---",
        f"  Total tests m = {fdr['m_total_strip_line1']} | Rejected total = {fdr['n_rejected_total']} "
        f"| Unstratified = {fdr['n_rejected_unstratified']} | Within-Folio = {fdr['n_rejected_within_folio']} "
        f"| Single-Bifolio (QT_B6/QM_B2) = {fdr['n_rejected_single_bifolio']}",
    ])
    sig_list = [e for e in payload["bh_fdr_entries"] if e["reject_005"]]
    if sig_list:
        lines.append("  BH-FDR Rejected entries:")
        for e in sig_list:
            lines.append(f"    {e['test_id']}: obs={e['obs']:.5f}, Z={e['z']:+.2f}, {e['p_str']}, q_BH={e['q_bh_fdr']:.6f}")
    else:
        lines.append("  BH-FDR Rejected entries: NONE (0 rejected at q < 0.05)")

    return "\n".join(lines) + "\n"


def main() -> None:
    payload = run_probe_h1()
    txt = format_report_stdout(payload)
    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    log_path = LOGS_DIR / "probe_h1_gallows_key.txt"
    json_path = LOGS_DIR / "probe_h1_gallows_key.json"
    log_path.write_text(txt, encoding="utf-8")
    json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(txt)
    print(f"[Saved raw stdout -> {log_path}]")
    print(f"[Saved JSON summary -> {json_path}]")


if __name__ == "__main__":
    main()
