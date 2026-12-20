"""Track 3.2 — Forensic Scribal Error Confusion Matrix & Adjacent d=1 Stutter Audit.

Explicitly separates two distinct forensic channels (zero conflation):
  1. Channel A (`[alt1:alt2]` inline uncertain/overwritten readings in raw `corpus/ZL3b-n.txt`):
     primarily transcriber visual-ambiguity baseline (plus possible scribal overwrites).
  2. Channel B (Live Scribal Production):
     - Adjacent `d = 1` word stutters (`edit_dist(w_t, w_{t+1}) == 1`, `len >= 3`) across clean
       running lines of `ZL3b-n` (Full, Currier A/B, H1..H5), `v101` (Full, Currier A/B, H1..H5),
       and 5 controls (`S3_naibbe`, `S4_cardan`, `S6_markov`, `Sloane_MS3188`, `Celsus V` Latin),
       calibrated against `N_perms = 1,000` within-line word-order shuffles.
     - `<!corr?>` and explicit scribal correction annotations (`22` total in `ZL3b-n.txt`).
  3. Channel C (`<->` inline illustration-gap markers, `758` total): analyzed strictly separately
     as physical drawing interruptions rather than scribal errors.

Tests Mantel & Partial Mantel correlations (`N_perms = 1,000`, raw `log1p` AND frequency-normalized
`PMI / O-E lift`) of EVA glyph confusion matrices against:
  - `S_vis`: Pre-defined EVA visual stroke families ({c,e,o,a}, {k,t,p,f}, {i,n,m,r,l}, {y,d,s,q})
  - `S_fsa`: `TenStateSlotFSA` positional co-membership (both fitted posterior & schema binary)
  - `S_naibbe`: Greshko `naibbe_tables.csv` plaintext-letter homophone sharing
"""

from __future__ import annotations

import json
import math
import re
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import polars as pl
from scipy.stats import binomtest, spearmanr
from statsmodels.stats.multitest import multipletests

from experiments.e1_calibration.control_texts import load_control_corpus, wrap_tokens_into_lines
from experiments.e1_calibration.schemes import OFFICIAL_NAIBBE_CSV, load_official_naibbe_map
from experiments.e2_decisive_controls.common import (
    CANONICAL_V101_PATH,
    CANONICAL_ZL_PATH,
    SLOT_FSA_EMISSIONS,
    TenStateSlotFSA,
    extract_clean_running_lines,
    load_canonical,
    tokenize_glyphs,
)
from experiments.e4_cryptanalysis.controls_e4 import (
    generate_s3_labeled,
    generate_s4_labeled,
    generate_s6_labeled,
    load_sloane_labeled,
    normalize_23,
)
from experiments.hunter_sprints.sprint3_nomenclator import (
    LOGS_DIR,
    REPO_ROOT,
    SEED_PRIMARY,
    append_sprint3_ledger_rows,
    sanitize_json,
)
from voynich_lab.ledger import format_exact_p, perm_p_bound

ZL3B_RAW_PATH = REPO_ROOT / "corpus" / "ZL3b-n.txt"
N_PERMS: int = 1000

# Pre-registered E3/E4 EVA visual stroke-family groups (17 core EVA glyphs)
EVA_STROKE_FAMILIES: dict[str, tuple[str, ...]] = {
    "bench_loop": ("c", "e", "o", "a"),
    "gallows": ("k", "t", "p", "f"),
    "minim": ("i", "n", "m", "r", "l"),
    "plume_tail": ("y", "d", "s", "q"),
}
EVA_CORE_17: tuple[str, ...] = tuple(sorted(g for grp in EVA_STROKE_FAMILIES.values() for g in grp))
EVA_EXT_19: tuple[str, ...] = tuple(sorted(set(EVA_CORE_17) | {"g", "h"}))

_LOCUS_RE = re.compile(r"^<(f\d+[rv]\d*)\.([^,;>]+),([^;>]+)(?:;[^>]+)?>\s*(.*)$")
_BRACKET_RE = re.compile(r"\[([^\[\]]+)\]")
_CORR_COMMENT_RE = re.compile(r"<!([^>]+)>")
_CORR_KEYWORDS = ("corr", "over", "eras", "edit", "scrat", "writ", "rewrit", "fix", "del", "ins", "bar")


# ---------------------------------------------------------------------------
# 1. Raw ZL3b-n.txt Parser for [a:b], <!corr?>, and <-> Drawing Gaps
# ---------------------------------------------------------------------------
def parse_raw_zl3b_markers(path: Path = ZL3B_RAW_PATH) -> dict[str, Any]:
    raw_lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    single_pairs: list[tuple[str, str]] = []
    multi_pairs: list[tuple[str, str]] = []
    bracket_examples: list[dict[str, str]] = []
    corr_notes: list[dict[str, str]] = []
    gap_boundary_pairs: list[tuple[str, str]] = []
    n_brackets_total = 0
    n_brackets_colon = 0
    n_gap_markers = 0

    for ln in raw_lines:
        s = ln.strip()
        if not s or s.startswith("#"):
            continue
        m = _LOCUS_RE.match(s)
        if not m:
            continue
        folio, line_id, locus, text = m.group(1), m.group(2), m.group(3), m.group(4)

        # 1a. Inline [alt1:alt2] brackets
        for bm in _BRACKET_RE.finditer(text):
            n_brackets_total += 1
            inner = bm.group(1)
            if ":" not in inner:
                continue
            n_brackets_colon += 1
            parts = [p.strip().lower() for p in inner.split(":")]
            if all(len(p) == 1 and p.isalpha() for p in parts):
                for i in range(len(parts)):
                    for j in range(i + 1, len(parts)):
                        if parts[i] != parts[j]:
                            single_pairs.append((parts[i], parts[j]))
                if len(bracket_examples) < 12:
                    bracket_examples.append({"folio": folio, "line": line_id, "bracket": f"[{inner}]"})
            else:
                if len(parts) >= 2:
                    multi_pairs.append((parts[0], parts[1]))

        # 1b. Explicit <!corr?> & correction-like editorial comments
        for cm in _CORR_COMMENT_RE.finditer(text):
            note = cm.group(1).strip()
            low = note.lower()
            if any(k in low for k in _CORR_KEYWORDS):
                corr_notes.append({
                    "folio": folio,
                    "line": line_id,
                    "locus": locus,
                    "comment": f"<!{note}>",
                    "snippet": text[:110],
                })

        # 1c. Separate <-> drawing-gap markers (physical illustration interruptions, NOT errors)
        if "<->" in text:
            n_gap_markers += text.count("<->")
            cleaned = re.sub(r"<![^>]*>", "", text).replace("<%>", "").replace("<$>", "")
            segs = cleaned.split("<->")
            for left_seg, right_seg in zip(segs[:-1], segs[1:]):
                l_toks = [re.sub(r"[^a-z]", "", p.lower()) for p in re.split(r"[.,\s]+", left_seg.strip()) if p]
                r_toks = [re.sub(r"[^a-z]", "", p.lower()) for p in re.split(r"[.,\s]+", right_seg.strip()) if p]
                l_toks = [t for t in l_toks if t]
                r_toks = [t for t in r_toks if t]
                if l_toks and r_toks:
                    gap_boundary_pairs.append((l_toks[-1], r_toks[0]))

    # Check how often words flanking a physical <-> drawing gap are d=1 stutters
    gap_d1_sub = 0
    gap_d1_indel = 0
    for a, b in gap_boundary_pairs:
        if len(a) >= 3 and len(b) >= 3:
            k, _ = classify_edit1_glyphs(tuple(a), tuple(b))
            if k == "sub":
                gap_d1_sub += 1
            elif k == "indel":
                gap_d1_indel += 1

    return {
        "n_brackets_total": n_brackets_total,
        "n_brackets_with_colon": n_brackets_colon,
        "n_single_char_pairs": len(single_pairs),
        "n_multi_or_illegible_pairs": len(multi_pairs),
        "single_char_pairs": single_pairs,
        "top15_single_sym": Counter(tuple(sorted(p)) for p in single_pairs).most_common(15),
        "top15_single_dir": Counter(single_pairs).most_common(15),
        "top15_multi_or_illegible": Counter(multi_pairs).most_common(15),
        "n_corr_comments": len(corr_notes),
        "corr_comment_counts": dict(Counter(x["comment"] for x in corr_notes).most_common()),
        "corr_notes_sample": corr_notes[:12],
        "n_drawing_gap_markers": n_gap_markers,
        "n_gap_flanking_word_pairs": len(gap_boundary_pairs),
        "gap_flanking_d1_total": gap_d1_sub + gap_d1_indel,
        "gap_flanking_d1_sub": gap_d1_sub,
        "gap_flanking_d1_indel": gap_d1_indel,
        "gap_flanking_d1_rate_pct": round(100.0 * (gap_d1_sub + gap_d1_indel) / max(1, len(gap_boundary_pairs)), 3),
    }


# ---------------------------------------------------------------------------
# 2. Adjacent d=1 Word Stutters & Fast Within-Line Shuffle Nulls
# ---------------------------------------------------------------------------
def classify_edit1_glyphs(
    ga: tuple[str, ...],
    gb: tuple[str, ...],
) -> tuple[str, tuple[str, str] | None]:
    """Return ('sub', (g1, g2)), ('indel', (del_or_ins_g, '')), or ('none', None)."""
    la, lb = len(ga), len(gb)
    if abs(la - lb) > 1 or ga == gb:
        return "none", None
    if la == lb:
        diff_pos = -1
        for i in range(la):
            if ga[i] != gb[i]:
                if diff_pos >= 0:
                    return "none", None
                diff_pos = i
        if diff_pos >= 0:
            return "sub", (ga[diff_pos], gb[diff_pos])
        return "none", None
    # Indel (|la - lb| == 1)
    short, long = (ga, gb) if la < lb else (gb, ga)
    i = j = diffs = 0
    extra_g = ""
    while i < len(short) and j < len(long):
        if short[i] != long[j]:
            diffs += 1
            if diffs > 1:
                return "none", None
            extra_g = long[j]
            j += 1
        else:
            i += 1
            j += 1
    if diffs == 0:
        extra_g = long[-1]
    return "indel", (extra_g, "")


def audit_d1_stutters_on_lines(
    lines: Sequence[Sequence[str]],
    *,
    alphabet: str = "eva",
    min_len: int = 3,
    n_perms: int = N_PERMS,
    seed: int = SEED_PRIMARY,
) -> dict[str, Any]:
    """Compute observed adjacent d=1 stutter rates vs N_perms within-line word-order shuffles."""
    gw_lines: list[list[tuple[str, ...]]] = []
    for ln in lines:
        gws = [tokenize_glyphs(w, alphabet) for w in ln if w]
        if len(gws) >= 2:
            gw_lines.append(gws)

    # Precompute per-line adjacency matrices for blazing-fast exact within-line shuffles
    total_adj = 0
    obs_sub = 0
    obs_indel = 0
    sub_pairs: list[tuple[str, str]] = []
    sub_examples: list[tuple[str, str, str, str]] = []
    line_sub_mats: list[np.ndarray] = []
    line_ind_mats: list[np.ndarray] = []

    for gws in gw_lines:
        L = len(gws)
        total_adj += L - 1
        s_mat = np.zeros((L, L), dtype=np.uint8)
        i_mat = np.zeros((L, L), dtype=np.uint8)
        for u in range(L):
            if len(gws[u]) < min_len:
                continue
            for v in range(u + 1, L):
                if len(gws[v]) < min_len:
                    continue
                kind, pair = classify_edit1_glyphs(gws[u], gws[v])
                if kind == "sub":
                    s_mat[u, v] = s_mat[v, u] = 1
                    if v == u + 1 and pair is not None:
                        obs_sub += 1
                        sub_pairs.append(pair)
                        if len(sub_examples) < 15:
                            sub_examples.append(("".join(gws[u]), "".join(gws[v]), pair[0], pair[1]))
                elif kind == "indel":
                    i_mat[u, v] = i_mat[v, u] = 1
                    if v == u + 1:
                        obs_indel += 1
        if s_mat.any() or i_mat.any():
            line_sub_mats.append(s_mat)
            line_ind_mats.append(i_mat)

    obs_tot = obs_sub + obs_indel
    # Within-line permutation null (vectorized per line across all n_perms!)
    rng = np.random.default_rng(seed + 3201)
    null_sub = np.zeros(n_perms, dtype=np.int64)
    null_ind = np.zeros(n_perms, dtype=np.int64)
    for s_mat, i_mat in zip(line_sub_mats, line_ind_mats):
        L = s_mat.shape[0]
        # Generate n_perms random permutations of 0..L-1
        perms = np.argsort(rng.random((n_perms, L)), axis=1)
        u_idx = perms[:, :-1]
        v_idx = perms[:, 1:]
        if s_mat.any():
            null_sub += s_mat[u_idx, v_idx].sum(axis=1, dtype=np.int64)
        if i_mat.any():
            null_ind += i_mat[u_idx, v_idx].sum(axis=1, dtype=np.int64)
    null_tot = null_sub + null_ind

    def _stats(obs_c: int, null_arr: np.ndarray) -> dict[str, Any]:
        rate = 100.0 * obs_c / max(1, total_adj)
        n_rates = 100.0 * null_arr / max(1, total_adj)
        mu = float(np.mean(n_rates))
        sd = float(np.std(n_rates, ddof=1)) if len(n_rates) > 1 else 0.0
        z = float((rate - mu) / max(sd, 1e-9))
        k_ge = int(np.sum(null_arr >= obs_c))
        pv, ps = perm_p_bound(k_ge, n_perms)
        return {
            "count": int(obs_c),
            "rate_pct": rate,
            "null_mean_pct": mu,
            "null_sd_pct": sd,
            "fold_enrichment": float(rate / max(mu, 1e-9)),
            "z_score": z,
            "perm_p": pv,
            "perm_p_str": ps,
        }

    return {
        "n_lines": len(gw_lines),
        "n_adj_pairs": int(total_adj),
        "total_d1": _stats(obs_tot, null_tot),
        "sub_d1": _stats(obs_sub, null_sub),
        "indel_d1": _stats(obs_indel, null_ind),
        "sub_pairs": sub_pairs,
        "top15_sub_sym": Counter(tuple(sorted(p)) for p in sub_pairs).most_common(15),
        "sub_examples": sub_examples,
    }


# ---------------------------------------------------------------------------
# 3. Confusion Matrix Construction, Predictor Matrices, Mantel & Partial Mantel
# ---------------------------------------------------------------------------
def build_confusion_matrices(
    pairs: Sequence[tuple[str, str]],
    glyphs: Sequence[str],
    corpus_glyph_counts: Counter[str] | None = None,
) -> dict[str, Any]:
    g2i = {g: i for i, g in enumerate(glyphs)}
    K = len(glyphs)
    M_dir = np.zeros((K, K), dtype=np.float64)
    n_in = 0
    for a, b in pairs:
        ia, ib = g2i.get(a), g2i.get(b)
        if ia is not None and ib is not None and ia != ib:
            M_dir[ia, ib] += 1.0
            n_in += 1
    M_sym = M_dir + M_dir.T
    np.fill_diagonal(M_sym, 0.0)

    # 1. Raw log1p symmetric confusion
    M_log = np.log1p(M_sym)

    # 2. Frequency-normalized PMI / O-E Lift (controlled for error-matrix marginals)
    row_s = M_sym.sum(axis=1)
    tot_s = max(1.0, float(row_s.sum()))
    q = (row_s + 0.5) / (tot_s + 0.5 * K)
    expected = np.outer(q, q)
    np.fill_diagonal(expected, 0.0)
    expected = expected / max(1e-12, float(expected.sum()))
    obs_prob = (M_sym + 0.5)
    np.fill_diagonal(obs_prob, 0.0)
    obs_prob = obs_prob / max(1e-12, float(obs_prob.sum()))
    M_pmi_err = np.log(np.maximum(obs_prob, 1e-12) / np.maximum(expected, 1e-12))
    np.fill_diagonal(M_pmi_err, 0.0)

    # 3. Corpus glyph-frequency O/E lift (controlled for manuscript-wide glyph frequencies)
    M_pmi_corp = M_pmi_err.copy()
    if corpus_glyph_counts is not None:
        cf = np.array([float(corpus_glyph_counts.get(g, 0)) + 1.0 for g in glyphs], dtype=np.float64)
        cf /= cf.sum()
        exp_c = np.outer(cf, cf)
        np.fill_diagonal(exp_c, 0.0)
        exp_c /= max(1e-12, float(exp_c.sum()))
        M_pmi_corp = np.log(np.maximum(obs_prob, 1e-12) / np.maximum(exp_c, 1e-12))
        np.fill_diagonal(M_pmi_corp, 0.0)

    # 4. Directed asymmetry tests on pairs with M_sym[i,j] >= 10
    asym_rows: list[dict[str, Any]] = []
    asym_p: list[float] = []
    for i in range(K):
        for j in range(i + 1, K):
            n_ij = int(M_dir[i, j])
            n_ji = int(M_dir[j, i])
            tot = n_ij + n_ji
            if tot >= 10:
                pv_raw = float(binomtest(n_ij, tot, p=0.5, alternative="two-sided").pvalue)
                pv, ps = format_exact_p(pv_raw, floor_n=10000)
                asym_rows.append({
                    "pair": f"{glyphs[i]}<->{glyphs[j]}",
                    "fwd": f"{glyphs[i]}->{glyphs[j]}",
                    "n_fwd": n_ij,
                    "n_rev": n_ji,
                    "total": tot,
                    "fwd_frac": round(n_ij / tot, 4),
                    "binom_p": pv,
                    "binom_p_str": ps,
                })
                asym_p.append(pv)
    if asym_p:
        _, qv, _, _ = multipletests(asym_p, alpha=0.05, method="fdr_bh")
        for r, q_i in zip(asym_rows, qv):
            r["q_bh_fdr"] = float(q_i)
    asym_rows.sort(key=lambda r: r["total"], reverse=True)

    return {
        "n_pairs_in_alphabet": n_in,
        "M_dir": M_dir,
        "M_sym": M_sym,
        "M_log": M_log,
        "M_pmi_err": M_pmi_err,
        "M_pmi_corp": M_pmi_corp,
        "directed_asymmetry": asym_rows,
    }


def build_predictor_matrices(
    glyphs: Sequence[str],
    voynich_clean_words: Sequence[str],
    *,
    include_g_in_minim: bool = False,
) -> dict[str, np.ndarray]:
    """Construct S_vis (visual), S_fsa (TenStateSlotFSA), and S_naibbe (Greshko CSV) over `glyphs`."""
    g2i = {g: i for i, g in enumerate(glyphs)}
    K = len(glyphs)

    # 1. Visual Stroke Similarity Matrix (E3/E4 pre-defined EVA stroke families)
    fams = {k: list(v) for k, v in EVA_STROKE_FAMILIES.items()}
    if include_g_in_minim:
        fams["minim"].append("g")
        fams["bench_loop"].append("h")
    g2fam = {g: fname for fname, gs in fams.items() for g in gs}
    S_vis = np.zeros((K, K), dtype=np.float64)
    for i, gi in enumerate(glyphs):
        for j, gj in enumerate(glyphs):
            if i != j and g2fam.get(gi) is not None and g2fam.get(gi) == g2fam.get(gj):
                S_vis[i, j] = 1.0

    # 2a. Slot-FSA Schema Co-Membership (from TenStateSlotFSA.SLOT_FSA_EMISSIONS)
    states = sorted(SLOT_FSA_EMISSIONS.keys())
    st_mat_bin = np.zeros((K, len(states)), dtype=np.float64)
    for si, st in enumerate(states):
        for chunk in SLOT_FSA_EMISSIONS[st]:
            if len(chunk) == 1 and chunk in g2i:
                st_mat_bin[g2i[chunk], si] = 1.0
            else:
                # Also credit multi-char slot chunks gently (0.5) so ch/sh/qo/dy/iin glyphs reflect their slots
                for ch in set(chunk):
                    if ch in g2i:
                        st_mat_bin[g2i[ch], si] = max(st_mat_bin[g2i[ch], si], 0.5)
    norms_b = np.maximum(np.linalg.norm(st_mat_bin, axis=1, keepdims=True), 1e-12)
    S_fsa_schema = (st_mat_bin / norms_b) @ (st_mat_bin / norms_b).T
    np.fill_diagonal(S_fsa_schema, 0.0)

    # 2b. Empirically Fitted TenStateSlotFSA Posterior Glyph-by-Slot Profile Cosine (primary S_fsa!)
    fsa = TenStateSlotFSA(alpha=0.5, em_iters=10).fit(voynich_clean_words)
    emit_states = sorted(fsa.emit_vocab.keys())
    st_mat_emp = np.zeros((K, len(emit_states)), dtype=np.float64)
    for si, s_idx in enumerate(emit_states):
        for chunk in fsa.emit_vocab[s_idx]:
            p_em = float(fsa.emit_prob.get((s_idx, chunk), 0.0))
            if p_em <= 0.0:
                continue
            for ch in chunk:
                if ch in g2i:
                    st_mat_emp[g2i[ch], si] += p_em
    norms_e = np.maximum(np.linalg.norm(st_mat_emp, axis=1, keepdims=True), 1e-12)
    S_fsa_fitted = (st_mat_emp / norms_e) @ (st_mat_emp / norms_e).T
    np.fill_diagonal(S_fsa_fitted, 0.0)

    # 3. Greshko Naibbe Plaintext-Letter Sharing Matrix (directly from naibbe_tables.csv)
    nmap = load_official_naibbe_map(OFFICIAL_NAIBBE_CSV)
    assert nmap is not None
    # Group homophonic EVA cipher strings by (state, plaintext_letter)
    by_st_pt: dict[tuple[str, str], list[str]] = defaultdict(list)
    glyph_pt_prof = np.zeros((K, 23), dtype=np.float64)
    pt_letters = sorted({k.split("_")[-1] for k in nmap})
    pt2i = {c: i for i, c in enumerate(pt_letters)}
    for k, ev_str in nmap.items():
        st, _tbl, pt = k.split("_")
        by_st_pt[(st, pt)].append(ev_str)
        pi = pt2i[pt]
        for ch in ev_str:
            if ch in g2i:
                glyph_pt_prof[g2i[ch], pi] += 1.0

    # 3a. Direct 1-char substitution pairs between homophones encoding the SAME plaintext letter
    S_naibbe_hom_sub = np.zeros((K, K), dtype=np.float64)
    for (_st, _pt), homs in by_st_pt.items():
        for a_i in range(len(homs)):
            for b_i in range(a_i + 1, len(homs)):
                kind, pair = classify_edit1_glyphs(tuple(homs[a_i]), tuple(homs[b_i]))
                if kind == "sub" and pair is not None:
                    ia, ib = g2i.get(pair[0]), g2i.get(pair[1])
                    if ia is not None and ib is not None and ia != ib:
                        S_naibbe_hom_sub[ia, ib] += 1.0
                        S_naibbe_hom_sub[ib, ia] += 1.0
    if S_naibbe_hom_sub.max() > 0:
        S_naibbe_hom_sub = np.log1p(S_naibbe_hom_sub)

    # 3b. Plaintext-letter co-membership profile cosine
    norms_n = np.maximum(np.linalg.norm(glyph_pt_prof, axis=1, keepdims=True), 1e-12)
    S_naibbe_prof = (glyph_pt_prof / norms_n) @ (glyph_pt_prof / norms_n).T
    np.fill_diagonal(S_naibbe_prof, 0.0)

    return {
        "S_vis": S_vis,
        "S_fsa_fitted": S_fsa_fitted,
        "S_fsa_schema": S_fsa_schema,
        "S_naibbe_hom_sub": S_naibbe_hom_sub,
        "S_naibbe_prof": S_naibbe_prof,
    }


def _upper_tri(mat: np.ndarray) -> np.ndarray:
    iu = np.triu_indices(mat.shape[0], k=1)
    return mat[iu]


def _pearson(x: np.ndarray, y: np.ndarray) -> float:
    xc = x - x.mean()
    yc = y - y.mean()
    den = float(np.linalg.norm(xc) * np.linalg.norm(yc))
    if den < 1e-12:
        return 0.0
    return float(np.dot(xc, yc) / den)


def mantel_test(
    A: np.ndarray,
    B: np.ndarray,
    *,
    n_perms: int = N_PERMS,
    seed: int = SEED_PRIMARY,
) -> dict[str, Any]:
    """Exact row/column permutation Mantel test (Pearson r and Spearman rho)."""
    K = A.shape[0]
    iu = np.triu_indices(K, k=1)
    a_obs = A[iu]
    b_obs = B[iu]
    r_obs = _pearson(a_obs, b_obs)
    rho_obs = float(spearmanr(a_obs, b_obs).statistic)
    if not math.isfinite(rho_obs):
        rho_obs = 0.0

    rng = np.random.default_rng(seed)
    bc = b_obs - b_obs.mean()
    b_norm = max(1e-12, float(np.linalg.norm(bc)))

    # Pre-rank b_obs for fast Spearman permutations
    b_rk = np.argsort(np.argsort(b_obs)).astype(np.float64)
    b_rkc = b_rk - b_rk.mean()
    b_rkn = max(1e-12, float(np.linalg.norm(b_rkc)))

    null_r = np.empty(n_perms, dtype=np.float64)
    null_rho = np.empty(n_perms, dtype=np.float64)
    for p in range(n_perms):
        perm = rng.permutation(K)
        ap = A[np.ix_(perm, perm)][iu]
        ac = ap - ap.mean()
        an = max(1e-12, float(np.linalg.norm(ac)))
        null_r[p] = float(np.dot(ac, bc) / (an * b_norm))

        ark = np.argsort(np.argsort(ap)).astype(np.float64)
        arkc = ark - ark.mean()
        arkn = max(1e-12, float(np.linalg.norm(arkc)))
        null_rho[p] = float(np.dot(arkc, b_rkc) / (arkn * b_rkn))

    k_r_ge = int(np.sum(null_r >= r_obs - 1e-12))
    k_rho_ge = int(np.sum(null_rho >= rho_obs - 1e-12))
    p_r, p_r_s = perm_p_bound(k_r_ge, n_perms)
    p_rho, p_rho_s = perm_p_bound(k_rho_ge, n_perms)
    z_r = float((r_obs - float(np.mean(null_r))) / max(1e-9, float(np.std(null_r, ddof=1))))
    return {
        "r_pearson": r_obs,
        "z_pearson": z_r,
        "p_pearson": p_r,
        "p_pearson_str": p_r_s,
        "rho_spearman": rho_obs,
        "p_spearman": p_rho,
        "p_spearman_str": p_rho_s,
    }


def partial_mantel_test(
    A: np.ndarray,
    B: np.ndarray,
    controls: Sequence[np.ndarray],
    *,
    n_perms: int = N_PERMS,
    seed: int = SEED_PRIMARY,
) -> dict[str, Any]:
    """Partial Mantel correlation r(A, B | controls) via OLS residualization + row/col perms of A."""
    K = A.shape[0]
    iu = np.triu_indices(K, k=1)
    a_obs = A[iu]
    b_obs = B[iu]
    Z_cols = [np.ones(len(a_obs), dtype=np.float64)] + [C[iu] for C in controls]
    Z = np.column_stack(Z_cols)
    # Orthonormal basis Q of control space so residualization is O(n*p) per permutation
    Q, _ = np.linalg.qr(Z, mode="reduced")

    def _resid(v: np.ndarray) -> np.ndarray:
        return v - Q @ (Q.T @ v)

    ra_obs = _resid(a_obs)
    rb_obs = _resid(b_obs)
    r_obs = _pearson(ra_obs, rb_obs)
    rb_n = max(1e-12, float(np.linalg.norm(rb_obs)))

    rng = np.random.default_rng(seed)
    null_r = np.empty(n_perms, dtype=np.float64)
    for p in range(n_perms):
        perm = rng.permutation(K)
        ap = A[np.ix_(perm, perm)][iu]
        rap = _resid(ap)
        rn = max(1e-12, float(np.linalg.norm(rap)))
        null_r[p] = float(np.dot(rap, rb_obs) / (rn * rb_n))

    k_ge = int(np.sum(null_r >= r_obs - 1e-12))
    pv, ps = perm_p_bound(k_ge, n_perms)
    z = float((r_obs - float(np.mean(null_r))) / max(1e-9, float(np.std(null_r, ddof=1))))
    return {
        "r_partial": r_obs,
        "z_partial": z,
        "p_partial": pv,
        "p_partial_str": ps,
    }


def run_track_3_2(*, n_perms: int = N_PERMS, seed: int = SEED_PRIMARY) -> tuple[dict[str, Any], str]:
    t0 = time.perf_counter()
    print(f"[Track 3.2] Parsing raw ZL3b-n.txt markers & running d=1 stutter + Mantel audit (N_perms={n_perms})...", flush=True)

    # 1. Raw ZL3b-n markers ([a:b], <!corr?>, <-> drawing gaps)
    raw_markers = parse_raw_zl3b_markers(ZL3B_RAW_PATH)

    # 2. Load Voynich ZL3b-n & v101 + 5 controls for d=1 stutter rate comparison
    zl_canon = load_canonical(CANONICAL_ZL_PATH)
    v1_canon = load_canonical(CANONICAL_V101_PATH)
    pliny_toks = load_control_corpus("latin_herbal_pliny_nh20").tokens
    celsus_toks = [w for r in load_control_corpus("latin_pharma_celsus_v").tokens if (w := normalize_23(r))]
    celsus_lines = wrap_tokens_into_lines(celsus_toks, seed=seed + 100)

    s3_corp = generate_s3_labeled(pliny_toks, n_match=15000, seed=seed)
    s4_corp = generate_s4_labeled(n_match=15000, seed=seed)
    s6_corp = generate_s6_labeled(n_match=15000, seed=seed)
    sloane_corp = load_sloane_labeled(n_match=4079, seed=seed)

    def _lines_from_canon(can: dict[str, Any], cur: str | None = None, hand: str | None = None) -> list[list[str]]:
        return [r["tokens"] for r in extract_clean_running_lines(can, currier=cur, hand=hand, min_line_len=2)]

    stutter_corpora: list[tuple[str, str, list[list[str]]]] = [
        ("Voy_ZL3b_All", "eva", _lines_from_canon(zl_canon)),
        ("Voy_ZL3b_CurrierB", "eva", _lines_from_canon(zl_canon, cur="B")),
        ("Voy_ZL3b_CurrierA", "eva", _lines_from_canon(zl_canon, cur="A")),
        ("Voy_ZL3b_H1", "eva", _lines_from_canon(zl_canon, hand="H1")),
        ("Voy_ZL3b_H2", "eva", _lines_from_canon(zl_canon, hand="H2")),
        ("Voy_ZL3b_H3", "eva", _lines_from_canon(zl_canon, hand="H3")),
        ("Voy_ZL3b_H4", "eva", _lines_from_canon(zl_canon, hand="H4")),
        ("Voy_ZL3b_H5", "eva", _lines_from_canon(zl_canon, hand="H5")),
        ("Voy_v101_All", "v101", _lines_from_canon(v1_canon)),
        ("Voy_v101_CurrierB", "v101", _lines_from_canon(v1_canon, cur="B")),
        ("Voy_v101_CurrierA", "v101", _lines_from_canon(v1_canon, cur="A")),
        ("Ctrl_Celsus_V_Latin", "latin", celsus_lines),
        ("Ctrl_S3_naibbe_Pliny", "eva", s3_corp.lines),
        ("Ctrl_S4_cardan_slot", "eva", s4_corp.lines),
        ("Ctrl_S6_markov_drift", "eva", s6_corp.lines),
        ("Ctrl_Sloane_MS3188", "latin", sloane_corp.lines),
    ]

    stutter_results: dict[str, dict[str, Any]] = {}
    p_stut_tot: list[tuple[str, float]] = []
    for idx_c, (cname, alpha, lns) in enumerate(stutter_corpora):
        res = audit_d1_stutters_on_lines(lns, alphabet=alpha, min_len=3, n_perms=n_perms, seed=seed + idx_c * 17)
        stutter_results[cname] = res
        p_stut_tot.append((cname, res["total_d1"]["perm_p"]))

    _, q_stut, _, _ = multipletests([x[1] for x in p_stut_tot], alpha=0.05, method="fdr_bh")
    for (cname, _), qv in zip(p_stut_tot, q_stut):
        stutter_results[cname]["total_d1"]["q_bh_fdr"] = float(qv)

    # 3. Confusion matrices (Channel A: [a:b], Channel B: d=1 stutters All / CurB / CurA, Combined)
    zl_all_words = [w for ln in _lines_from_canon(zl_canon) for w in ln]
    zl_glyph_counts = Counter(ch for w in zl_all_words for ch in w)

    cm_ab = build_confusion_matrices(raw_markers["single_char_pairs"], EVA_CORE_17, zl_glyph_counts)
    cm_d1_all = build_confusion_matrices(stutter_results["Voy_ZL3b_All"]["sub_pairs"], EVA_CORE_17, zl_glyph_counts)
    cm_d1_curB = build_confusion_matrices(stutter_results["Voy_ZL3b_CurrierB"]["sub_pairs"], EVA_CORE_17, zl_glyph_counts)
    cm_d1_curA = build_confusion_matrices(stutter_results["Voy_ZL3b_CurrierA"]["sub_pairs"], EVA_CORE_17, zl_glyph_counts)
    cm_comb = build_confusion_matrices(
        raw_markers["single_char_pairs"] + stutter_results["Voy_ZL3b_All"]["sub_pairs"],
        EVA_CORE_17,
        zl_glyph_counts,
    )
    # Sensitivity on 19-glyph extended alphabet (including g, h)
    cm_ab_19 = build_confusion_matrices(raw_markers["single_char_pairs"], EVA_EXT_19, zl_glyph_counts)
    cm_d1_19 = build_confusion_matrices(stutter_results["Voy_ZL3b_All"]["sub_pairs"], EVA_EXT_19, zl_glyph_counts)

    preds_17 = build_predictor_matrices(EVA_CORE_17, zl_all_words, include_g_in_minim=False)
    preds_19 = build_predictor_matrices(EVA_EXT_19, zl_all_words, include_g_in_minim=True)

    # Inter-predictor baseline correlations (transparently report S_vis vs S_fsa overlap!)
    pred_overlap = {
        "r_Svis_Sfsa_fitted": _pearson(_upper_tri(preds_17["S_vis"]), _upper_tri(preds_17["S_fsa_fitted"])),
        "r_Svis_Sfsa_schema": _pearson(_upper_tri(preds_17["S_vis"]), _upper_tri(preds_17["S_fsa_schema"])),
        "r_Svis_Snaibbe_sub": _pearson(_upper_tri(preds_17["S_vis"]), _upper_tri(preds_17["S_naibbe_hom_sub"])),
        "r_Sfsa_Snaibbe_sub": _pearson(_upper_tri(preds_17["S_fsa_fitted"]), _upper_tri(preds_17["S_naibbe_hom_sub"])),
        "r_ab_vs_d1_log": _pearson(_upper_tri(cm_ab["M_log"]), _upper_tri(cm_d1_all["M_log"])),
        "r_ab_vs_d1_pmi": _pearson(_upper_tri(cm_ab["M_pmi_err"]), _upper_tri(cm_d1_all["M_pmi_err"])),
    }

    # 4. Run Mantel & Partial Mantel battery across Channel A ([a:b]), Channel B (d=1 stutters), Combined
    channels = [
        ("ChA_brackets_ab", cm_ab, "Transcriber visual-ambiguity baseline (+ possible overwrites)"),
        ("ChB_stutters_d1_all", cm_d1_all, "Live scribal production: adjacent d=1 stutters (All ZL3b)"),
        ("ChB_stutters_d1_CurB", cm_d1_curB, "Live scribal production: adjacent d=1 stutters (Currier B)"),
        ("ChB_stutters_d1_CurA", cm_d1_curA, "Live scribal production: adjacent d=1 stutters (Currier A)"),
        ("Combined_ab_plus_d1", cm_comb, "Pooled reference ([a:b] + d=1 stutters)"),
    ]
    pred_list = [
        ("S_vis", preds_17["S_vis"]),
        ("S_fsa_fitted", preds_17["S_fsa_fitted"]),
        ("S_fsa_schema", preds_17["S_fsa_schema"]),
        ("S_naibbe_hom_sub", preds_17["S_naibbe_hom_sub"]),
        ("S_naibbe_prof", preds_17["S_naibbe_prof"]),
    ]

    mantel_results: dict[str, dict[str, Any]] = {}
    partial_results: dict[str, dict[str, Any]] = {}
    p_mantel_all: list[tuple[str, str, float]] = []
    p_partial_all: list[tuple[str, float]] = []

    sd_ctr = seed + 5000
    for ch_name, cm, _desc in channels:
        for rep_name, mat in (("log1p", cm["M_log"]), ("pmi_err", cm["M_pmi_err"]), ("pmi_corp", cm["M_pmi_corp"])):
            for p_name, p_mat in pred_list:
                sd_ctr += 1
                mkey = f"{ch_name}|{rep_name}|{p_name}"
                mt = mantel_test(mat, p_mat, n_perms=n_perms, seed=sd_ctr)
                mantel_results[mkey] = mt
                p_mantel_all.append((mkey, "pearson", mt["p_pearson"]))

            # Partial Mantel disentangling S_vis vs S_fsa_fitted vs S_naibbe_hom_sub
            for ptag, Bmat, ctrl_list in (
                ("S_vis|S_fsa", preds_17["S_vis"], [preds_17["S_fsa_fitted"]]),
                ("S_fsa|S_vis", preds_17["S_fsa_fitted"], [preds_17["S_vis"]]),
                ("S_naibbe_sub|S_vis+S_fsa", preds_17["S_naibbe_hom_sub"], [preds_17["S_vis"], preds_17["S_fsa_fitted"]]),
                ("S_naibbe_prof|S_vis+S_fsa", preds_17["S_naibbe_prof"], [preds_17["S_vis"], preds_17["S_fsa_fitted"]]),
            ):
                sd_ctr += 1
                pkey = f"{ch_name}|{rep_name}|{ptag}"
                pm = partial_mantel_test(mat, Bmat, ctrl_list, n_perms=n_perms, seed=sd_ctr)
                partial_results[pkey] = pm
                p_partial_all.append((pkey, pm["p_partial"]))

    # 19-glyph sensitivity check (including g, h)
    sens19: dict[str, Any] = {}
    for ch_s, cm_s in (("ChA_ab_19g", cm_ab_19), ("ChB_d1_19g", cm_d1_19)):
        for rep_s, mat_s in (("log1p", cm_s["M_log"]), ("pmi_err", cm_s["M_pmi_err"])):
            for p_n in ("S_vis", "S_fsa_fitted", "S_naibbe_hom_sub"):
                sd_ctr += 1
                sens19[f"{ch_s}|{rep_s}|{p_n}"] = mantel_test(mat_s, preds_19[p_n], n_perms=n_perms, seed=sd_ctr)

    # Apply statsmodels BH-FDR across the Mantel and Partial Mantel families
    _, q_m, _, _ = multipletests([x[2] for x in p_mantel_all], alpha=0.05, method="fdr_bh")
    for (mkey, _, _), qv in zip(p_mantel_all, q_m):
        mantel_results[mkey]["q_bh_fdr"] = float(qv)

    _, q_pm, _, _ = multipletests([x[1] for x in p_partial_all], alpha=0.05, method="fdr_bh")
    for (pkey, _), qv in zip(p_partial_all, q_pm):
        partial_results[pkey]["q_bh_fdr"] = float(qv)

    # Derive crisp forensic verdict distinguishing Channel A vs Channel B
    ab_vis = partial_results["ChA_brackets_ab|pmi_err|S_vis|S_fsa"]
    ab_fsa = partial_results["ChA_brackets_ab|pmi_err|S_fsa|S_vis"]
    d1_vis = partial_results["ChB_stutters_d1_all|pmi_err|S_vis|S_fsa"]
    d1_fsa = partial_results["ChB_stutters_d1_all|pmi_err|S_fsa|S_vis"]
    d1_nai = partial_results["ChB_stutters_d1_all|pmi_err|S_naibbe_sub|S_vis+S_fsa"]
    d1_log_vis = partial_results["ChB_stutters_d1_all|log1p|S_vis|S_fsa"]
    d1_log_fsa = partial_results["ChB_stutters_d1_all|log1p|S_fsa|S_vis"]

    verdict_parts: list[str] = []
    if ab_vis["r_partial"] > ab_fsa["r_partial"] and ab_vis["q_bh_fdr"] < 0.05:
        verdict_parts.append("Channel A ([a:b] inline ambiguity) is driven by VISUAL STROKE SIMILARITY")
    else:
        verdict_parts.append("Channel A ([a:b]) shows mixed/weak visual vs slot signal")

    if d1_fsa["q_bh_fdr"] < 0.05 and d1_vis["q_bh_fdr"] < 0.05:
        verdict_parts.append("Channel B (d=1 live stutters) shows BOTH Slot-FSA positional co-membership AND visual stroke similarity")
    elif d1_fsa["q_bh_fdr"] < 0.05 and d1_vis["q_bh_fdr"] >= 0.05:
        verdict_parts.append("Channel B (d=1 live stutters) is driven by SLOT-FSA POSITIONAL DRIFT (independent of visual stroke similarity)")
    elif d1_vis["q_bh_fdr"] < 0.05 and d1_fsa["q_bh_fdr"] >= 0.05:
        verdict_parts.append("Channel B (d=1 live stutters) is driven by VISUAL COPYING similarity (independent of Slot-FSA)")
    else:
        verdict_parts.append("Channel B (d=1 live stutters) shows neither clean partial visual nor partial Slot-FSA dominance under PMI")

    if d1_nai["q_bh_fdr"] < 0.05:
        verdict_parts.append("Significant partial Naibbe homophone signal detected")
    else:
        verdict_parts.append("Naibbe plaintext-letter cipher-table slip hypothesis NOT_SUPPORTED after controlling for S_vis + S_fsa")

    verdict = " | ".join(verdict_parts)
    total_sec = round(time.perf_counter() - t0, 2)

    # Strip raw pair lists from JSON payload to keep JSON compact & clean
    stut_clean = {
        k: {kk: vv for kk, vv in v.items() if kk != "sub_pairs"}
        for k, v in stutter_results.items()
    }
    raw_clean = {k: v for k, v in raw_markers.items() if k != "single_char_pairs"}

    payload = {
        "track": "Track_3_2_Scribal_Errors",
        "runtime_sec": total_sec,
        "n_perms": n_perms,
        "eva_core_17": list(EVA_CORE_17),
        "eva_stroke_families": {k: list(v) for k, v in EVA_STROKE_FAMILIES.items()},
        "raw_zl3b_markers": raw_clean,
        "stutter_audit": stut_clean,
        "predictor_intercorrelations": pred_overlap,
        "confusion_matrices_17": {
            "ChA_brackets_ab_sym": cm_ab["M_sym"].tolist(),
            "ChA_brackets_ab_dir": cm_ab["M_dir"].tolist(),
            "ChB_stutters_d1_sym": cm_d1_all["M_sym"].tolist(),
            "ChB_stutters_d1_dir": cm_d1_all["M_dir"].tolist(),
            "ChA_directed_asymmetry": cm_ab["directed_asymmetry"][:12],
            "ChB_directed_asymmetry": cm_d1_all["directed_asymmetry"][:12],
        },
        "mantel_results": mantel_results,
        "partial_mantel_results": partial_results,
        "sensitivity_19g": sens19,
        "verdict": verdict,
    }

    # Format clean raw stdout log
    out: list[str] = [
        "==========================================================================================================================================",
        "HUNTER SPRINT 3 — TRACK 3.2: FORENSIC SCRIBAL ERROR CONFUSION MATRIX & ADJACENT d=1 STUTTER AUDIT",
        f"N_perms={n_perms} | Seed={seed} | Core EVA Alphabet (17 glyphs): {''.join(EVA_CORE_17)} | Runtime: {total_sec:.1f}s",
        f"VERDICT: {verdict}",
        "==========================================================================================================================================",
        "",
        "--- 1. RAW ZL3b-n.txt MARKER INVENTORY (STRICT SEPARATION OF CHANNELS) ---",
        f"  Channel A ([alt1:alt2] transcriber ambiguity / possible overwrites): total={raw_markers['n_brackets_total']}, colon={raw_markers['n_brackets_with_colon']}, single-char={raw_markers['n_single_char_pairs']}, multi/illegible={raw_markers['n_multi_or_illegible_pairs']}",
        f"    Top 10 single-char [a:b] (sym): {raw_markers['top15_single_sym'][:10]}",
        f"    Top 8 multi-char/illegible:     {raw_markers['top15_multi_or_illegible'][:8]}",
        f"  Channel B (<!corr?> editorial scribal correction notes): total={raw_markers['n_corr_comments']} -> {raw_markers['corr_comment_counts']}",
        f"  Channel C (<-> physical illustration-gap markers, SEPARATED): total={raw_markers['n_drawing_gap_markers']}, flanking pairs={raw_markers['n_gap_flanking_word_pairs']}, d=1 rate across gap={raw_markers['gap_flanking_d1_rate_pct']:.3f}% ({raw_markers['gap_flanking_d1_total']} total: {raw_markers['gap_flanking_d1_sub']} sub + {raw_markers['gap_flanking_d1_indel']} indel)",
        "",
        "--- 2. ADJACENT d=1 WORD STUTTER RATES (len >= 3) VS 1,000 WITHIN-LINE SHUFFLES ---",
        f"  {'Corpus':<24} | {'AdjPairs':>8} | {'d=1 Tot':>7} | {'Rate%':>6} | {'Null%':>6} | {'Fold':>5} | {'Z':>6} | {'p_perm':<11} | {'q_BH':>7} | {'Sub% / Indel%'}",
        "  " + "-" * 124,
    ]
    for cname, res in stutter_results.items():
        td = res["total_d1"]
        sd = res["sub_d1"]
        id_ = res["indel_d1"]
        q_s = "<0.001" if td["q_bh_fdr"] < 0.001 else f"{td['q_bh_fdr']:6.4f}"
        out.append(
            f"  {cname:<24} | {res['n_adj_pairs']:>8} | {td['count']:>7} | {td['rate_pct']:6.3f} | "
            f"{td['null_mean_pct']:6.3f} | {td['fold_enrichment']:5.2f} | {td['z_score']:+6.2f} | "
            f"{td['perm_p_str']:<11} | {q_s:>7} | {sd['rate_pct']:.3f}% ({sd['count']}) / {id_['rate_pct']:.3f}% ({id_['count']})"
        )

    out.extend([
        "",
        "  Top 12 d=1 Substitution Stutter Pairs (ZL3b All): " + str(stutter_results["Voy_ZL3b_All"]["top15_sub_sym"][:12]),
        "  Top 12 d=1 Substitution Stutter Pairs (v101 All): " + str(stutter_results["Voy_v101_All"]["top15_sub_sym"][:12]),
        "",
        "--- 3. PREDICTOR INTER-CORRELATIONS & CHANNEL A vs CHANNEL B CORRELATION ---",
        f"  r(S_vis, S_fsa_fitted)={pred_overlap['r_Svis_Sfsa_fitted']:+.3f} | r(S_vis, S_fsa_schema)={pred_overlap['r_Svis_Sfsa_schema']:+.3f} | "
        f"r(S_vis, S_naibbe_sub)={pred_overlap['r_Svis_Snaibbe_sub']:+.3f} | r(S_fsa, S_naibbe_sub)={pred_overlap['r_Sfsa_Snaibbe_sub']:+.3f}",
        f"  r(ChannelA_[a:b], ChannelB_d1): log1p={pred_overlap['r_ab_vs_d1_log']:+.3f}, pmi_err={pred_overlap['r_ab_vs_d1_pmi']:+.3f}",
        "",
        "--- 4. MANTEL CORRELATIONS (N_perms = 1,000; RAW log1p & FREQUENCY-ADJUSTED PMI) ---",
        f"  {'Channel':<22} | {'Matrix':<8} | {'Predictor':<17} | {'r_Pears':>7} | {'Z':>6} | {'p_perm':<11} | {'q_BH':>7} | {'rho_Spr':>7}",
        "  " + "-" * 108,
    ])
    for ch_name in ("ChA_brackets_ab", "ChB_stutters_d1_all", "ChB_stutters_d1_CurB", "ChB_stutters_d1_CurA", "Combined_ab_plus_d1"):
        for rep_name in ("log1p", "pmi_err"):
            for p_name in ("S_vis", "S_fsa_fitted", "S_naibbe_hom_sub", "S_naibbe_prof"):
                mt = mantel_results[f"{ch_name}|{rep_name}|{p_name}"]
                q_s = "<0.001" if mt["q_bh_fdr"] < 0.001 else f"{mt['q_bh_fdr']:6.4f}"
                out.append(
                    f"  {ch_name:<22} | {rep_name:<8} | {p_name:<17} | {mt['r_pearson']:+7.3f} | {mt['z_pearson']:+6.2f} | "
                    f"{mt['p_pearson_str']:<11} | {q_s:>7} | {mt['rho_spearman']:+7.3f}"
                )

    out.extend([
        "",
        "--- 5. PARTIAL MANTEL CORRELATIONS (DISENTANGLING VISUAL vs SLOT-FSA vs NAIBBE) ---",
        f"  {'Channel':<22} | {'Matrix':<8} | {'Partial Test':<26} | {'r_part':>7} | {'Z':>6} | {'p_perm':<11} | {'q_BH':>7}",
        "  " + "-" * 104,
    ])
    for ch_name in ("ChA_brackets_ab", "ChB_stutters_d1_all", "ChB_stutters_d1_CurB", "ChB_stutters_d1_CurA"):
        for rep_name in ("log1p", "pmi_err"):
            for ptag in ("S_vis|S_fsa", "S_fsa|S_vis", "S_naibbe_sub|S_vis+S_fsa"):
                pm = partial_results[f"{ch_name}|{rep_name}|{ptag}"]
                q_s = "<0.001" if pm["q_bh_fdr"] < 0.001 else f"{pm['q_bh_fdr']:6.4f}"
                out.append(
                    f"  {ch_name:<22} | {rep_name:<8} | {ptag:<26} | {pm['r_partial']:+7.3f} | {pm['z_partial']:+6.2f} | "
                    f"{pm['p_partial_str']:<11} | {q_s:>7}"
                )

    out.extend(["", "--- 6. DIRECTED ASYMMETRY CHECK (TOP PAIRS WITH n >= 10) ---"])
    for label, rows_a in (("ChA [a:b]", cm_ab["directed_asymmetry"][:8]), ("ChB d=1 sub", cm_d1_all["directed_asymmetry"][:8])):
        out.append(f"  {label}:")
        for r in rows_a:
            out.append(
                f"    {r['fwd']:<7} {r['n_fwd']:>3} vs {r['n_rev']:>3} (tot={r['total']:>3}, frac={r['fwd_frac']:.3f}, {r['binom_p_str']}, q_BH={r.get('q_bh_fdr', 1.0):.4f})"
            )

    txt = "\n".join(out) + "\n"
    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    (LOGS_DIR / "track_3_2_scribal_errors.txt").write_text(txt, encoding="utf-8")
    (LOGS_DIR / "track_3_2_scribal_errors.json").write_text(json.dumps(sanitize_json(payload), indent=2) + "\n", encoding="utf-8")

    # Isolated Sprint 3 ledger entries
    zl_st = stutter_results["Voy_ZL3b_All"]["total_d1"]
    v1_st = stutter_results["Voy_v101_All"]["total_d1"]
    ledger_rows = [
        {
            "Claim_ID": "S3_T32_STUTTER_ZL3B",
            "Track": "Track_3_2",
            "Metric": "ZL3b_All_adjacent_d1_stutter_rate_pct",
            "Value": f"{zl_st['rate_pct']:.3f}%",
            "CI_or_SD": f"null={zl_st['null_mean_pct']:.3f}+/-{zl_st['null_sd_pct']:.3f}% (fold={zl_st['fold_enrichment']:.2f}x, Z={zl_st['z_score']:+.2f})",
            "p_value": zl_st["perm_p_str"],
            "q_BH_FDR": f"{max(zl_st['q_bh_fdr'], 1e-4):.4f}",
            "Script_Path": "experiments/hunter_sprints/sprint3_nomenclator/track_3_2_scribal_errors.py",
            "Seed": str(seed),
            "Raw_Stdout_File": "experiments/hunter_sprints/sprint3_nomenclator/logs/track_3_2_scribal_errors.txt",
        },
        {
            "Claim_ID": "S3_T32_STUTTER_V101",
            "Track": "Track_3_2",
            "Metric": "v101_All_adjacent_d1_stutter_rate_pct",
            "Value": f"{v1_st['rate_pct']:.3f}%",
            "CI_or_SD": f"null={v1_st['null_mean_pct']:.3f}+/-{v1_st['null_sd_pct']:.3f}% (fold={v1_st['fold_enrichment']:.2f}x, Z={v1_st['z_score']:+.2f})",
            "p_value": v1_st["perm_p_str"],
            "q_BH_FDR": f"{max(v1_st['q_bh_fdr'], 1e-4):.4f}",
            "Script_Path": "experiments/hunter_sprints/sprint3_nomenclator/track_3_2_scribal_errors.py",
            "Seed": str(seed),
            "Raw_Stdout_File": "experiments/hunter_sprints/sprint3_nomenclator/logs/track_3_2_scribal_errors.txt",
        },
        {
            "Claim_ID": "S3_T32_PMANTEL_AB_VIS",
            "Track": "Track_3_2",
            "Metric": "ChA_brackets_ab_pmi_partial_Mantel_Svis_given_Sfsa",
            "Value": f"{ab_vis['r_partial']:+.4f}",
            "CI_or_SD": f"Z={ab_vis['z_partial']:+.2f}",
            "p_value": ab_vis["p_partial_str"],
            "q_BH_FDR": f"{max(ab_vis['q_bh_fdr'], 1e-4):.4f}",
            "Script_Path": "experiments/hunter_sprints/sprint3_nomenclator/track_3_2_scribal_errors.py",
            "Seed": str(seed),
            "Raw_Stdout_File": "experiments/hunter_sprints/sprint3_nomenclator/logs/track_3_2_scribal_errors.txt",
        },
        {
            "Claim_ID": "S3_T32_PMANTEL_D1_FSA",
            "Track": "Track_3_2",
            "Metric": "ChB_stutters_d1_pmi_partial_Mantel_Sfsa_given_Svis",
            "Value": f"{d1_fsa['r_partial']:+.4f}",
            "CI_or_SD": f"Z={d1_fsa['z_partial']:+.2f} (log1p r={d1_log_fsa['r_partial']:+.4f})",
            "p_value": d1_fsa["p_partial_str"],
            "q_BH_FDR": f"{max(d1_fsa['q_bh_fdr'], 1e-4):.4f}",
            "Script_Path": "experiments/hunter_sprints/sprint3_nomenclator/track_3_2_scribal_errors.py",
            "Seed": str(seed),
            "Raw_Stdout_File": "experiments/hunter_sprints/sprint3_nomenclator/logs/track_3_2_scribal_errors.txt",
        },
        {
            "Claim_ID": "S3_T32_PMANTEL_D1_VIS",
            "Track": "Track_3_2",
            "Metric": "ChB_stutters_d1_pmi_partial_Mantel_Svis_given_Sfsa",
            "Value": f"{d1_vis['r_partial']:+.4f}",
            "CI_or_SD": f"Z={d1_vis['z_partial']:+.2f} (log1p r={d1_log_vis['r_partial']:+.4f})",
            "p_value": d1_vis["p_partial_str"],
            "q_BH_FDR": f"{max(d1_vis['q_bh_fdr'], 1e-4):.4f}",
            "Script_Path": "experiments/hunter_sprints/sprint3_nomenclator/track_3_2_scribal_errors.py",
            "Seed": str(seed),
            "Raw_Stdout_File": "experiments/hunter_sprints/sprint3_nomenclator/logs/track_3_2_scribal_errors.txt",
        },
        {
            "Claim_ID": "S3_T32_PMANTEL_D1_NAIBBE",
            "Track": "Track_3_2",
            "Metric": "ChB_stutters_d1_pmi_partial_Mantel_Snaibbe_given_Svis_Sfsa",
            "Value": f"{d1_nai['r_partial']:+.4f}",
            "CI_or_SD": f"Z={d1_nai['z_partial']:+.2f}",
            "p_value": d1_nai["p_partial_str"],
            "q_BH_FDR": f"{max(d1_nai['q_bh_fdr'], 1e-4):.4f}",
            "Script_Path": "experiments/hunter_sprints/sprint3_nomenclator/track_3_2_scribal_errors.py",
            "Seed": str(seed),
            "Raw_Stdout_File": "experiments/hunter_sprints/sprint3_nomenclator/logs/track_3_2_scribal_errors.txt",
        },
    ]
    append_sprint3_ledger_rows(ledger_rows, replace_track="Track_3_2")
    return payload, txt


def main() -> None:
    _, txt = run_track_3_2()
    print(txt)


if __name__ == "__main__":
    main()
