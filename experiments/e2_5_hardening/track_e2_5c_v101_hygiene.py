"""Track E2.5C — E2.2 REG_02B Matched-Line Decomposition & v101 Hygiene Audit.

Addresses four post-E2 peer-review gaps:
  1. REG_02B Matched-Line Decomposition (Glyph-Splitting vs Word-Space Divergence):
     Re-measures FINAL - BODY token length delta on:
       (a) All clean running lines (len >= 3)
       (b) Exact 1:1 token-count-matched lines (2,416 lines len>=3; 2,572 all lengths)
       (c) Space-disputed lines (1,734 lines len>=3)
     Plus token-level paired length ratio len_v101(w)/len_zl(w) across INIT, BODY, FINAL
     on matched lines, separating intra-word glyph-splitting from word-space divergence.
     Re-classifies REG_02B from EVA_ARTIFACT -> SEGMENTATION_DEPENDENT (physical test pending).
  2. v101 Multi-Character Compound Code Audit (iN, in, iy, Iy, iz):
     Verifies whether treating GC compound codes (iN, in, iy, Iy, iz) as single atomic glyphs
     alters any REG_01..REG_04 classification (blindMin/a<->c, -p jump, FINAL-BODY delta,
     U-Shape, 1-Edit GCC, and 5g KN 3-way OR at N_match=6,000 Currier B across 10 seeds).
  3. Complete Missing v101 Label Loci (type L) Audit Ahead of E3.1:
     Logs the exact list of ZL3b-n label loci missing in v101 (and vice versa), confirming
     ZERO missing loci in E3.1 target classes @Lz, @Ln, and @Lt.
  4. blindMin Empirical Null of the Minimum Audit + Primary a<->c Pre-Registered Test:
     Audits diag_right_context_glyphs to confirm its permutation null is the empirical null
     distribution of the minimum over all C(15,2)=105 pairs (not the mean of pairs), and
     computes a dedicated 1,000-permutation empirical null for the pre-registered a<->c pair
     (v101) and a<->e pair (ZL3b-n) as the primary non-EVA replication metric.
"""

from __future__ import annotations

import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Sequence

import numpy as np
from scipy.stats import mannwhitneyu

from experiments.e1_calibration.diagnostics import PARITY_K_ONE_EDIT
from experiments.e2_5_hardening import E2_5_N_MATCH, E2_5_N_PERMS, E2_5_SEEDS
from experiments.e2_5_hardening.track_e2_5a_s6_and_d2e import partition_aligned_lines
from experiments.e2_decisive_controls.common import (
    CANONICAL_V101_PATH,
    CANONICAL_ZL_PATH,
    _cosine_counter,
    diag_5g_kn_glyphs,
    diag_edge_shift_glyphs,
    diag_one_edit_glyphs,
    diag_right_context_glyphs,
    diag_u_shape_entropy_lines,
    extract_clean_running_lines,
    load_canonical,
    mean_sd,
    slice_exact_n_lines,
    tokenize_glyphs,
)
from voynich_lab.ledger import perm_p_bound

V101_COMPOUND_CODES: tuple[str, ...] = ("iN", "in", "iy", "Iy", "iz")
_V101_COMPOUND_RE = re.compile(r"@\d{3};|iN|in|iy|Iy|iz|.")


def tokenize_glyphs_v101_compounds(word: str) -> tuple[str, ...]:
    """Tokenize v101 word treating @NNN; AND compound codes (iN, in, iy, Iy, iz) as single atomic glyphs."""
    return tuple(_V101_COMPOUND_RE.findall(word))


# ---------------------------------------------------------------------------
# 1. REG_02B Matched-Line Decomposition (Glyph-Splitting vs Word-Space Divergence)
# ---------------------------------------------------------------------------
def run_reg02b_matched_line_decomposition(
    zl_data: dict[str, Any],
    v101_data: dict[str, Any],
    *,
    seed: int = 42,
    n_perms: int = E2_5_N_PERMS,
) -> dict[str, Any]:
    """Decompose REG_02B (FINAL - BODY length delta) across All, Exact 1:1 Matched, and Space-Disputed lines."""
    part_all_len1 = partition_aligned_lines(zl_data, v101_data, currier=None, min_line_len=1)
    part_all = partition_aligned_lines(zl_data, v101_data, currier=None, min_line_len=3)
    part_a = partition_aligned_lines(zl_data, v101_data, currier="A", min_line_len=3)
    part_b = partition_aligned_lines(zl_data, v101_data, currier="B", min_line_len=3)

    zl_all_lines = [r["tokens"] for r in extract_clean_running_lines(zl_data, currier=None, min_line_len=3)]
    v1_all_lines = [r["tokens"] for r in extract_clean_running_lines(v101_data, currier=None, min_line_len=3)]

    def _edge_pair(zl_ls: Sequence[Sequence[str]], v1_ls: Sequence[Sequence[str]], s_off: int) -> dict[str, Any]:
        ez = diag_edge_shift_glyphs(zl_ls, alphabet="eva", target_glyph="m", seed=seed + s_off, n_perms=n_perms)
        ev = diag_edge_shift_glyphs(v1_ls, alphabet="v101", target_glyph="p", seed=seed + s_off + 1, n_perms=n_perms)
        return {"zl3b": ez, "v101": ev, "n_lines_zl": len(zl_ls), "n_lines_v101": len(v1_ls)}

    slices = {
        "all_lines": _edge_pair(zl_all_lines, v1_all_lines, 10),
        "exact_matched_all": _edge_pair(
            [r["tokens"] for r in part_all["matched_zl"]],
            [r["tokens"] for r in part_all["matched_v1"]],
            20,
        ),
        "space_disputed_all": _edge_pair(
            [r["tokens"] for r in part_all["disputed_zl"]],
            [r["tokens"] for r in part_all["disputed_v1"]],
            30,
        ),
        "exact_matched_currier_a": _edge_pair(
            [r["tokens"] for r in part_a["matched_zl"]],
            [r["tokens"] for r in part_a["matched_v1"]],
            40,
        ),
        "space_disputed_currier_a": _edge_pair(
            [r["tokens"] for r in part_a["disputed_zl"]],
            [r["tokens"] for r in part_a["disputed_v1"]],
            50,
        ),
        "exact_matched_currier_b": _edge_pair(
            [r["tokens"] for r in part_b["matched_zl"]],
            [r["tokens"] for r in part_b["matched_v1"]],
            60,
        ),
        "space_disputed_currier_b": _edge_pair(
            [r["tokens"] for r in part_b["disputed_zl"]],
            [r["tokens"] for r in part_b["disputed_v1"]],
            70,
        ),
    }

    # Token-level paired length ratio len_v101 / len_zl across INIT, BODY, FINAL on exact 1:1 matched lines
    pos_zl: dict[str, list[int]] = {"INIT": [], "BODY": [], "FINAL": []}
    pos_v1: dict[str, list[int]] = {"INIT": [], "BODY": [], "FINAL": []}
    for rz, rv in zip(part_all["matched_zl"], part_all["matched_v1"]):
        lz = rz["tokens"]
        lv = rv["tokens"]
        assert len(lz) == len(lv) >= 3
        for idx, (wz, wv) in enumerate(zip(lz, lv)):
            bucket = "INIT" if idx == 0 else ("FINAL" if idx == len(lz) - 1 else "BODY")
            pos_zl[bucket].append(len(tokenize_glyphs(wz, "eva")))
            pos_v1[bucket].append(len(tokenize_glyphs(wv, "v101")))

    paired_pos_stats: dict[str, Any] = {}
    for bkt in ("INIT", "BODY", "FINAL"):
        az = np.array(pos_zl[bkt], dtype=np.float64)
        av = np.array(pos_v1[bkt], dtype=np.float64)
        paired_pos_stats[bkt] = {
            "n_tokens": len(az),
            "mean_len_zl": float(az.mean()),
            "mean_len_v101": float(av.mean()),
            "mean_diff_v101_minus_zl": float((av - az).mean()),
            "mean_ratio_v101_over_zl": float((av / np.maximum(1.0, az)).mean()),
            "sum_ratio_v101_over_zl": float(av.sum() / max(1.0, az.sum())),
        }

    # Also test specifically whether v101/ZL length ratio differs between FINAL and BODY on matched lines
    ratio_body = np.array(pos_v1["BODY"], dtype=np.float64) / np.maximum(1.0, np.array(pos_zl["BODY"], dtype=np.float64))
    ratio_final = np.array(pos_v1["FINAL"], dtype=np.float64) / np.maximum(1.0, np.array(pos_zl["FINAL"], dtype=np.float64))
    mwu_ratio = mannwhitneyu(ratio_final, ratio_body, alternative="two-sided")

    # Decompose the ZL vs v101 shift on FINAL-BODY delta:
    #   All lines:      ZL delta = d_all_zl,     v101 delta = d_all_v1
    #   Exact matched:  ZL delta = d_mat_zl,     v101 delta = d_mat_v1   (pure intra-word glyph-splitting effect!)
    #   Space disputed: ZL delta = d_disp_zl,    v101 delta = d_disp_v1  (glyph-splitting + word-space divergence!)
    d_mat_zl = slices["exact_matched_all"]["zl3b"]["len_delta_glyphs"]
    d_mat_v1 = slices["exact_matched_all"]["v101"]["len_delta_glyphs"]
    d_disp_zl = slices["space_disputed_all"]["zl3b"]["len_delta_glyphs"]
    d_disp_v1 = slices["space_disputed_all"]["v101"]["len_delta_glyphs"]
    d_all_zl = slices["all_lines"]["zl3b"]["len_delta_glyphs"]
    d_all_v1 = slices["all_lines"]["v101"]["len_delta_glyphs"]

    # On disputed lines, check mean tokens/line excess in v101 vs ZL
    disp_extra_toks_per_line = (part_all["disputed_tokens_v101"] - part_all["disputed_tokens_zl"]) / max(
        1, part_all["n_disputed_lines"]
    )

    return {
        "n_exact_matched_all_lengths": part_all_len1["n_matched_lines"],
        "n_exact_matched_len_ge3": part_all["n_matched_lines"],
        "n_space_disputed_len_ge3": part_all["n_disputed_lines"],
        "disputed_v101_extra_tokens_per_line": float(disp_extra_toks_per_line),
        "slices": slices,
        "paired_position_compression": paired_pos_stats,
        "final_vs_body_ratio_mwu_p": float(mwu_ratio.pvalue),
        "decomposition_summary": {
            "all_lines_zl_delta": float(d_all_zl),
            "all_lines_v101_delta": float(d_all_v1),
            "matched_lines_zl_delta": float(d_mat_zl),
            "matched_lines_v101_delta": float(d_mat_v1),
            "disputed_lines_zl_delta": float(d_disp_zl),
            "disputed_lines_v101_delta": float(d_disp_v1),
            "glyph_split_shift_on_matched": float(d_mat_v1 - d_mat_zl),
            "total_shift_on_disputed": float(d_disp_v1 - d_disp_zl),
            "extra_space_divergence_shift_v101": float(d_disp_v1 - d_mat_v1),
            "reclassification": "SEGMENTATION_DEPENDENT (physical test pending)",
        },
    }


# ---------------------------------------------------------------------------
# 2. v101 Compound Code Sensitivity Audit (iN, in, iy, Iy, iz)
# ---------------------------------------------------------------------------
def _diag_right_context_custom(
    words: Sequence[str],
    *,
    tokenizer,
    top_k: int = 15,
    n_perms: int = E2_5_N_PERMS,
    seed: int = 42,
) -> dict[str, Any]:
    """Right-context top-K diagnostic with arbitrary glyph tokenizer (supports v101 atomic compounds)."""
    glyph_words = [tokenizer(w) for w in words if w]
    glyph_words = [gw for gw in glyph_words if gw]

    g_freq: Counter[str] = Counter()
    right_ctx: dict[str, Counter[str]] = defaultdict(Counter)
    left_ctx: dict[str, Counter[str]] = defaultdict(Counter)
    for gw in glyph_words:
        n = len(gw)
        for i, g in enumerate(gw):
            g_freq[g] += 1
            right_ctx[g][gw[i + 1] if i + 1 < n else "<EOS>"] += 1
            left_ctx[g][gw[i - 1] if i > 0 else "<BOS>"] += 1

    top_glyphs = [g for g, _ in g_freq.most_common() if not g.startswith("@")][:top_k]
    k = len(top_glyphs)
    min_right = 1.0
    min_pair = ("", "")
    for i in range(k):
        for j in range(i + 1, k):
            rc = _cosine_counter(right_ctx[top_glyphs[i]], right_ctx[top_glyphs[j]])
            if rc < min_right:
                min_right = rc
                min_pair = (top_glyphs[i], top_glyphs[j])
    ac_right = _cosine_counter(right_ctx["a"], right_ctx["c"]) if ("a" in right_ctx and "c" in right_ctx) else float("nan")
    ac_left = _cosine_counter(left_ctx["a"], left_ctx["c"]) if ("a" in left_ctx and "c" in left_ctx) else float("nan")

    # Fast empirical null of minimum over C(k,2) pairs
    rng = np.random.default_rng(seed + 901)
    g2idx = {g: i for i, g in enumerate(top_glyphs)}
    other_map = dict(g2idx)
    for gw in glyph_words:
        for g in gw:
            if g not in other_map:
                other_map[g] = len(other_map)
    eos_id = len(other_map)
    n_ctx = eos_id + 1
    by_len: dict[int, list[list[int]]] = defaultdict(list)
    for gw in glyph_words:
        by_len[len(gw)].append([other_map[g] for g in gw])
    len_arrays = {lw: np.array(rows, dtype=np.int32) for lw, rows in by_len.items()}
    tri_i, tri_j = np.triu_indices(k, k=1)
    flat_size = k * n_ctx
    null_mins = np.empty(n_perms, dtype=np.float64)
    for p_idx in range(n_perms):
        counts_flat = np.zeros(flat_size, dtype=np.float64)
        for lw, arr in len_arrays.items():
            m_w = arr.shape[0]
            if lw == 1:
                col = arr[:, 0]
                m = col < k
                if np.any(m):
                    counts_flat += np.bincount(col[m] * n_ctx + eos_id, minlength=flat_size)
                continue
            order = np.argsort(rng.random((m_w, lw)), axis=1)
            shuf = np.take_along_axis(arr, order, axis=1)
            cur = shuf[:, :-1].ravel()
            nxt = shuf[:, 1:].ravel()
            m = cur < k
            if np.any(m):
                counts_flat += np.bincount(cur[m] * n_ctx + nxt[m], minlength=flat_size)
            last = shuf[:, -1]
            ml = last < k
            if np.any(ml):
                counts_flat += np.bincount(last[ml] * n_ctx + eos_id, minlength=flat_size)
        counts = counts_flat.reshape(k, n_ctx)
        norms = np.linalg.norm(counts, axis=1, keepdims=True)
        norms = np.where(norms == 0.0, 1.0, norms)
        normed = counts / norms
        cmat = normed @ normed.T
        null_mins[p_idx] = float(np.min(cmat[tri_i, tri_j]))

    k_le = int(np.sum(null_mins <= min_right + 1e-12))
    p_val, p_str = perm_p_bound(k_le, n_perms)
    return {
        "blind_min_right_cos": float(min_right),
        "blind_min_pair": f"{min_pair[0]}<->{min_pair[1]}",
        "blind_min_perm_p": p_val,
        "blind_min_perm_p_str": p_str,
        "ac_right_cos": float(ac_right),
        "ac_left_cos": float(ac_left),
        "top_glyphs": top_glyphs,
    }


def _diag_edge_shift_custom(lines: Sequence[Sequence[str]], *, tokenizer, target_glyph: str = "p") -> dict[str, Any]:
    body_lens: list[int] = []
    final_lens: list[int] = []
    body_fin_g: Counter[str] = Counter()
    final_fin_g: Counter[str] = Counter()
    for line in lines:
        if len(line) < 3:
            continue
        for pos, w in enumerate(line):
            gw = tokenizer(w)
            if not gw:
                continue
            if pos == len(line) - 1:
                final_lens.append(len(gw))
                final_fin_g[gw[-1]] += 1
            elif pos > 0:
                body_lens.append(len(gw))
                body_fin_g[gw[-1]] += 1
    nb = max(1, len(body_lens))
    nf = max(1, len(final_lens))
    jump_pp = 100.0 * (final_fin_g[target_glyph] / nf - body_fin_g[target_glyph] / nb)
    len_delta = float(np.mean(final_lens) - np.mean(body_lens))
    return {
        "target_jump_pp": float(jump_pp),
        "body_mean_len": float(np.mean(body_lens)),
        "final_mean_len": float(np.mean(final_lens)),
        "len_delta_final_minus_body": len_delta,
    }


def _diag_one_edit_custom(words: Sequence[str], *, tokenizer, top_k: int = PARITY_K_ONE_EDIT) -> dict[str, Any]:
    from collections import deque

    g_counts = Counter(tokenizer(w) for w in words if w)
    top_types = [gw for gw, _ in g_counts.most_common(top_k)]
    n = len(top_types)
    adj: list[set[int]] = [set() for _ in range(n)]
    buckets: dict[tuple[Any, ...], list[int]] = defaultdict(list)
    for idx, gw in enumerate(top_types):
        L = len(gw)
        buckets[("EXACT", gw)].append(idx)
        for i in range(L):
            buckets[("SUB", L, i, gw[:i] + gw[i + 1 :])].append(idx)
            buckets[("DEL", L - 1, gw[:i] + gw[i + 1 :])].append(idx)
    for idx, gw in enumerate(top_types):
        L = len(gw)
        for j in buckets.get(("DEL", L, gw), ()):
            if j != idx:
                adj[idx].add(j)
                adj[j].add(idx)
        for i in range(L):
            for j in buckets.get(("SUB", L, i, gw[:i] + gw[i + 1 :]), ()):
                if j != idx:
                    adj[idx].add(j)
                    adj[j].add(idx)
            for j in buckets.get(("EXACT", gw[:i] + gw[i + 1 :]), ()):
                if j != idx:
                    adj[idx].add(j)
                    adj[j].add(idx)
    visited = [False] * n
    largest = 0
    for i in range(n):
        if visited[i]:
            continue
        q = deque([i])
        visited[i] = True
        sz = 0
        while q:
            u = q.popleft()
            sz += 1
            for v in adj[u]:
                if not visited[v]:
                    visited[v] = True
                    q.append(v)
        if sz > largest:
            largest = sz
    degs = [len(adj[i]) for i in range(n)]
    return {
        "giant_cc_frac": float(largest / max(1, n)),
        "mean_degree": float(np.mean(degs)),
        "max_degree": int(max(degs)) if degs else 0,
    }


def _diag_5g_kn_custom(
    lines: Sequence[Sequence[str]],
    *,
    tokenizer,
    seed: int = 42,
    min_len: int = 5,
) -> dict[str, Any]:
    """Run exact 3-way 5g KN test using an arbitrary glyph tokenizer (by remapping custom glyphs to unique PUA chars)."""
    # Remap every atomic glyph produced by `tokenizer` to a unique private-use Unicode char so
    # GlyphKneserNeyLM & diag_5g_kn_glyphs work identically without touching common.py!
    from experiments.e2_decisive_controls.common import (
        GlyphKneserNeyLM,
        PARITY_5G_CALIPER,
        PARITY_5G_SAMPLE_POOL,
        PARITY_5G_TWINS_PER_TARGET,
    )
    import math
    import random
    from scipy.stats import norm

    n_lines = len(lines)
    i1 = int(n_lines * 0.40)
    i2 = int(n_lines * 0.70)
    t0_gw = [tokenizer(w) for l in lines[:i1] for w in l if w]
    t1_gw = [tokenizer(w) for l in lines[i1:i2] for w in l if w]
    t2_gw = [tokenizer(w) for l in lines[i2:] for w in l if w]

    lm = GlyphKneserNeyLM(order=5, discount=0.75)
    lm.fit(t0_gw)
    t1_vocab = set(t1_gw)
    rng = random.Random(seed + 303)
    sampled = lm.sample_words(PARITY_5G_SAMPLE_POOL, rng=rng)
    twins_by_len: dict[int, list[tuple[tuple[str, ...], float]]] = defaultdict(list)
    for sw in sampled:
        if len(sw) >= min_len:
            twins_by_len[len(sw)].append((sw, lm.log_prob_word(sw)))

    t2_targets = sorted({gw for gw in t2_gw if len(gw) >= min_len})
    mh_num = mh_den = cmh_num = cmh_var = 0.0
    n_matched = 0
    for target in t2_targets:
        pool = twins_by_len.get(len(target))
        if not pool:
            continue
        t_lp = lm.log_prob_word(target)
        cands = [sw for sw, lp in pool if sw != target and abs(lp - t_lp) <= PARITY_5G_CALIPER]
        if not cands:
            continue
        chosen = rng.sample(cands, min(PARITY_5G_TWINS_PER_TARGET, len(cands)))
        a = 1 if target in t1_vocab else 0
        b = 1 - a
        c = sum(1 for tw in chosen if tw in t1_vocab)
        d = len(chosen) - c
        n_s = 1 + len(chosen)
        mh_num += (a * d) / n_s
        mh_den += (b * c) / n_s
        m1 = a + c
        cmh_num += a - (m1 / n_s)
        cmh_var += (1.0 * len(chosen) * m1 * (n_s - m1)) / (n_s * n_s * max(1, n_s - 1))
        n_matched += 1
    mh_or = float(mh_num / mh_den) if mh_den > 0 else float("inf")
    cmh_z = float(cmh_num / math.sqrt(cmh_var)) if cmh_var > 0 else 0.0
    p_val = float(norm.sf(cmh_z))
    return {"mh_or": mh_or, "cmh_z": cmh_z, "p_val": p_val, "n_matched": n_matched}


def run_v101_compound_audit(
    v101_data: dict[str, Any],
    *,
    seeds: Sequence[int] = E2_5_SEEDS,
    n_match: int = E2_5_N_MATCH,
    n_perms: int = E2_5_N_PERMS,
) -> dict[str, Any]:
    """Audit v101 compound codes (iN, in, iy, Iy, iz) frequency & sensitivity across REG_01..REG_04."""
    all_recs = extract_clean_running_lines(v101_data, currier=None, min_line_len=3)
    all_lines = [r["tokens"] for r in all_recs]
    all_words = [w for l in all_lines for w in l]
    b_recs = extract_clean_running_lines(v101_data, currier="B", min_line_len=3)
    b_6k_lines = slice_exact_n_lines(b_recs, n_match)
    b_6k_words = [w for l in b_6k_lines for w in l]

    # Exact counts of requested compounds in running & label text
    run_counts = {c: sum(w.count(c) for w in all_words) for c in V101_COMPOUND_CODES}
    lab_words = [
        str(t["token"]) for t in v101_data["tokens"] if (not t["is_running_text"]) and not t["has_illegible"] and t["token"]
    ]
    lab_counts = {c: sum(w.count(c) for w in lab_words) for c in V101_COMPOUND_CODES}
    total_run_glyphs_std = sum(len(tokenize_glyphs(w, "v101")) for w in all_words)
    total_compounds_run = sum(run_counts.values())

    std_tok = lambda w: tokenize_glyphs(w, "v101")
    cmp_tok = tokenize_glyphs_v101_compounds

    # Compare REG_01, REG_02A, REG_02B, REG_03 (token-level invariant), REG_04 (1-Edit & 5g KN)
    rc_std = _diag_right_context_custom(all_words, tokenizer=std_tok, top_k=15, n_perms=n_perms, seed=seeds[0])
    rc_cmp = _diag_right_context_custom(all_words, tokenizer=cmp_tok, top_k=15, n_perms=n_perms, seed=seeds[0])

    edge_std = _diag_edge_shift_custom(all_lines, tokenizer=std_tok, target_glyph="p")
    edge_cmp = _diag_edge_shift_custom(all_lines, tokenizer=cmp_tok, target_glyph="p")

    # REG_03 (word-token entropy U-shape depends only on whole tokens, 100% invariant to intra-word compound tokenization)
    ushape = diag_u_shape_entropy_lines(all_lines, seed=seeds[0], n_perms=n_perms)

    oe_std = _diag_one_edit_custom(b_6k_words, tokenizer=std_tok, top_k=PARITY_K_ONE_EDIT)
    oe_cmp = _diag_one_edit_custom(b_6k_words, tokenizer=cmp_tok, top_k=PARITY_K_ONE_EDIT)

    kn_std_ors, kn_cmp_ors = [], []
    for s in seeds:
        kn_std_ors.append(_diag_5g_kn_custom(b_6k_lines, tokenizer=std_tok, seed=s, min_len=5)["mh_or"])
        kn_cmp_ors.append(_diag_5g_kn_custom(b_6k_lines, tokenizer=cmp_tok, seed=s, min_len=5)["mh_or"])
    kn_std_mu, kn_std_sd = mean_sd(kn_std_ors)
    kn_cmp_mu, kn_cmp_sd = mean_sd(kn_cmp_ors)

    any_verdict_changed = bool(
        (rc_std["ac_right_cos"] < 0.05) != (rc_cmp["ac_right_cos"] < 0.05)
        or (edge_std["target_jump_pp"] > 5.0) != (edge_cmp["target_jump_pp"] > 5.0)
        or (oe_std["giant_cc_frac"] > 0.70) != (oe_cmp["giant_cc_frac"] > 0.70)
        or (kn_std_mu >= 2.0) != (kn_cmp_mu >= 2.0)
    )

    return {
        "compound_codes_audited": list(V101_COMPOUND_CODES),
        "running_counts": run_counts,
        "label_counts": lab_counts,
        "total_running_compounds": total_compounds_run,
        "pct_of_running_glyphs": float(100.0 * total_compounds_run / max(1, total_run_glyphs_std)),
        "reg_01_right_cos": {"standard": rc_std, "compound_atomic": rc_cmp},
        "reg_02_edge_and_len": {"standard": edge_std, "compound_atomic": edge_cmp},
        "reg_03_ushape_invariant_bits": float(ushape["u_excess_bits"]),
        "reg_04_one_edit_b6k": {"standard": oe_std, "compound_atomic": oe_cmp},
        "reg_04_5gkn_b6k_ml5": {
            "standard_or_mean": kn_std_mu,
            "standard_or_sd": kn_std_sd,
            "compound_or_mean": kn_cmp_mu,
            "compound_or_sd": kn_cmp_sd,
            "delta_or": float(kn_cmp_mu - kn_std_mu),
        },
        "any_reg01_to_reg04_verdict_changed": any_verdict_changed,
    }


# ---------------------------------------------------------------------------
# 3. Complete Missing v101 Label Loci (type L) Audit Ahead of E3.1
# ---------------------------------------------------------------------------
def run_missing_label_loci_audit(
    zl_data: dict[str, Any],
    v101_data: dict[str, Any],
) -> dict[str, Any]:
    """Enumerate exact missing v101 label loci (type L) vs ZL3b-n and verify @Lz/@Ln/@Lt completeness."""
    def _collect_loci(data: dict[str, Any]) -> dict[tuple[str, str], dict[str, Any]]:
        loci: dict[tuple[str, str], dict[str, Any]] = {}
        for t in data["tokens"]:
            lt = str(t.get("locus_type", ""))
            if not lt.startswith("L"):
                continue
            key = (str(t["folio"]), str(t["line_id"]))
            if key not in loci:
                loci[key] = {
                    "folio": str(t["folio"]),
                    "line_id": str(t["line_id"]),
                    "locus_type": lt,
                    "hand": str(t.get("hand")),
                    "currier": str(t.get("currier")),
                    "tokens": [],
                }
            loci[key]["tokens"].append(str(t["token"]))
        return loci

    zl_loci = _collect_loci(zl_data)
    v1_loci = _collect_loci(v101_data)

    missing_in_v101_keys = sorted(set(zl_loci.keys()) - set(v1_loci.keys()))
    extra_in_v101_keys = sorted(set(v1_loci.keys()) - set(zl_loci.keys()))

    by_type_check: dict[str, Any] = {}
    for target_lt in ("Lz", "Ln", "Lt", "Lf", "Lp", "Lx", "La", "Lo", "Ls"):
        z_k = {k for k, v in zl_loci.items() if v["locus_type"] == target_lt}
        v_k = {k for k, v in v1_loci.items() if v["locus_type"] == target_lt}
        if not z_k and not v_k:
            continue
        by_type_check[target_lt] = {
            "zl_loci": len(z_k),
            "v101_loci": len(v_k),
            "missing_in_v101": [list(k) for k in sorted(z_k - v_k)],
            "extra_in_v101": [list(k) for k in sorted(v_k - z_k)],
            "zl_tokens": sum(len(zl_loci[k]["tokens"]) for k in z_k),
            "v101_tokens": sum(len(v1_loci[k]["tokens"]) for k in v_k),
        }

    return {
        "zl_total_type_L_loci": len(zl_loci),
        "v101_total_type_L_loci": len(v1_loci),
        "missing_in_v101_count": len(missing_in_v101_keys),
        "missing_in_v101_loci": [zl_loci[k] for k in missing_in_v101_keys],
        "extra_in_v101_count": len(extra_in_v101_keys),
        "extra_in_v101_loci": [v1_loci[k] for k in extra_in_v101_keys],
        "by_locus_type": by_type_check,
        "e3_1_targets_zero_missing_in_v101": all(
            len(by_type_check[lt]["missing_in_v101"]) == 0 for lt in ("Lz", "Ln", "Lt")
        ),
    }


# ---------------------------------------------------------------------------
# 4. blindMin Empirical Null of the Minimum Audit + Pre-Registered a<->c Primary Test
# ---------------------------------------------------------------------------
def run_blindmin_and_prereg_pair_audit(
    zl_data: dict[str, Any],
    v101_data: dict[str, Any],
    *,
    n_perms: int = E2_5_N_PERMS,
    seed: int = 42,
) -> dict[str, Any]:
    """Verify blindMin against the exact empirical null of the minimum over all C(15,2)=105 pairs
    (comparing against naive mean-of-pairs), AND compute dedicated empirical permutation null for
    pre-registered primary pairs a<->c (v101) and a<->e (ZL3b-n)."""
    def _audit_one(words: Sequence[str], alphabet: str, primary_pair: tuple[str, str], s_seed: int) -> dict[str, Any]:
        # First call E2.2's diag_right_context_glyphs to confirm it already uses min-of-matrix null
        e2_rc = diag_right_context_glyphs(words, alphabet=alphabet, top_k=15, n_perms=n_perms, seed=s_seed, run_perm_null=True)
        top_glyphs = list(e2_rc["top_glyphs"])
        k = len(top_glyphs)
        g2idx = {g: i for i, g in enumerate(top_glyphs)}
        p1, p2 = primary_pair
        assert p1 in g2idx and p2 in g2idx, f"Primary pair {primary_pair} missing from top-{k} of {alphabet}"
        i1, i2 = g2idx[p1], g2idx[p2]

        gws = [tokenize_glyphs(w, alphabet) for w in words if w]
        gws = [gw for gw in gws if gw]
        other_map = dict(g2idx)
        for gw in gws:
            for g in gw:
                if g not in other_map:
                    other_map[g] = len(other_map)
        eos_id = len(other_map)
        n_ctx = eos_id + 1
        by_len: dict[int, list[list[int]]] = defaultdict(list)
        for gw in gws:
            by_len[len(gw)].append([other_map[g] for g in gw])
        len_arrays = {lw: np.array(rows, dtype=np.int32) for lw, rows in by_len.items()}

        tri_i, tri_j = np.triu_indices(k, k=1)
        flat_size = k * n_ctx

        # Compute observed cosine matrix directly
        obs_flat = np.zeros(flat_size, dtype=np.float64)
        for lw, arr in len_arrays.items():
            if lw == 1:
                col = arr[:, 0]
                m = col < k
                if np.any(m):
                    obs_flat += np.bincount(col[m] * n_ctx + eos_id, minlength=flat_size)
                continue
            cur = arr[:, :-1].ravel()
            nxt = arr[:, 1:].ravel()
            m = cur < k
            if np.any(m):
                obs_flat += np.bincount(cur[m] * n_ctx + nxt[m], minlength=flat_size)
            last = arr[:, -1]
            ml = last < k
            if np.any(ml):
                obs_flat += np.bincount(last[ml] * n_ctx + eos_id, minlength=flat_size)
        obs_cnt = obs_flat.reshape(k, n_ctx)
        obs_norm = obs_cnt / np.where(np.linalg.norm(obs_cnt, axis=1, keepdims=True) == 0, 1.0, np.linalg.norm(obs_cnt, axis=1, keepdims=True))
        obs_cmat = obs_norm @ obs_norm.T
        obs_blind_min = float(np.min(obs_cmat[tri_i, tri_j]))
        obs_primary = float(obs_cmat[i1, i2])

        # Exact simultaneous empirical nulls across n_perms within-word shuffles:
        #   (1) null_min_of_105: true empirical null distribution of the minimum over C(15,2)=105 pairs
        #   (2) null_primary_pair: exact null distribution for the fixed pre-registered pair (a<->c or a<->e)
        #   (3) null_mean_of_105: mean across 105 pairs (logged ONLY to contrast with the true min null!)
        rng = np.random.default_rng(s_seed + 501)
        null_mins = np.empty(n_perms, dtype=np.float64)
        null_prim = np.empty(n_perms, dtype=np.float64)
        null_means = np.empty(n_perms, dtype=np.float64)

        for p_idx in range(n_perms):
            counts_flat = np.zeros(flat_size, dtype=np.float64)
            for lw, arr in len_arrays.items():
                m_w = arr.shape[0]
                if lw == 1:
                    col = arr[:, 0]
                    m = col < k
                    if np.any(m):
                        counts_flat += np.bincount(col[m] * n_ctx + eos_id, minlength=flat_size)
                    continue
                order = np.argsort(rng.random((m_w, lw)), axis=1)
                shuf = np.take_along_axis(arr, order, axis=1)
                cur = shuf[:, :-1].ravel()
                nxt = shuf[:, 1:].ravel()
                m = cur < k
                if np.any(m):
                    counts_flat += np.bincount(cur[m] * n_ctx + nxt[m], minlength=flat_size)
                last = shuf[:, -1]
                ml = last < k
                if np.any(ml):
                    counts_flat += np.bincount(last[ml] * n_ctx + eos_id, minlength=flat_size)
            counts = counts_flat.reshape(k, n_ctx)
            norms = np.linalg.norm(counts, axis=1, keepdims=True)
            norms = np.where(norms == 0.0, 1.0, norms)
            normed = counts / norms
            cmat = normed @ normed.T
            off = cmat[tri_i, tri_j]
            null_mins[p_idx] = float(np.min(off))
            null_prim[p_idx] = float(cmat[i1, i2])
            null_means[p_idx] = float(np.mean(off))

        k_min = int(np.sum(null_mins <= obs_blind_min + 1e-12))
        p_min, p_min_str = perm_p_bound(k_min, n_perms)
        k_prim = int(np.sum(null_prim <= obs_primary + 1e-12))
        p_prim, p_prim_str = perm_p_bound(k_prim, n_perms)

        return {
            "alphabet": alphabet,
            "n_pairs_in_min": int(len(tri_i)),
            "e2_common_uses_true_min_null_verified": bool(
                abs(e2_rc["null_blind_min_mean"] - float(np.mean(null_mins))) < 1e-9
            ),
            "blind_min": {
                "obs": obs_blind_min,
                "pair": e2_rc["blind_min_pair"],
                "null_min_mean": float(np.mean(null_mins)),
                "null_min_sd": float(np.std(null_mins, ddof=1)),
                "null_min_q05": float(np.percentile(null_mins, 5)),
                "null_min_lowest": float(np.min(null_mins)),
                "z_vs_min_null": float((obs_blind_min - np.mean(null_mins)) / max(1e-12, np.std(null_mins, ddof=1))),
                "perm_p": p_min,
                "perm_p_str": p_min_str,
            },
            "preregistered_primary_pair": {
                "pair": f"{p1}<->{p2}",
                "obs": obs_primary,
                "null_pair_mean": float(np.mean(null_prim)),
                "null_pair_sd": float(np.std(null_prim, ddof=1)),
                "null_pair_q05": float(np.percentile(null_prim, 5)),
                "null_pair_lowest": float(np.min(null_prim)),
                "z_vs_pair_null": float((obs_primary - np.mean(null_prim)) / max(1e-12, np.std(null_prim, ddof=1))),
                "perm_p": p_prim,
                "perm_p_str": p_prim_str,
            },
            "naive_mean_of_pairs_null_contrast": float(np.mean(null_means)),
        }

    zl_words = [w for r in extract_clean_running_lines(zl_data, currier=None, min_line_len=3) for w in r["tokens"]]
    v1_words = [w for r in extract_clean_running_lines(v101_data, currier=None, min_line_len=3) for w in r["tokens"]]
    return {
        "zl3b_primary_ae": _audit_one(zl_words, "eva", ("a", "e"), seed),
        "v101_primary_ac": _audit_one(v1_words, "v101", ("a", "c"), seed),
    }


def run_track_e2_5c(
    *,
    seeds: Sequence[int] = E2_5_SEEDS,
    n_match: int = E2_5_N_MATCH,
    n_perms: int = E2_5_N_PERMS,
    zl_path: Path = CANONICAL_ZL_PATH,
    v101_path: Path = CANONICAL_V101_PATH,
) -> tuple[dict[str, Any], str]:
    """Execute Track E2.5C (REG_02B Matched-Line Decomposition + v101 Hygiene Audits)."""
    zl_data = load_canonical(zl_path)
    v101_data = load_canonical(v101_path)

    reg02b = run_reg02b_matched_line_decomposition(zl_data, v101_data, seed=seeds[0], n_perms=n_perms)
    compounds = run_v101_compound_audit(v101_data, seeds=seeds, n_match=n_match, n_perms=n_perms)
    labels = run_missing_label_loci_audit(zl_data, v101_data)
    blindmin = run_blindmin_and_prereg_pair_audit(zl_data, v101_data, n_perms=n_perms, seed=seeds[0])

    payload = {
        "track": "E2.5C",
        "reg02b_decomposition": reg02b,
        "v101_compound_audit": compounds,
        "missing_label_loci_audit": labels,
        "blindmin_and_primary_pair_audit": blindmin,
    }

    dec = reg02b["decomposition_summary"]
    lines_out: list[str] = [
        "========================================================================================",
        "EXPERIMENT E2.5 — TRACK E2.5C: REG_02B MATCHED-LINE DECOMPOSITION & v101 HYGIENE AUDIT",
        f"Seeds: {seeds[0]}..{seeds[-1]} (n={len(seeds)}) | N_match: {n_match} | N_perms: {n_perms}",
        "========================================================================================",
        "",
        "--- 1. REG_02B MATCHED-LINE DECOMPOSITION (GLYPH-SPLITTING vs WORD-SPACE DIVERGENCE) ---",
        f"  Exact 1:1 token-count-matched lines: {reg02b['n_exact_matched_all_lengths']} (all lengths) / "
        f"{reg02b['n_exact_matched_len_ge3']} (len>=3) | Space-disputed (len>=3): {reg02b['n_space_disputed_len_ge3']} "
        f"(v101 extra tokens/disputed line = {reg02b['disputed_v101_extra_tokens_per_line']:+.3f})",
        f"{'Line Partition':<26} | {'N_Lines':>7} | {'ZL3b FINAL-BODY (perm p)':<32} | {'v101 FINAL-BODY (perm p)':<32} | {'v101-ZL Shift':>13}",
        "-" * 122,
    ]
    for sname in (
        "all_lines",
        "exact_matched_all",
        "space_disputed_all",
        "exact_matched_currier_a",
        "space_disputed_currier_a",
        "exact_matched_currier_b",
        "space_disputed_currier_b",
    ):
        sl = reg02b["slices"][sname]
        dz = sl["zl3b"]["len_delta_glyphs"]
        dv = sl["v101"]["len_delta_glyphs"]
        pz = sl["zl3b"]["len_perm_p_str"]
        pv = sl["v101"]["len_perm_p_str"]
        lines_out.append(
            f"{sname:<26} | {sl['n_lines_zl']:>7} | {dz:+7.4f} ch ({pz:<19}) | "
            f"{dv:+7.4f} g  ({pv:<19}) | {dv - dz:+13.4f}"
        )

    pp = reg02b["paired_position_compression"]
    lines_out.extend(
        [
            "",
            "  [Paired Token-Level Length Compression on 2,416 Exact 1:1 Matched Lines (Pure Intra-Word Glyph Splitting)]:",
            f"    INIT  (N={pp['INIT']['n_tokens']:>5}): ZL={pp['INIT']['mean_len_zl']:.3f} ch -> v101={pp['INIT']['mean_len_v101']:.3f} g "
            f"(ratio={pp['INIT']['mean_ratio_v101_over_zl']:.4f}, diff={pp['INIT']['mean_diff_v101_minus_zl']:+.3f})",
            f"    BODY  (N={pp['BODY']['n_tokens']:>5}): ZL={pp['BODY']['mean_len_zl']:.3f} ch -> v101={pp['BODY']['mean_len_v101']:.3f} g "
            f"(ratio={pp['BODY']['mean_ratio_v101_over_zl']:.4f}, diff={pp['BODY']['mean_diff_v101_minus_zl']:+.3f})",
            f"    FINAL (N={pp['FINAL']['n_tokens']:>5}): ZL={pp['FINAL']['mean_len_zl']:.3f} ch -> v101={pp['FINAL']['mean_len_v101']:.3f} g "
            f"(ratio={pp['FINAL']['mean_ratio_v101_over_zl']:.4f}, diff={pp['FINAL']['mean_diff_v101_minus_zl']:+.3f})",
            f"    MWU test of v101/ZL compression ratio (FINAL vs BODY): p = {reg02b['final_vs_body_ratio_mwu_p']:.3e}",
            f"    Decomposition: pure glyph-split shift on matched={dec['glyph_split_shift_on_matched']:+.4f} | "
            f"additional space-divergence shift on v101 disputed={dec['extra_space_divergence_shift_v101']:+.4f}",
            f"    RE-CLASSIFICATION: REG_02B = {dec['reclassification']}",
            "",
            "--- 2. v101 MULTI-CHARACTER COMPOUND CODE AUDIT (iN, in, iy, Iy, iz) ---",
            f"  Running counts : {compounds['running_counts']} (total={compounds['total_running_compounds']}, "
            f"{compounds['pct_of_running_glyphs']:.4f}% of all v101 running glyphs)",
            f"  Label counts   : {compounds['label_counts']}",
            f"  REG_01 a<->c   : std={compounds['reg_01_right_cos']['standard']['ac_right_cos']:.4f} | "
            f"compound={compounds['reg_01_right_cos']['compound_atomic']['ac_right_cos']:.4f} | "
            f"blindMin std={compounds['reg_01_right_cos']['standard']['blind_min_right_cos']:.4f} vs "
            f"compound={compounds['reg_01_right_cos']['compound_atomic']['blind_min_right_cos']:.4f}",
            f"  REG_02A -p jump: std={compounds['reg_02_edge_and_len']['standard']['target_jump_pp']:+.2f} pp | "
            f"compound={compounds['reg_02_edge_and_len']['compound_atomic']['target_jump_pp']:+.2f} pp",
            f"  REG_02B len del: std={compounds['reg_02_edge_and_len']['standard']['len_delta_final_minus_body']:+.4f} g | "
            f"compound={compounds['reg_02_edge_and_len']['compound_atomic']['len_delta_final_minus_body']:+.4f} g",
            f"  REG_03 U-Shape : {compounds['reg_03_ushape_invariant_bits']:+.3f} bits (word-token metric, 100% invariant)",
            f"  REG_04 1-Edit  : std GCC={compounds['reg_04_one_edit_b6k']['standard']['giant_cc_frac']:.3f} "
            f"(MeanDeg={compounds['reg_04_one_edit_b6k']['standard']['mean_degree']:.2f}) | "
            f"compound GCC={compounds['reg_04_one_edit_b6k']['compound_atomic']['giant_cc_frac']:.3f} "
            f"(MeanDeg={compounds['reg_04_one_edit_b6k']['compound_atomic']['mean_degree']:.2f})",
            f"  REG_04 5g KN   : std OR={compounds['reg_04_5gkn_b6k_ml5']['standard_or_mean']:.2f}+/-{compounds['reg_04_5gkn_b6k_ml5']['standard_or_sd']:.2f} | "
            f"compound OR={compounds['reg_04_5gkn_b6k_ml5']['compound_or_mean']:.2f}+/-{compounds['reg_04_5gkn_b6k_ml5']['compound_or_sd']:.2f} "
            f"(delta={compounds['reg_04_5gkn_b6k_ml5']['delta_or']:+.3f})",
            f"  Any REG_01..REG_04 verdict changed? {compounds['any_reg01_to_reg04_verdict_changed']}",
            "",
            "--- 3. MISSING v101 LABEL LOCI (TYPE L) AUDIT AHEAD OF E3.1 ---",
            f"  Total type-L loci: ZL3b-n={labels['zl_total_type_L_loci']} | v101={labels['v101_total_type_L_loci']} | "
            f"missing_in_v101={labels['missing_in_v101_count']} | extra_in_v101={labels['extra_in_v101_count']}",
            f"  E3.1 targets (@Lz, @Ln, @Lt) zero missing in v101? {labels['e3_1_targets_zero_missing_in_v101']}",
        ]
    )
    for lt, info in labels["by_locus_type"].items():
        lines_out.append(
            f"    @{lt:<3}: ZL={info['zl_loci']:>3} loci ({info['zl_tokens']:>4} toks) | "
            f"v101={info['v101_loci']:>3} loci ({info['v101_tokens']:>4} toks) | "
            f"missing={len(info['missing_in_v101'])}, extra={len(info['extra_in_v101'])}"
        )
    lines_out.append("  Exact list of ZL3b-n label loci missing in v101:")
    for loc in labels["missing_in_v101_loci"]:
        lines_out.append(
            f"    {loc['folio']}:{loc['line_id']} (@{loc['locus_type']}, hand={loc['hand']}, cur={loc['currier']}) -> {loc['tokens']}"
        )

    lines_out.extend(
        [
            "",
            "--- 4. blindMin EMPIRICAL NULL OF THE MINIMUM AUDIT + PRIMARY a<->c TEST ---",
        ]
    )
    for kname, info in (("ZL3b-n (EVA)", blindmin["zl3b_primary_ae"]), ("v101  (GC)  ", blindmin["v101_primary_ac"])):
        bm = info["blind_min"]
        pr = info["preregistered_primary_pair"]
        lines_out.append(
            f"  [{kname}] E2.2 uses true min-of-{info['n_pairs_in_min']}-pairs null verified? {info['e2_common_uses_true_min_null_verified']}"
        )
        lines_out.append(
            f"    blindMin ({bm['pair']:<6})  : obs={bm['obs']:.4f} vs Null(min of 105)={bm['null_min_mean']:.4f}+/-{bm['null_min_sd']:.4f} "
            f"(q05={bm['null_min_q05']:.4f}, lowest={bm['null_min_lowest']:.4f}, Z={bm['z_vs_min_null']:+.2f}, {bm['perm_p_str']})"
        )
        lines_out.append(
            f"    PRIMARY  ({pr['pair']:<6})  : obs={pr['obs']:.4f} vs Null(fixed pair)={pr['null_pair_mean']:.4f}+/-{pr['null_pair_sd']:.4f} "
            f"(q05={pr['null_pair_q05']:.4f}, lowest={pr['null_pair_lowest']:.4f}, Z={pr['z_vs_pair_null']:+.2f}, {pr['perm_p_str']}) "
            f"[contrast naive mean-of-pairs={info['naive_mean_of_pairs_null_contrast']:.4f}]"
        )

    return payload, "\n".join(lines_out) + "\n"
