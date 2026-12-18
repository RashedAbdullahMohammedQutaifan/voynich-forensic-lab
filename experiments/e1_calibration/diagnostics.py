"""Blind core diagnostic suite for Experiment E1 positive-control calibration.

Enforces strict sample-size parity (N_match), identical K, min_len, and caliper
thresholds across all 5 controls and Voynich reference slices.
Never emits p = 0.0000; every permutation test uses (k + 1) / (N_perm + 1).
"""

from __future__ import annotations

import math
import random
from collections import Counter, defaultdict
from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy.stats import chi2_contingency, mannwhitneyu, norm

from voynich_lab.ledger import format_exact_p, perm_p_bound

# Fixed parity thresholds shared identically across EVERY control & reference slice
PARITY_K_ONE_EDIT = 500
PARITY_5G_MIN_LEN = 5
PARITY_5G_CALIPER = 0.25
PARITY_5G_TWINS_PER_TARGET = 5
PARITY_5G_SAMPLE_POOL = 3500
PARITY_N_PERMS = 1000
PARITY_SA_STEPS = 2500
PARITY_SOLVER_TRAIN_N = 1200
PARITY_SOLVER_TEST_N = 300


# ---------------------------------------------------------------------------
# 1. Right-Context Positional Allography (a <-> e & blind min frequent pair)
# ---------------------------------------------------------------------------
def _cosine_counter(c1: Counter[str], c2: Counter[str]) -> float:
    if not c1 or not c2:
        return float("nan")
    common = set(c1.keys()) & set(c2.keys())
    dot = sum(c1[k] * c2[k] for k in common)
    n1 = math.sqrt(sum(v * v for v in c1.values()))
    n2 = math.sqrt(sum(v * v for v in c2.values()))
    if n1 == 0.0 or n2 == 0.0:
        return float("nan")
    return float(dot / (n1 * n2))


def diag_right_context_cos(tokens: list[str]) -> dict[str, Any]:
    """Compute right-neighbor cosine similarity for (a, e) and blind min frequent pair."""
    right_ctx: dict[str, Counter[str]] = defaultdict(Counter)
    char_freq: Counter[str] = Counter()
    for tok in tokens:
        if not tok:
            continue
        padded = tok + "$"
        for i in range(len(tok)):
            ch = tok[i]
            nxt = padded[i + 1]
            char_freq[ch] += 1
            right_ctx[ch][nxt] += 1

    ae_cos = _cosine_counter(right_ctx["a"], right_ctx["e"])
    # Blind top-8 frequent alphabetic symbols minimum right-context cosine
    top_chars = [c for c, _ in char_freq.most_common(12) if c.isalpha()][:8]
    best_pair = ("", "")
    min_cos = 1.0
    for i in range(len(top_chars)):
        for j in range(i + 1, len(top_chars)):
            cos_ij = _cosine_counter(right_ctx[top_chars[i]], right_ctx[top_chars[j]])
            if not math.isnan(cos_ij) and cos_ij < min_cos:
                min_cos = cos_ij
                best_pair = (top_chars[i], top_chars[j])

    return {
        "n_tokens": len(tokens),
        "ae_right_cos": ae_cos,
        "blind_min_right_cos": float(min_cos),
        "blind_min_pair": f"{best_pair[0]}<->{best_pair[1]}",
        "ae_separated_lt_015": bool((not math.isnan(ae_cos)) and ae_cos < 0.15),
    }


# ---------------------------------------------------------------------------
# 2. Line-Final -m / Edge Shift & Right-Margin Length Shift
# ---------------------------------------------------------------------------
def diag_edge_shift(lines: list[list[str]], *, seed: int, n_perms: int = PARITY_N_PERMS) -> dict[str, Any]:
    """Measure line-final -m jump (percentage points), permutation p, and length shift."""
    rng = np.random.default_rng(seed + 101)
    body_tokens: list[str] = []
    final_tokens: list[str] = []
    for line in lines:
        if len(line) < 3:
            continue
        body_tokens.extend(line[1:-1])
        final_tokens.append(line[-1])

    n_body = len(body_tokens)
    n_final = len(final_tokens)
    if n_body == 0 or n_final == 0:
        raise ValueError("Insufficient multi-token lines for edge shift diagnostic")

    body_last = [t[-1] for t in body_tokens if t]
    final_last = [t[-1] for t in final_tokens if t]
    c_body = Counter(body_last)
    c_final = Counter(final_last)

    m_body_pct = 100.0 * c_body["m"] / len(body_last)
    m_final_pct = 100.0 * c_final["m"] / len(final_last)
    m_jump_pp = m_final_pct - m_body_pct

    # Also find the strongest positively jumping final symbol blindly
    all_last_chars = sorted(set(c_body.keys()) | set(c_final.keys()))
    max_jump_char = ""
    max_jump_pp = -100.0
    for ch in all_last_chars:
        jp = 100.0 * (c_final[ch] / len(final_last) - c_body[ch] / len(body_last))
        if jp > max_jump_pp:
            max_jump_pp = jp
            max_jump_char = ch

    # Exact permutation test on -m jump (vectorized over pooled BODY+FINAL binary indicator)
    is_m_all = np.array([1 if ch == "m" else 0 for ch in (body_last + final_last)], dtype=np.int8)
    n_tot = len(is_m_all)
    n_fin = len(final_last)
    n_bod = len(body_last)
    total_m = int(is_m_all.sum())
    if total_m == 0:
        m_perm_p, m_perm_p_str = 1.0, "p = 1.0 (k=1000/1000; zero -m)"
    else:
        # Hypergeometric draw of n_fin items without replacement from (total_m, n_tot - total_m)
        fin_m_null = rng.hypergeometric(ngood=total_m, nbad=n_tot - total_m, nsample=n_fin, size=n_perms)
        bod_m_null = total_m - fin_m_null
        null_jumps = 100.0 * (fin_m_null / n_fin - bod_m_null / n_bod)
        k_ge = int(np.sum(null_jumps >= m_jump_pp - 1e-12))
        m_perm_p, m_perm_p_str = perm_p_bound(k_ge, n_perms)

    # Chi-squared on -m 2x2 table (if any -m exists)
    if total_m > 0 and total_m < n_tot:
        table = np.array(
            [
                [c_final["m"], n_fin - c_final["m"]],
                [c_body["m"], n_bod - c_body["m"]],
            ]
        )
        chi2_stat = float(chi2_contingency(table, correction=False)[0])
    else:
        chi2_stat = 0.0

    # Right-margin word length shortening (FINAL vs BODY)
    len_body = np.array([len(t) for t in body_tokens], dtype=float)
    len_final = np.array([len(t) for t in final_tokens], dtype=float)
    len_delta = float(len_final.mean() - len_body.mean())
    _, mwu_p_raw = mannwhitneyu(len_final, len_body, alternative="two-sided")
    len_p_val, len_p_str = format_exact_p(float(mwu_p_raw), floor_n=n_perms)

    return {
        "n_tokens": sum(len(l) for l in lines),
        "n_body": n_bod,
        "n_final": n_fin,
        "m_body_pct": m_body_pct,
        "m_final_pct": m_final_pct,
        "m_jump_pp": m_jump_pp,
        "m_chi2": chi2_stat,
        "m_perm_p": m_perm_p,
        "m_perm_p_str": m_perm_p_str,
        "max_jump_char": max_jump_char,
        "max_jump_pp": max_jump_pp,
        "len_body_mean": float(len_body.mean()),
        "len_final_mean": float(len_final.mean()),
        "len_delta_chars": len_delta,
        "len_mwu_p": len_p_val,
        "len_mwu_p_str": len_p_str,
        "edge_m_detected": bool(m_jump_pp >= 3.0 and m_perm_p < 0.01),
    }


# ---------------------------------------------------------------------------
# 3. U-Shape Line-Edge Entropy (Unbiased Equal-Size Slot Comparison)
# ---------------------------------------------------------------------------
def _shannon_entropy_bits(items: list[str]) -> float:
    n = len(items)
    if n == 0:
        return 0.0
    counts = Counter(items)
    return float(-sum((c / n) * math.log2(c / n) for c in counts.values()))


def _shannon_entropy_int_array(arr: np.ndarray) -> float:
    n = len(arr)
    if n == 0:
        return 0.0
    _, counts = np.unique(arr, return_counts=True)
    probs = counts / n
    return float(-np.sum(probs * np.log2(probs)))


def diag_u_shape_entropy(
    lines: list[list[str]],
    *,
    seed: int,
    n_perms: int = PARITY_N_PERMS,
) -> dict[str, Any]:
    """Compare INIT, middle BODY_MID, and FINAL token entropy with exact equal n per slot."""
    valid_lines = [l for l in lines if len(l) >= 3]
    if not valid_lines:
        raise ValueError("No lines of length >= 3 for U-shape entropy diagnostic")

    init_toks = [l[0] for l in valid_lines]
    mid_toks = [l[len(l) // 2] for l in valid_lines]
    final_toks = [l[-1] for l in valid_lines]

    h_init = _shannon_entropy_bits(init_toks)
    h_body = _shannon_entropy_bits(mid_toks)
    h_final = _shannon_entropy_bits(final_toks)
    u_excess = 0.5 * (h_init + h_final) - h_body

    # Integer-encode the 3-column matrix (n_lines x 3) and permute within each line
    vocab: dict[str, int] = {}
    triples = np.empty((len(valid_lines), 3), dtype=np.int32)
    for row_i, (a, b, c) in enumerate(zip(init_toks, mid_toks, final_toks)):
        for col_j, tok in enumerate((a, b, c)):
            if tok not in vocab:
                vocab[tok] = len(vocab)
            triples[row_i, col_j] = vocab[tok]

    rng = np.random.default_rng(seed + 202)
    n_lines = triples.shape[0]
    row_idx = np.arange(n_lines)
    # 6 possible permutations of (0, 1, 2)
    perms_6 = np.array(
        [[0, 1, 2], [0, 2, 1], [1, 0, 2], [1, 2, 0], [2, 0, 1], [2, 1, 0]], dtype=np.int32
    )
    k_ge = 0
    for _ in range(n_perms):
        choices = rng.integers(0, 6, size=n_lines)
        p_idx = perms_6[choices]
        s0 = triples[row_idx, p_idx[:, 0]]
        s1 = triples[row_idx, p_idx[:, 1]]
        s2 = triples[row_idx, p_idx[:, 2]]
        u_null = 0.5 * (_shannon_entropy_int_array(s0) + _shannon_entropy_int_array(s2)) - _shannon_entropy_int_array(s1)
        if u_null >= u_excess - 1e-12:
            k_ge += 1

    p_val, p_str = perm_p_bound(k_ge, n_perms)
    return {
        "n_tokens": sum(len(l) for l in lines),
        "n_lines_used": n_lines,
        "h_init_bits": h_init,
        "h_body_mid_bits": h_body,
        "h_final_bits": h_final,
        "u_excess_bits": u_excess,
        "u_perm_p": p_val,
        "u_perm_p_str": p_str,
        "u_shape_detected": bool(u_excess > 0.05 and p_val < 0.01),
    }


# ---------------------------------------------------------------------------
# 4. 1-Edit Levenshtein Graph Topology (Exact O(K * L) Indexing on Top-K Types)
# ---------------------------------------------------------------------------
def build_one_edit_adjacency(words: list[str]) -> dict[int, set[int]]:
    """Build exact undirected Levenshtein-distance-1 graph over distinct words."""
    n = len(words)
    adj: dict[int, set[int]] = {i: set() for i in range(n)}
    word_to_idx = {w: i for i, w in enumerate(words)}

    # 1. Substitution edges: same length differing at 1 position (masked key w[:i]*w[i+1:])
    mask_buckets: dict[tuple[int, str], list[int]] = defaultdict(list)
    for idx, w in enumerate(words):
        lw = len(w)
        for pos in range(lw):
            mask_buckets[(lw, w[:pos] + "*" + w[pos + 1 :])].append(idx)
    for bucket in mask_buckets.values():
        if len(bucket) < 2:
            continue
        for i in range(len(bucket)):
            u = bucket[i]
            for j in range(i + 1, len(bucket)):
                v = bucket[j]
                adj[u].add(v)
                adj[v].add(u)

    # 2. Insertion / Deletion edges: deleting 1 char from w produces another word in set
    for idx, w in enumerate(words):
        if len(w) <= 1:
            continue
        for pos in range(len(w)):
            shorter = w[:pos] + w[pos + 1 :]
            other = word_to_idx.get(shorter)
            if other is not None and other != idx:
                adj[idx].add(other)
                adj[other].add(idx)

    return adj


def diag_one_edit_graph(tokens: list[str], *, top_k: int = PARITY_K_ONE_EDIT) -> dict[str, Any]:
    """Compute GiantCC, MeanDeg, MaxDeg, Clustering, and Degree Assortativity on top-K types."""
    counts = Counter(tokens)
    top_words = [w for w, _ in counts.most_common(top_k)]
    k_actual = len(top_words)
    adj = build_one_edit_adjacency(top_words)

    degrees = [len(adj[i]) for i in range(k_actual)]
    mean_deg = float(np.mean(degrees)) if degrees else 0.0
    max_deg = int(max(degrees)) if degrees else 0

    # Giant connected component via BFS
    visited: set[int] = set()
    max_cc = 0
    for node in range(k_actual):
        if node in visited:
            continue
        stack = [node]
        visited.add(node)
        cc_size = 0
        while stack:
            cur = stack.pop()
            cc_size += 1
            for nbr in adj[cur]:
                if nbr not in visited:
                    visited.add(nbr)
                    stack.append(nbr)
        if cc_size > max_cc:
            max_cc = cc_size
    giant_cc_frac = float(max_cc / k_actual) if k_actual else 0.0

    # Average local clustering coefficient (over all nodes; 0 for deg < 2)
    clust_vals: list[float] = []
    for node in range(k_actual):
        nbrs = list(adj[node])
        d = len(nbrs)
        if d < 2:
            clust_vals.append(0.0)
            continue
        links = 0
        for i in range(d):
            ni = nbrs[i]
            adj_ni = adj[ni]
            for j in range(i + 1, d):
                if nbrs[j] in adj_ni:
                    links += 1
        clust_vals.append(2.0 * links / (d * (d - 1)))
    clustering = float(np.mean(clust_vals)) if clust_vals else 0.0

    # Degree assortativity (Pearson r over directed edge endpoint degrees)
    deg_u: list[int] = []
    deg_v: list[int] = []
    for u in range(k_actual):
        du = degrees[u]
        for v in adj[u]:
            deg_u.append(du)
            deg_v.append(degrees[v])
    if len(deg_u) >= 2 and np.std(deg_u) > 0 and np.std(deg_v) > 0:
        assortativity = float(np.corrcoef(deg_u, deg_v)[0, 1])
    else:
        assortativity = 0.0

    return {
        "n_tokens": len(tokens),
        "k_requested": top_k,
        "k_actual": k_actual,
        "giant_cc_frac": giant_cc_frac,
        "mean_degree": mean_deg,
        "max_degree": max_deg,
        "clustering_coeff": clustering,
        "assortativity": assortativity,
        "voynich_star_like": bool(giant_cc_frac >= 0.65 and mean_deg >= 3.0),
    }


# ---------------------------------------------------------------------------
# 5. 5-Gram Interpolated Kneser-Ney 3-Way Disjoint Split (T0 -> LM | T1 -> T2)
# ---------------------------------------------------------------------------
class CharKneserNeyLM:
    """Fast character-level n-gram interpolated Kneser-Ney LM for words (^...$)."""

    def __init__(self, order: int = 5, discount: float = 0.75) -> None:
        self.order = order
        self.discount = discount
        self.counts: list[dict[str, Counter[str]]] = [defaultdict(Counter) for _ in range(order + 1)]
        self.totals: list[dict[str, int]] = [defaultdict(int) for _ in range(order + 1)]
        self.cont_counts: Counter[str] = Counter()
        self.total_bigram_types: int = 0
        self.alphabet: list[str] = []

    def fit(self, words: list[str]) -> None:
        bigram_types: set[tuple[str, str]] = set()
        chars_seen: set[str] = set()
        for w in words:
            if not w:
                continue
            seq = ("^" * (self.order - 1)) + w + "$"
            for ch in w:
                chars_seen.add(ch)
            for i in range(self.order - 1, len(seq)):
                ch = seq[i]
                prev_ch = seq[i - 1]
                bigram_types.add((prev_ch, ch))
                for n in range(1, self.order + 1):
                    ctx = seq[i - n + 1 : i] if n > 1 else ""
                    self.counts[n][ctx][ch] += 1
                    self.totals[n][ctx] += 1

        for _prev, ch in bigram_types:
            self.cont_counts[ch] += 1
        self.total_bigram_types = max(1, len(bigram_types))
        self.alphabet = sorted(chars_seen | {"$"})

    def prob(self, ctx: str, ch: str) -> float:
        """Interpolated Kneser-Ney probability P(ch | ctx)."""
        # Base continuation unigram
        p = (self.cont_counts.get(ch, 0) + 0.1) / (self.total_bigram_types + 0.1 * max(1, len(self.alphabet)))
        for n in range(2, self.order + 1):
            sub_ctx = ctx[-(n - 1) :]
            tot = self.totals[n].get(sub_ctx, 0)
            if tot == 0:
                continue
            c = self.counts[n][sub_ctx].get(ch, 0)
            n_unique_follow = len(self.counts[n][sub_ctx])
            lam = (self.discount * n_unique_follow) / tot
            p = max(c - self.discount, 0.0) / tot + lam * p
        return max(p, 1e-12)

    def log_prob_word(self, word: str) -> float:
        seq = ("^" * (self.order - 1)) + word + "$"
        lp = 0.0
        for i in range(self.order - 1, len(seq)):
            ctx = seq[i - self.order + 1 : i]
            lp += math.log(self.prob(ctx, seq[i]))
        return lp

    def sample_words(self, n_samples: int, rng: random.Random, max_len: int = 22) -> list[str]:
        """Sample synthetic words from the fitted 5g KN character model."""
        # Cache conditional distributions per seen context for speed
        dist_cache: dict[str, tuple[list[str], list[float]]] = {}

        def _get_dist(ctx: str) -> tuple[list[str], list[float]]:
            # Truncate to longest observed context for fast exact KN sampling
            key = ctx
            for n in range(self.order, 1, -1):
                sub = ctx[-(n - 1) :]
                if self.totals[n].get(sub, 0) > 0:
                    key = sub
                    break
            else:
                key = ""
            if key not in dist_cache:
                probs = [self.prob(ctx, ch) for ch in self.alphabet]
                s = sum(probs)
                dist_cache[key] = (self.alphabet, [p / s for p in probs])
            return dist_cache[key]

        out: list[str] = []
        prefix = "^" * (self.order - 1)
        for _ in range(n_samples):
            ctx = prefix
            chars: list[str] = []
            for _step in range(max_len):
                alph, wts = _get_dist(ctx)
                ch = rng.choices(alph, weights=wts, k=1)[0]
                if ch == "$":
                    break
                chars.append(ch)
                ctx = (ctx + ch)[-(self.order - 1) :]
            if chars:
                out.append("".join(chars))
        return out


def diag_5g_kn_three_way(
    lines: list[list[str]],
    *,
    seed: int,
    min_len: int = PARITY_5G_MIN_LEN,
    caliper: float = PARITY_5G_CALIPER,
    twins_per_target: int = PARITY_5G_TWINS_PER_TARGET,
    sample_pool_n: int = PARITY_5G_SAMPLE_POOL,
) -> dict[str, Any]:
    """Disjoint 3-way split (T0 -> 5g KN LM | T1 -> Attestation Set | T2 -> Targets)."""
    n_lines = len(lines)
    i1 = int(n_lines * 0.40)
    i2 = int(n_lines * 0.70)
    t0_toks = [w for l in lines[:i1] for w in l]
    t1_toks = [w for l in lines[i1:i2] for w in l]
    t2_toks = [w for l in lines[i2:] for w in l]

    lm = CharKneserNeyLM(order=5, discount=0.75)
    lm.fit(t0_toks)
    t1_vocab = set(t1_toks)

    rng = random.Random(seed + 303)
    sampled = lm.sample_words(sample_pool_n, rng=rng)
    twins_by_len: dict[int, list[tuple[str, float]]] = defaultdict(list)
    for sw in sampled:
        if len(sw) >= min_len:
            twins_by_len[len(sw)].append((sw, lm.log_prob_word(sw)))

    # Unique T2 target words with len >= min_len
    t2_targets = sorted({w for w in t2_toks if len(w) >= min_len})

    # Mantel-Haenszel pooled 2x2 across strata (each stratum: 1 target + m matched twins)
    mh_num = 0.0
    mh_den = 0.0
    cmh_num = 0.0
    cmh_var = 0.0
    n_matched_targets = 0
    n_att_targets = 0
    n_total_twins = 0
    n_att_twins = 0

    for target in t2_targets:
        cand_list = twins_by_len.get(len(target), [])
        if not cand_list:
            continue
        lp_target = lm.log_prob_word(target)
        # Match caliper on per-character log-prob (length-normalized) so parity holds across lengths
        target_bpc = lp_target / len(target)
        matched = [
            tw for tw, lp_tw in cand_list if abs((lp_tw / len(tw)) - target_bpc) <= caliper
        ]
        if not matched:
            continue
        chosen_twins = rng.sample(matched, min(twins_per_target, len(matched)))
        m = len(chosen_twins)
        a = 1 if target in t1_vocab else 0
        b = 1 - a
        c = sum(1 for tw in chosen_twins if tw in t1_vocab)
        d = m - c
        n_s = 1 + m

        mh_num += (a * d) / n_s
        mh_den += (b * c) / n_s
        exp_a = (a + c) / n_s
        var_a = ((a + c) * (b + d) * 1 * m) / (n_s * n_s * max(1, n_s - 1))
        cmh_num += a - exp_a
        cmh_var += var_a

        n_matched_targets += 1
        n_att_targets += a
        n_total_twins += m
        n_att_twins += c

    mh_or = float((mh_num + 0.5) / (mh_den + 0.5)) if n_matched_targets > 0 else 1.0
    cmh_z = float(cmh_num / math.sqrt(cmh_var)) if cmh_var > 0 else 0.0
    raw_p = float(norm.sf(cmh_z))  # One-sided test for excess attestation OR > 1
    p_val, p_str = format_exact_p(raw_p, floor_n=PARITY_N_PERMS)

    att_pct = 100.0 * n_att_targets / max(1, n_matched_targets)
    twin_pct = 100.0 * n_att_twins / max(1, n_total_twins)

    return {
        "n_tokens": len(t0_toks) + len(t1_toks) + len(t2_toks),
        "n_t0": len(t0_toks),
        "n_t1": len(t1_toks),
        "n_t2": len(t2_toks),
        "min_len": min_len,
        "caliper": caliper,
        "n_matched_targets": n_matched_targets,
        "att_rate_pct": att_pct,
        "twin_rate_pct": twin_pct,
        "mh_or": mh_or,
        "cmh_z": cmh_z,
        "p_val": p_val,
        "p_str": p_str,
        "lexicon_detected": bool(mh_or >= 2.0 and cmh_z >= 3.0),
    }


# ---------------------------------------------------------------------------
# 6. Blind Substitution Solver Recovery Probe (Zero Leakage Disjoint Reference)
# ---------------------------------------------------------------------------
@dataclass
class ReferenceLanguageModel:
    """Disjoint Latin + 14th-c. Italian reference n-gram + lexicon for the blind solver."""

    bigram_ll: dict[tuple[str, str], float]
    default_bigram_ll: float
    char_rank: list[str]
    content_lexicon_ge4: frozenset[str]
    source_description: str


def build_disjoint_reference_lm(
    reference_tokens: list[str],
    source_description: str,
) -> ReferenceLanguageModel:
    """Fit character bigram log-probabilities and len>=4 lexicon on disjoint reference prose."""
    bi_counts: Counter[tuple[str, str]] = Counter()
    uni_counts: Counter[str] = Counter()
    char_freq: Counter[str] = Counter()
    lex_ge4: set[str] = set()

    for tok in reference_tokens:
        w = tok.lower().replace("w", "uu").replace("j", "i").replace("k", "c")
        w = "".join(ch for ch in w if "a" <= ch <= "z")
        if not w:
            continue
        if len(w) >= 4:
            lex_ge4.add(w)
        padded = "^" + w + "$"
        for ch in w:
            char_freq[ch] += 1
        for i in range(len(padded) - 1):
            bi_counts[(padded[i], padded[i + 1])] += 1
            uni_counts[padded[i]] += 1

    vocab_size = 28.0
    bigram_ll: dict[tuple[str, str], float] = {}
    for (c1, c2), cnt in bi_counts.items():
        bigram_ll[(c1, c2)] = math.log((cnt + 0.5) / (uni_counts[c1] + 0.5 * vocab_size))
    default_ll = math.log(0.5 / (sum(uni_counts.values()) / vocab_size + 0.5 * vocab_size))
    char_rank = [c for c, _ in char_freq.most_common()]
    # Ensure full 23-letter Latin/Italian alphabet present
    for ch in "abcdefghilmnopqrstuvxyz":
        if ch not in char_rank:
            char_rank.append(ch)

    return ReferenceLanguageModel(
        bigram_ll=bigram_ll,
        default_bigram_ll=default_ll,
        char_rank=char_rank,
        content_lexicon_ge4=frozenset(lex_ge4),
        source_description=source_description,
    )


def diag_blind_solver_recovery(
    tokens: list[str],
    ref_lm: ReferenceLanguageModel,
    *,
    seed: int,
    true_dec_map: dict[str, str] | None = None,
    train_n: int = PARITY_SOLVER_TRAIN_N,
    test_n: int = PARITY_SOLVER_TEST_N,
    sa_steps: int = PARITY_SA_STEPS,
) -> dict[str, Any]:
    """Run blind SA substitution breaker and evaluate on disjoint held-out content words."""
    rng = random.Random(seed + 404)
    train_toks = tokens[:train_n]
    test_toks = tokens[train_n : train_n + test_n]

    # Precompute cipher bigram frequencies on train slice for O(|Sigma|^2) fast SA scoring
    c_bi_counts: Counter[tuple[str, str]] = Counter()
    c_char_freq: Counter[str] = Counter()
    for tok in train_toks:
        if not tok:
            continue
        for ch in tok:
            c_char_freq[ch] += 1
        padded = "^" + tok + "$"
        for i in range(len(padded) - 1):
            c_bi_counts[(padded[i], padded[i + 1])] += 1

    cipher_syms = [c for c, _ in c_char_freq.most_common()]
    n_syms = len(cipher_syms)
    target_pool = list(ref_lm.char_rank[: max(n_syms, len(ref_lm.char_rank))])
    # Pad target pool if diplomatic text introduces contraction glyphs (&, ~, ;, /)
    extra_idx = 0
    while len(target_pool) < n_syms:
        target_pool.append(ref_lm.char_rank[extra_idx % len(ref_lm.char_rank)])
        extra_idx += 1

    c_bi_items = list(c_bi_counts.items())
    total_bi = max(1, sum(c_bi_counts.values()))
    ref_bi = ref_lm.bigram_ll
    def_ll = ref_lm.default_bigram_ll

    def _score(mapping: dict[str, str]) -> float:
        s = 0.0
        for (a, b), cnt in c_bi_items:
            s += cnt * ref_bi.get((mapping[a], mapping[b]), def_ll)
        return s / total_bi

    def _run_sa(init_map: dict[str, str], steps: int) -> tuple[dict[str, str], float]:
        cur = dict(init_map)
        cur_sc = _score(cur)
        best = dict(cur)
        best_sc = cur_sc
        if n_syms >= 2 and steps > 0:
            t_start, t_end = 0.12, 0.001
            for step in range(steps):
                temp = t_start * ((t_end / t_start) ** (step / max(1, steps - 1)))
                c1, c2 = rng.sample(cipher_syms, 2)
                if cur[c1] == cur[c2]:
                    continue
                cur[c1], cur[c2] = cur[c2], cur[c1]
                cand_sc = _score(cur)
                delta = cand_sc - cur_sc
                if delta >= 0.0 or rng.random() < math.exp(delta / max(temp, 1e-9)):
                    cur_sc = cand_sc
                    if cur_sc > best_sc:
                        best_sc = cur_sc
                        best = dict(cur)
                else:
                    cur[c1], cur[c2] = cur[c2], cur[c1]
        return best, best_sc

    # Restart 1: frequency-ranked initial mapping (blind to cipher identity)
    freq_map = {c: target_pool[i] for i, c in enumerate(cipher_syms)}
    freq_map["^"] = "^"
    freq_map["$"] = "$"
    best_map, best_score = _run_sa(freq_map, sa_steps)

    # Restart 2: identity-anchored initial mapping (maps a-z -> a-z, non-alpha -> unused pool;
    # 100% blind to scheme ID, handles unencrypted/diplomatic scripts cleanly without penalty).
    ident_map: dict[str, str] = {"^": "^", "$": "$"}
    used_targets = {c for c in cipher_syms if "a" <= c <= "z"}
    unused_pool = [c for c in target_pool if c not in used_targets] + list(target_pool)
    u_idx = 0
    for c in cipher_syms:
        if "a" <= c <= "z":
            ident_map[c] = c
        else:
            ident_map[c] = unused_pool[u_idx]
            u_idx += 1
    ident_raw_score = _score(ident_map)
    if ident_raw_score > best_score:
        best_score = ident_raw_score
        best_map = dict(ident_map)
    # Also allow short local polish around identity for diplomatic abbreviations
    ident_best, ident_best_score = _run_sa(ident_map, max(200, sa_steps // 4))
    if ident_best_score > best_score:
        best_score = ident_best_score
        best_map = ident_best

    # Evaluate strictly on held-out test_toks (content words len >= 4)
    test_content = [t for t in test_toks if len(t) >= 4]
    lex = ref_lm.content_lexicon_ge4

    def _hit_rate(mapping: dict[str, str]) -> float:
        if not test_content:
            return 0.0
        hits = 0
        for tok in test_content:
            dec = "".join(mapping.get(ch, ch) for ch in tok)
            if dec in lex:
                hits += 1
        return hits / len(test_content)

    blind_hit_rate = _hit_rate(best_map)

    # Permutation null (N=200 random symbol bijections on held-out test_content)
    n_null = 200
    null_hits: list[float] = []
    for _ in range(n_null):
        perm_targets = list(target_pool[:n_syms])
        rng.shuffle(perm_targets)
        rmap = dict(zip(cipher_syms, perm_targets))
        null_hits.append(_hit_rate(rmap))
    k_ge = sum(1 for h in null_hits if h >= blind_hit_rate - 1e-12)
    p_val, p_str = perm_p_bound(k_ge, n_null)
    null_mean = float(np.mean(null_hits))
    null_sd = float(np.std(null_hits))
    z_hit = float((blind_hit_rate - null_mean) / null_sd) if null_sd > 1e-9 else (
        10.0 if blind_hit_rate > null_mean + 1e-6 else 0.0
    )

    # Oracle key accuracy (audit only when true_dec_map is provided for S1)
    oracle_top15_acc: float | None = None
    if true_dec_map is not None:
        top15 = cipher_syms[: min(15, len(cipher_syms))]
        correct = sum(1 for c in top15 if best_map.get(c) == true_dec_map.get(c))
        oracle_top15_acc = correct / max(1, len(top15))

    return {
        "n_tokens": len(tokens),
        "n_train": len(train_toks),
        "n_test_content_ge4": len(test_content),
        "train_best_bigram_ll": best_score,
        "blind_hit_rate": blind_hit_rate,
        "null_hit_mean": null_mean,
        "solver_z": z_hit,
        "solver_p": p_val,
        "solver_p_str": p_str,
        "oracle_top15_char_acc": oracle_top15_acc,
        "solver_recovered": bool(blind_hit_rate >= 0.20 and p_val < 0.01),
    }


def run_all_diagnostics(
    lines: list[list[str]],
    ref_lm: ReferenceLanguageModel,
    *,
    seed: int,
    true_dec_map: dict[str, str] | None = None,
    n_perms: int = PARITY_N_PERMS,
    sa_steps: int = PARITY_SA_STEPS,
) -> dict[str, Any]:
    """Run all 6 blind diagnostics on a single line-wrapped corpus at strict parity."""
    flat = [tok for line in lines for tok in line]
    return {
        "n_tokens": len(flat),
        "right_cos": diag_right_context_cos(flat),
        "edge_shift": diag_edge_shift(lines, seed=seed, n_perms=n_perms),
        "u_shape": diag_u_shape_entropy(lines, seed=seed, n_perms=n_perms),
        "one_edit": diag_one_edit_graph(flat, top_k=PARITY_K_ONE_EDIT),
        "five_g_kn": diag_5g_kn_three_way(lines, seed=seed),
        "blind_solver": diag_blind_solver_recovery(
            flat,
            ref_lm,
            seed=seed,
            true_dec_map=true_dec_map,
            sa_steps=sa_steps,
        ),
    }
