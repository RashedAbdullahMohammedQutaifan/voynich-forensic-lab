"""Shared atomic-glyph tokenizers, leak-free folio splitters, generalized diagnostics,
and properly normalized 10-state FSA models for Experiment E2.

All probabilistic models satisfy strict normalization over Sigma^* (zero OOV cheating),
exact unit consistency (bits, bits/char, bits/token, bits/page), collision-free boundary
sentinels (handling literal '^' and '$' glyphs in v101), and deterministic seeding.
"""

from __future__ import annotations

import hashlib
import math
import random
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Sequence

import numpy as np
from scipy.stats import chi2_contingency, mannwhitneyu, norm

from experiments.e1_calibration.diagnostics import (
    PARITY_5G_CALIPER,
    PARITY_5G_MIN_LEN,
    PARITY_5G_SAMPLE_POOL,
    PARITY_5G_TWINS_PER_TARGET,
    PARITY_K_ONE_EDIT,
    build_one_edit_adjacency,
)
from voynich_lab.corpus import load_canonical, load_canonical_polars
from voynich_lab.ledger import format_exact_p, perm_p_bound

REPO_ROOT = Path(__file__).resolve().parents[2]
CANONICAL_ZL_PATH = REPO_ROOT / "data" / "processed" / "canonical.json"
CANONICAL_V101_PATH = REPO_ROOT / "data" / "processed" / "canonical_v101.json"

# Collision-free Unicode Private Use Area boundary sentinels (never collide with v101 '^' or '$')
BOS_SYM = "\uE000"
EOS_SYM = "\uE001"
UNK_SYM = "\uE002"

_V101_GLYPH_RE = re.compile(r"@\d+;|.")


# ---------------------------------------------------------------------------
# 1. Atomic Glyph Tokenization & Utility Helpers
# ---------------------------------------------------------------------------
def tokenize_glyphs(token: str, alphabet: str = "eva") -> tuple[str, ...]:
    """Split a token into atomic glyphs without fracturing v101 @NNN; escapes."""
    if not token:
        return ()
    if alphabet == "v101":
        return tuple(_V101_GLYPH_RE.findall(token))
    if alphabet in ("eva", "latin", "raw"):
        return tuple(token)
    raise ValueError(f"Unsupported alphabet: {alphabet!r}")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def mean_sd(vals: Sequence[float]) -> tuple[float, float]:
    arr = np.asarray(vals, dtype=float)
    valid = arr[~np.isnan(arr)]
    if len(valid) == 0:
        return float("nan"), float("nan")
    return float(np.mean(valid)), float(np.std(valid, ddof=1 if len(valid) > 1 else 0))


def shuffle_chars_within_words(
    tokens: Sequence[str],
    *,
    alphabet: str,
    seed: int,
) -> list[str]:
    """Shuffle atomic glyphs strictly within each word, preserving exact word lengths & frequencies."""
    rng = random.Random(seed)
    out: list[str] = []
    for tok in tokens:
        glyphs = list(tokenize_glyphs(tok, alphabet))
        if len(glyphs) > 1:
            rng.shuffle(glyphs)
        out.append("".join(glyphs))
    return out


# ---------------------------------------------------------------------------
# 2. Corpus Grouping, Exact-N Whole-Line & Contiguous-Folio Sampling, Folio K-Folds
# ---------------------------------------------------------------------------
def group_tokens_to_line_records(
    tokens: Sequence[dict[str, Any]],
    *,
    min_line_len: int = 1,
) -> list[dict[str, Any]]:
    """Group canonical token dicts into ordered manuscript line records."""
    lines_map: dict[int, list[dict[str, Any]]] = {}
    order: list[int] = []
    for tok in tokens:
        lseq = int(tok["line_seq"])
        if lseq not in lines_map:
            lines_map[lseq] = []
            order.append(lseq)
        lines_map[lseq].append(tok)

    records: list[dict[str, Any]] = []
    for lseq in order:
        items = lines_map[lseq]
        if len(items) < min_line_len:
            continue
        records.append(
            {
                "line_seq": lseq,
                "folio": str(items[0]["folio"]),
                "hand": str(items[0]["hand"]),
                "currier": items[0]["currier"],
                "tokens": [str(t["token"]) for t in items],
                "line_len": len(items),
            }
        )
    return records


def extract_clean_running_lines(
    canonical_data: dict[str, Any],
    *,
    currier: str | None = None,
    hand: str | None = None,
    min_line_len: int = 3,
) -> list[dict[str, Any]]:
    """Extract clean, non-illegible running-text lines filtered by optional currier/hand."""
    filtered: list[dict[str, Any]] = []
    for t in canonical_data["tokens"]:
        if not t["is_running_text"] or t["has_illegible"]:
            continue
        if currier is not None and t["currier"] != currier:
            continue
        if hand is not None and t["hand"] != hand:
            continue
        filtered.append(t)
    return group_tokens_to_line_records(filtered, min_line_len=min_line_len)


def slice_exact_n_lines(
    line_records: Sequence[dict[str, Any]],
    n_match: int,
) -> list[list[str]]:
    """Assemble exact N_match tokens from sequential running lines (matching E1 slice rule)."""
    selected: list[list[str]] = []
    total = 0
    for rec in line_records:
        line = list(rec["tokens"])
        if len(line) < 3:
            continue
        if total + len(line) > n_match:
            need = n_match - total
            if need >= 3:
                selected.append(line[:need])
                total += need
            elif need > 0 and selected:
                selected[-1].extend(line[:need])
                total += need
            break
        selected.append(line)
        total += len(line)
        if total == n_match:
            break
    if total != n_match:
        raise ValueError(f"Could not assemble exact N_match={n_match} tokens (got {total})")
    return selected


def sample_matched_whole_lines(
    lines: Sequence[list[str]],
    *,
    target_tokens: int,
    seed: int,
    target_lines: int | None = None,
) -> list[list[str]]:
    """Sample intact un-truncated lines without replacement to hit exact target_tokens parity.

    Preserves authentic INIT/BODY/FINAL tokens on every line without ever clipping a line end.
    """
    n_avail = len(lines)
    if sum(len(l) for l in lines) < target_tokens:
        raise ValueError(
            f"Available tokens ({sum(len(l) for l in lines)}) < target_tokens ({target_tokens})"
        )
    rng = random.Random(seed)
    indices = list(range(n_avail))
    rng.shuffle(indices)

    chosen: list[int] = []
    total = 0
    if target_lines is not None and target_lines <= n_avail:
        chosen = indices[:target_lines]
        remaining = indices[target_lines:]
        total = sum(len(lines[i]) for i in chosen)
    else:
        remaining = []
        for idx in indices:
            ln = len(lines[idx])
            if total + ln <= target_tokens:
                chosen.append(idx)
                total += ln
            else:
                remaining.append(idx)

    # Exact subset-sum 1-for-1 swap adjustment keeping intact un-truncated lines
    chosen_set = set(chosen)
    if total != target_tokens:
        by_len: dict[int, list[int]] = defaultdict(list)
        for idx in remaining:
            by_len[len(lines[idx])].append(idx)

        for _ in range(400):
            diff = target_tokens - total
            if diff == 0:
                break
            if diff > 0 and diff in by_len and by_len[diff] and target_lines is None:
                add_idx = by_len[diff].pop()
                chosen.append(add_idx)
                chosen_set.add(add_idx)
                total += diff
                break

            swapped = False
            rng.shuffle(chosen)
            for pos, c_idx in enumerate(chosen):
                c_len = len(lines[c_idx])
                needed_len = c_len + diff
                if needed_len in by_len and by_len[needed_len]:
                    r_idx = by_len[needed_len].pop()
                    chosen[pos] = r_idx
                    chosen_set.remove(c_idx)
                    chosen_set.add(r_idx)
                    by_len[c_len].append(c_idx)
                    total = target_tokens
                    swapped = True
                    break
            if swapped:
                break

            # Incremental step toward target_tokens
            step_done = False
            for pos, c_idx in enumerate(chosen):
                c_len = len(lines[c_idx])
                best_r_len: int | None = None
                best_gap = abs(diff)
                for r_len, cand_list in by_len.items():
                    if not cand_list:
                        continue
                    new_gap = abs(target_tokens - (total - c_len + r_len))
                    if new_gap < best_gap:
                        best_gap = new_gap
                        best_r_len = r_len
                if best_r_len is not None:
                    r_idx = by_len[best_r_len].pop()
                    chosen[pos] = r_idx
                    chosen_set.remove(c_idx)
                    chosen_set.add(r_idx)
                    by_len[c_len].append(c_idx)
                    total = total - c_len + best_r_len
                    step_done = True
                    break
            if not step_done:
                break

    if total != target_tokens:
        raise ValueError(
            f"Could not match exact intact-line target_tokens={target_tokens} (reached {total})"
        )

    # Restore original manuscript order of selected intact lines
    chosen.sort()
    return [list(lines[i]) for i in chosen]


def sample_contiguous_folio_block(
    line_records: Sequence[dict[str, Any]],
    *,
    target_tokens: int,
    seed_index: int,
    total_seeds: int = 10,
) -> dict[str, Any]:
    """Extract an intact contiguous ~2-folio block from manuscript order matching target_tokens.

    Spreads starting positions deterministically across the available manuscript range so
    10 seeds cover distinct contiguous blocks without truncating any line's FINAL token.
    """
    n_lines = len(line_records)
    if n_lines == 0:
        raise ValueError("Empty line_records for contiguous block sampling")

    # Find distinct valid start indices where a contiguous non-wrapping window can reach target_tokens
    prefix_sums = [0]
    for rec in line_records:
        prefix_sums.append(prefix_sums[-1] + int(rec["line_len"]))
    total_avail = prefix_sums[-1]
    if total_avail < target_tokens:
        raise ValueError(f"Insufficient tokens ({total_avail}) for contiguous block ({target_tokens})")

    # Prefer contiguous physical folio runs (avoiding folio_num gaps > 2 such as f95 -> f103)
    def _folio_num(fid: str) -> int:
        m = re.match(r"^f(\d+)", fid)
        return int(m.group(1)) if m else -1

    def _window_is_physically_contiguous(s: int, e: int) -> bool:
        for k in range(s + 1, e):
            f_prev = _folio_num(str(line_records[k - 1]["folio"]))
            f_cur = _folio_num(str(line_records[k]["folio"]))
            if f_prev >= 0 and f_cur >= 0 and abs(f_cur - f_prev) > 3:
                return False
        return True

    # Prefer folio-boundary starts where a physically contiguous window reaches target_tokens
    folio_starts: list[int] = []
    for idx in range(n_lines):
        is_fstart = idx == 0 or (line_records[idx]["folio"] != line_records[idx - 1]["folio"])
        if not is_fstart:
            continue
        if total_avail - prefix_sums[idx] < target_tokens:
            continue
        e_probe = idx
        while e_probe < n_lines and (prefix_sums[e_probe] - prefix_sums[idx]) < target_tokens:
            e_probe += 1
        if e_probe <= n_lines and _window_is_physically_contiguous(idx, e_probe):
            folio_starts.append(idx)

    if len(folio_starts) >= total_seeds:
        pos = int(round(seed_index * (len(folio_starts) - 1) / max(1, total_seeds - 1)))
        start_idx = folio_starts[pos]
    elif folio_starts:
        start_idx = folio_starts[seed_index % len(folio_starts)]
    else:
        max_start = 0
        for idx in range(n_lines):
            if total_avail - prefix_sums[idx] >= target_tokens:
                max_start = idx
        start_idx = int(round(seed_index * max_start / max(1, total_seeds - 1)))

    # Search small neighborhood of intact contiguous windows around start_idx for closest (ideally exact) token count
    best_span: tuple[int, int] | None = None
    best_err = 10**9
    for s in range(max(0, start_idx - 12), min(n_lines, start_idx + 13)):
        e = s
        while e < n_lines and (prefix_sums[e] - prefix_sums[s]) < target_tokens:
            e += 1
        for cand_e in (e - 1, e):
            if cand_e <= s or cand_e > n_lines:
                continue
            if folio_starts and not _window_is_physically_contiguous(s, cand_e):
                continue
            tok_n = prefix_sums[cand_e] - prefix_sums[s]
            err = abs(tok_n - target_tokens)
            if err < best_err:
                best_err = err
                best_span = (s, cand_e)
                if best_err == 0:
                    break
        if best_err == 0:
            break

    assert best_span is not None
    s_idx, e_idx = best_span
    sub_records = line_records[s_idx:e_idx]
    folios = sorted({str(r["folio"]) for r in sub_records})
    lines_out = [list(r["tokens"]) for r in sub_records]
    return {
        "lines": lines_out,
        "n_tokens": sum(len(l) for l in lines_out),
        "n_lines": len(lines_out),
        "folios": folios,
        "start_line_idx": s_idx,
        "end_line_idx": e_idx,
        "token_delta_vs_target": sum(len(l) for l in lines_out) - target_tokens,
    }


def make_folio_folds(
    folio_ids: Sequence[str],
    *,
    n_folds: int = 5,
    seed: int = 42,
) -> list[tuple[set[str], set[str]]]:
    """Create strictly disjoint whole-folio K-fold train/test partitions."""
    unique_folios = sorted(set(folio_ids))
    if len(unique_folios) < n_folds:
        raise ValueError(f"Need at least {n_folds} unique folios, got {len(unique_folios)}")
    rng = random.Random(seed)
    shuffled = list(unique_folios)
    rng.shuffle(shuffled)

    buckets: list[list[str]] = [[] for _ in range(n_folds)]
    for i, fid in enumerate(shuffled):
        buckets[i % n_folds].append(fid)

    all_set = set(unique_folios)
    folds: list[tuple[set[str], set[str]]] = []
    for k in range(n_folds):
        test_set = set(buckets[k])
        train_set = all_set - test_set
        assert train_set.isdisjoint(test_set), "Folio leakage detected in fold construction!"
        assert len(train_set) + len(test_set) == len(all_set)
        folds.append((train_set, test_set))
    return folds


def assign_pseudo_folios(
    lines: Sequence[list[str]],
    *,
    tokens_per_folio: int = 165,
) -> dict[str, list[str]]:
    """Group synthetic/control lines into sequential pseudo-folios for leak-free folio K-fold CV."""
    folios: dict[str, list[str]] = {}
    cur_idx = 0
    cur_toks: list[str] = []
    for line in lines:
        cur_toks.extend(line)
        if len(cur_toks) >= tokens_per_folio:
            folios[f"pf{cur_idx:03d}"] = cur_toks
            cur_idx += 1
            cur_toks = []
    if cur_toks:
        if cur_idx > 0 and len(cur_toks) < tokens_per_folio // 3:
            folios[f"pf{cur_idx - 1:03d}"].extend(cur_toks)
        else:
            folios[f"pf{cur_idx:03d}"] = cur_toks
    return folios


# ---------------------------------------------------------------------------
# 3. Generalized Atomic-Glyph Diagnostics (EVA & v101 Safe)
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


def _blind_min_right_cos_matrix(
    glyph_words: Sequence[tuple[str, ...]],
    top_glyphs: Sequence[str],
) -> tuple[float, tuple[str, str], np.ndarray]:
    """Compute exact K x K right-context cosine matrix over top_glyphs using NumPy."""
    k = len(top_glyphs)
    g2i = {g: i for i, g in enumerate(top_glyphs)}
    # Right context includes all observed glyphs + EOS_SYM
    ctx_vocab: dict[str, int] = {EOS_SYM: 0}
    for w in glyph_words:
        for g in w:
            if g not in ctx_vocab:
                ctx_vocab[g] = len(ctx_vocab)
    m = len(ctx_vocab)
    mat = np.zeros((k, m), dtype=np.float64)
    for w in glyph_words:
        lw = len(w)
        for pos in range(lw):
            gi = g2i.get(w[pos])
            if gi is None:
                continue
            nxt = w[pos + 1] if pos + 1 < lw else EOS_SYM
            mat[gi, ctx_vocab[nxt]] += 1.0

    norms = np.linalg.norm(mat, axis=1, keepdims=True)
    norms = np.where(norms == 0.0, 1.0, norms)
    normed = mat / norms
    cos_mat = normed @ normed.T
    min_val = 1.0
    best_pair = ("", "")
    for i in range(k):
        for j in range(i + 1, k):
            v = float(cos_mat[i, j])
            if v < min_val:
                min_val = v
                best_pair = (top_glyphs[i], top_glyphs[j])
    return min_val, best_pair, cos_mat


def diag_right_context_glyphs(
    tokens: Sequence[str],
    *,
    alphabet: str = "eva",
    top_k: int = 15,
    n_perms: int = 1000,
    seed: int = 42,
    run_perm_null: bool = True,
) -> dict[str, Any]:
    """Generalized atomic-glyph right- and left-context cosine analysis (EVA & v101)."""
    glyph_words = [tokenize_glyphs(t, alphabet) for t in tokens if t]
    right_ctx: dict[str, Counter[str]] = defaultdict(Counter)
    left_ctx: dict[str, Counter[str]] = defaultdict(Counter)
    g_freq: Counter[str] = Counter()

    for gw in glyph_words:
        lw = len(gw)
        for i in range(lw):
            g = gw[i]
            g_freq[g] += 1
            nxt = gw[i + 1] if i + 1 < lw else EOS_SYM
            prv = gw[i - 1] if i > 0 else BOS_SYM
            right_ctx[g][nxt] += 1
            left_ctx[g][prv] += 1

    if alphabet == "eva":
        top_glyphs = [g for g, _ in g_freq.most_common() if g.isalpha()][:top_k]
    else:
        # v101: include ALL single-character glyphs (letters, digits 0-9, uppercase, symbols);
        # high-ASCII escapes (@NNN;) are rare and naturally outside top-15 anyway.
        top_glyphs = [g for g, _ in g_freq.most_common() if not g.startswith("@")][:top_k]

    k = len(top_glyphs)
    right_cos_mat = np.ones((k, k), dtype=float)
    left_cos_mat = np.ones((k, k), dtype=float)
    all_pairs: list[dict[str, Any]] = []
    min_right = 1.0
    min_pair = ("", "")

    for i in range(k):
        for j in range(i + 1, k):
            gi, gj = top_glyphs[i], top_glyphs[j]
            rc = _cosine_counter(right_ctx[gi], right_ctx[gj])
            lc = _cosine_counter(left_ctx[gi], left_ctx[gj])
            right_cos_mat[i, j] = right_cos_mat[j, i] = rc
            left_cos_mat[i, j] = left_cos_mat[j, i] = lc
            if not math.isnan(rc):
                all_pairs.append(
                    {
                        "pair": f"{gi}<->{gj}",
                        "g1": gi,
                        "g2": gj,
                        "right_cos": rc,
                        "left_cos": lc,
                        "freq_g1": g_freq[gi],
                        "freq_g2": g_freq[gj],
                    }
                )
                if rc < min_right:
                    min_right = rc
                    min_pair = (gi, gj)

    all_pairs.sort(key=lambda x: x["right_cos"])
    complementary_pairs = [
        p for p in all_pairs if p["right_cos"] < 0.05 and (not math.isnan(p["left_cos"])) and p["left_cos"] > 0.25
    ]

    ae_right = _cosine_counter(right_ctx["a"], right_ctx["e"]) if ("a" in right_ctx and "e" in right_ctx) else float("nan")
    ae_left = _cosine_counter(left_ctx["a"], left_ctx["e"]) if ("a" in left_ctx and "e" in left_ctx) else float("nan")

    # Fast vectorized within-word glyph-shuffled permutation null for blind_min_right_cos
    perm_res: dict[str, Any] = {}
    if run_perm_null and n_perms > 0 and k >= 2:
        rng = np.random.default_rng(seed + 501)
        g2idx = {g: i for i, g in enumerate(top_glyphs)}
        # Map every non-top glyph to its own index starting at k, EOS at m-1
        other_map: dict[str, int] = dict(g2idx)
        for gw in glyph_words:
            for g in gw:
                if g not in other_map:
                    other_map[g] = len(other_map)
        eos_id = len(other_map)
        n_ctx = eos_id + 1

        # Group words by length for fast batched within-word shuffling
        by_len: dict[int, list[list[int]]] = defaultdict(list)
        for gw in glyph_words:
            by_len[len(gw)].append([other_map[g] for g in gw])
        len_arrays = {lw: np.array(rows, dtype=np.int32) for lw, rows in by_len.items()}

        null_mins = np.empty(n_perms, dtype=np.float64)
        tri_i, tri_j = np.triu_indices(k, k=1)
        flat_size = k * n_ctx
        for p_idx in range(n_perms):
            counts_flat = np.zeros(flat_size, dtype=np.float64)
            for lw, arr in len_arrays.items():
                m_w = arr.shape[0]
                if lw == 1:
                    col = arr[:, 0]
                    mask = col < k
                    if np.any(mask):
                        counts_flat += np.bincount(col[mask] * n_ctx + eos_id, minlength=flat_size)
                    continue
                keys = rng.random((m_w, lw))
                order = np.argsort(keys, axis=1)
                shuf = np.take_along_axis(arr, order, axis=1)
                cur = shuf[:, :-1].ravel()
                nxt = shuf[:, 1:].ravel()
                mask = cur < k
                if np.any(mask):
                    counts_flat += np.bincount(cur[mask] * n_ctx + nxt[mask], minlength=flat_size)
                last = shuf[:, -1]
                mask_l = last < k
                if np.any(mask_l):
                    counts_flat += np.bincount(last[mask_l] * n_ctx + eos_id, minlength=flat_size)

            counts = counts_flat.reshape(k, n_ctx)
            norms = np.linalg.norm(counts, axis=1, keepdims=True)
            norms = np.where(norms == 0.0, 1.0, norms)
            normed = counts / norms
            cmat = normed @ normed.T
            null_mins[p_idx] = float(np.min(cmat[tri_i, tri_j]))

        k_le = int(np.sum(null_mins <= min_right + 1e-12))
        p_val, p_str = perm_p_bound(k_le, n_perms)
        null_mu = float(np.mean(null_mins))
        null_sd = float(np.std(null_mins, ddof=1)) if n_perms > 1 else 0.0
        z_val = float((min_right - null_mu) / null_sd) if null_sd > 1e-12 else 0.0
        perm_res = {
            "null_blind_min_mean": null_mu,
            "null_blind_min_sd": null_sd,
            "blind_min_z": z_val,
            "blind_min_perm_p": p_val,
            "blind_min_perm_p_str": p_str,
        }

    return {
        "alphabet": alphabet,
        "n_tokens": len(glyph_words),
        "top_k": k,
        "top_glyphs": top_glyphs,
        "top_glyph_freqs": {g: int(g_freq[g]) for g in top_glyphs},
        "ae_right_cos": ae_right,
        "ae_left_cos": ae_left,
        "blind_min_right_cos": float(min_right),
        "blind_min_pair": f"{min_pair[0]}<->{min_pair[1]}",
        "blind_min_left_cos": float(
            _cosine_counter(left_ctx[min_pair[0]], left_ctx[min_pair[1]])
            if min_pair[0] and min_pair[1]
            else float("nan")
        ),
        "complementary_pairs_lt005_leftgt025": complementary_pairs[:10],
        "top5_lowest_right_cos_pairs": all_pairs[:5],
        "right_cos_matrix": right_cos_mat.tolist(),
        "left_cos_matrix": left_cos_mat.tolist(),
        **perm_res,
    }


def diag_edge_shift_glyphs(
    lines: Sequence[Sequence[str]],
    *,
    alphabet: str = "eva",
    target_glyph: str = "m",
    seed: int = 42,
    n_perms: int = 1000,
) -> dict[str, Any]:
    """Atomic-glyph line-final conservation jump + right-margin length shortening (EVA & v101)."""
    rng = np.random.default_rng(seed + 101)
    body_glyphs: list[tuple[str, ...]] = []
    final_glyphs: list[tuple[str, ...]] = []
    for line in lines:
        if len(line) < 3:
            continue
        for tok in line[1:-1]:
            gw = tokenize_glyphs(tok, alphabet)
            if gw:
                body_glyphs.append(gw)
        gw_f = tokenize_glyphs(line[-1], alphabet)
        if gw_f:
            final_glyphs.append(gw_f)

    n_body = len(body_glyphs)
    n_final = len(final_glyphs)
    if n_body == 0 or n_final == 0:
        raise ValueError("Insufficient multi-token lines for edge shift diagnostic")

    body_last = [gw[-1] for gw in body_glyphs]
    final_last = [gw[-1] for gw in final_glyphs]
    c_body = Counter(body_last)
    c_final = Counter(final_last)

    all_last = sorted(set(c_body.keys()) | set(c_final.keys()))
    deltas: dict[str, float] = {}
    for g in all_last:
        deltas[g] = 100.0 * (c_final[g] / n_final - c_body[g] / n_body)
    conservation_sum_pp = float(sum(deltas.values()))
    assert abs(conservation_sum_pp) < 1e-8, f"Edge conservation sum violated: {conservation_sum_pp}"

    ranked_up = sorted(deltas.items(), key=lambda kv: kv[1], reverse=True)
    ranked_down = sorted(deltas.items(), key=lambda kv: kv[1])
    max_jump_glyph, max_jump_pp = ranked_up[0]

    # Target glyph (-m in EVA) hypergeometric permutation test
    t_body_pct = 100.0 * c_body[target_glyph] / n_body
    t_final_pct = 100.0 * c_final[target_glyph] / n_final
    t_jump_pp = t_final_pct - t_body_pct
    tot_t = c_body[target_glyph] + c_final[target_glyph]
    n_tot = n_body + n_final
    if tot_t == 0:
        t_perm_p, t_perm_p_str = 1.0, f"p = 1.0 (k={n_perms}/{n_perms}; zero -{target_glyph})"
        t_chi2 = 0.0
    else:
        fin_null = rng.hypergeometric(ngood=tot_t, nbad=n_tot - tot_t, nsample=n_final, size=n_perms)
        bod_null = tot_t - fin_null
        null_jumps = 100.0 * (fin_null / n_final - bod_null / n_body)
        k_ge = int(np.sum(null_jumps >= t_jump_pp - 1e-12))
        t_perm_p, t_perm_p_str = perm_p_bound(k_ge, n_perms)
        table = np.array(
            [[c_final[target_glyph], n_final - c_final[target_glyph]], [c_body[target_glyph], n_body - c_body[target_glyph]]]
        )
        t_chi2 = float(chi2_contingency(table, correction=False)[0]) if tot_t < n_tot else 0.0

    # Blind max-statistic permutation test over ALL final glyphs simultaneously (controls multiple-glyph search!)
    g2id = {g: i for i, g in enumerate(all_last)}
    pooled = np.array([g2id[g] for g in (body_last + final_last)], dtype=np.int32)
    n_g = len(all_last)
    total_counts = np.bincount(pooled, minlength=n_g).astype(np.float64)
    k_max_ge = 0
    for _ in range(n_perms):
        fin_idx = rng.choice(n_tot, size=n_final, replace=False)
        fin_cnt = np.bincount(pooled[fin_idx], minlength=n_g).astype(np.float64)
        bod_cnt = total_counts - fin_cnt
        null_max_jump = float(np.max(100.0 * (fin_cnt / n_final - bod_cnt / n_body)))
        if null_max_jump >= max_jump_pp - 1e-12:
            k_max_ge += 1
    max_perm_p, max_perm_p_str = perm_p_bound(k_max_ge, n_perms)

    # Right-margin atomic-glyph shortening (FINAL vs BODY): Mann-Whitney U + permutation p
    len_body = np.array([len(gw) for gw in body_glyphs], dtype=float)
    len_final = np.array([len(gw) for gw in final_glyphs], dtype=float)
    len_delta = float(len_final.mean() - len_body.mean())
    _, mwu_raw = mannwhitneyu(len_final, len_body, alternative="two-sided")
    len_mwu_p, len_mwu_p_str = format_exact_p(float(mwu_raw), floor_n=n_perms)

    pooled_lens = np.concatenate([len_body, len_final])
    sum_all_lens = float(pooled_lens.sum())
    k_len_le = 0
    for _ in range(n_perms):
        fin_idx = rng.choice(n_tot, size=n_final, replace=False)
        fin_sum = float(pooled_lens[fin_idx].sum())
        bod_sum = sum_all_lens - fin_sum
        null_delta = (fin_sum / n_final) - (bod_sum / n_body)
        if null_delta <= len_delta + 1e-12:
            k_len_le += 1
    len_perm_p, len_perm_p_str = perm_p_bound(k_len_le, n_perms)

    return {
        "alphabet": alphabet,
        "n_tokens": sum(len(l) for l in lines),
        "n_body": n_body,
        "n_final": n_final,
        "conservation_sum_pp": conservation_sum_pp,
        "target_glyph": target_glyph,
        "m_body_pct": t_body_pct,
        "m_final_pct": t_final_pct,
        "m_jump_pp": t_jump_pp,
        "m_chi2": t_chi2,
        "m_perm_p": t_perm_p,
        "m_perm_p_str": t_perm_p_str,
        "max_jump_glyph": max_jump_glyph,
        "max_jump_body_pct": 100.0 * c_body[max_jump_glyph] / n_body,
        "max_jump_final_pct": 100.0 * c_final[max_jump_glyph] / n_final,
        "max_jump_pp": float(max_jump_pp),
        "max_jump_perm_p": max_perm_p,
        "max_jump_perm_p_str": max_perm_p_str,
        "top3_rising_pp": [(g, round(float(v), 4)) for g, v in ranked_up[:3]],
        "top3_falling_pp": [(g, round(float(v), 4)) for g, v in ranked_down[:3]],
        "len_body_mean": float(len_body.mean()),
        "len_final_mean": float(len_final.mean()),
        "len_delta_glyphs": len_delta,
        "len_mwu_p": len_mwu_p,
        "len_mwu_p_str": len_mwu_p_str,
        "len_perm_p": len_perm_p,
        "len_perm_p_str": len_perm_p_str,
    }


def _shannon_entropy_int_array(arr: np.ndarray) -> float:
    n = len(arr)
    if n == 0:
        return 0.0
    _, counts = np.unique(arr, return_counts=True)
    probs = counts / n
    return float(-np.sum(probs * np.log2(probs)))


def diag_u_shape_entropy_lines(
    lines: Sequence[Sequence[str]],
    *,
    seed: int = 42,
    n_perms: int = 1000,
) -> dict[str, Any]:
    """Unbiased equal-n INIT, BODY_MID, FINAL token entropy with within-line slot permutations."""
    valid = [l for l in lines if len(l) >= 3]
    if not valid:
        raise ValueError("No lines of length >= 3 for U-shape entropy diagnostic")

    init_toks = [l[0] for l in valid]
    mid_toks = [l[len(l) // 2] for l in valid]
    final_toks = [l[-1] for l in valid]

    vocab: dict[str, int] = {}
    triples = np.empty((len(valid), 3), dtype=np.int32)
    for r_i, (a, b, c) in enumerate(zip(init_toks, mid_toks, final_toks)):
        for c_j, tok in enumerate((a, b, c)):
            if tok not in vocab:
                vocab[tok] = len(vocab)
            triples[r_i, c_j] = vocab[tok]

    h_init = _shannon_entropy_int_array(triples[:, 0])
    h_body = _shannon_entropy_int_array(triples[:, 1])
    h_final = _shannon_entropy_int_array(triples[:, 2])
    u_excess = 0.5 * (h_init + h_final) - h_body

    rng = np.random.default_rng(seed + 202)
    n_lines = triples.shape[0]
    row_idx = np.arange(n_lines)
    perms_6 = np.array(
        [[0, 1, 2], [0, 2, 1], [1, 0, 2], [1, 2, 0], [2, 0, 1], [2, 1, 0]], dtype=np.int32
    )
    k_ge = 0
    for _ in range(n_perms):
        p_idx = perms_6[rng.integers(0, 6, size=n_lines)]
        u_null = 0.5 * (
            _shannon_entropy_int_array(triples[row_idx, p_idx[:, 0]])
            + _shannon_entropy_int_array(triples[row_idx, p_idx[:, 2]])
        ) - _shannon_entropy_int_array(triples[row_idx, p_idx[:, 1]])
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
    }


def diag_one_edit_glyphs(
    tokens: Sequence[str],
    *,
    alphabet: str = "eva",
    top_k: int = PARITY_K_ONE_EDIT,
) -> dict[str, Any]:
    """Exact glyph-level Levenshtein-1 graph topology on top-K types (safe for v101 @NNN; glyphs)."""
    counts = Counter(tokens)
    top_words = [w for w, _ in counts.most_common(top_k)]
    k_actual = len(top_words)

    # Bijectively remap every atomic glyph to a single private-use codepoint for exact 1-edit indexing
    g2cp: dict[str, str] = {}
    encoded_words: list[str] = []
    for w in top_words:
        gw = tokenize_glyphs(w, alphabet)
        chars: list[str] = []
        for g in gw:
            if g not in g2cp:
                g2cp[g] = chr(0xE100 + len(g2cp))
            chars.append(g2cp[g])
        encoded_words.append("".join(chars))

    adj = build_one_edit_adjacency(encoded_words)
    degrees = [len(adj[i]) for i in range(k_actual)]
    mean_deg = float(np.mean(degrees)) if degrees else 0.0
    max_deg = int(max(degrees)) if degrees else 0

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

    clust_vals: list[float] = []
    for node in range(k_actual):
        nbrs = list(adj[node])
        d = len(nbrs)
        if d < 2:
            clust_vals.append(0.0)
            continue
        links = 0
        for i in range(d):
            adj_ni = adj[nbrs[i]]
            for j in range(i + 1, d):
                if nbrs[j] in adj_ni:
                    links += 1
        clust_vals.append(2.0 * links / (d * (d - 1)))
    clustering = float(np.mean(clust_vals)) if clust_vals else 0.0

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
        "alphabet": alphabet,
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
# 4. Generalized Glyph-Level 5-Gram Kneser-Ney LM (With Exact MDL & 3-Way Split)
# ---------------------------------------------------------------------------
class GlyphKneserNeyLM:
    """Interpolated Kneser-Ney n-gram LM over atomic glyph tuples using private-use BOS/EOS."""

    def __init__(self, order: int = 5, discount: float = 0.75) -> None:
        self.order = order
        self.discount = discount
        self.counts: list[dict[tuple[str, ...], Counter[str]]] = [
            defaultdict(Counter) for _ in range(order + 1)
        ]
        self.totals: list[dict[tuple[str, ...], int]] = [defaultdict(int) for _ in range(order + 1)]
        self.cont_counts: Counter[str] = Counter()
        self.total_bigram_types: int = 0
        self.alphabet: list[str] = []
        self.n_train_events: int = 0

    def fit(self, words_glyphs: Sequence[tuple[str, ...]]) -> None:
        bigram_types: set[tuple[str, str]] = set()
        syms_seen: set[str] = set()
        n_events = 0
        bos_pad = (BOS_SYM,) * (self.order - 1)
        for gw in words_glyphs:
            if not gw:
                continue
            seq = bos_pad + gw + (EOS_SYM,)
            for g in gw:
                syms_seen.add(g)
            for i in range(self.order - 1, len(seq)):
                sym = seq[i]
                prev_sym = seq[i - 1]
                bigram_types.add((prev_sym, sym))
                n_events += 1
                for n in range(1, self.order + 1):
                    ctx = seq[i - n + 1 : i] if n > 1 else ()
                    self.counts[n][ctx][sym] += 1
                    self.totals[n][ctx] += 1

        for _prev, sym in bigram_types:
            self.cont_counts[sym] += 1
        self.total_bigram_types = max(1, len(bigram_types))
        self.alphabet = sorted(syms_seen | {EOS_SYM, UNK_SYM})
        self.n_train_events = n_events

    def prob(self, ctx: tuple[str, ...], sym: str) -> float:
        """Strictly normalized interpolated Kneser-Ney probability P(sym | ctx)."""
        vocab_n = max(1, len(self.alphabet))
        p = (self.cont_counts.get(sym, 0) + 0.1) / (self.total_bigram_types + 0.1 * vocab_n)
        for n in range(2, self.order + 1):
            sub_ctx = ctx[-(n - 1) :]
            tot = self.totals[n].get(sub_ctx, 0)
            if tot == 0:
                continue
            c = self.counts[n][sub_ctx].get(sym, 0)
            n_unique_follow = len(self.counts[n][sub_ctx])
            lam = (self.discount * n_unique_follow) / tot
            p = max(c - self.discount, 0.0) / tot + lam * p
        return max(p, 1e-12)

    def log_prob_word(self, gw: tuple[str, ...]) -> float:
        """Natural log probability ln P(gw)."""
        seq = (BOS_SYM,) * (self.order - 1) + gw + (EOS_SYM,)
        lp = 0.0
        for i in range(self.order - 1, len(seq)):
            ctx = seq[i - self.order + 1 : i]
            sym = seq[i] if (seq[i] == EOS_SYM or seq[i] in self.cont_counts) else UNK_SYM
            lp += math.log(self.prob(ctx, sym))
        return lp

    def log2_prob_word(self, gw: tuple[str, ...]) -> float:
        """Base-2 log probability log2 P(gw) in bits."""
        return self.log_prob_word(gw) / math.log(2.0)

    def count_free_parameters(self) -> tuple[int, int]:
        """Return (k_eff_params, n_active_contexts) across orders 1..order."""
        k_eff = max(0, len(self.alphabet) - 1)  # base continuation distribution
        n_ctx = 1
        for n in range(2, self.order + 1):
            for _ctx, follow in self.counts[n].items():
                n_ctx += 1
                k_eff += max(1, len(follow))  # each context stores its observed follow counts
        return k_eff, n_ctx

    def model_cost_bits(self) -> float:
        """Two-part Rissanen/BIC model description length in bits."""
        k_eff, n_ctx = self.count_free_parameters()
        n_ev = max(2, self.n_train_events)
        # Parameter precision + context index overhead
        param_bits = 0.5 * k_eff * math.log2(n_ev)
        struct_bits = n_ctx * math.log2(max(2, len(self.alphabet)))
        return float(param_bits + struct_bits)

    def evaluate_words(self, words_glyphs: Sequence[tuple[str, ...]]) -> dict[str, Any]:
        """Compute out-of-sample NLL (bits), bpc, PPL, bits/token, and MDL on held-out words."""
        n_tok = 0
        n_word_chars = 0
        n_events = 0
        total_nll_bits = 0.0
        cache: dict[tuple[str, ...], float] = {}
        for gw in words_glyphs:
            if not gw:
                continue
            nll = cache.get(gw)
            if nll is None:
                nll = -self.log2_prob_word(gw)
                cache[gw] = nll
            total_nll_bits += nll
            n_tok += 1
            n_word_chars += len(gw)
            n_events += len(gw) + 1

        if n_tok == 0:
            raise ValueError("Cannot evaluate LM on zero words")
        bpc_eos = total_nll_bits / n_events
        bpc_word = total_nll_bits / n_word_chars
        bits_per_tok = total_nll_bits / n_tok
        # Dimensional sanity invariant: bits/token == bpc_with_eos * mean(len + 1)
        assert abs(bits_per_tok - bpc_eos * (n_events / n_tok)) < 1e-9
        k_eff, n_ctx = self.count_free_parameters()
        m_cost = self.model_cost_bits()
        tot_mdl = total_nll_bits + m_cost
        return {
            "n_tokens": n_tok,
            "n_word_chars": n_word_chars,
            "n_events_with_eos": n_events,
            "data_nll_bits": float(total_nll_bits),
            "bpc_with_eos": float(bpc_eos),
            "bpc_word_chars": float(bpc_word),
            "ppl_with_eos": float(2.0 ** bpc_eos),
            "bits_per_token": float(bits_per_tok),
            "k_eff_params": int(k_eff),
            "n_active_contexts": int(n_ctx),
            "model_cost_bits": float(m_cost),
            "total_mdl_bits": float(tot_mdl),
            "total_mdl_bpc": float(tot_mdl / n_events),
        }

    def sample_words(
        self,
        n_samples: int,
        rng: random.Random,
        max_len: int = 22,
    ) -> list[tuple[str, ...]]:
        """Sample synthetic glyph-tuple words from the fitted Kneser-Ney LM."""
        dist_cache: dict[tuple[str, ...], tuple[list[str], list[float]]] = {}
        gen_alph = [g for g in self.alphabet if g != UNK_SYM]

        def _get_dist(ctx: tuple[str, ...]) -> tuple[list[str], list[float]]:
            key: tuple[str, ...] = ()
            for n in range(self.order, 1, -1):
                sub = ctx[-(n - 1) :]
                if self.totals[n].get(sub, 0) > 0:
                    key = sub
                    break
            if key not in dist_cache:
                probs = [self.prob(ctx, g) for g in gen_alph]
                s = sum(probs)
                dist_cache[key] = (gen_alph, [p / s for p in probs])
            return dist_cache[key]

        out: list[tuple[str, ...]] = []
        prefix = (BOS_SYM,) * (self.order - 1)
        for _ in range(n_samples):
            ctx = prefix
            glyphs: list[str] = []
            for _step in range(max_len):
                alph, wts = _get_dist(ctx)
                sym = rng.choices(alph, weights=wts, k=1)[0]
                if sym == EOS_SYM:
                    break
                glyphs.append(sym)
                ctx = (ctx + (sym,))[-(self.order - 1) :]
            if glyphs:
                out.append(tuple(glyphs))
        return out


def diag_5g_kn_glyphs(
    lines: Sequence[Sequence[str]],
    *,
    alphabet: str = "eva",
    seed: int = 42,
    min_len: int = PARITY_5G_MIN_LEN,
    caliper: float = PARITY_5G_CALIPER,
    twins_per_target: int = PARITY_5G_TWINS_PER_TARGET,
    sample_pool_n: int = PARITY_5G_SAMPLE_POOL,
) -> dict[str, Any]:
    """Disjoint 3-way split (T0 -> 5g KN | T1 -> Attestation | T2 -> Targets) over atomic glyphs."""
    n_lines = len(lines)
    i1 = int(n_lines * 0.40)
    i2 = int(n_lines * 0.70)
    t0_gw = [tokenize_glyphs(w, alphabet) for l in lines[:i1] for w in l if w]
    t1_gw = [tokenize_glyphs(w, alphabet) for l in lines[i1:i2] for w in l if w]
    t2_gw = [tokenize_glyphs(w, alphabet) for l in lines[i2:] for w in l if w]

    lm = GlyphKneserNeyLM(order=5, discount=0.75)
    lm.fit(t0_gw)
    t1_vocab = set(t1_gw)

    rng = random.Random(seed + 303)
    sampled = lm.sample_words(sample_pool_n, rng=rng)
    twins_by_len: dict[int, list[tuple[tuple[str, ...], float]]] = defaultdict(list)
    for sw in sampled:
        if len(sw) >= min_len:
            twins_by_len[len(sw)].append((sw, lm.log_prob_word(sw)))

    t2_targets = sorted({gw for gw in t2_gw if len(gw) >= min_len})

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
        target_bpc = lp_target / len(target)
        matched = [tw for tw, lp_tw in cand_list if abs((lp_tw / len(tw)) - target_bpc) <= caliper]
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
    raw_p = float(norm.sf(cmh_z))
    p_val, p_str = format_exact_p(raw_p, floor_n=1000)

    return {
        "alphabet": alphabet,
        "n_tokens": len(t0_gw) + len(t1_gw) + len(t2_gw),
        "n_t0": len(t0_gw),
        "n_t1": len(t1_gw),
        "n_t2": len(t2_gw),
        "min_len": min_len,
        "caliper": caliper,
        "n_matched_targets": n_matched_targets,
        "att_rate_pct": 100.0 * n_att_targets / max(1, n_matched_targets),
        "twin_rate_pct": 100.0 * n_att_twins / max(1, n_total_twins),
        "mh_or": mh_or,
        "cmh_z": cmh_z,
        "p_val": p_val,
        "p_str": p_str,
        "lexicon_detected": bool(mh_or >= 2.0 and cmh_z >= 3.0),
    }


# ---------------------------------------------------------------------------
# 5. Properly Normalized Canonical 10-State Slot-FSA (EVA Voynich Grammar)
# ---------------------------------------------------------------------------
SLOT_FSA_STATES: tuple[str, ...] = (
    "START",
    "PRE_Q",
    "ONSET",
    "V_E",
    "V_OA",
    "BRIDGE",
    "CODA_IN",
    "CODA_LR",
    "CODA_DY",
    "END",
)
_STATE_TO_IDX: dict[str, int] = {s: i for i, s in enumerate(SLOT_FSA_STATES)}
_IDX_START = _STATE_TO_IDX["START"]
_IDX_END = _STATE_TO_IDX["END"]

SLOT_FSA_ALLOWED_ARCS: dict[str, tuple[str, ...]] = {
    "START": ("PRE_Q", "ONSET", "V_E", "V_OA", "CODA_IN", "CODA_LR", "CODA_DY"),
    "PRE_Q": ("ONSET", "V_E", "V_OA", "BRIDGE", "CODA_IN", "CODA_LR", "CODA_DY"),
    "ONSET": ("V_E", "V_OA", "BRIDGE", "CODA_IN", "CODA_LR", "CODA_DY", "END"),
    "V_E": ("BRIDGE", "CODA_DY", "CODA_LR", "CODA_IN", "END"),
    "V_OA": ("BRIDGE", "CODA_IN", "CODA_LR", "CODA_DY", "END"),
    "BRIDGE": ("BRIDGE", "V_E", "V_OA", "CODA_IN", "CODA_LR", "CODA_DY", "END"),
    "CODA_IN": ("CODA_LR", "CODA_DY", "END"),
    "CODA_LR": ("CODA_DY", "END"),
    "CODA_DY": ("END",),
    "END": (),
}

SLOT_FSA_EMISSIONS: dict[str, tuple[str, ...]] = {
    "PRE_Q": ("qo", "q", "y", "d", "s", "l", "r"),
    "ONSET": (
        "cth", "ckh", "cph", "cfh", "ch", "sh",
        "k", "t", "p", "f", "d", "s", "l", "r", "c", "h", "x", "v", "z", "b", "g", "m", "n",
    ),
    "V_E": ("eeee", "eee", "ee", "e"),
    "V_OA": ("eo", "oe", "oa", "oo", "o", "a"),
    "BRIDGE": (
        "cth", "ckh", "cph", "cfh", "ch", "sh",
        "k", "t", "p", "f", "d", "s", "l", "r", "c", "h", "x", "v", "z",
    ),
    "CODA_IN": ("iiin", "iin", "in", "iii", "ii", "i", "n", "m", "g"),
    "CODA_LR": ("l", "r", "s", "m", "n", "g"),
    "CODA_DY": ("dy", "hy", "ky", "ty", "ly", "ry", "sy", "py", "fy", "y", "d"),
}


class TenStateSlotFSA:
    """Properly normalized 10-State Voynich Slot-FSA with Forward DP + Unigram Fallback Mixture.

    Mathematical guarantee:
      P_mix(w) = pi_cov * P_FSA(w) + (1 - pi_cov) * P_uni(w),
    where sum_{w in Sigma^*} P_FSA(w) = 1 (exact marginal over all valid FSA generation paths)
    and sum_{w in Sigma^*} P_uni(w) = 1. Every held-out token—covered or uncovered—receives a
    strictly valid probability with zero OOV cherry-picking.
    """

    def __init__(self, alpha: float = 0.5, em_iters: int = 12) -> None:
        self.alpha = alpha
        self.em_iters = em_iters
        self.n_states = len(SLOT_FSA_STATES)
        self.allowed_next: dict[int, tuple[int, ...]] = {
            _STATE_TO_IDX[u]: tuple(_STATE_TO_IDX[v] for v in vs)
            for u, vs in SLOT_FSA_ALLOWED_ARCS.items()
        }
        self.allowed_prev: dict[int, tuple[int, ...]] = {i: () for i in range(self.n_states)}
        prev_tmp: dict[int, list[int]] = defaultdict(list)
        for u, vs in self.allowed_next.items():
            for v in vs:
                prev_tmp[v].append(u)
        for v, us in prev_tmp.items():
            self.allowed_prev[v] = tuple(us)

        self.emit_vocab: dict[int, tuple[str, ...]] = {
            _STATE_TO_IDX[s]: chunks for s, chunks in SLOT_FSA_EMISSIONS.items()
        }
        self.emit_set: dict[int, set[str]] = {
            s_i: set(chunks) for s_i, chunks in self.emit_vocab.items()
        }
        # Flat O(1) chunk -> tuple[(state_idx, chunk_idx)] lookup for fast DP
        c2s_tmp: dict[str, list[tuple[int, int]]] = defaultdict(list)
        self.chunk_to_idx: dict[int, dict[str, int]] = {}
        for s_i, chunks in self.emit_vocab.items():
            self.chunk_to_idx[s_i] = {c: ci for ci, c in enumerate(chunks)}
            for ci, c in enumerate(chunks):
                c2s_tmp[c].append((s_i, ci))
        self.chunk_to_states: dict[str, tuple[tuple[int, int], ...]] = {
            c: tuple(lst) for c, lst in c2s_tmp.items()
        }
        self.max_chunk_len: int = max(len(c) for chunks in SLOT_FSA_EMISSIONS.values() for c in chunks)

        # Learned parameters (populated by fit())
        self.trans_mat: list[list[float]] = [[0.0] * self.n_states for _ in range(self.n_states)]
        self.emit_mat: dict[int, list[float]] = {
            s_i: [0.0] * len(chunks) for s_i, chunks in self.emit_vocab.items()
        }
        self.trans_prob: dict[tuple[int, int], float] = {}
        self.emit_prob: dict[tuple[int, str], float] = {}
        self.pi_cov: float = 0.9
        self.uni_prob: dict[str, float] = {}
        self.uni_unk_prob: float = 1e-4
        self.active_arcs: set[tuple[str, str]] = set()
        self.expected_arc_counts: dict[tuple[str, str], float] = {}
        self.n_train_events: int = 0
        self.train_coverage_frac: float = 0.0

    def _sync_dense_tables(self) -> None:
        self.trans_mat = [[0.0] * self.n_states for _ in range(self.n_states)]
        for (u, v), p in self.trans_prob.items():
            self.trans_mat[u][v] = p
        for s_i, chunks in self.emit_vocab.items():
            self.emit_mat[s_i] = [self.emit_prob[(s_i, c)] for c in chunks]

    def _init_uniform(self) -> None:
        self.trans_prob.clear()
        for u, vs in self.allowed_next.items():
            if not vs:
                continue
            p = 1.0 / len(vs)
            for v in vs:
                self.trans_prob[(u, v)] = p
        self.emit_prob.clear()
        for s_i, chunks in self.emit_vocab.items():
            p = 1.0 / len(chunks)
            for c in chunks:
                self.emit_prob[(s_i, c)] = p
        self._sync_dense_tables()

    def _precompute_matches(self, word: str) -> list[list[tuple[int, int, int, str]]]:
        lw = len(word)
        c2s = self.chunk_to_states
        mcl = self.max_chunk_len
        matches_at: list[list[tuple[int, int, int, str]]] = [[] for _ in range(lw)]
        for pos in range(lw):
            lim = lw if pos + mcl > lw else pos + mcl
            bucket = matches_at[pos]
            for end in range(pos + 1, lim + 1):
                sub = word[pos:end]
                hit = c2s.get(sub)
                if hit is not None:
                    for s_i, ci in hit:
                        bucket.append((s_i, ci, end, sub))
        return matches_at

    def _forward_backward_word(
        self,
        word: str,
        matches_at: list[list[tuple[int, int, int, str]]] | None = None,
    ) -> tuple[float, list[dict[int, float]], list[dict[int, float]], list[list[tuple[int, int, int, str]]]]:
        """Exact Forward-Backward DP over (char_pos, state) for a single word."""
        lw = len(word)
        if matches_at is None:
            matches_at = self._precompute_matches(word)
        tmat = self.trans_mat
        emat = self.emit_mat

        fwd: list[dict[int, float]] = [{} for _ in range(lw + 1)]
        fwd[0][_IDX_START] = 1.0
        for pos in range(lw):
            cur_states = fwd[pos]
            if not cur_states:
                continue
            m_list = matches_at[pos]
            if not m_list:
                continue
            cur_items = list(cur_states.items())
            for s_v, ci, end_pos, _chunk in m_list:
                e_p = emat[s_v][ci]
                if e_p <= 0.0:
                    continue
                acc = 0.0
                for s_u, f_u in cur_items:
                    t_p = tmat[s_u][s_v]
                    if t_p > 0.0:
                        acc += f_u * t_p
                if acc > 0.0:
                    nxt_d = fwd[end_pos]
                    nxt_d[s_v] = nxt_d.get(s_v, 0.0) + acc * e_p

        p_word = 0.0
        for s_u, f_u in fwd[lw].items():
            t_end = tmat[s_u][_IDX_END]
            if t_end > 0.0:
                p_word += f_u * t_end

        if p_word <= 0.0:
            return 0.0, fwd, [], matches_at

        bwd: list[dict[int, float]] = [{} for _ in range(lw + 1)]
        bwd_lw = bwd[lw]
        for s_u in fwd[lw]:
            t_end = tmat[s_u][_IDX_END]
            if t_end > 0.0:
                bwd_lw[s_u] = t_end

        for pos in range(lw - 1, -1, -1):
            m_list = matches_at[pos]
            if not m_list or not fwd[pos]:
                continue
            bwd_pos = bwd[pos]
            for s_u in fwd[pos]:
                row_u = tmat[s_u]
                acc = 0.0
                for s_v, ci, end_pos, _chunk in m_list:
                    b_v = bwd[end_pos].get(s_v, 0.0)
                    if b_v <= 0.0:
                        continue
                    t_p = row_u[s_v]
                    if t_p > 0.0:
                        acc += t_p * emat[s_v][ci] * b_v
                if acc > 0.0:
                    bwd_pos[s_u] = acc

        return p_word, fwd, bwd, matches_at

    def fit(self, words: Sequence[str]) -> "TenStateSlotFSA":
        """Fit transition, emission, fallback unigram, and mixture weights strictly on training words."""
        self._init_uniform()
        word_counts = Counter(w for w in words if w)
        total_toks = sum(word_counts.values())
        if total_toks == 0:
            raise ValueError("Cannot fit TenStateSlotFSA on empty word sequence")

        char_cnt: Counter[str] = Counter()
        total_events = 0
        for w, cnt in word_counts.items():
            for ch in w:
                char_cnt[ch] += cnt
            char_cnt[EOS_SYM] += cnt
            total_events += cnt * (len(w) + 1)
        self.n_train_events = total_events
        v_size = len(char_cnt) + 1
        denom = total_events + self.alpha * v_size
        self.uni_prob = {ch: (c + self.alpha) / denom for ch, c in char_cnt.items()}
        self.uni_unk_prob = self.alpha / denom

        parseable: list[tuple[str, int, list[list[tuple[int, int, int, str]]]]] = []
        n_cov = 0
        for w, cnt in word_counts.items():
            m_at = self._precompute_matches(w)
            p_w, _, _, _ = self._forward_backward_word(w, matches_at=m_at)
            if p_w > 0.0:
                parseable.append((w, cnt, m_at))
                n_cov += cnt

        self.train_coverage_frac = n_cov / total_toks
        self.pi_cov = (n_cov + 0.5) / (total_toks + 1.0)

        n_st = self.n_states
        for _it in range(self.em_iters):
            t_counts = [[0.0] * n_st for _ in range(n_st)]
            e_counts: dict[int, list[float]] = {
                s_i: [0.0] * len(chunks) for s_i, chunks in self.emit_vocab.items()
            }
            tmat = self.trans_mat
            emat = self.emit_mat

            for w, cnt, m_at in parseable:
                p_w, fwd, bwd, _ = self._forward_backward_word(w, matches_at=m_at)
                if p_w <= 0.0:
                    continue
                scale = cnt / p_w
                lw = len(w)
                for pos in range(lw):
                    cur_states = fwd[pos]
                    if not cur_states:
                        continue
                    cur_items = list(cur_states.items())
                    for s_v, ci, end_pos, _chunk in m_at[pos]:
                        b_v = bwd[end_pos].get(s_v, 0.0)
                        if b_v <= 0.0:
                            continue
                        ep_bv = scale * emat[s_v][ci] * b_v
                        e_row = e_counts[s_v]
                        for s_u, f_u in cur_items:
                            t_p = tmat[s_u][s_v]
                            if t_p > 0.0:
                                post = f_u * t_p * ep_bv
                                t_counts[s_u][s_v] += post
                                e_row[ci] += post
                for s_u, f_u in fwd[lw].items():
                    t_end = tmat[s_u][_IDX_END]
                    if t_end > 0.0:
                        t_counts[s_u][_IDX_END] += scale * f_u * t_end

            for u, vs in self.allowed_next.items():
                if not vs:
                    continue
                row_u = t_counts[u]
                tot_u = sum(row_u[v] for v in vs) + self.alpha * len(vs)
                for v in vs:
                    self.trans_prob[(u, v)] = (row_u[v] + self.alpha) / tot_u

            for s_i, chunks in self.emit_vocab.items():
                erow = e_counts[s_i]
                tot_s = sum(erow) + self.alpha * len(chunks)
                for ci, c in enumerate(chunks):
                    self.emit_prob[(s_i, c)] = (erow[ci] + self.alpha) / tot_s

            self._sync_dense_tables()

            total_t_mass = max(1e-12, sum(sum(row) for row in t_counts))
            self.expected_arc_counts = {
                (SLOT_FSA_STATES[u], SLOT_FSA_STATES[v]): float(t_counts[u][v])
                for u, vs in self.allowed_next.items()
                for v in vs
                if t_counts[u][v] > 0.0
            }
            self.active_arcs = {
                k for k, val in self.expected_arc_counts.items() if val / total_t_mass >= 0.001
            }

        return self

    def prob_unigram_fallback(self, word: str) -> float:
        p = 1.0
        for ch in word:
            p *= self.uni_prob.get(ch, self.uni_unk_prob)
        p *= self.uni_prob.get(EOS_SYM, self.uni_unk_prob)
        return max(p, 1e-300)

    def prob_fsa_only(self, word: str) -> float:
        p_w, _, _, _ = self._forward_backward_word(word)
        return float(p_w)

    def prob_word(self, word: str) -> float:
        """Proper normalized mixture probability P_mix(w) > 0 for every string w."""
        p_fsa = self.prob_fsa_only(word)
        p_uni = self.prob_unigram_fallback(word)
        return max(self.pi_cov * p_fsa + (1.0 - self.pi_cov) * p_uni, 1e-300)

    def log2_prob_word(self, word: str) -> float:
        return math.log2(self.prob_word(word))

    def dialect_arc_weights(self, words: Sequence[str] | None = None) -> dict[str, Any]:
        """Compute expected arc transition shares (including V_E->CODA_DY, ONSET->V_E, V_OA->BRIDGE)."""
        if words is None:
            arc_counts = dict(self.expected_arc_counts)
        else:
            arc_counts_raw: dict[tuple[str, str], float] = defaultdict(float)
            word_counts = Counter(w for w in words if w)
            for w, cnt in word_counts.items():
                p_w, fwd, bwd, matches_at = self._forward_backward_word(w)
                if p_w <= 0.0:
                    continue
                scale = cnt / p_w
                lw = len(w)
                for pos in range(lw):
                    cur_states = fwd[pos]
                    if not cur_states:
                        continue
                    for s_v, ci, end_pos, chunk in matches_at[pos]:
                        b_v = bwd[end_pos].get(s_v, 0.0)
                        if b_v <= 0.0:
                            continue
                        e_p = self.emit_mat[s_v][ci]
                        for s_u, f_u in cur_states.items():
                            t_p = self.trans_mat[s_u][s_v]
                            if t_p > 0.0:
                                arc_counts_raw[(SLOT_FSA_STATES[s_u], SLOT_FSA_STATES[s_v])] += (
                                    scale * f_u * t_p * e_p * b_v
                                )
                for s_u, f_u in fwd[lw].items():
                    t_end = self.trans_prob.get((s_u, _IDX_END), 0.0)
                    if t_end > 0.0:
                        arc_counts_raw[(SLOT_FSA_STATES[s_u], "END")] += scale * f_u * t_end
            arc_counts = dict(arc_counts_raw)

        total_arcs = max(1e-12, sum(arc_counts.values()))
        shares = {f"{u}->{v}": 100.0 * val / total_arcs for (u, v), val in arc_counts.items()}
        active = {f"{u}->{v}" for (u, v), val in arc_counts.items() if val / total_arcs >= 0.001}
        return {
            "total_expected_transitions": float(total_arcs),
            "n_active_arcs": len(active),
            "active_arcs": sorted(active),
            "ve_to_coda_dy_pct": float(shares.get("V_E->CODA_DY", 0.0)),
            "onset_to_ve_pct": float(shares.get("ONSET->V_E", 0.0)),
            "voa_to_bridge_pct": float(shares.get("V_OA->BRIDGE", 0.0)),
            "top_arcs_pct": sorted(shares.items(), key=lambda kv: kv[1], reverse=True)[:12],
        }

    def count_free_parameters(self) -> int:
        """Count exact free continuous parameters across transitions, emissions, mixture & fallback."""
        k_trans = sum(max(0, len(vs) - 1) for vs in self.allowed_next.values() if vs)
        k_emit = sum(max(0, len(chunks) - 1) for chunks in self.emit_vocab.values())
        k_uni = len(self.uni_prob)  # includes UNK escape
        return int(k_trans + k_emit + 1 + k_uni)

    def model_cost_bits(self) -> float:
        """Two-part Rissanen/BIC model description length in bits."""
        k_eff = self.count_free_parameters()
        n_ev = max(2, self.n_train_events)
        n_arcs = sum(len(vs) for vs in self.allowed_next.values())
        struct_bits = n_arcs * math.log2(self.n_states * self.n_states)
        return float(0.5 * k_eff * math.log2(n_ev) + struct_bits)

    def evaluate_words(self, words: Sequence[str]) -> dict[str, Any]:
        """Evaluate OOS coverage (secondary), proper bpc, PPL, bits/token, and Total MDL."""
        n_tok = 0
        n_cov = 0
        n_word_chars = 0
        n_events = 0
        total_nll_bits = 0.0
        cache: dict[str, tuple[float, bool]] = {}

        for w in words:
            if not w:
                continue
            cached = cache.get(w)
            if cached is None:
                p_fsa = self.prob_fsa_only(w)
                p_uni = self.prob_unigram_fallback(w)
                p_mix = max(self.pi_cov * p_fsa + (1.0 - self.pi_cov) * p_uni, 1e-300)
                cached = (-math.log2(p_mix), p_fsa > 0.0)
                cache[w] = cached
            nll, is_cov = cached
            total_nll_bits += nll
            n_tok += 1
            if is_cov:
                n_cov += 1
            n_word_chars += len(w)
            n_events += len(w) + 1

        if n_tok == 0:
            raise ValueError("Cannot evaluate TenStateSlotFSA on zero words")

        bpc_eos = total_nll_bits / n_events
        bpc_word = total_nll_bits / n_word_chars
        bits_per_tok = total_nll_bits / n_tok
        assert abs(bits_per_tok - bpc_eos * (n_events / n_tok)) < 1e-9

        m_cost = self.model_cost_bits()
        tot_mdl = total_nll_bits + m_cost
        return {
            "n_tokens": n_tok,
            "n_word_chars": n_word_chars,
            "n_events_with_eos": n_events,
            "raw_coverage_pct": float(100.0 * n_cov / n_tok),
            "data_nll_bits": float(total_nll_bits),
            "bpc_with_eos": float(bpc_eos),
            "bpc_word_chars": float(bpc_word),
            "ppl_with_eos": float(2.0 ** bpc_eos),
            "bits_per_token": float(bits_per_tok),
            "k_eff_params": self.count_free_parameters(),
            "model_cost_bits": float(m_cost),
            "total_mdl_bits": float(tot_mdl),
            "total_mdl_bpc": float(tot_mdl / n_events),
        }


# ---------------------------------------------------------------------------
# 6. Alphabet-Agnostic Complexity-Matched 10-State Learned FSA (Batch NumPy EM)
# ---------------------------------------------------------------------------
class LearnedTenStateFSA:
    """Alphabet-agnostic 10-state discrete character FSA (START + 8 emitting states + END).

    Trained strictly on held-in training folds via vectorized batch Baum-Welch EM in NumPy.
    Enables strictly matched apples-to-apples MDL and Bits/Page comparisons across:
      Voynich ZL3b-n, Voynich v101, Within-Word Shuffled Voynich, S3 Naibbe, S4 Cardan, S5 Latin.
    """

    def __init__(
        self,
        n_emit_states: int = 8,
        em_iters: int = 20,
        alpha: float = 0.5,
        seed: int = 42,
    ) -> None:
        self.n_emit_states = n_emit_states  # + START + END = 10 total states
        self.n_total_states = n_emit_states + 2
        self.em_iters = em_iters
        self.alpha = alpha
        self.seed = seed

        self.g2i: dict[str, int] = {}
        self.unk_idx: int = 0
        self.vocab_size: int = 1
        self.n_train_events: int = 0

        # Parameters:
        # pi: (S,) START -> state s
        # A:  (S, S) state s -> state s'
        # end_p: (S,) state s -> END  (for each s: sum(A[s,:]) + end_p[s] == 1.0)
        # B:  (S, V) emission prob P(glyph | state s)
        self.pi: np.ndarray = np.ones(n_emit_states) / n_emit_states
        self.A: np.ndarray = np.ones((n_emit_states, n_emit_states)) / (n_emit_states + 1)
        self.end_p: np.ndarray = np.ones(n_emit_states) / (n_emit_states + 1)
        self.B: np.ndarray = np.ones((n_emit_states, 1))

    def fit(self, words_glyphs: Sequence[tuple[str, ...]]) -> "LearnedTenStateFSA":
        counts = Counter(gw for gw in words_glyphs if gw)
        if not counts:
            raise ValueError("Cannot fit LearnedTenStateFSA on empty corpus")

        glyph_set = sorted({g for gw in counts for g in gw})
        self.g2i = {g: i for i, g in enumerate(glyph_set)}
        self.unk_idx = len(glyph_set)
        self.vocab_size = self.unk_idx + 1  # +1 UNK bucket
        self.n_train_events = sum((len(gw) + 1) * c for gw, c in counts.items())

        # Group unique word types by length for batched NumPy forward-backward
        by_len: dict[int, tuple[np.ndarray, np.ndarray]] = {}
        tmp_w: dict[int, list[list[int]]] = defaultdict(list)
        tmp_c: dict[int, list[float]] = defaultdict(list)
        for gw, cnt in counts.items():
            tmp_w[len(gw)].append([self.g2i[g] for g in gw])
            tmp_c[len(gw)].append(float(cnt))
        for lw in sorted(tmp_w):
            by_len[lw] = (np.array(tmp_w[lw], dtype=np.int32), np.array(tmp_c[lw], dtype=np.float64))

        S = self.n_emit_states
        V = self.vocab_size
        rng = np.random.default_rng(self.seed + 707)

        # Deterministic positional + Dirichlet initialization (breaks symmetry cleanly)
        pi = rng.dirichlet(np.full(S, 2.0))
        A_raw = np.zeros((S, S + 1), dtype=np.float64)
        for s in range(S):
            # Mild left-to-right positional bias plus full flexibility
            base = np.full(S + 1, 0.5)
            if s + 1 < S:
                base[s + 1] += 2.0
            base[s] += 0.8
            base[S] += 1.5 if s >= S - 2 else 0.3
            A_raw[s] = rng.dirichlet(base)
        A = A_raw[:, :S]
        end_p = A_raw[:, S]
        B = rng.dirichlet(np.full(V, 1.5), size=S)

        for _it in range(self.em_iters):
            acc_pi = np.zeros(S, dtype=np.float64)
            acc_A = np.zeros((S, S), dtype=np.float64)
            acc_end = np.zeros(S, dtype=np.float64)
            acc_B = np.zeros((S, V), dtype=np.float64)

            for lw, (w_arr, c_arr) in by_len.items():
                M = w_arr.shape[0]
                # alpha_f: (M, lw, S), scales: (M, lw)
                alpha_f = np.empty((M, lw, S), dtype=np.float64)
                scales = np.empty((M, lw), dtype=np.float64)

                # t = 0
                emit_0 = B[:, w_arr[:, 0]].T  # (M, S)
                a0 = pi[None, :] * emit_0
                sc0 = np.maximum(a0.sum(axis=1), 1e-300)
                alpha_f[:, 0, :] = a0 / sc0[:, None]
                scales[:, 0] = sc0

                for t in range(1, lw):
                    emit_t = B[:, w_arr[:, t]].T  # (M, S)
                    at = (alpha_f[:, t - 1, :] @ A) * emit_t
                    sct = np.maximum(at.sum(axis=1), 1e-300)
                    alpha_f[:, t, :] = at / sct[:, None]
                    scales[:, t] = sct

                # Final absorbing END transition scaling
                p_end = alpha_f[:, lw - 1, :] * end_p[None, :]  # (M, S)
                z_end = np.maximum(p_end.sum(axis=1), 1e-300)

                # Backward beta_b: (M, lw, S)
                beta_b = np.empty((M, lw, S), dtype=np.float64)
                beta_b[:, lw - 1, :] = end_p[None, :] / z_end[:, None]
                for t in range(lw - 2, -1, -1):
                    emit_nxt = B[:, w_arr[:, t + 1]].T  # (M, S)
                    bt = (emit_nxt * beta_b[:, t + 1, :]) @ A.T
                    beta_b[:, t, :] = bt / scales[:, t + 1][:, None]

                # Posterior state occupancy gamma: (M, lw, S)
                gamma = alpha_f * beta_b
                # Normalize each step strictly for numerical safety
                g_sum = np.maximum(gamma.sum(axis=2, keepdims=True), 1e-300)
                gamma /= g_sum

                weighted_gamma = gamma * c_arr[:, None, None]
                acc_pi += weighted_gamma[:, 0, :].sum(axis=0)
                acc_end += weighted_gamma[:, lw - 1, :].sum(axis=0)

                # Accumulate emissions via fast vectorized bincount (replaces slow unbuffered np.add.at)
                flat_sym = w_arr.ravel()
                flat_wg = weighted_gamma.reshape(-1, S)
                for s_i in range(S):
                    acc_B[s_i] += np.bincount(flat_sym, weights=flat_wg[:, s_i], minlength=V)

                # Accumulate transitions xi_sum = sum_{m,t} c_m * alpha[m,t,i] * A[i,j] * B[j,w_{t+1}] * beta[m,t+1,j] / scale[m,t+1]
                for t in range(lw - 1):
                    emit_nxt = B[:, w_arr[:, t + 1]].T  # (M, S)
                    right = (emit_nxt * beta_b[:, t + 1, :]) / scales[:, t + 1][:, None]  # (M, S)
                    left = alpha_f[:, t, :] * c_arr[:, None]  # (M, S)
                    acc_A += (left.T @ right) * A

            # Smoothed M-step (ensures exact row normalization and strictly positive probabilities)
            pi = (acc_pi + self.alpha) / (acc_pi.sum() + self.alpha * S)
            trans_denom = acc_A.sum(axis=1) + acc_end + self.alpha * (S + 1)
            A = (acc_A + self.alpha) / trans_denom[:, None]
            end_p = (acc_end + self.alpha) / trans_denom
            B = (acc_B + self.alpha) / (acc_B.sum(axis=1, keepdims=True) + self.alpha * V)

        self.pi = pi
        self.A = A
        self.end_p = end_p
        self.B = B
        return self

    def log2_prob_word(self, gw: tuple[str, ...]) -> float:
        """Exact Forward log2 P(gw) in bits."""
        if not gw:
            return -100.0
        idxs = [self.g2i.get(g, self.unk_idx) for g in gw]
        a = self.pi * self.B[:, idxs[0]]
        sc = float(a.sum())
        if sc <= 1e-300:
            return -1000.0
        log2_p = math.log2(sc)
        a = a / sc
        for idx in idxs[1:]:
            a = (a @ self.A) * self.B[:, idx]
            sc = float(a.sum())
            if sc <= 1e-300:
                return -1000.0
            log2_p += math.log2(sc)
            a = a / sc
        p_end = float(np.dot(a, self.end_p))
        if p_end <= 1e-300:
            return -1000.0
        return float(log2_p + math.log2(p_end))

    def count_free_parameters(self) -> int:
        S = self.n_emit_states
        V = self.vocab_size
        # (S - 1) start transitions + S * S state/end transitions + S * (V - 1) emissions
        return int((S - 1) + S * S + S * (V - 1))

    def model_cost_bits(self) -> float:
        k_eff = self.count_free_parameters()
        n_ev = max(2, self.n_train_events)
        struct_bits = self.n_emit_states * (self.n_emit_states + 1) * math.log2(self.n_total_states)
        return float(0.5 * k_eff * math.log2(n_ev) + struct_bits)

    def evaluate_words(self, words_glyphs: Sequence[tuple[str, ...]]) -> dict[str, Any]:
        """Evaluate OOS NLL (bits), bpc, PPL, bits/token, and Total MDL on held-out words."""
        n_tok = 0
        n_word_chars = 0
        n_events = 0
        total_nll_bits = 0.0
        cache: dict[tuple[str, ...], float] = {}
        for gw in words_glyphs:
            if not gw:
                continue
            nll = cache.get(gw)
            if nll is None:
                nll = -self.log2_prob_word(gw)
                cache[gw] = nll
            total_nll_bits += nll
            n_tok += 1
            n_word_chars += len(gw)
            n_events += len(gw) + 1

        if n_tok == 0:
            raise ValueError("Cannot evaluate LearnedTenStateFSA on zero words")

        bpc_eos = total_nll_bits / n_events
        bpc_word = total_nll_bits / n_word_chars
        bits_per_tok = total_nll_bits / n_tok
        assert abs(bits_per_tok - bpc_eos * (n_events / n_tok)) < 1e-9

        m_cost = self.model_cost_bits()
        tot_mdl = total_nll_bits + m_cost
        return {
            "n_tokens": n_tok,
            "n_word_chars": n_word_chars,
            "n_events_with_eos": n_events,
            "data_nll_bits": float(total_nll_bits),
            "bpc_with_eos": float(bpc_eos),
            "bpc_word_chars": float(bpc_word),
            "ppl_with_eos": float(2.0 ** bpc_eos),
            "bits_per_token": float(bits_per_tok),
            "k_eff_params": self.count_free_parameters(),
            "model_cost_bits": float(m_cost),
            "total_mdl_bits": float(tot_mdl),
            "total_mdl_bpc": float(tot_mdl / n_events),
        }


__all__ = [
    "REPO_ROOT",
    "CANONICAL_ZL_PATH",
    "CANONICAL_V101_PATH",
    "BOS_SYM",
    "EOS_SYM",
    "UNK_SYM",
    "SLOT_FSA_STATES",
    "SLOT_FSA_ALLOWED_ARCS",
    "SLOT_FSA_EMISSIONS",
    "tokenize_glyphs",
    "sha256_file",
    "mean_sd",
    "shuffle_chars_within_words",
    "group_tokens_to_line_records",
    "extract_clean_running_lines",
    "slice_exact_n_lines",
    "sample_matched_whole_lines",
    "sample_contiguous_folio_block",
    "make_folio_folds",
    "assign_pseudo_folios",
    "diag_right_context_glyphs",
    "diag_edge_shift_glyphs",
    "diag_u_shape_entropy_lines",
    "diag_one_edit_glyphs",
    "GlyphKneserNeyLM",
    "diag_5g_kn_glyphs",
    "TenStateSlotFSA",
    "LearnedTenStateFSA",
    "load_canonical",
    "load_canonical_polars",
]
