"""Disjoint historical language models, aligned ground-truth cipher controls,
and homogeneous Voynich unit loaders for Experiment E4 (Tracks E4.3 & E4.4).

Strict Zero-Leakage Guarantee:
  - Latin LM & lexicon: Celsus De Medicina Book V (17,682 tokens) — completely separate
    author/work from Pliny NH XX (13,367 tokens) used for S1, S2, S3_pliny, S3_key_switched.
  - 14th-c. Italian LM & lexicon: Il libro della cucina tokens[6500:] (4,246 tokens) —
    strictly disjoint from head tokens[:6000] used for S3_it14 (with >= 500-token buffer;
    N=6,000 Naibbe consumes ~2,420 tokens, leaving >= 4,000-token buffer).
  - Optional 3rd LM (ENHG Kuchemaistrey 1490): double-keyed DTAE, never used as positive
    control source text.
  - Every cipher wrapper verifies exact token-identical ciphertext parity with
    experiments/e1_calibration/schemes.py (S1, S2, S3) in unit tests.
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
import random
import re
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from experiments.e1_calibration.control_texts import (
    load_control_corpus,
    normalize_historical_word,
    sha256_file,
    wrap_tokens_into_lines,
)
from experiments.e1_calibration.schemes import (
    MEDIEVAL_ALPHABET_23,
    NAIBBE_CARD_WEIGHTS_52,
    NAIBBE_RESPACING_NUMERATOR,
    NAIBBE_SPACE_REMOVAL_RATE,
    OFFICIAL_NAIBBE_CSV,
    _HOMOPHONE_COUNTS,
    _VERBOSE_CHUNKS_POOL,
    _normalize_medieval_23,
    generate_s4_cardan_slot_table,
    load_official_naibbe_map,
)
from experiments.e2_5_hardening.s6_generator import generate_s6_markov_affix_drift
from experiments.e2_decisive_controls.common import (
    CANONICAL_V101_PATH,
    CANONICAL_ZL_PATH,
    extract_clean_running_lines,
    load_canonical,
    slice_exact_n_lines,
)
from experiments.e4_cryptanalysis import (
    IT14_HEAD_END,
    IT14_TAIL_START,
    MANIFEST_PATH,
    REPO_ROOT,
    RZ_TABLE_PATH,
    SLOANE_MS3188_PATH,
)

ALPHA_23: str = MEDIEVAL_ALPHABET_23
CHAR2IDX: dict[str, int] = {ch: i for i, ch in enumerate(ALPHA_23)}
IDX2CHAR: tuple[str, ...] = tuple(ALPHA_23)
BOS_IDX = 23
EOS_IDX = 24


def normalize_23(word: str) -> str:
    """Fold accents and apply Greshko's exact 23-letter Latin/Romance normalization (w->uu, j->i, k->c)."""
    w = normalize_historical_word(word)
    return _normalize_medieval_23(w)


class FastCharKneserNey:
    """Fast interpolated Kneser-Ney character n-gram LM (supports word-bounded and continuous streams)."""

    def __init__(self, order: int = 4, discount: float = 0.75) -> None:
        self.order = order
        self.discount = discount
        self.counts: list[dict[str, Counter[str]]] = [defaultdict(Counter) for _ in range(order + 1)]
        self.totals: list[dict[str, int]] = [defaultdict(int) for _ in range(order + 1)]
        self.cont: Counter[str] = Counter()
        self.total_bi: int = 1
        self.alpha_size: int = 23
        self._cache: dict[tuple[str, str], float] = {}

    def fit_words(self, words: Sequence[str]) -> FastCharKneserNey:
        bi_types: set[tuple[str, str]] = set()
        chars: set[str] = set()
        pad = "^" * (self.order - 1)
        for w in words:
            if not w:
                continue
            seq = pad + w + "$"
            chars.update(w)
            for i in range(self.order - 1, len(seq)):
                ch = seq[i]
                bi_types.add((seq[i - 1], ch))
                for n in range(1, self.order + 1):
                    ctx = seq[i - n + 1 : i] if n > 1 else ""
                    self.counts[n][ctx][ch] += 1
                    self.totals[n][ctx] += 1
        for _, ch in bi_types:
            self.cont[ch] += 1
        self.total_bi = max(1, len(bi_types))
        self.alpha_size = max(1, len(chars | {"$"}))
        self._cache.clear()
        return self

    def fit_stream(self, text: str) -> FastCharKneserNey:
        bi_types: set[tuple[str, str]] = set()
        seq = ("^" * (self.order - 1)) + text
        chars = set(text)
        for i in range(self.order - 1, len(seq)):
            ch = seq[i]
            bi_types.add((seq[i - 1], ch))
            for n in range(1, self.order + 1):
                ctx = seq[i - n + 1 : i] if n > 1 else ""
                self.counts[n][ctx][ch] += 1
                self.totals[n][ctx] += 1
        for _, ch in bi_types:
            self.cont[ch] += 1
        self.total_bi = max(1, len(bi_types))
        self.alpha_size = max(1, len(chars))
        self._cache.clear()
        return self

    def log2_prob(self, ctx: str, ch: str) -> float:
        key = (ctx, ch)
        cached = self._cache.get(key)
        if cached is not None:
            return cached
        p = (self.cont.get(ch, 0) + 0.1) / (self.total_bi + 0.1 * self.alpha_size)
        for n in range(2, self.order + 1):
            sub = ctx[-(n - 1) :]
            tot = self.totals[n].get(sub, 0)
            if tot == 0:
                continue
            row = self.counts[n][sub]
            c = row.get(ch, 0)
            lam = (self.discount * len(row)) / tot
            p = max(c - self.discount, 0.0) / tot + lam * p
        lp = math.log2(max(p, 1e-12))
        if len(self._cache) < 250_000:
            self._cache[key] = lp
        return lp

    def bpc_words(self, words: Sequence[str]) -> float:
        """Cross-entropy in bits per predicted character (including EOS '$') across words."""
        pad = "^" * (self.order - 1)
        tot_lp = 0.0
        tot_n = 0
        for w in words:
            if not w:
                continue
            seq = pad + w + "$"
            for i in range(self.order - 1, len(seq)):
                tot_lp += self.log2_prob(seq[i - self.order + 1 : i], seq[i])
                tot_n += 1
        return float(-tot_lp / max(1, tot_n))

    def bpc_stream(self, text: str) -> float:
        """Cross-entropy in bits per character across a continuous space-less stream."""
        if not text:
            return float("nan")
        seq = ("^" * (self.order - 1)) + text
        tot_lp = 0.0
        for i in range(self.order - 1, len(seq)):
            tot_lp += self.log2_prob(seq[i - self.order + 1 : i], seq[i])
        return float(-tot_lp / len(text))

    def bpc_stream_from_chunks(self, chunks: Sequence[str]) -> float:
        return self.bpc_stream("".join(chunks))

    def bpc_lines_stream(self, lines: Sequence[str]) -> float:
        """Average bits per character over space-less decoded lines (resets context at line start)."""
        pad = "^" * (self.order - 1)
        tot_lp = 0.0
        tot_n = 0
        for ln in lines:
            if not ln:
                continue
            seq = pad + ln
            for i in range(self.order - 1, len(seq)):
                tot_lp += self.log2_prob(seq[i - self.order + 1 : i], seq[i])
                tot_n += 1
        return float(-tot_lp / max(1, tot_n))


@dataclass
class DisjointTextLM:
    """Disjoint historical reference LM (23-letter normalized) for solver_v3 optimization & evaluation."""

    name: str
    language: str
    source_sha256: str
    token_range_note: str
    n_tokens: int
    n_chars: int
    pi_23: np.ndarray              # shape (23,) smoothed unigram probs
    log_T_word: np.ndarray         # shape (25, 25) natural-log bigram probs (with BOS=23, EOS=24)
    log_T_stream: np.ndarray       # shape (23, 23) natural-log space-less bigram probs
    T_word: np.ndarray             # shape (25, 25) probs
    T_stream: np.ndarray           # shape (23, 23) probs
    kn4_word: FastCharKneserNey
    kn4_stream: FastCharKneserNey
    kn5_stream: FastCharKneserNey
    lex_all: frozenset[str]
    lex_ge4: frozenset[str]
    word_logp: dict[str, float]
    max_word_len: int
    oov_char_logp: float

    def viterbi_segment(self, stream: str) -> list[str]:
        """Exact Viterbi DP unigram word segmentation of a space-less character stream."""
        n = len(stream)
        if n == 0:
            return []
        dp = np.full(n + 1, -1e18, dtype=np.float64)
        bt = np.zeros(n + 1, dtype=np.int32)
        dp[0] = 0.0
        wlp = self.word_logp
        max_l = min(self.max_word_len, 18)
        oov_p = self.oov_char_logp
        for i in range(n):
            base = dp[i]
            # Single-character OOV fallback (penalized so real multi-char words are preferred,
            # while genuine garbage breaks into 1-char OOVs instead of fake long hits)
            c_oov = base + oov_p
            if c_oov > dp[i + 1]:
                dp[i + 1] = c_oov
                bt[i + 1] = i
            lim = min(n, i + max_l)
            for j in range(i + 1, lim + 1):
                sub = stream[i:j]
                lp = wlp.get(sub)
                if lp is not None:
                    cand = base + lp
                    if cand > dp[j]:
                        dp[j] = cand
                        bt[j] = i
        words: list[str] = []
        cur = n
        while cur > 0:
            prev = int(bt[cur])
            words.append(stream[prev:cur])
            cur = prev
        words.reverse()
        return words


def build_disjoint_lm(
    raw_tokens: Sequence[str],
    *,
    name: str,
    language: str,
    source_sha256: str,
    token_range_note: str,
) -> DisjointTextLM:
    norm_words = [w for raw in raw_tokens if (w := normalize_23(raw))]
    stream = "".join(norm_words)

    uni = np.full(23, 0.5, dtype=np.float64)
    for ch in stream:
        uni[CHAR2IDX[ch]] += 1.0
    pi_23 = uni / uni.sum()

    # Word-bounded bigram matrix (25 x 25)
    cw = np.full((25, 25), 0.25, dtype=np.float64)
    cw[:, BOS_IDX] = 1e-6
    cw[EOS_IDX, :] = 1e-6
    for w in norm_words:
        prev = BOS_IDX
        for ch in w:
            ci = CHAR2IDX[ch]
            cw[prev, ci] += 1.0
            prev = ci
        cw[prev, EOS_IDX] += 1.0
    T_word = cw / cw.sum(axis=1, keepdims=True)
    log_T_word = np.log(np.maximum(T_word, 1e-12))

    # Continuous space-less bigram matrix (23 x 23)
    cs = np.full((23, 23), 0.25, dtype=np.float64)
    if len(stream) >= 2:
        arr = np.fromiter((CHAR2IDX[c] for c in stream), dtype=np.int32, count=len(stream))
        np.add.at(cs, (arr[:-1], arr[1:]), 1.0)
    T_stream = cs / cs.sum(axis=1, keepdims=True)
    log_T_stream = np.log(np.maximum(T_stream, 1e-12))

    kn4_w = FastCharKneserNey(order=4, discount=0.75).fit_words(norm_words)
    kn4_s = FastCharKneserNey(order=4, discount=0.75).fit_stream(stream)
    kn5_s = FastCharKneserNey(order=5, discount=0.75).fit_stream(stream)

    w_counts = Counter(norm_words)
    tot_w = float(sum(w_counts.values()))
    # Restrict Viterbi dictionary to words of len >= 2 (plus top frequent 1-letter words like a, e, o, i)
    top1 = {w for w, c in w_counts.items() if len(w) == 1 and c >= 10}
    lex_all = frozenset(w for w in w_counts if len(w) >= 2 or w in top1)
    lex_ge4 = frozenset(w for w in w_counts if len(w) >= 4)
    word_logp = {w: math.log(w_counts[w] / (tot_w + 50.0)) for w in lex_all}
    oov_char_logp = math.log(1.0 / (tot_w * 4.0)) - 2.0  # strong penalty so real dict words win, fake 1-chars stay OOV

    return DisjointTextLM(
        name=name,
        language=language,
        source_sha256=source_sha256,
        token_range_note=token_range_note,
        n_tokens=len(norm_words),
        n_chars=len(stream),
        pi_23=pi_23,
        log_T_word=log_T_word,
        log_T_stream=log_T_stream,
        T_word=T_word,
        T_stream=T_stream,
        kn4_word=kn4_w,
        kn4_stream=kn4_s,
        kn5_stream=kn5_s,
        lex_all=lex_all,
        lex_ge4=lex_ge4,
        word_logp=word_logp,
        max_word_len=max((len(w) for w in lex_all), default=12),
        oov_char_logp=oov_char_logp,
    )


_LM_CACHE: dict[str, DisjointTextLM] = {}


def load_all_disjoint_lms(*, include_optional_third: bool = True) -> dict[str, DisjointTextLM]:
    """Load strictly disjoint Latin (Celsus V), 14c Italian tail, and optional ENHG 1490 LMs."""
    out: dict[str, DisjointTextLM] = {}
    if "latin_celsus_v" not in _LM_CACHE:
        cel = load_control_corpus("latin_pharma_celsus_v")
        _LM_CACHE["latin_celsus_v"] = build_disjoint_lm(
            cel.tokens,
            name="latin_celsus_v",
            language="Latin",
            source_sha256=cel.sha256,
            token_range_note=f"Celsus De Medicina Book V full (0..{len(cel.tokens)-1}); strictly disjoint from Pliny NH XX",
        )
    out["latin_celsus_v"] = _LM_CACHE["latin_celsus_v"]

    if "it14_tail" not in _LM_CACHE:
        it14 = load_control_corpus("italian_recipes_sec14")
        tail = it14.tokens[IT14_TAIL_START:]
        assert len(tail) >= 3500
        _LM_CACHE["it14_tail"] = build_disjoint_lm(
            tail,
            name="it14_tail",
            language="Italian_14c",
            source_sha256=it14.sha256,
            token_range_note=f"italian_recipes_sec14.txt[{IT14_TAIL_START}..{len(it14.tokens)-1}]; strictly disjoint from head[0..{IT14_HEAD_END-1}]",
        )
    out["it14_tail"] = _LM_CACHE["it14_tail"]

    if include_optional_third and MANIFEST_PATH.exists():
        manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
        enhg = manifest.get("e4_sources", {}).get("optional_third_lm_german_enhg_1490", {})
        if enhg.get("status") == "downloaded":
            if "de_enhg_1490" not in _LM_CACHE:
                p = REPO_ROOT / enhg["target_path"]
                actual_sha = sha256_file(p)
                assert actual_sha == enhg["sha256"]
                toks = p.read_text(encoding="utf-8").split()
                _LM_CACHE["de_enhg_1490"] = build_disjoint_lm(
                    toks,
                    name="de_enhg_1490",
                    language="German_ENHG_1490",
                    source_sha256=actual_sha,
                    token_range_note=f"Kuchemaistrey 1490 DTAE double-keyed (0..{len(toks)-1}); never used as control plaintext",
                )
            out["de_enhg_1490"] = _LM_CACHE["de_enhg_1490"]
    return out


# ---------------------------------------------------------------------------
# Aligned Ground-Truth Cipher Controls (exact parity with schemes.py)
# ---------------------------------------------------------------------------
@dataclass
class LabeledCorpus:
    corpus_id: str
    ground_truth_has_language: bool | None
    language: str
    seed: int
    n_tokens: int
    lines: list[list[str]]
    gt_token_plaintexts: list[str] | None = None   # aligned 1:1 with flat cipher tokens
    gt_line_plaintexts: list[list[str]] | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def flat_tokens(self) -> list[str]:
        return [w for ln in self.lines for w in ln]


def _wrap_aligned(
    cipher_tokens: list[str],
    gt_tokens: list[str] | None,
    n_match: int,
    seed: int,
) -> tuple[list[list[str]], list[list[str]] | None]:
    c_exact = cipher_tokens[:n_match]
    lines = wrap_tokens_into_lines(c_exact, seed=seed + 10_000)
    if gt_tokens is None:
        return lines, None
    g_exact = gt_tokens[:n_match]
    g_lines: list[list[str]] = []
    idx = 0
    for ln in lines:
        g_lines.append(g_exact[idx : idx + len(ln)])
        idx += len(ln)
    return lines, g_lines


def generate_s1_labeled(plaintext_tokens: Sequence[str], *, n_match: int, seed: int) -> LabeledCorpus:
    rng = random.Random(seed)
    plain_a = list(ALPHA_23)
    cipher_a = list(ALPHA_23)
    rng.shuffle(cipher_a)
    enc = dict(zip(plain_a, cipher_a))
    dec = dict(zip(cipher_a, plain_a))
    encoded, plain_used = [], []
    for raw in plaintext_tokens:
        w = _normalize_medieval_23(raw)
        if not w:
            continue
        encoded.append("".join(enc[c] for c in w))
        plain_used.append(w)
        if len(encoded) == n_match:
            break
    lines, g_lines = _wrap_aligned(encoded, plain_used, n_match, seed)
    return LabeledCorpus(
        corpus_id="S1_monoalphabetic",
        ground_truth_has_language=True,
        language="Latin",
        seed=seed,
        n_tokens=n_match,
        lines=lines,
        gt_token_plaintexts=plain_used[:n_match],
        gt_line_plaintexts=g_lines,
        metadata={"true_dec_map": dec},
    )


def generate_s2_labeled(plaintext_tokens: Sequence[str], *, n_match: int, seed: int) -> LabeledCorpus:
    rng = random.Random(seed)
    pool = list(_VERBOSE_CHUNKS_POOL)
    rng.shuffle(pool)
    homophones: dict[str, list[str]] = {}
    dec_chunk: dict[str, str] = {}
    cur = 0
    for ch in ALPHA_23:
        k = _HOMOPHONE_COUNTS[ch]
        homophones[ch] = pool[cur : cur + k]
        for ck in homophones[ch]:
            dec_chunk[ck] = ch
        cur += k
    encoded, plain_used = [], []
    for raw in plaintext_tokens:
        w = _normalize_medieval_23(raw)
        if not w:
            continue
        encoded.append("".join(rng.choice(homophones[c]) for c in w))
        plain_used.append(w)
        if len(encoded) == n_match:
            break
    lines, g_lines = _wrap_aligned(encoded, plain_used, n_match, seed)
    return LabeledCorpus(
        corpus_id="S2_verbose_homophonic",
        ground_truth_has_language=True,
        language="Latin",
        seed=seed,
        n_tokens=n_match,
        lines=lines,
        gt_token_plaintexts=plain_used[:n_match],
        gt_line_plaintexts=g_lines,
        metadata={"true_chunk_dec": dec_chunk, "n_chunks": cur},
    )


def permute_naibbe_glyph_map(base_map: dict[str, str], perm_plain_to_slot: dict[str, str]) -> dict[str, str]:
    """Permute plaintext letters -> table-slot glyph labels identically across all 6 tables x 3 states."""
    out: dict[str, str] = {}
    for state in ("unigram", "prefix", "suffix"):
        for tbl in ("alpha", "beta1", "beta2", "beta3", "gamma1", "gamma2"):
            for ch in ALPHA_23:
                slot_ch = perm_plain_to_slot[ch]
                out[f"{state}_{tbl}_{ch}"] = base_map[f"{state}_{tbl}_{slot_ch}"]
    return out


def generate_s3_labeled(
    plaintext_tokens: Sequence[str],
    *,
    n_match: int,
    seed: int,
    language: str = "Latin",
    corpus_id: str = "S3_naibbe_2025_official",
    glyph_map_override: dict[str, str] | None = None,
    start_token_offset: int = 0,
) -> LabeledCorpus:
    rng = random.Random(seed)
    glyph_map = glyph_map_override if glyph_map_override is not None else load_official_naibbe_map(OFFICIAL_NAIBBE_CSV)
    assert glyph_map is not None
    unigram_glyphs = {g for k, g in glyph_map.items() if k.startswith("unigram_")}

    def _new_deck() -> list[str]:
        deck: list[str] = []
        for tname, cnt in NAIBBE_CARD_WEIGHTS_52.items():
            deck.extend([tname] * cnt)
        rng.shuffle(deck)
        return deck

    sub_tokens = plaintext_tokens[start_token_offset:]
    stream_chars = "".join(_normalize_medieval_23(w) for w in sub_tokens)

    ngrams: list[str] = []
    i = 0
    target_pre = int(n_match * 1.12) + 50
    while i < len(stream_chars) and len(ngrams) < target_pre:
        if i == len(stream_chars) - 1 or rng.random() < (NAIBBE_RESPACING_NUMERATOR / 36.0):
            ngrams.append(stream_chars[i])
            i += 1
        else:
            ngrams.append(stream_chars[i : i + 2])
            i += 2

    # Compute exact max source plaintext token index consumed (for Agent B zero-leakage check)
    chars_needed = sum(len(ng) for ng in ngrams)
    acc_c = 0
    max_tok_consumed = start_token_offset
    for off, raw in enumerate(sub_tokens):
        w = _normalize_medieval_23(raw)
        acc_c += len(w)
        max_tok_consumed = start_token_offset + off
        if acc_c >= chars_needed:
            break

    deck = _new_deck()
    d_idx = 0
    raw_ct: list[str] = []
    raw_pt: list[str] = []
    for tok in ngrams:
        if len(tok) == 1:
            if d_idx >= len(deck):
                deck, d_idx = _new_deck(), 0
            tbl = deck[d_idx]
            d_idx += 1
            raw_ct.append(glyph_map[f"unigram_{tbl}_{tok}"])
            raw_pt.append(tok)
        else:
            combined = ""
            for _ in range(64):
                if d_idx >= len(deck):
                    deck, d_idx = _new_deck(), 0
                tp = deck[d_idx]
                d_idx += 1
                if d_idx >= len(deck):
                    deck, d_idx = _new_deck(), 0
                ts = deck[d_idx]
                d_idx += 1
                combined = glyph_map[f"prefix_{tp}_{tok[0]}"] + glyph_map[f"suffix_{ts}_{tok[1]}"]
                if combined not in unigram_glyphs:
                    break
            raw_ct.append(combined)
            raw_pt.append(tok)

    spaced_ct = [raw_ct[0]]
    spaced_pt = [raw_pt[0]]
    for ct, pt in zip(raw_ct[1:], raw_pt[1:]):
        if rng.random() < NAIBBE_SPACE_REMOVAL_RATE:
            spaced_ct[-1] += ct
            spaced_pt[-1] += pt
        else:
            spaced_ct.append(ct)
            spaced_pt.append(pt)
        if len(spaced_ct) >= n_match + 20:
            break

    lines, g_lines = _wrap_aligned(spaced_ct, spaced_pt, n_match, seed)
    return LabeledCorpus(
        corpus_id=corpus_id,
        ground_truth_has_language=True,
        language=language,
        seed=seed,
        n_tokens=n_match,
        lines=lines,
        gt_token_plaintexts=spaced_pt[:n_match],
        gt_line_plaintexts=g_lines,
        metadata={
            "start_token_offset": start_token_offset,
            "max_token_index_consumed": max_tok_consumed,
            "tables_csv_sha256": sha256_file(OFFICIAL_NAIBBE_CSV),
            "is_permuted_key": glyph_map_override is not None,
        },
    )


def generate_s3_key_switched_labeled(
    plaintext_tokens: Sequence[str],
    *,
    n_match: int,
    seed: int,
    block_size: int = 1200,
) -> LabeledCorpus:
    """Encrypt contiguous plaintext with an independent random 23-letter Naibbe key every `block_size` tokens.

    At n_match=1200: 1 single bifolio key (random permutation of official Naibbe tables).
    At n_match=6000: 5 independent bifolio keys (testing pooled vs single-bifolio recovery!).
    """
    base_map = load_official_naibbe_map(OFFICIAL_NAIBBE_CSV)
    assert base_map is not None
    n_blocks = max(1, math.ceil(n_match / block_size))
    all_ct: list[str] = []
    all_pt: list[str] = []
    perms: list[dict[str, str]] = []
    tok_off = 0
    for bi in range(n_blocks):
        need = min(block_size, n_match - len(all_ct))
        krng = random.Random(seed * 100 + bi + 7)
        slots = list(ALPHA_23)
        krng.shuffle(slots)
        p_map = dict(zip(ALPHA_23, slots))
        perms.append(p_map)
        g_map = permute_naibbe_glyph_map(base_map, p_map)
        blk = generate_s3_labeled(
            plaintext_tokens,
            n_match=need,
            seed=seed * 10 + bi + 1,
            glyph_map_override=g_map,
            start_token_offset=tok_off,
        )
        all_ct.extend(blk.flat_tokens)
        assert blk.gt_token_plaintexts is not None
        all_pt.extend(blk.gt_token_plaintexts)
        tok_off = int(blk.metadata["max_token_index_consumed"]) + 10
    lines, g_lines = _wrap_aligned(all_ct, all_pt, n_match, seed)
    return LabeledCorpus(
        corpus_id="S3_key_switched_bifolio",
        ground_truth_has_language=True,
        language="Latin",
        seed=seed,
        n_tokens=n_match,
        lines=lines,
        gt_token_plaintexts=all_pt[:n_match],
        gt_line_plaintexts=g_lines,
        metadata={"n_keys": n_blocks, "block_size": block_size, "key_permutations": perms},
    )


def generate_s4_labeled(*, n_match: int, seed: int) -> LabeledCorpus:
    out = generate_s4_cardan_slot_table(n_match=n_match, seed=seed)
    return LabeledCorpus(
        corpus_id="S4_cardan_slot_table",
        ground_truth_has_language=False,
        language="NONE",
        seed=seed,
        n_tokens=out.n_tokens,
        lines=out.lines,
    )


def generate_s6_labeled(*, n_match: int, seed: int) -> LabeledCorpus:
    out = generate_s6_markov_affix_drift(n_match=n_match, seed=seed)
    return LabeledCorpus(
        corpus_id="S6_markov_affix_drift",
        ground_truth_has_language=False,
        language="NONE",
        seed=seed,
        n_tokens=out.n_tokens,
        lines=out.lines,
    )


def load_sloane_labeled(*, n_match: int, seed: int) -> LabeledCorpus:
    """Load Sloane MS 3188 (4,058 clean tokens total; NEVER loops/duplicates if n_match > available)."""
    raw_lines: list[list[str]] = []
    with SLOANE_MS3188_PATH.open("r", encoding="utf-8", errors="replace", newline="") as fh:
        reader = csv.reader(fh)
        _hdr = next(reader, None)
        for row in reader:
            ws = [re.sub(r"[^a-z]", "", c.strip().lower()) for c in row[2:]]
            ws = [w for w in ws if w]
            if ws:
                raw_lines.append(ws)
    flat = [w for ln in raw_lines for w in ln]
    avail = len(flat)
    if n_match >= avail:
        chosen = raw_lines
        actual_n = avail
        note = f"full_available_{avail}_of_requested_{n_match}"
    else:
        # Deterministic staggered contiguous start window per seed
        max_start = avail - n_match
        st = int(((seed - 42) * 317) % (max_start + 1)) if max_start > 0 else 0
        sub = flat[st : st + n_match]
        chosen = wrap_tokens_into_lines(sub, seed=seed + 20_000)
        actual_n = n_match
        note = f"contiguous_slice_{st}..{st + n_match - 1}"
    return LabeledCorpus(
        corpus_id="Sloane_MS3188",
        ground_truth_has_language=False,
        language="Enochian_glossolalia",
        seed=seed,
        n_tokens=actual_n,
        lines=chosen,
        metadata={"sha256": sha256_file(SLOANE_MS3188_PATH), "slice_note": note, "total_available": avail},
    )


# ---------------------------------------------------------------------------
# Homogeneous Voynich Target Units (ZL3b-n & v101)
# ---------------------------------------------------------------------------
TARGET_BIFOLIOS: tuple[tuple[str, str], ...] = (
    ("QT_B6", "Q20 Starred-B H3 (largest B bifolio, RZ=Bs/Bs+)"),
    ("QT_B1", "Q20 Starred-B H3 (RZ=B+/Bb)"),
    ("QM_B1", "Q13 Bio-B H2 (pure RZ=Bb+)"),
    ("QM_B2", "Q13 Bio-B H2 (RZ=B+/Bb+)"),
    ("QA_B1", "Q1 Herbal-A H1 (largest pure Q1-7 H1 A- bifolio)"),
    ("QG_B1", "Q7 Herbal-A H1 (pure RZ=A bifolio)"),
)


def load_voynich_target_units(alphabet: str = "ZL3b") -> dict[str, LabeledCorpus]:
    """Load isolated homogeneous single bifolios + pooled Currier B (6,000) & Currier A (6,000)."""
    canon_path = CANONICAL_ZL_PATH if alphabet == "ZL3b" else CANONICAL_V101_PATH
    canon = load_canonical(canon_path)
    src_sha = str(canon["source_sha256"])
    rz_map = {r["folio"]: r for r in csv.DictReader(RZ_TABLE_PATH.open("r", encoding="utf-8", newline=""))}

    # Index clean running lines by quire_bifolio_id
    by_bif: dict[str, list[list[str]]] = defaultdict(list)
    by_bif_pages: dict[str, set[str]] = defaultdict(set)
    line_map: dict[int, list[dict[str, Any]]] = {}
    order: list[int] = []
    for t in canon["tokens"]:
        if not t["is_running_text"] or t["has_illegible"] or not t["token"]:
            continue
        ls = int(t["line_seq"])
        if ls not in line_map:
            line_map[ls] = []
            order.append(ls)
        line_map[ls].append(t)
    for ls in order:
        items = line_map[ls]
        fol = str(items[0]["folio"])
        bid = str(rz_map.get(fol, {}).get("quire_bifolio_id", ""))
        if bid:
            by_bif[bid].append([str(x["token"]) for x in items])
            by_bif_pages[bid].add(fol)

    units: dict[str, LabeledCorpus] = {}
    for bid, desc in TARGET_BIFOLIOS:
        lns = by_bif.get(bid, [])
        nt = sum(len(l) for l in lns)
        if nt >= 100:
            units[f"Voy_{alphabet}_{bid}"] = LabeledCorpus(
                corpus_id=f"Voy_{alphabet}_{bid}",
                ground_truth_has_language=None,
                language="UNKNOWN_VOYNICH",
                seed=0,
                n_tokens=nt,
                lines=lns,
                metadata={
                    "alphabet": alphabet,
                    "unit_type": "single_bifolio",
                    "bifolio_id": bid,
                    "description": desc,
                    "pages": sorted(by_bif_pages[bid]),
                    "below_1200_cal_scale": nt < 1200,
                    "source_sha256": src_sha,
                },
            )

    for cur in ("B", "A"):
        recs = extract_clean_running_lines(canon, currier=cur, min_line_len=3)
        lns = slice_exact_n_lines(recs, 6000)
        units[f"Voy_{alphabet}_Currier{cur}_6000"] = LabeledCorpus(
            corpus_id=f"Voy_{alphabet}_Currier{cur}_6000",
            ground_truth_has_language=None,
            language="UNKNOWN_VOYNICH",
            seed=0,
            n_tokens=6000,
            lines=lns,
            metadata={
                "alphabet": alphabet,
                "unit_type": "pooled_currier",
                "currier": cur,
                "description": f"Pooled Currier {cur} running text (first 6,000 clean tokens)",
                "source_sha256": src_sha,
            },
        )
    return units


def split_train_test_lines(
    lines: Sequence[Sequence[str]],
    gt_lines: Sequence[Sequence[str]] | None = None,
    *,
    train_frac: float = 0.80,
) -> tuple[list[list[str]], list[list[str]], list[list[str]] | None, list[list[str]] | None]:
    """Strict contiguous intact-line 80/20 split (never shuffles lines between train and test)."""
    n_l = len(lines)
    cut = max(5, min(n_l - 5, int(round(n_l * train_frac))))
    tr = [list(l) for l in lines[:cut]]
    te = [list(l) for l in lines[cut:]]
    if gt_lines is None:
        return tr, te, None, None
    return tr, te, [list(l) for l in gt_lines[:cut]], [list(l) for l in gt_lines[cut:]]
