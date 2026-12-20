"""Isolated Sprint 2 historical LMs, positive/negative controls, and full-scale Voynich units.

Builds cleanly on read-only imports from locked `experiments/e4_cryptanalysis/controls_e4.py`:
  1. 4th Historical LM (`latin_abbrev_cons`): deterministic medieval abbreviated/consonantal
     Latin derived strictly from disjoint `Celsus De Medicina V` (zero overlap with `Pliny NH XX`),
     plus matching `S2_latin_abbrev_cons` and `S3_latin_abbrev_cons` controls from `Pliny NH XX`.
  2. Zero-loop `N_large` budget verification across `Pliny NH XX`, `It14 head[0..5999]`, and
     `Pliny_abbrev` under authentic `S3_naibbe_2025_official`.
  3. 30-seed contiguous 80/20 line-block loader for `Sloane MS 3188` at full `4,079` clean tokens
     (zero text looping).
  4. Full-scale Voynich unit loaders (`Currier B`, `Currier A`, `H2_B`, `H3_B`, `H1_A`, and
     largest homogeneous bifolios `QT_B6`, `QM_B2`, `QT_B1`) in BOTH `ZL3b-n` and `v101`.
"""

from __future__ import annotations

import csv
import re
from collections import defaultdict
from typing import Any, Sequence

from experiments.e1_calibration.control_texts import load_control_corpus
from experiments.e2_decisive_controls.common import (
    CANONICAL_V101_PATH,
    CANONICAL_ZL_PATH,
    extract_clean_running_lines,
    load_canonical,
)
from experiments.e4_cryptanalysis import (
    IT14_HEAD_END,
    IT14_TAIL_START,
    RZ_TABLE_PATH,
    SLOANE_MS3188_PATH,
)
from experiments.e4_cryptanalysis.controls_e4 import (
    DisjointTextLM,
    LabeledCorpus,
    build_disjoint_lm,
    generate_s1_labeled,
    generate_s2_labeled,
    generate_s3_labeled,
    generate_s4_labeled,
    generate_s6_labeled,
    load_all_disjoint_lms,
    normalize_23,
    sha256_file,
)
from experiments.hunter_sprints.sprint2_fast_e5 import SEEDS_POS_10

MEDIEVAL_TERMINAL_CONTRACTIONS: tuple[tuple[str, str], ...] = (
    ("ibus", "b"),
    ("orum", "r"),
    ("arum", "r"),
    ("tur", "t"),
    ("que", "q"),
    ("um", ""),
    ("us", ""),
    ("is", ""),
)

_SPRINT2_LM_CACHE: dict[str, DisjointTextLM] = {}
_SLOANE_RAW_CACHE: tuple[list[list[str]], str] | None = None


def abbrev_latin_word(raw: str) -> str:
    """Deterministic medieval abbreviated/consonantal Latin transform (normalized to ALPHA_23).

    Steps:
      1. Accent-fold and apply Greshko's exact 23-letter normalization (`normalize_23`).
      2. Apply first matching medieval terminal contraction (`-ibus/-orum/-arum/-tur/-que/-um/-us/-is`)
         whenever at least 2 stem characters precede the contracted ending (`len(w) > len(suf) + 1`).
      3. Strip internal medial vowels (`a, e, i, o, u`) that are NOT word-initial.
    """
    w = normalize_23(raw)
    if not w:
        return ""
    for suf, rep in MEDIEVAL_TERMINAL_CONTRACTIONS:
        if len(w) > len(suf) + 1 and w.endswith(suf):
            w = w[: -len(suf)] + rep
            break
    if len(w) > 1:
        w = w[0] + "".join(ch for ch in w[1:] if ch not in "aeiou")
    return w


def transform_latin_abbrev_tokens(tokens: Sequence[str]) -> list[str]:
    """Deterministically convert a Latin token sequence into abbreviated/consonantal form."""
    return [w for raw in tokens if (w := abbrev_latin_word(raw))]


def load_all_sprint2_lms() -> dict[str, DisjointTextLM]:
    """Load all 4 disjoint historical LMs (`latin_celsus_v`, `it14_tail`, `de_enhg_1490`, `latin_abbrev_cons`)."""
    out = dict(load_all_disjoint_lms(include_optional_third=True))
    if "latin_abbrev_cons" not in _SPRINT2_LM_CACHE:
        cel = load_control_corpus("latin_pharma_celsus_v")
        cel_abbrev = transform_latin_abbrev_tokens(cel.tokens)
        _SPRINT2_LM_CACHE["latin_abbrev_cons"] = build_disjoint_lm(
            cel_abbrev,
            name="latin_abbrev_cons",
            language="Latin_Abbrev_Cons",
            source_sha256=cel.sha256,
            token_range_note=(
                f"Celsus De Medicina Book V deterministic abbreviated/consonantal transform "
                f"(0..{len(cel.tokens)-1}, {len(cel_abbrev)} tokens); strictly disjoint from Pliny NH XX"
            ),
        )
    out["latin_abbrev_cons"] = _SPRINT2_LM_CACHE["latin_abbrev_cons"]
    return out


def generate_s2_latin_abbrev_labeled(
    pliny_tokens: Sequence[str],
    *,
    n_match: int,
    seed: int,
) -> LabeledCorpus:
    """Matching `S2_verbose_homophonic` control over deterministic abbreviated/consonantal Pliny NH XX."""
    abbrev_toks = transform_latin_abbrev_tokens(pliny_tokens)
    corp = generate_s2_labeled(abbrev_toks, n_match=n_match, seed=seed)
    assert len(corp.flat_tokens) == n_match, f"S2_latin_abbrev_cons shortfall: {len(corp.flat_tokens)} != {n_match}"
    corp.corpus_id = "S2_latin_abbrev_cons"
    corp.language = "Latin_Abbrev_Cons"
    corp.metadata["transform"] = "abbrev_latin_word_v1"
    return corp


def generate_s3_strict_nonloop(
    plaintext_tokens: Sequence[str],
    *,
    n_match: int,
    seed: int,
    language: str,
    corpus_id: str,
) -> LabeledCorpus:
    """Wrapper around `controls_e4.generate_s3_labeled` asserting zero looping & exact `n_match` tokens."""
    corp = generate_s3_labeled(
        plaintext_tokens,
        n_match=n_match,
        seed=seed,
        language=language,
        corpus_id=corpus_id,
    )
    actual_n = len(corp.flat_tokens)
    if actual_n != n_match:
        raise ValueError(f"{corpus_id} non-looping shortfall: got {actual_n} < requested {n_match} (seed={seed})")
    return corp


def generate_s3_latin_abbrev_labeled(
    pliny_tokens: Sequence[str],
    *,
    n_match: int,
    seed: int,
) -> LabeledCorpus:
    """Matching `S3_naibbe_2025_official` control over deterministic abbreviated/consonantal Pliny NH XX."""
    abbrev_toks = transform_latin_abbrev_tokens(pliny_tokens)
    corp = generate_s3_strict_nonloop(
        abbrev_toks,
        n_match=n_match,
        seed=seed,
        language="Latin_Abbrev_Cons",
        corpus_id="S3_latin_abbrev_cons",
    )
    corp.metadata["transform"] = "abbrev_latin_word_v1"
    return corp


def compute_zero_loop_n_large(seeds: Sequence[int] = SEEDS_POS_10) -> dict[str, Any]:
    """Measure exact maximum non-looped `S3_naibbe_2025_official` token yields across positive corpora.

    Guarantees zero text looping and zero leakage into `Celsus V` or `It14 tail[6500:]`.
    """
    pliny = load_control_corpus("latin_herbal_pliny_nh20")
    celsus = load_control_corpus("latin_pharma_celsus_v")
    it14 = load_control_corpus("italian_recipes_sec14")
    assert pliny.sha256 != celsus.sha256, "Pliny NH XX and Celsus V SHA-256 must differ!"
    it14_head = it14.tokens[:IT14_HEAD_END]
    pliny_abbrev = transform_latin_abbrev_tokens(pliny.tokens)

    pliny_yields: list[int] = []
    it14_yields: list[int] = []
    abbrev_yields: list[int] = []
    max_it14_idx = 0

    for sd in seeds:
        cp = generate_s3_labeled(pliny.tokens, n_match=99999, seed=int(sd), language="Latin", corpus_id="probe_pliny")
        ci = generate_s3_labeled(it14_head, n_match=99999, seed=int(sd), language="Italian_14c", corpus_id="probe_it14")
        ca = generate_s3_labeled(pliny_abbrev, n_match=99999, seed=int(sd), language="Latin_Abbrev_Cons", corpus_id="probe_abbrev")
        pliny_yields.append(len(cp.flat_tokens))
        it14_yields.append(len(ci.flat_tokens))
        abbrev_yields.append(len(ca.flat_tokens))
        max_it14_idx = max(max_it14_idx, int(ci.metadata["max_token_index_consumed"]))

    assert max_it14_idx < IT14_TAIL_START, f"It14 leakage detected: {max_it14_idx} >= {IT14_TAIL_START}"
    min_pliny = min(pliny_yields)
    min_it14 = min(it14_yields)
    min_abbrev = min(abbrev_yields)
    n_large = min(15000, min_pliny, min_it14, min_abbrev)

    return {
        "n_large": int(n_large),
        "seeds_checked": [int(s) for s in seeds],
        "pliny_nonloop_min": int(min_pliny),
        "pliny_nonloop_max": int(max(pliny_yields)),
        "it14_head_nonloop_min": int(min_it14),
        "it14_head_nonloop_max": int(max(it14_yields)),
        "pliny_abbrev_nonloop_min": int(min_abbrev),
        "pliny_abbrev_nonloop_max": int(max(abbrev_yields)),
        "max_it14_token_index_consumed": int(max_it14_idx),
        "it14_tail_start": int(IT14_TAIL_START),
        "zero_leakage_verified": bool(pliny.sha256 != celsus.sha256 and max_it14_idx < IT14_TAIL_START),
        "pliny_sha256": pliny.sha256,
        "celsus_sha256": celsus.sha256,
        "it14_sha256": it14.sha256,
    }


def _load_sloane_full_lines() -> tuple[list[list[str]], str]:
    global _SLOANE_RAW_CACHE
    if _SLOANE_RAW_CACHE is not None:
        return _SLOANE_RAW_CACHE
    raw_lines: list[list[str]] = []
    with SLOANE_MS3188_PATH.open("r", encoding="utf-8", errors="replace", newline="") as fh:
        reader = csv.reader(fh)
        _hdr = next(reader, None)
        for row in reader:
            ws = [re.sub(r"[^a-z]", "", c.strip().lower()) for c in row[2:]]
            ws = [w for w in ws if w]
            if ws:
                raw_lines.append(ws)
    _SLOANE_RAW_CACHE = (raw_lines, sha256_file(SLOANE_MS3188_PATH))
    return _SLOANE_RAW_CACHE


def load_sloane_30seed_split(
    seed: int,
    *,
    n_blocks: int = 30,
    train_frac: float = 0.80,
) -> tuple[LabeledCorpus, list[list[str]], list[list[str]]]:
    """Load full Sloane MS 3188 (4,079 clean tokens, zero looping) with 30 deterministic 80/20 contiguous blocks.

    - `seed = 42` (`idx = 0`) holds out the final 20% contiguous block `[n_lines - te_len : n_lines]`,
      matching `split_train_test_lines` identically.
    - `seed = 43..71` (`idx = 1..29`) slide the contiguous 20% test block evenly across the full
      541-line manuscript with strict train/test line disjointness and zero duplication.
    """
    raw_lines, src_sha = _load_sloane_full_lines()
    n_lines = len(raw_lines)
    total_toks = sum(len(ln) for ln in raw_lines)
    te_len = max(5, min(n_lines - 5, int(round(n_lines * (1.0 - train_frac)))))
    max_start = n_lines - te_len
    idx = (int(seed) - 42) % max(1, n_blocks)
    if idx == 0:
        start = max_start
    else:
        # Spread idx = 1..n_blocks-1 evenly across [0 .. max_start - 1]
        start = int(round((idx - 1) * max(0, max_start - 1) / max(1, n_blocks - 2)))
    end = start + te_len
    te_lines = [list(ln) for ln in raw_lines[start:end]]
    tr_lines = [list(ln) for ln in raw_lines[:start]] + [list(ln) for ln in raw_lines[end:]]
    assert len(tr_lines) + len(te_lines) == n_lines
    assert sum(len(ln) for ln in tr_lines) + sum(len(ln) for ln in te_lines) == total_toks

    corp = LabeledCorpus(
        corpus_id="Sloane_MS3188",
        ground_truth_has_language=False,
        language="Enochian_glossolalia",
        seed=int(seed),
        n_tokens=total_toks,
        lines=[list(ln) for ln in raw_lines],
        metadata={
            "sha256": src_sha,
            "total_available": total_toks,
            "block_idx": int(idx),
            "test_line_range": [int(start), int(end - 1)],
            "zero_loop_verified": True,
        },
    )
    return corp, tr_lines, te_lines


SPRINT2_BIFOLIOS: tuple[tuple[str, str], ...] = (
    ("QT_B6", "Q20 Starred-B H3 (largest homogeneous B bifolio, RZ=Bs/Bs+)"),
    ("QM_B2", "Q13 Bio-B H2 (RZ=B+/Bb+)"),
    ("QT_B1", "Q20 Starred-B H3 (RZ=B+/Bb)"),
)


def load_sprint2_voynich_units(alphabet: str = "ZL3b") -> dict[str, LabeledCorpus]:
    """Load full Currier A/B, single-scribe Currier slices (H2_B, H3_B, H1_A), and 3 largest bifolios."""
    assert alphabet in ("ZL3b", "v101"), f"Unsupported alphabet: {alphabet}"
    canon_path = CANONICAL_ZL_PATH if alphabet == "ZL3b" else CANONICAL_V101_PATH
    canon = load_canonical(canon_path)
    src_sha = str(canon["source_sha256"])
    rz_map = {r["folio"]: r for r in csv.DictReader(RZ_TABLE_PATH.open("r", encoding="utf-8", newline=""))}

    units: dict[str, LabeledCorpus] = {}

    # 1. Full Currier B & Full Currier A (clean running lines, min_line_len=1)
    for cur in ("B", "A"):
        recs = extract_clean_running_lines(canon, currier=cur, min_line_len=1)
        lns = [list(r["tokens"]) for r in recs]
        nt = sum(len(l) for l in lns)
        uid = f"Voy_{alphabet}_Currier{cur}_full"
        units[uid] = LabeledCorpus(
            corpus_id=uid,
            ground_truth_has_language=None,
            language="UNKNOWN_VOYNICH",
            seed=0,
            n_tokens=nt,
            lines=lns,
            metadata={
                "alphabet": alphabet,
                "unit_type": "full_currier",
                "currier": cur,
                "n_lines": len(lns),
                "description": f"Full Currier {cur} clean running text ({alphabet})",
                "source_sha256": src_sha,
            },
        )

    # 2. Single-Scribe Currier Slices (H2_B, H3_B, H1_A)
    for hand, cur in (("H2", "B"), ("H3", "B"), ("H1", "A")):
        recs = extract_clean_running_lines(canon, currier=cur, hand=hand, min_line_len=1)
        lns = [list(r["tokens"]) for r in recs]
        nt = sum(len(l) for l in lns)
        uid = f"Voy_{alphabet}_{hand}_{cur}"
        units[uid] = LabeledCorpus(
            corpus_id=uid,
            ground_truth_has_language=None,
            language="UNKNOWN_VOYNICH",
            seed=0,
            n_tokens=nt,
            lines=lns,
            metadata={
                "alphabet": alphabet,
                "unit_type": "single_scribe_currier",
                "hand": hand,
                "currier": cur,
                "n_lines": len(lns),
                "description": f"Single-scribe {hand} Currier {cur} clean running text ({alphabet})",
                "source_sha256": src_sha,
            },
        )

    # 3. Largest Homogeneous Bifolios (QT_B6, QM_B2, QT_B1)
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

    for bid, desc in SPRINT2_BIFOLIOS:
        lns = by_bif.get(bid, [])
        nt = sum(len(l) for l in lns)
        if nt >= 100:
            uid = f"Voy_{alphabet}_{bid}"
            units[uid] = LabeledCorpus(
                corpus_id=uid,
                ground_truth_has_language=None,
                language="UNKNOWN_VOYNICH",
                seed=0,
                n_tokens=nt,
                lines=lns,
                metadata={
                    "alphabet": alphabet,
                    "unit_type": "single_bifolio",
                    "bifolio_id": bid,
                    "n_lines": len(lns),
                    "pages": sorted(by_bif_pages[bid]),
                    "description": f"{desc} ({alphabet})",
                    "source_sha256": src_sha,
                },
            )

    return units


__all__ = [
    "MEDIEVAL_TERMINAL_CONTRACTIONS",
    "SPRINT2_BIFOLIOS",
    "abbrev_latin_word",
    "compute_zero_loop_n_large",
    "generate_s1_labeled",
    "generate_s2_labeled",
    "generate_s2_latin_abbrev_labeled",
    "generate_s3_latin_abbrev_labeled",
    "generate_s3_strict_nonloop",
    "generate_s4_labeled",
    "generate_s6_labeled",
    "load_all_sprint2_lms",
    "load_sloane_30seed_split",
    "load_sprint2_voynich_units",
    "transform_latin_abbrev_tokens",
]
