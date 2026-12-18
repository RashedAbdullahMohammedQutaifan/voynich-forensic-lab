"""Ground-truth encryption and generation schemes for Experiment E1 calibration.

All 5 schemes operate deterministically given an explicit integer seed and return
exact N_match tokens wrapped into manuscript-like lines:
  1. S1_monoalphabetic          — 1:1 bijection onto EVA-style single-char symbols
  2. S2_verbose_homophonic      — frequency-weighted 1-to-many verbose EVA chunks
  3. S3_naibbe_2025_official    — Greshko (Cryptologia 2025) official tables & algorithm
     (or S3_naibbe_2025_proxy if official CSV tables are absent)
  4. S4_cardan_slot_table       — true negative control (zero underlying language)
  5. S5_diplomatic_latin        — authentic medieval abbreviations + line-final compression
"""

from __future__ import annotations

import csv
import hashlib
import random
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from experiments.e1_calibration.control_texts import wrap_tokens_into_lines

REPO_ROOT = Path(__file__).resolve().parents[2]
OFFICIAL_NAIBBE_CSV = (
    REPO_ROOT / "corpus" / "controls" / "naibbe_2025_official" / "references" / "naibbe_tables.csv"
)

# Greshko (2025) published Naibbe defaults (naibbe.py)
NAIBBE_TABLES_ORDER: tuple[str, ...] = ("alpha", "beta1", "beta2", "beta3", "gamma1", "gamma2")
NAIBBE_CARD_WEIGHTS_52: dict[str, int] = {
    "alpha": 20,
    "beta1": 8,
    "beta2": 8,
    "beta3": 8,
    "gamma1": 4,
    "gamma2": 4,
}
NAIBBE_RESPACING_NUMERATOR = 17  # 17/36 unigram, 19/36 bigram
NAIBBE_SPACE_REMOVAL_RATE = 0.03

# 23-letter medieval Latin alphabet used in Greshko's Naibbe (w->uu, j->i, k->c)
MEDIEVAL_ALPHABET_23: str = "abcdefghilmnopqrstuvxyz"


@dataclass
class SchemeOutput:
    scheme_id: str
    ground_truth_has_language: bool
    is_official_naibbe: bool | None
    seed: int
    n_tokens: int
    lines: list[list[str]]
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def flat_tokens(self) -> list[str]:
        return [tok for line in self.lines for tok in line]


def _normalize_medieval_23(word: str) -> str:
    """Apply Greshko's exact Latin normalization (w->uu, j->i, k->c)."""
    w = word.lower().replace("w", "uu").replace("j", "i").replace("k", "c")
    return "".join(ch for ch in w if ch in MEDIEVAL_ALPHABET_23)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _enforce_exact_n(tokens: list[str], n_match: int, seed: int) -> list[list[str]]:
    if len(tokens) < n_match:
        raise ValueError(f"Generated only {len(tokens)} tokens, need exact N_match={n_match}")
    exact_tokens = tokens[:n_match]
    lines = wrap_tokens_into_lines(exact_tokens, seed=seed + 10_000)
    total = sum(len(line) for line in lines)
    assert total == n_match, f"Line wrapping drifted token count: {total} != {n_match}"
    return lines


# ---------------------------------------------------------------------------
# Scheme 1: 1:1 Monoalphabetic Substitution
# ---------------------------------------------------------------------------
def generate_s1_monoalphabetic(
    plaintext_tokens: tuple[str, ...],
    *,
    n_match: int,
    seed: int,
) -> SchemeOutput:
    """Deterministic random 1:1 bijection preserving word boundaries."""
    rng = random.Random(seed)
    plain_alpha = list(MEDIEVAL_ALPHABET_23)
    cipher_alpha = list(MEDIEVAL_ALPHABET_23)
    rng.shuffle(cipher_alpha)
    enc_map = dict(zip(plain_alpha, cipher_alpha))
    dec_map = dict(zip(cipher_alpha, plain_alpha))

    encoded: list[str] = []
    plain_used: list[str] = []
    for raw_w in plaintext_tokens:
        w = _normalize_medieval_23(raw_w)
        if not w:
            continue
        encoded.append("".join(enc_map[ch] for ch in w))
        plain_used.append(w)
        if len(encoded) == n_match:
            break

    lines = _enforce_exact_n(encoded, n_match, seed)
    return SchemeOutput(
        scheme_id="S1_monoalphabetic",
        ground_truth_has_language=True,
        is_official_naibbe=None,
        seed=seed,
        n_tokens=n_match,
        lines=lines,
        metadata={
            "alphabet_size": len(plain_alpha),
            "true_decryption_map": dec_map,
            "plaintext_sample_hash": hashlib.sha256(" ".join(plain_used).encode()).hexdigest()[:16],
        },
    )


# ---------------------------------------------------------------------------
# Scheme 2: Verbose Homophonic Substitution (Word-Boundary Preserving)
# ---------------------------------------------------------------------------
_VERBOSE_CHUNKS_POOL: tuple[str, ...] = (
    "qo", "ch", "sh", "ok", "ot", "ol", "or", "al", "ar", "da", "de", "dy",
    "ee", "ey", "ai", "in", "ke", "te", "pe", "fe", "lo", "ro", "so", "to",
    "ka", "ta", "pa", "fa", "la", "ra", "sa", "na", "ma", "ko", "po", "fo",
    "cth", "ckh", "cph", "cfh", "che", "she", "oke", "ote", "dai", "kai",
    "tai", "sai", "qok", "qot", "edy", "eey", "ain", "iin", "oly", "ary",
    "ory", "aly", "ody", "oty", "oky", "eky", "ety", "ely", "ery", "eny",
)

# Approximate Latin letter frequency tiers -> number of homophones assigned per letter
_HOMOPHONE_COUNTS: dict[str, int] = {
    "e": 4, "i": 4, "a": 4, "u": 4, "t": 3, "s": 3, "r": 3, "n": 3, "o": 3,
    "c": 3, "m": 3, "l": 2, "d": 2, "p": 2, "b": 2, "q": 2, "g": 2, "f": 2,
    "h": 2, "x": 1, "v": 1, "y": 1, "z": 1,
}


def generate_s2_verbose_homophonic(
    plaintext_tokens: tuple[str, ...],
    *,
    n_match: int,
    seed: int,
) -> SchemeOutput:
    """Frequency-weighted 1-to-many verbose EVA chunk homophonic substitution."""
    rng = random.Random(seed)
    pool = list(_VERBOSE_CHUNKS_POOL)
    rng.shuffle(pool)

    homophones: dict[str, list[str]] = {}
    cursor = 0
    for ch in MEDIEVAL_ALPHABET_23:
        k = _HOMOPHONE_COUNTS[ch]
        homophones[ch] = pool[cursor : cursor + k]
        cursor += k

    encoded: list[str] = []
    for raw_w in plaintext_tokens:
        w = _normalize_medieval_23(raw_w)
        if not w:
            continue
        chunks = [rng.choice(homophones[ch]) for ch in w]
        encoded.append("".join(chunks))
        if len(encoded) == n_match:
            break

    lines = _enforce_exact_n(encoded, n_match, seed)
    return SchemeOutput(
        scheme_id="S2_verbose_homophonic",
        ground_truth_has_language=True,
        is_official_naibbe=None,
        seed=seed,
        n_tokens=n_match,
        lines=lines,
        metadata={
            "total_homophone_chunks": cursor,
            "homophones_per_letter_range": [min(_HOMOPHONE_COUNTS.values()), max(_HOMOPHONE_COUNTS.values())],
            "preserves_word_boundaries": True,
        },
    )


# ---------------------------------------------------------------------------
# Scheme 3: Naibbe Cipher (Greshko, Cryptologia 2025 — Official Tables or Explicit Proxy)
# ---------------------------------------------------------------------------
def load_official_naibbe_map(csv_path: Path = OFFICIAL_NAIBBE_CSV) -> dict[str, str] | None:
    """Load Greshko's official references/naibbe_tables.csv if present on disk."""
    if not csv_path.exists():
        return None
    mapping: dict[str, str] = {}
    with csv_path.open("r", encoding="utf-8-sig", newline="") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            code = str(row["code"]).strip()
            glyphs = str(row["glyphs"]).strip()
            if code and glyphs:
                mapping[code] = glyphs
    # Official CSV contains 414 rows (6 tables x 3 states x 23 letters = 414)
    if len(mapping) < 400:
        return None
    return mapping


def _build_proxy_naibbe_map(seed: int) -> dict[str, str]:
    """Fallback proxy tables strictly labeled S3_naibbe_2025_proxy if official CSV is absent."""
    rng = random.Random(seed + 777)
    unigram_pool = [
        "ol", "or", "al", "ar", "daiin", "aiin", "shedy", "chedy", "qokedy", "qokain",
        "qokal", "qokar", "okedy", "okal", "okar", "otal", "otar", "chey", "shey",
        "qokeedy", "qokeey", "okeedy", "okeey", "dal", "dar", "dain", "ain", "shol",
        "chol", "chor", "shor", "otey", "okey", "qokey", "qoky", "oky", "oty", "cthy",
        "qokol", "okol", "otol", "qokor", "okor", "otor", "qokdy", "okdy", "otdy",
    ]
    prefix_pool = ["qo", "ch", "sh", "ok", "ot", "o", "d", "s", "c", "p", "t", "k", "f", "l", "yk"]
    suffix_pool = [
        "aiin", "ain", "al", "ar", "am", "an", "edy", "eey", "ey", "dy", "ol", "or",
        "chy", "shy", "ky", "ty", "y", "in", "eedy", "eeo", "od", "os", "es",
    ]
    mapping: dict[str, str] = {}
    used_uni: set[str] = set()
    for t_idx, tname in enumerate(NAIBBE_TABLES_ORDER):
        for l_idx, ch in enumerate(MEDIEVAL_ALPHABET_23):
            u = unigram_pool[(t_idx * 23 + l_idx) % len(unigram_pool)]
            if u in used_uni:
                u = f"{u}{chr(ord('a') + (t_idx % 5))}"
            used_uni.add(u)
            mapping[f"unigram_{tname}_{ch}"] = u
            mapping[f"prefix_{tname}_{ch}"] = rng.choice(prefix_pool)
            mapping[f"suffix_{tname}_{ch}"] = rng.choice(suffix_pool)
    return mapping


def generate_s3_naibbe(
    plaintext_tokens: tuple[str, ...],
    *,
    n_match: int,
    seed: int,
    official_csv: Path = OFFICIAL_NAIBBE_CSV,
    force_proxy: bool = False,
) -> SchemeOutput:
    """Encrypt plaintext using Greshko's official Naibbe (2025) cipher or explicit proxy."""
    rng = random.Random(seed)
    official_map = None if force_proxy else load_official_naibbe_map(official_csv)
    is_official = official_map is not None

    if is_official:
        glyph_map = official_map
        scheme_id = "S3_naibbe_2025_official"
        table_sha = _sha256_file(official_csv)
    else:
        glyph_map = _build_proxy_naibbe_map(seed)
        scheme_id = "S3_naibbe_2025_proxy"
        table_sha = "proxy_synthetic_table"

    unigram_glyphs = {g for k, g in glyph_map.items() if k.startswith("unigram_")}

    def _new_deck() -> list[str]:
        deck: list[str] = []
        for tname, count in NAIBBE_CARD_WEIGHTS_52.items():
            deck.extend([tname] * count)
        rng.shuffle(deck)
        return deck

    # Continuous normalized medieval Latin/Italian stream (exact Greshko clean_line logic)
    stream_chars = "".join(_normalize_medieval_23(w) for w in plaintext_tokens)

    # 1. Exact Greshko respacing (RESPACING = 17/36 unigram, 19/36 bigram)
    ngrams: list[str] = []
    i = 0
    # Need slightly more tokens than n_match to absorb ~3% space removal cleanly
    target_pre_tokens = int(n_match * 1.12) + 50
    while i < len(stream_chars) and len(ngrams) < target_pre_tokens:
        if i == len(stream_chars) - 1 or rng.random() < (NAIBBE_RESPACING_NUMERATOR / 36.0):
            ngrams.append(stream_chars[i])
            i += 1
        else:
            ngrams.append(stream_chars[i : i + 2])
            i += 2

    # 2. Exact Greshko 52-card weighted table encryption with UNAMBIGUOUS=True collision check
    deck = _new_deck()
    deck_idx = 0
    raw_cipher_tokens: list[str] = []
    ambiguity_retries = 0

    for tok in ngrams:
        if len(tok) == 1:
            if deck_idx >= len(deck):
                deck = _new_deck()
                deck_idx = 0
            tbl = deck[deck_idx]
            deck_idx += 1
            raw_cipher_tokens.append(glyph_map[f"unigram_{tbl}_{tok}"])
        else:
            for _attempt in range(64):
                if deck_idx >= len(deck):
                    deck = _new_deck()
                    deck_idx = 0
                t_pre = deck[deck_idx]
                deck_idx += 1
                if deck_idx >= len(deck):
                    deck = _new_deck()
                    deck_idx = 0
                t_suf = deck[deck_idx]
                deck_idx += 1
                combined = glyph_map[f"prefix_{t_pre}_{tok[0]}"] + glyph_map[f"suffix_{t_suf}_{tok[1]}"]
                if combined not in unigram_glyphs:
                    raw_cipher_tokens.append(combined)
                    break
                ambiguity_retries += 1
            else:
                raw_cipher_tokens.append(combined)

    # 3. Exact Greshko optional space removal (SPACE_REMOVAL_RATE = 0.03)
    spaced_tokens: list[str] = [raw_cipher_tokens[0]]
    for tok in raw_cipher_tokens[1:]:
        if rng.random() < NAIBBE_SPACE_REMOVAL_RATE:
            spaced_tokens[-1] = spaced_tokens[-1] + tok
        else:
            spaced_tokens.append(tok)
        if len(spaced_tokens) >= n_match + 20:
            break

    lines = _enforce_exact_n(spaced_tokens, n_match, seed)
    spec_audit = {
        "implementation_mode": "official_greshko_2025" if is_official else "proxy_fallback",
        "reference_citation": (
            "Greshko, M. A. (2025). The Naibbe cipher: a substitution cipher that encrypts "
            "Latin and Italian as Voynich Manuscript-like ciphertext. Cryptologia. "
            "doi:10.1080/01611194.2025.2566408"
        ),
        "tables_csv_sha256": table_sha,
        "respacing_p_unigram": f"{NAIBBE_RESPACING_NUMERATOR}/36 ({NAIBBE_RESPACING_NUMERATOR/36:.4f})",
        "deck_weights_52": NAIBBE_CARD_WEIGHTS_52,
        "unambiguous_bigram_guard": True,
        "space_removal_rate": NAIBBE_SPACE_REMOVAL_RATE,
        "ambiguity_retries": ambiguity_retries,
        "spec_delta_vs_paper": (
            "Exact published 414-entry references/naibbe_tables.csv and naibbe.py algorithm; "
            "only difference is isolated per-seed random.Random(seed) RNG and fixed N_match line wrapping."
            if is_official
            else "PROXY tables synthesized (official CSV unavailable)."
        ),
    }
    return SchemeOutput(
        scheme_id=scheme_id,
        ground_truth_has_language=True,
        is_official_naibbe=is_official,
        seed=seed,
        n_tokens=n_match,
        lines=lines,
        metadata=spec_audit,
    )


# ---------------------------------------------------------------------------
# Scheme 4: Cardan / Fixed Slot-Table Generator (TRUE NEGATIVE CONTROL — Zero Language)
# ---------------------------------------------------------------------------
_SLOT_PREFIXES: list[tuple[str, float]] = [
    ("qo", 0.22), ("ch", 0.18), ("sh", 0.14), ("o", 0.12), ("d", 0.10),
    ("ok", 0.08), ("ot", 0.07), ("y", 0.04), ("p", 0.02), ("t", 0.02), ("", 0.01),
]
# Explicit branch A vs branch E slot table enforcing Voynich-like a/e right-context rules
# with ZERO underlying plaintext language!
_SLOT_CORES_A: list[tuple[str, float]] = [
    ("aiin", 0.24), ("ain", 0.18), ("al", 0.18), ("ar", 0.18), ("am", 0.08),
    ("an", 0.07), ("air", 0.04), ("ail", 0.03),
]
_SLOT_CORES_E: list[tuple[str, float]] = [
    ("edy", 0.24), ("eedy", 0.16), ("eey", 0.16), ("ey", 0.15), ("ed", 0.09),
    ("eo", 0.07), ("eky", 0.05), ("ety", 0.04), ("eeo", 0.04),
]
_SLOT_CORES_O: list[tuple[str, float]] = [
    ("ol", 0.28), ("or", 0.24), ("ody", 0.16), ("oky", 0.12), ("oty", 0.10), ("oy", 0.10),
]
_SLOT_OPT_BRIDGE: list[tuple[str, float]] = [
    ("", 0.62), ("k", 0.14), ("t", 0.12), ("ch", 0.07), ("sh", 0.05),
]


def _weighted_choice(rng: random.Random, items: list[tuple[str, float]]) -> str:
    vals = [x[0] for x in items]
    wts = [x[1] for x in items]
    return rng.choices(vals, weights=wts, k=1)[0]


def generate_s4_cardan_slot_table(
    *,
    n_match: int,
    seed: int,
) -> SchemeOutput:
    """Memoryless fixed slot-table generator (Cardan negative control, zero language)."""
    rng = random.Random(seed)
    tokens: list[str] = []
    for _ in range(n_match):
        pre = _weighted_choice(rng, _SLOT_PREFIXES)
        bridge = _weighted_choice(rng, _SLOT_OPT_BRIDGE)
        branch = rng.random()
        if branch < 0.36:
            core = _weighted_choice(rng, _SLOT_CORES_A)
        elif branch < 0.78:
            core = _weighted_choice(rng, _SLOT_CORES_E)
        else:
            core = _weighted_choice(rng, _SLOT_CORES_O)
        tok = f"{pre}{bridge}{core}"
        tokens.append(tok)

    lines = _enforce_exact_n(tokens, n_match, seed)
    return SchemeOutput(
        scheme_id="S4_cardan_slot_table",
        ground_truth_has_language=False,
        is_official_naibbe=None,
        seed=seed,
        n_tokens=n_match,
        lines=lines,
        metadata={
            "underlying_language": "NONE (true negative control)",
            "memoryless_iid_tokens": True,
            "slot_architecture": "[Prefix | OptionalBridge | Branch(A/E/O)Core]",
        },
    )


# ---------------------------------------------------------------------------
# Scheme 5: Abbreviated / Diplomatic Medieval Latin (with Line Breaks & Margin Compression)
# ---------------------------------------------------------------------------
_DIPLOMATIC_WHOLE_WORD: dict[str, str] = {
    "et": "&",
    "est": "e~",
    "cum": "c~",
    "non": "n~",
    "quod": "qd",
    "sed": "s~",
    "per": "p~",
    "pro": "p/",
    "aqua": "aq~",
    "aquae": "aq~e",
    "radix": "rdx",
    "radice": "rdce",
    "herba": "hb~",
    "semen": "smn",
    "oleum": "ol~",
    "vino": "vn~",
    "melle": "ml~",
    "contra": "c~a",
    "autem": "aut~",
    "etiam": "et~",
}


def _apply_diplomatic_word(word: str, *, is_line_final: bool, rng: random.Random) -> str:
    """Apply authentic 14th-15th c. medieval Latin diplomatic contractions & margin -m."""
    w = _normalize_medieval_23(word)
    if not w:
        return "et"
    if w in _DIPLOMATIC_WHOLE_WORD:
        out = _DIPLOMATIC_WHOLE_WORD[w]
    else:
        out = w
        if out.startswith("per") and len(out) > 4:
            out = "p~" + out[3:]
        elif out.startswith("pro") and len(out) > 4:
            out = "p/" + out[3:]
        elif out.startswith("con") and len(out) > 5:
            out = "9" + out[3:]
        if out.endswith("que") and len(out) > 4:
            out = out[:-3] + "q;"
        elif out.endswith("bus") and len(out) > 4:
            out = out[:-3] + "b;"

    # Authentic right-margin scribal suspension at line end (-um/-us/-am/-em/-is/-er -> -m)
    if is_line_final and len(out) >= 5 and rng.random() < 0.55:
        for suf in ("orum", "arum", "ibus", "tur", "um", "us", "am", "em", "is", "er", "en"):
            if out.endswith(suf) and len(out) - len(suf) >= 2:
                out = out[: -len(suf)] + "m"
                break
    return out


def generate_s5_diplomatic_latin(
    plaintext_tokens: tuple[str, ...],
    *,
    n_match: int,
    seed: int,
) -> SchemeOutput:
    """Diplomatic medieval Latin preserving line breaks, contractions, and right-margin -m."""
    rng = random.Random(seed)
    base_words = [w for raw in plaintext_tokens if (w := _normalize_medieval_23(raw))]
    raw_lines = _enforce_exact_n(base_words, n_match, seed)

    diplomatic_lines: list[list[str]] = []
    for line in raw_lines:
        new_line = [
            _apply_diplomatic_word(tok, is_line_final=(idx == len(line) - 1), rng=rng)
            for idx, tok in enumerate(line)
        ]
        diplomatic_lines.append(new_line)

    assert sum(len(l) for l in diplomatic_lines) == n_match
    return SchemeOutput(
        scheme_id="S5_diplomatic_latin",
        ground_truth_has_language=True,
        is_official_naibbe=None,
        seed=seed,
        n_tokens=n_match,
        lines=diplomatic_lines,
        metadata={
            "contraction_lexicon_size": len(_DIPLOMATIC_WHOLE_WORD),
            "right_margin_m_suspension_prob": 0.55,
            "preserves_line_breaks": True,
        },
    )
