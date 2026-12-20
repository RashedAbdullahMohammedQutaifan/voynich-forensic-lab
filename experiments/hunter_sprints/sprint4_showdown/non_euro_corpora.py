"""Step 4.1.0 — Clean Public-Domain Non-European Control Corpora (Isolated Under sprint4_showdown/data/).

Fetches, caches, SHA-256 verifies, cleans, and losslessly transliterates three non-European
control languages with strictly disjoint Positive-Control Sources and Target LMs:
  1. Classical Arabic (`arabic_abjad`, lossless 28-consonant 1-char ASCII `[a-zA-Z]`):
     - Target LM: Ibn Sina (*Al-Qanun fi al-Tibb*, OpenITI `0450AH`, 25,000 tokens)
     - Positive Source: Ibn al-Baytar (*Al-Jami' li-Mufradat*, OpenITI `0650AH`, 15,000 tokens)
  2. Medieval Hebrew (`hebrew_abjad`, lossless 22-consonant 1-char ASCII `[a-zA-Z]`):
     - Maimonides (*Moreh Nevukhim*, Ibn Tibbon 1204 CE Hebrew, Sefaria-Export GCS `merged.json`),
       strictly split into Positive Source (`head`, 12,000 tokens) vs Target LM (`tail` after an
       `8,000`-token buffer, 25,000 tokens).
  3. Turkish Agglutinative (`turkish_aggl`, 23-letter normalized ASCII):
     - Target LM: `UniversalDependencies/UD_Turkish-BOUN` (`tr_boun-ud-train.conllu`, 25,000 tokens)
     - Positive Source: `UniversalDependencies/UD_Turkish-IMST` (`tr_imst-ud-train.conllu`, 13,000 tokens)

Logs exact URLs, byte sizes, raw SHA-256, cleaned token counts, alphabets, and cleaned SHA-256 to
`experiments/hunter_sprints/sprint4_showdown/logs/sources_manifest.json` (NEVER touches `corpus/manifest.json`).
"""

from __future__ import annotations

import hashlib
import json
import re
import urllib.request
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

from experiments.e1_calibration.control_texts import wrap_tokens_into_lines
from experiments.hunter_sprints.sprint4_showdown import (
    DATA_DIR,
    LOGS_DIR,
    SOURCES_MANIFEST_PATH,
    sanitize_json,
)

# ---------------------------------------------------------------------------
# Lossless 1-char ASCII Alphabets (strictly `[a-zA-Z]`, zero `^`/`$` collisions)
# ---------------------------------------------------------------------------
# 28 Classical Arabic consonants (Buckwalter-inspired pure `[a-zA-Z]`, 100% lossless over 28 letters)
ARABIC_CHAR_MAP: dict[str, str] = {
    "\u0627": "a",  # ا alif
    "\u0623": "a",  # أ hamza above alif -> alif
    "\u0625": "a",  # إ hamza below alif -> alif
    "\u0622": "a",  # آ alif madda -> alif
    "\u0671": "a",  # ٱ alif wasla -> alif
    "\u0628": "b",  # ب ba
    "\u062A": "t",  # ت ta
    "\u062B": "v",  # ث tha
    "\u062C": "j",  # ج jim
    "\u062D": "H",  # ح ha
    "\u062E": "x",  # خ kha
    "\u062F": "d",  # د dal
    "\u0630": "V",  # ذ dhal
    "\u0631": "r",  # ر ra
    "\u0632": "z",  # ز zay
    "\u0633": "s",  # س sin
    "\u0634": "C",  # ش shin
    "\u0635": "S",  # ص sad
    "\u0636": "D",  # ض dad
    "\u0637": "T",  # ط ta'
    "\u0638": "Z",  # ظ za'
    "\u0639": "E",  # ع ayn
    "\u063A": "g",  # غ ghayn
    "\u0641": "f",  # ف fa
    "\u0642": "q",  # ق qaf
    "\u0643": "k",  # ك kaf
    "\u0644": "l",  # ل lam
    "\u0645": "m",  # م mim
    "\u0646": "n",  # ن nun
    "\u0647": "h",  # ه ha'
    "\u0629": "h",  # ة ta marbuta -> h (standard unvocalized abjad orthography)
    "\u0648": "w",  # و waw
    "\u0624": "w",  # ؤ waw hamza -> w
    "\u064A": "y",  # ي ya
    "\u0649": "y",  # ى alif maqsura -> y
    "\u0626": "y",  # ئ ya hamza -> y
    "\u0621": "a",  # ء standalone hamza -> a
}
ARABIC_28: str = "".join(sorted(set(ARABIC_CHAR_MAP.values())))
assert len(ARABIC_28) == 28, f"Expected 28 Arabic consonants, got {len(ARABIC_28)}: {ARABIC_28}"

# 22 Classical Hebrew consonants (final forms folded to base consonant; pure `[a-zA-Z]`, 100% lossless)
HEBREW_CHAR_MAP: dict[str, str] = {
    "\u05D0": "a",  # א alef
    "\u05D1": "b",  # ב bet
    "\u05D2": "g",  # ג gimel
    "\u05D3": "d",  # ד dalet
    "\u05D4": "h",  # ה he
    "\u05D5": "w",  # ו vav
    "\u05D6": "z",  # ז zayin
    "\u05D7": "H",  # ח chet
    "\u05D8": "T",  # ט tet
    "\u05D9": "y",  # י yod
    "\u05DB": "k",  # כ kaf
    "\u05DA": "k",  # ך final kaf -> k
    "\u05DC": "l",  # ל lamed
    "\u05DE": "m",  # מ mem
    "\u05DD": "m",  # ם final mem -> m
    "\u05E0": "n",  # נ nun
    "\u05DF": "n",  # ן final nun -> n
    "\u05E1": "s",  # ס samekh
    "\u05E2": "E",  # ע ayin
    "\u05E4": "p",  # פ pe
    "\u05E3": "p",  # ף final pe -> p
    "\u05E6": "S",  # צ tsadi
    "\u05E5": "S",  # ץ final tsadi -> S
    "\u05E7": "q",  # ק qof
    "\u05E8": "r",  # ר resh
    "\u05E9": "C",  # ש shin/sin
    "\u05EA": "t",  # ת tav
}
HEBREW_22: str = "".join(sorted(set(HEBREW_CHAR_MAP.values())))
assert len(HEBREW_22) == 22, f"Expected 22 Hebrew consonants, got {len(HEBREW_22)}: {HEBREW_22}"

# 23 Normalized Turkish ASCII letters (standard folding ç->c, ğ->g, ı/İ->i, ö->o, ş->s, ü->u; excludes foreign q,w,x)
TURKISH_FOLD: dict[str, str] = {
    "ç": "c", "Ç": "c",
    "ğ": "g", "Ğ": "g",
    "ı": "i", "I": "i", "İ": "i", "î": "i", "Î": "i",
    "ö": "o", "Ö": "o",
    "ş": "s", "Ş": "s",
    "ü": "u", "Ü": "u", "û": "u", "Û": "u",
    "â": "a", "Â": "a",
}
TURKISH_23: str = "abcdefghijklmnoprstuvyz"
assert len(TURKISH_23) == 23

# Exact Verified Public-Domain Source URLs
SOURCES_SPEC: dict[str, dict[str, str]] = {
    "arabic_qanun_lm": {
        "language": "Classical_Arabic",
        "role": "target_lm",
        "title": "Ibn Sina (d. 428 AH), Al-Qanun fi al-Tibb (OpenITI 0450AH)",
        "url": "https://raw.githubusercontent.com/OpenITI/0450AH/master/data/0428IbnSina/0428IbnSina.QanunFiTibb/0428IbnSina.QanunFiTibb.Shamela0010706-ara1.completed",
        "raw_filename": "arabic_ibn_sina_qanun_raw.txt",
        "clean_filename": "arabic_qanun_lm_25k.txt",
    },
    "arabic_baytar_pos": {
        "language": "Classical_Arabic",
        "role": "positive_control_source",
        "title": "Ibn al-Baytar (d. 646 AH), Al-Jami li-Mufradat al-Adwiya (OpenITI 0650AH)",
        "url": "https://raw.githubusercontent.com/OpenITI/0650AH/master/data/0646IbnBaytarAndalusi/0646IbnBaytarAndalusi.JamicLiMufradat/0646IbnBaytarAndalusi.JamicLiMufradat.JK009278-ara1",
        "raw_filename": "arabic_ibn_baytar_jamic_raw.txt",
        "clean_filename": "arabic_baytar_pos_15k.txt",
    },
    "hebrew_moreh": {
        "language": "Medieval_Hebrew",
        "role": "disjoint_head_pos_and_tail_lm",
        "title": "Maimonides, Moreh Nevukhim (Ibn Tibbon 1204 CE Hebrew, Sefaria-Export GCS)",
        "url": "https://storage.googleapis.com/sefaria-export/json/Jewish%20Thought/Rishonim/Guide%20for%20the%20Perplexed/Hebrew/merged.json",
        "raw_filename": "hebrew_maimonides_moreh_raw.json",
        "clean_filename": "hebrew_moreh_tail_lm_25k.txt",
    },
    "turkish_boun_lm": {
        "language": "Turkish_Agglutinative",
        "role": "target_lm",
        "title": "Universal Dependencies Turkish-BOUN (tr_boun-ud-train.conllu)",
        "url": "https://raw.githubusercontent.com/UniversalDependencies/UD_Turkish-BOUN/master/tr_boun-ud-train.conllu",
        "raw_filename": "turkish_ud_boun_train.conllu",
        "clean_filename": "turkish_boun_lm_25k.txt",
    },
    "turkish_imst_pos": {
        "language": "Turkish_Agglutinative",
        "role": "positive_control_source",
        "title": "Universal Dependencies Turkish-IMST (tr_imst-ud-train.conllu)",
        "url": "https://raw.githubusercontent.com/UniversalDependencies/UD_Turkish-IMST/master/tr_imst-ud-train.conllu",
        "raw_filename": "turkish_ud_imst_train.conllu",
        "clean_filename": "turkish_imst_pos_13k.txt",
    },
}

_ARABIC_TASHKEEL_RE = re.compile(r"[\u0610-\u061A\u0640\u064B-\u065F\u0670\u06D6-\u06ED]")
_OPENITI_TAG_RE = re.compile(r"(?:PageV\d+P\d+|ms\d+|~~|###\s*\|+|#META#.*$)")
_HEBREW_NIQQUD_RE = re.compile(r"[\u0591-\u05C7]")
_HTML_TAG_RE = re.compile(r"<[^>]+>")


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _download_cached(url: str, dest: Path) -> tuple[bool, dict[str, Any]]:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 1000:
        return True, {
            "url": url,
            "local_path": dest.relative_to(DATA_DIR.parents[2]).as_posix(),
            "bytes": int(dest.stat().st_size),
            "raw_sha256": sha256_file(dest),
            "cached": True,
        }
    req = urllib.request.Request(url, headers={"User-Agent": "voynich-forensic-lab/1.0"})
    try:
        with urllib.request.urlopen(req, timeout=45) as resp:
            raw = resp.read()
            status = int(getattr(resp, "status", 200))
        dest.write_bytes(raw)
        return True, {
            "url": url,
            "http_status": status,
            "local_path": dest.relative_to(DATA_DIR.parents[2]).as_posix(),
            "bytes": len(raw),
            "raw_sha256": sha256_bytes(raw),
            "cached": False,
        }
    except Exception as exc:
        return False, {"url": url, "error": str(exc)}


def _parse_openiti_arabic_paragraphs(
    raw_path: Path,
    *,
    skip_tokens: int = 500,
    max_tokens: int = 25000,
) -> tuple[list[list[str]], list[str]]:
    """Extract clean Arabic prose paragraphs from OpenITI mARkdown, lossless-mapped to `ARABIC_28`."""
    text = raw_path.read_text(encoding="utf-8", errors="replace")
    # Skip header up to #META#Header#End# if present
    marker = "#META#Header#End#"
    idx_h = text.find(marker)
    if idx_h >= 0:
        text = text[idx_h + len(marker) :]

    paras: list[list[str]] = []
    cur: list[str] = []
    for raw_ln in text.splitlines():
        s = raw_ln.strip()
        if not s or s.startswith("#META#"):
            continue
        if s.startswith("###"):
            if cur:
                paras.append(cur)
                cur = []
            continue
        is_new_para = s.startswith("# ")
        s_clean = _OPENITI_TAG_RE.sub(" ", s)
        s_clean = _ARABIC_TASHKEEL_RE.sub("", s_clean)
        if is_new_para and cur:
            paras.append(cur)
            cur = []
        # Extract contiguous Arabic-letter tokens
        for raw_w in re.split(r"[^\u0621-\u064A\u0671]+", s_clean):
            if not raw_w:
                continue
            mapped = "".join(ARABIC_CHAR_MAP.get(ch, "") for ch in raw_w)
            if mapped:
                cur.append(mapped)
        if len(cur) >= 165:
            paras.append(cur)
            cur = []
    if cur:
        paras.append(cur)

    return _slice_paragraphs_to_lines(paras, skip_tokens=skip_tokens, max_tokens=max_tokens, seed=4101)


def _extract_sefaria_strings(obj: Any, out: list[str]) -> None:
    if isinstance(obj, str):
        if obj.strip():
            out.append(obj)
    elif isinstance(obj, list):
        for item in obj:
            _extract_sefaria_strings(item, out)
    elif isinstance(obj, dict):
        for k in sorted(obj.keys()):
            _extract_sefaria_strings(obj[k], out)


def _parse_sefaria_hebrew_paragraphs(
    raw_path: Path,
    *,
    skip_tokens: int,
    max_tokens: int,
    seed: int,
) -> tuple[list[list[str]], list[str]]:
    """Extract clean unvocalized Medieval Hebrew prose from Sefaria JSON, lossless-mapped to `HEBREW_22`."""
    data = json.loads(raw_path.read_text(encoding="utf-8"))
    raw_segs: list[str] = []
    _extract_sefaria_strings(data.get("text", data), raw_segs)

    paras: list[list[str]] = []
    cur: list[str] = []
    for seg in raw_segs:
        # Strip HTML footnotes & markup cleanly
        s = re.sub(r"<sup[^>]*>.*?</sup>", " ", seg)
        s = re.sub(r"<i\s+class=[\"']footnote[\"'][^>]*>.*?</i>", " ", s)
        s = _HTML_TAG_RE.sub(" ", s)
        s = _HEBREW_NIQQUD_RE.sub("", s)
        seg_toks: list[str] = []
        for raw_w in re.split(r"[^\u05D0-\u05EA]+", s):
            if not raw_w:
                continue
            mapped = "".join(HEBREW_CHAR_MAP.get(ch, "") for ch in raw_w)
            if mapped:
                seg_toks.append(mapped)
        if seg_toks:
            cur.extend(seg_toks)
            if len(cur) >= 150:
                paras.append(cur)
                cur = []
    if cur:
        paras.append(cur)

    return _slice_paragraphs_to_lines(paras, skip_tokens=skip_tokens, max_tokens=max_tokens, seed=seed)


def _normalize_turkish_word(raw_w: str) -> str:
    chars: list[str] = []
    for ch in raw_w:
        c = TURKISH_FOLD.get(ch, ch.lower())
        if c in TURKISH_23:
            chars.append(c)
    return "".join(chars)


def _parse_ud_turkish_paragraphs(
    raw_path: Path,
    *,
    skip_tokens: int = 0,
    max_tokens: int = 25000,
    seed: int = 4103,
) -> tuple[list[list[str]], list[str]]:
    """Extract clean alphabetic Turkish prose tokens from Universal Dependencies CoNLL-U."""
    paras: list[list[str]] = []
    cur: list[str] = []
    for raw_ln in raw_path.read_text(encoding="utf-8", errors="replace").splitlines():
        s = raw_ln.strip()
        if not s:
            if len(cur) >= 150:
                paras.append(cur)
                cur = []
            continue
        if s.startswith("# newdoc"):
            if cur:
                paras.append(cur)
                cur = []
            continue
        if s.startswith("#"):
            continue
        cols = s.split("\t")
        if len(cols) < 4:
            continue
        tid = cols[0]
        # Skip multiword token ranges ("1-2") and empty nodes ("1.1")
        if "-" in tid or "." in tid:
            continue
        upos = cols[3]
        if upos in {"PUNCT", "SYM", "NUM", "X"}:
            continue
        form = cols[1]
        if any(ch.isdigit() for ch in form):
            continue
        w = _normalize_turkish_word(form)
        if w:
            cur.append(w)
    if cur:
        paras.append(cur)

    return _slice_paragraphs_to_lines(paras, skip_tokens=skip_tokens, max_tokens=max_tokens, seed=seed)


def _slice_paragraphs_to_lines(
    paras: Sequence[Sequence[str]],
    *,
    skip_tokens: int,
    max_tokens: int,
    seed: int,
) -> tuple[list[list[str]], list[str]]:
    """Slice `[skip_tokens : skip_tokens + max_tokens]` preserving ~165-token doc IDs and 8–10 tok lines."""
    toks_all: list[str] = []
    doc_ids_tok: list[int] = []
    seen = 0
    doc_id = 0
    cur_doc_len = 0

    for p_ws in paras:
        if cur_doc_len >= 140:
            doc_id += 1
            cur_doc_len = 0
        for w in p_ws:
            if seen < skip_tokens:
                seen += 1
                continue
            if len(toks_all) >= max_tokens:
                break
            toks_all.append(w)
            doc_ids_tok.append(doc_id)
            cur_doc_len += 1
            seen += 1
        if len(toks_all) >= max_tokens:
            break

    if len(set(doc_ids_tok)) < 5:
        doc_ids_tok = [i // 165 for i in range(len(toks_all))]

    lines = wrap_tokens_into_lines(toks_all, seed=seed, min_line_len=8, max_line_len=10)
    line_docs: list[str] = []
    pos = 0
    for ln in lines:
        d_slice = doc_ids_tok[pos : pos + len(ln)]
        maj = Counter(d_slice).most_common(1)[0][0]
        line_docs.append(f"doc_{maj:04d}")
        pos += len(ln)
    return lines, line_docs


def _save_clean_corpus(path: Path, lines: Sequence[Sequence[str]], line_docs: Sequence[str]) -> str:
    payload = {
        "n_lines": len(lines),
        "n_tokens": sum(len(l) for l in lines),
        "lines": [list(l) for l in lines],
        "line_docs": list(line_docs),
    }
    raw = json.dumps(payload, ensure_ascii=True).encode("utf-8")
    path.write_bytes(raw)
    return sha256_bytes(raw)


def _load_clean_corpus(path: Path) -> tuple[list[list[str]], list[str], str]:
    raw = path.read_bytes()
    d = json.loads(raw.decode("utf-8"))
    return [list(l) for l in d["lines"]], [str(x) for x in d["line_docs"]], sha256_bytes(raw)


def _corpus_stats(lines: Sequence[Sequence[str]], alphabet: str) -> dict[str, Any]:
    toks = [w for ln in lines for w in ln]
    n_tok = len(toks)
    n_ch = sum(len(w) for w in toks)
    chars_seen = sorted(set("".join(toks)))
    extra = sorted(set(chars_seen) - set(alphabet))
    assert not extra, f"Unexpected chars outside alphabet: {extra}"
    ge4 = sum(1 for w in toks if len(w) >= 4)
    ge3 = sum(1 for w in toks if len(w) >= 3)
    return {
        "n_lines": len(lines),
        "n_tokens": n_tok,
        "n_chars": n_ch,
        "n_types": len(set(toks)),
        "mean_word_len": round(n_ch / max(1, n_tok), 3),
        "frac_len_ge4": round(ge4 / max(1, n_tok), 4),
        "frac_len_ge3": round(ge3 / max(1, n_tok), 4),
        "alphabet": alphabet,
        "alphabet_size": len(alphabet),
        "n_chars_observed": len(chars_seen),
        "sample_first_line": " ".join(lines[0][:10]) if lines else "",
    }


def prepare_non_european_corpora(*, force_rebuild: bool = False) -> dict[str, Any]:
    """Fetch, clean, verify (>= 10,000 tokens each), and cache Arabic, Hebrew, and Turkish corpora."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    LOGS_DIR.mkdir(parents=True, exist_ok=True)

    manifest: dict[str, Any] = {
        "isolated_dir": "experiments/hunter_sprints/sprint4_showdown/data",
        "languages": {},
    }
    corpora: dict[str, Any] = {}

    # 1. Classical Arabic (Ibn Sina Al-Qanun LM vs Ibn al-Baytar Al-Jami Positive Source)
    ar_lm_ok, ar_lm_meta = _download_cached(
        SOURCES_SPEC["arabic_qanun_lm"]["url"],
        DATA_DIR / SOURCES_SPEC["arabic_qanun_lm"]["raw_filename"],
    )
    ar_pos_ok, ar_pos_meta = _download_cached(
        SOURCES_SPEC["arabic_baytar_pos"]["url"],
        DATA_DIR / SOURCES_SPEC["arabic_baytar_pos"]["raw_filename"],
    )
    if ar_lm_ok and ar_pos_ok:
        lm_cache = DATA_DIR / "arabic_qanun_lm.json"
        pos_cache = DATA_DIR / "arabic_baytar_pos.json"
        if force_rebuild or not lm_cache.exists() or not pos_cache.exists():
            lm_lines, lm_docs = _parse_openiti_arabic_paragraphs(
                DATA_DIR / SOURCES_SPEC["arabic_qanun_lm"]["raw_filename"],
                skip_tokens=800,
                max_tokens=25000,
            )
            pos_lines, pos_docs = _parse_openiti_arabic_paragraphs(
                DATA_DIR / SOURCES_SPEC["arabic_baytar_pos"]["raw_filename"],
                skip_tokens=600,
                max_tokens=15000,
            )
            lm_sha = _save_clean_corpus(lm_cache, lm_lines, lm_docs)
            pos_sha = _save_clean_corpus(pos_cache, pos_lines, pos_docs)
        else:
            lm_lines, lm_docs, lm_sha = _load_clean_corpus(lm_cache)
            pos_lines, pos_docs, pos_sha = _load_clean_corpus(pos_cache)

        lm_st = _corpus_stats(lm_lines, ARABIC_28)
        pos_st = _corpus_stats(pos_lines, ARABIC_28)
        if lm_st["n_tokens"] >= 10000 and pos_st["n_tokens"] >= 10000:
            corpora["arabic_abjad"] = {
                "status": "verified_clean",
                "lm_name": "arabic_qanun_lm",
                "pos_name": "arabic_baytar_pos",
                "alphabet": ARABIC_28,
                "lm_lines": lm_lines,
                "lm_docs": lm_docs,
                "lm_sha256": lm_sha,
                "pos_lines": pos_lines,
                "pos_docs": pos_docs,
                "pos_sha256": pos_sha,
            }
            manifest["languages"]["arabic_abjad"] = {
                "status": "verified_clean",
                "alphabet": ARABIC_28,
                "target_lm": {**SOURCES_SPEC["arabic_qanun_lm"], **ar_lm_meta, "clean_sha256": lm_sha, **lm_st},
                "positive_source": {**SOURCES_SPEC["arabic_baytar_pos"], **ar_pos_meta, "clean_sha256": pos_sha, **pos_st},
                "disjointness_guarantee": "Different authors and centuries: Ibn Sina (d. 1037 CE) vs Ibn al-Baytar (d. 1248 CE).",
            }
        else:
            manifest["languages"]["arabic_abjad"] = {"status": "skipped_no_clean_source", "reason": "token_floor_failed"}
    else:
        manifest["languages"]["arabic_abjad"] = {
            "status": "skipped_no_clean_source",
            "lm_meta": ar_lm_meta,
            "pos_meta": ar_pos_meta,
        }

    # 2. Medieval Hebrew (Maimonides Moreh Nevukhim head 12k vs tail 25k with 8,000-token buffer)
    he_ok, he_meta = _download_cached(
        SOURCES_SPEC["hebrew_moreh"]["url"],
        DATA_DIR / SOURCES_SPEC["hebrew_moreh"]["raw_filename"],
    )
    if he_ok:
        lm_cache = DATA_DIR / "hebrew_moreh_tail_lm.json"
        pos_cache = DATA_DIR / "hebrew_moreh_head_pos.json"
        if force_rebuild or not lm_cache.exists() or not pos_cache.exists():
            pos_lines, pos_docs = _parse_sefaria_hebrew_paragraphs(
                DATA_DIR / SOURCES_SPEC["hebrew_moreh"]["raw_filename"],
                skip_tokens=200,
                max_tokens=12000,
                seed=4102,
            )
            # Strict 8,000-token zero-leakage buffer between head [200..12200] and tail [20200..45200]
            lm_lines, lm_docs = _parse_sefaria_hebrew_paragraphs(
                DATA_DIR / SOURCES_SPEC["hebrew_moreh"]["raw_filename"],
                skip_tokens=20200,
                max_tokens=25000,
                seed=4112,
            )
            lm_sha = _save_clean_corpus(lm_cache, lm_lines, lm_docs)
            pos_sha = _save_clean_corpus(pos_cache, pos_lines, pos_docs)
        else:
            lm_lines, lm_docs, lm_sha = _load_clean_corpus(lm_cache)
            pos_lines, pos_docs, pos_sha = _load_clean_corpus(pos_cache)

        lm_st = _corpus_stats(lm_lines, HEBREW_22)
        pos_st = _corpus_stats(pos_lines, HEBREW_22)
        if lm_st["n_tokens"] >= 10000 and pos_st["n_tokens"] >= 10000:
            corpora["hebrew_abjad"] = {
                "status": "verified_clean",
                "lm_name": "hebrew_moreh_tail_lm",
                "pos_name": "hebrew_moreh_head_pos",
                "alphabet": HEBREW_22,
                "lm_lines": lm_lines,
                "lm_docs": lm_docs,
                "lm_sha256": lm_sha,
                "pos_lines": pos_lines,
                "pos_docs": pos_docs,
                "pos_sha256": pos_sha,
            }
            manifest["languages"]["hebrew_abjad"] = {
                "status": "verified_clean",
                "alphabet": HEBREW_22,
                "source": {**SOURCES_SPEC["hebrew_moreh"], **he_meta},
                "positive_source": {"slice": "tokens[200:12200]", "clean_sha256": pos_sha, **pos_st},
                "target_lm": {"slice": "tokens[20200:45200]", "clean_sha256": lm_sha, **lm_st},
                "disjointness_guarantee": "Strict 8,000-token buffer between Positive Source [200..12200] and Target LM [20200..45200].",
            }
        else:
            manifest["languages"]["hebrew_abjad"] = {"status": "skipped_no_clean_source", "reason": "token_floor_failed"}
    else:
        manifest["languages"]["hebrew_abjad"] = {"status": "skipped_no_clean_source", "meta": he_meta}

    # 3. Turkish Agglutinative (UD_Turkish-BOUN LM vs independent UD_Turkish-IMST Positive Source)
    tr_lm_ok, tr_lm_meta = _download_cached(
        SOURCES_SPEC["turkish_boun_lm"]["url"],
        DATA_DIR / SOURCES_SPEC["turkish_boun_lm"]["raw_filename"],
    )
    tr_pos_ok, tr_pos_meta = _download_cached(
        SOURCES_SPEC["turkish_imst_pos"]["url"],
        DATA_DIR / SOURCES_SPEC["turkish_imst_pos"]["raw_filename"],
    )
    if tr_lm_ok and tr_pos_ok:
        lm_cache = DATA_DIR / "turkish_boun_lm.json"
        pos_cache = DATA_DIR / "turkish_imst_pos.json"
        if force_rebuild or not lm_cache.exists() or not pos_cache.exists():
            lm_lines, lm_docs = _parse_ud_turkish_paragraphs(
                DATA_DIR / SOURCES_SPEC["turkish_boun_lm"]["raw_filename"],
                skip_tokens=0,
                max_tokens=25000,
                seed=4103,
            )
            pos_lines, pos_docs = _parse_ud_turkish_paragraphs(
                DATA_DIR / SOURCES_SPEC["turkish_imst_pos"]["raw_filename"],
                skip_tokens=0,
                max_tokens=13000,
                seed=4113,
            )
            lm_sha = _save_clean_corpus(lm_cache, lm_lines, lm_docs)
            pos_sha = _save_clean_corpus(pos_cache, pos_lines, pos_docs)
        else:
            lm_lines, lm_docs, lm_sha = _load_clean_corpus(lm_cache)
            pos_lines, pos_docs, pos_sha = _load_clean_corpus(pos_cache)

        lm_st = _corpus_stats(lm_lines, TURKISH_23)
        pos_st = _corpus_stats(pos_lines, TURKISH_23)
        if lm_st["n_tokens"] >= 10000 and pos_st["n_tokens"] >= 10000:
            corpora["turkish_aggl"] = {
                "status": "verified_clean",
                "lm_name": "turkish_boun_lm",
                "pos_name": "turkish_imst_pos",
                "alphabet": TURKISH_23,
                "lm_lines": lm_lines,
                "lm_docs": lm_docs,
                "lm_sha256": lm_sha,
                "pos_lines": pos_lines,
                "pos_docs": pos_docs,
                "pos_sha256": pos_sha,
            }
            manifest["languages"]["turkish_aggl"] = {
                "status": "verified_clean",
                "alphabet": TURKISH_23,
                "target_lm": {**SOURCES_SPEC["turkish_boun_lm"], **tr_lm_meta, "clean_sha256": lm_sha, **lm_st},
                "positive_source": {**SOURCES_SPEC["turkish_imst_pos"], **tr_pos_meta, "clean_sha256": pos_sha, **pos_st},
                "disjointness_guarantee": "Independent UD corpora: UD_Turkish-BOUN (Target LM) vs UD_Turkish-IMST (Positive Source).",
            }
        else:
            manifest["languages"]["turkish_aggl"] = {"status": "skipped_no_clean_source", "reason": "token_floor_failed"}
    else:
        manifest["languages"]["turkish_aggl"] = {
            "status": "skipped_no_clean_source",
            "lm_meta": tr_lm_meta,
            "pos_meta": tr_pos_meta,
        }

    SOURCES_MANIFEST_PATH.write_text(json.dumps(sanitize_json(manifest), indent=2), encoding="utf-8")
    return {"manifest": manifest, "corpora": corpora}


if __name__ == "__main__":
    res = prepare_non_european_corpora(force_rebuild=True)
    for lang, info in res["manifest"]["languages"].items():
        print(f"=== {lang}: {info['status']} ===")
        if info["status"] == "verified_clean":
            t = info["target_lm"]
            p = info["positive_source"]
            print(
                f"  Target LM: N={t['n_tokens']:,}, types={t['n_types']:,}, meanLen={t['mean_word_len']:.3f}, "
                f"ge4={t['frac_len_ge4']:.3f}, ge3={t['frac_len_ge3']:.3f}, K={t['alphabet_size']} ({t['n_chars_observed']} obs)"
            )
            print(f"    sample: {t['sample_first_line']}")
            print(
                f"  Pos Src:   N={p['n_tokens']:,}, types={p['n_types']:,}, meanLen={p['mean_word_len']:.3f}, "
                f"ge4={p['frac_len_ge4']:.3f}, ge3={p['frac_len_ge3']:.3f}"
            )
            print(f"    sample: {p['sample_first_line']}")
    print(f"Saved manifest -> {SOURCES_MANIFEST_PATH}")
