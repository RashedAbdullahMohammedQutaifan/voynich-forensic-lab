"""Unified deterministic IVTFF 2.0 preprocessor -> data/processed/canonical.json.

Explicitly records every filter rule and checksum so token count N never drifts
across experiments. Preserves all 5 scribe hands (H1..H5, explicitly including
H4 zodiac f67-f73 and H5), Currier language tags (A, B, None), quire ($Q),
folio/side (r/v), line slot (INIT, BODY, FINAL), paragraph index, and label vs.
running-text tags (@Lz, @Ln, @Lt, @Cc, @P0).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import polars as pl

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CORPUS_PATH = REPO_ROOT / "corpus" / "ZL3b-n.txt"
DEFAULT_OUTPUT_PATH = REPO_ROOT / "data" / "processed" / "canonical.json"

PREPROCESSOR_VERSION = "1.0.0"

_PAGE_HEADER_RE = re.compile(r"^<(?P<folio>f\d+[rv]\d*)>\s*(?:<!\s*(?P<vars>[^>]*)\s*>)?")
_PAGE_VAR_RE = re.compile(r"\$([A-Za-z])=([^\s>]+)")
_LOCUS_LINE_RE = re.compile(
    r"^<(?P<folio>f\d+[rv]\d*)\.(?P<line>[^,;>]+),(?P<locus>[^;>]+)(?:;(?P<transcriber>[^>]+))?>\s*(?P<text>.*)$"
)
_FOLIO_PARTS_RE = re.compile(r"^f(?P<num>\d+)(?P<side>[rv])(?P<panel>\d*)$")
_INLINE_TAG_RE = re.compile(r"<[^>]*>")
_BRACE_COMMENT_RE = re.compile(r"\{[^}]*\}")
_UNCERTAIN_BRACKET_RE = re.compile(r"\[([^\[\]]+)\]")
_HIGH_ASCII_RE = re.compile(r"@\d+;")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def normalize_hand(raw_hand: str | None) -> str:
    """Normalize IVTFF $H variable into canonical H1..H5 (or H_NONE/H<raw>)."""
    if raw_hand is None or not str(raw_hand).strip():
        return "H_NONE"
    val = str(raw_hand).strip()
    if val in {"1", "2", "3", "4", "5"}:
        return f"H{val}"
    if val.upper().startswith("H") and val[1:] in {"1", "2", "3", "4", "5"}:
        return val.upper()
    return f"H_{val.upper()}"


def normalize_currier(raw_lang: str | None) -> str | None:
    """Normalize IVTFF $L variable strictly into 'A', 'B', or None."""
    if raw_lang is None:
        return None
    val = str(raw_lang).strip().upper()
    if val in {"A", "B"}:
        return val
    return None


def detect_alphabet(first_lines: list[str], fallback: str = "eva") -> str:
    """Detect EVA vs v101 alphabet from the IVTFF header line."""
    for line in first_lines[:10]:
        low = line.lower()
        if "#=ivtff" in low:
            if "v101" in low or "gc" in low or "claston" in low:
                return "v101"
            if "eva" in low:
                return "eva"
    return fallback


def classify_locus(locus_raw: str) -> dict[str, Any]:
    """Classify IVTFF locus code (@P0, +P0, @Lz, @Ln, @Lt, @Cc, =Pt, etc.)."""
    raw = locus_raw.strip()
    prefix = raw[0] if raw and raw[0] in {"@", "+", "*", "=", "&", "-"} else ""
    body = raw[1:] if prefix else raw
    family = body[0].upper() if body else ""
    is_label = family == "L"
    is_paragraph = family == "P"
    is_circular = family == "C"
    is_radial = family == "R"
    is_running_text = is_paragraph or is_circular or is_radial

    if is_label:
        text_class = "label"
    elif is_paragraph:
        text_class = "running_paragraph"
    elif is_circular:
        text_class = "circular_text"
    elif is_radial:
        text_class = "radial_text"
    else:
        text_class = "other"

    return {
        "locus_raw": raw,
        "locus_prefix": prefix,
        "locus_type": body,
        "is_label": is_label,
        "is_running_text": is_running_text,
        "text_class": text_class,
        "starts_paragraph_locus": (prefix in {"@", "*"} and is_paragraph),
    }


def _resolve_brackets(text: str, policy: str = "first_reading") -> tuple[str, bool]:
    """Deterministically resolve IVTFF uncertain brackets like [a:o]."""
    had_uncertain = False

    def _repl(match: re.Match[str]) -> str:
        nonlocal had_uncertain
        had_uncertain = True
        options = match.group(1).split(":")
        if policy == "first_reading":
            return options[0]
        if policy == "drop":
            return ""
        raise ValueError(f"Unsupported uncertain_bracket_policy: {policy!r}")

    resolved = _UNCERTAIN_BRACKET_RE.sub(_repl, text)
    return resolved, had_uncertain


def clean_token_text(
    raw_token: str,
    *,
    alphabet: str,
    uncertain_bracket_policy: str = "first_reading",
) -> tuple[str, bool, bool]:
    """Clean a single raw IVTFF token according to alphabet-aware rules.

    Order of operations:
      1. Resolve IVTFF uncertain brackets [a:b] via uncertain_bracket_policy.
      2. Strip ligature braces '{' and '}' while preserving inner glyphs ({ck}eo -> ckeo).
      3. Apply alphabet-specific normalization (EVA a-z vs v101 multi-symbol charset).

    Returns (clean_token, has_uncertain, has_illegible).
    """
    resolved, has_uncertain = _resolve_brackets(raw_token, policy=uncertain_bracket_policy)
    resolved = resolved.replace("{", "").replace("}", "")
    if alphabet == "eva":
        has_illegible = ("?" in resolved) or ("*" in resolved)
        cleaned = _HIGH_ASCII_RE.sub("", resolved)
        cleaned = cleaned.replace("!", "").replace("%", "").replace("'", "").strip()
        cleaned = re.sub(r"[^a-z]", "", cleaned.lower())
        return cleaned, has_uncertain, has_illegible

    if alphabet == "v101":
        # v101 uses digits (0-9), letters (a-zA-Z), and symbols (!, +, #, (, &) as genuine glyphs.
        has_illegible = "?" in resolved
        cleaned = re.sub(r"\s+", "", resolved.strip())
        return cleaned, has_uncertain, has_illegible

    raise ValueError(f"Unsupported alphabet: {alphabet!r}")


def parse_ivtff(
    ivtff_path: str | Path,
    *,
    alphabet: str | None = None,
    transcriber_filter: str | None = None,
    uncertain_bracket_policy: str = "first_reading",
    split_on_comma: bool = True,
) -> dict[str, Any]:
    """Parse an IVTFF 2.0 transcription file into a deterministic canonical dictionary."""
    path = Path(ivtff_path)
    raw_text = path.read_text(encoding="utf-8", errors="replace")
    lines = raw_text.splitlines()
    detected_alphabet = alphabet or detect_alphabet(lines, fallback="eva")
    source_sha = sha256_file(path)

    filter_rules: dict[str, Any] = {
        "preprocessor_version": PREPROCESSOR_VERSION,
        "alphabet": detected_alphabet,
        "transcriber_filter": transcriber_filter,
        "uncertain_bracket_policy": uncertain_bracket_policy,
        "split_on_comma": split_on_comma,
        "strip_inline_angle_tags": True,
        "preserve_ligature_brace_glyphs": True,
        "drop_empty_tokens": True,
        "preserve_all_hands": ["H1", "H2", "H3", "H4", "H5"],
        "preserve_currier_values": ["A", "B", None],
        "line_slot_rule": "len==1 -> INIT (is_line_final=True); idx==0 -> INIT; idx==len-1 -> FINAL; else BODY",
    }

    folio_meta: dict[str, dict[str, Any]] = {}
    paragraph_counters: dict[str, int] = {}
    tokens: list[dict[str, Any]] = []
    line_seq = 0

    sep_pattern = re.compile(r"[.,\s]+") if split_on_comma else re.compile(r"[.\s]+")

    for raw_line in lines:
        stripped = raw_line.strip()
        if not stripped or stripped.startswith("#"):
            continue

        # 1. Check folio/page metadata header
        if not re.match(r"^<f\d+[rv]\d*\.", stripped):
            m_page = _PAGE_HEADER_RE.match(stripped)
            if m_page:
                folio = m_page.group("folio")
                vars_str = m_page.group("vars") or ""
                parsed_vars = dict(_PAGE_VAR_RE.findall(vars_str))
                f_parts = _FOLIO_PARTS_RE.match(folio)
                folio_meta[folio] = {
                    "folio": folio,
                    "folio_num": int(f_parts.group("num")) if f_parts else None,
                    "side": f_parts.group("side") if f_parts else None,
                    "panel": f_parts.group("panel") if f_parts else "",
                    "quire": parsed_vars.get("Q"),
                    "page_in_quire": parsed_vars.get("P"),
                    "bifolio": parsed_vars.get("B"),
                    "illustration": parsed_vars.get("I"),
                    "currier": normalize_currier(parsed_vars.get("L")),
                    "hand": normalize_hand(parsed_vars.get("H")),
                    "hand_raw": parsed_vars.get("H"),
                    "extra_vars": parsed_vars,
                }
                paragraph_counters.setdefault(folio, 0)
            continue

        # 2. Parse locus text line
        m_loc = _LOCUS_LINE_RE.match(stripped)
        if not m_loc:
            continue

        transcriber = m_loc.group("transcriber")
        if transcriber_filter is not None and transcriber != transcriber_filter:
            continue

        folio = m_loc.group("folio")
        line_id = m_loc.group("line").strip()
        locus_info = classify_locus(m_loc.group("locus"))
        raw_content = m_loc.group("text").strip()

        f_parts = _FOLIO_PARTS_RE.match(folio)
        meta = folio_meta.get(
            folio,
            {
                "folio": folio,
                "folio_num": int(f_parts.group("num")) if f_parts else None,
                "side": f_parts.group("side") if f_parts else None,
                "panel": f_parts.group("panel") if f_parts else "",
                "quire": None,
                "page_in_quire": None,
                "bifolio": None,
                "illustration": None,
                "currier": None,
                "hand": "H_NONE",
                "hand_raw": None,
                "extra_vars": {},
            },
        )

        # Track paragraph index per folio (avoid double-counting @P0 + <%>)
        starts_para = locus_info["starts_paragraph_locus"] or ("<%>" in raw_content)
        if locus_info["text_class"] == "running_paragraph":
            if starts_para or paragraph_counters.get(folio, 0) == 0:
                paragraph_counters[folio] = paragraph_counters.get(folio, 0) + 1
            para_idx: int | None = paragraph_counters[folio]
        else:
            para_idx = None

        # Strip inline angle-bracket tags (<%>, <$>, <->, <!comment>).
        # Keep {...} braces until token-level cleaning so [a:{b}] resolves cleanly without deleting ligatures.
        content_no_comments = raw_content.replace("<->", ".")
        content_no_comments = _INLINE_TAG_RE.sub("", content_no_comments).strip()
        if not content_no_comments:
            continue

        raw_parts = [p for p in sep_pattern.split(content_no_comments) if p]
        cleaned_line_items: list[tuple[str, str, bool, bool]] = []
        for part in raw_parts:
            clean_tok, has_unc, has_ill = clean_token_text(
                part,
                alphabet=detected_alphabet,
                uncertain_bracket_policy=uncertain_bracket_policy,
            )
            if not clean_tok:
                continue
            cleaned_line_items.append((part, clean_tok, has_unc, has_ill))

        if not cleaned_line_items:
            continue

        line_seq += 1
        line_len = len(cleaned_line_items)
        for idx, (tok_raw, tok_clean, has_unc, has_ill) in enumerate(cleaned_line_items):
            if line_len == 1:
                line_slot = "INIT"
                is_init, is_final = True, True
            elif idx == 0:
                line_slot = "INIT"
                is_init, is_final = True, False
            elif idx == line_len - 1:
                line_slot = "FINAL"
                is_init, is_final = False, True
            else:
                line_slot = "BODY"
                is_init, is_final = False, False

            tokens.append(
                {
                    "token_id": len(tokens) + 1,
                    "folio": folio,
                    "folio_num": meta["folio_num"],
                    "side": meta["side"],
                    "panel": meta["panel"],
                    "quire": meta["quire"],
                    "illustration": meta["illustration"],
                    "hand": meta["hand"],
                    "currier": meta["currier"],
                    "locus_raw": locus_info["locus_raw"],
                    "locus_type": locus_info["locus_type"],
                    "text_class": locus_info["text_class"],
                    "is_label": locus_info["is_label"],
                    "is_running_text": locus_info["is_running_text"],
                    "paragraph_index": para_idx,
                    "line_id": line_id,
                    "line_seq": line_seq,
                    "token_index_in_line": idx,
                    "line_token_count": line_len,
                    "line_slot": line_slot,
                    "is_line_initial": is_init,
                    "is_line_final": is_final,
                    "token_raw": tok_raw,
                    "token": tok_clean,
                    "token_len": len(tok_clean),
                    "has_uncertain": has_unc,
                    "has_illegible": has_ill,
                }
            )

    # Deterministic summary & token-stream SHA256 to prevent N drift across scripts
    token_stream_hash = hashlib.sha256(
        "\n".join(f"{t['folio']}|{t['line_id']}|{t['locus_raw']}|{t['token']}" for t in tokens).encode("utf-8")
    ).hexdigest()

    hand_counts = dict(sorted(Counter(t["hand"] for t in tokens).items()))
    currier_counts = dict(sorted(Counter(str(t["currier"]) for t in tokens).items()))
    slot_counts = dict(sorted(Counter(t["line_slot"] for t in tokens).items()))
    locus_counts = dict(sorted(Counter(t["locus_type"] for t in tokens).items()))
    clean_tokens_n = sum(1 for t in tokens if not t["has_illegible"])

    h3_a_n = sum(1 for t in tokens if t["hand"] == "H3" and t["currier"] == "A")
    h3_b_n = sum(1 for t in tokens if t["hand"] == "H3" and t["currier"] == "B")

    return {
        "schema_version": "1.0",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "source_file": path.name,
        "source_path": str(path).replace("\\", "/"),
        "source_sha256": source_sha,
        "canonical_token_stream_sha256": token_stream_hash,
        "filter_rules": filter_rules,
        "summary": {
            "total_folios_in_headers": len(folio_meta),
            "total_folios_with_tokens": len({t["folio"] for t in tokens}),
            "total_lines": line_seq,
            "token_count_N": len(tokens),
            "token_count_no_illegible": clean_tokens_n,
            "unique_types": len({t["token"] for t in tokens}),
            "counts_by_hand": hand_counts,
            "counts_by_currier": currier_counts,
            "counts_by_line_slot": slot_counts,
            "counts_by_locus_type": locus_counts,
            "label_token_count": sum(1 for t in tokens if t["is_label"]),
            "running_text_token_count": sum(1 for t in tokens if t["is_running_text"]),
            "h3_within_scribe_counts": {"H3_A": h3_a_n, "H3_B": h3_b_n},
        },
        "tokens": tokens,
    }


def get_h3_within_scribe_slices(
    canonical_data: dict[str, Any],
    *,
    running_text_only: bool = True,
    exclude_illegible: bool = True,
) -> dict[str, Any]:
    """Built-in helper slicing the natural within-scribe control: H3(Currier A) vs H3(Currier B)."""
    tokens = canonical_data["tokens"]

    def _keep(tok: dict[str, Any], currier_val: str) -> bool:
        if tok["hand"] != "H3" or tok["currier"] != currier_val:
            return False
        if running_text_only and not tok["is_running_text"]:
            return False
        if exclude_illegible and tok["has_illegible"]:
            return False
        return True

    h3_a = [t for t in tokens if _keep(t, "A")]
    h3_b = [t for t in tokens if _keep(t, "B")]
    return {
        "H3_A": h3_a,
        "H3_B": h3_b,
        "summary": {
            "running_text_only": running_text_only,
            "exclude_illegible": exclude_illegible,
            "n_H3_A": len(h3_a),
            "n_H3_B": len(h3_b),
            "folios_H3_A": sorted({t["folio"] for t in h3_a}),
            "folios_H3_B": sorted({t["folio"] for t in h3_b}),
            "quires_H3_A": sorted({str(t["quire"]) for t in h3_a if t["quire"] is not None}),
            "quires_H3_B": sorted({str(t["quire"]) for t in h3_b if t["quire"] is not None}),
        },
    }


def to_polars(canonical_data: dict[str, Any]) -> pl.DataFrame:
    """Convert canonical tokens list into a strongly-typed Polars DataFrame."""
    schema = {
        "token_id": pl.Int64,
        "folio": pl.String,
        "folio_num": pl.Int64,
        "side": pl.String,
        "panel": pl.String,
        "quire": pl.String,
        "illustration": pl.String,
        "hand": pl.String,
        "currier": pl.String,
        "locus_raw": pl.String,
        "locus_type": pl.String,
        "text_class": pl.String,
        "is_label": pl.Boolean,
        "is_running_text": pl.Boolean,
        "paragraph_index": pl.Int64,
        "line_id": pl.String,
        "line_seq": pl.Int64,
        "token_index_in_line": pl.Int64,
        "line_token_count": pl.Int64,
        "line_slot": pl.String,
        "is_line_initial": pl.Boolean,
        "is_line_final": pl.Boolean,
        "token_raw": pl.String,
        "token": pl.String,
        "token_len": pl.Int64,
        "has_uncertain": pl.Boolean,
        "has_illegible": pl.Boolean,
    }
    return pl.DataFrame(canonical_data["tokens"], schema=schema)


def write_canonical(
    ivtff_path: str | Path = DEFAULT_CORPUS_PATH,
    output_path: str | Path = DEFAULT_OUTPUT_PATH,
    *,
    alphabet: str | None = None,
    transcriber_filter: str | None = None,
) -> dict[str, Any]:
    """Parse IVTFF file and write deterministic canonical JSON."""
    data = parse_ivtff(
        ivtff_path,
        alphabet=alphabet,
        transcriber_filter=transcriber_filter,
    )
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return data


def main() -> None:
    parser = argparse.ArgumentParser(description="Preprocess IVTFF 2.0 corpus into canonical.json")
    parser.add_argument("--input", type=Path, default=DEFAULT_CORPUS_PATH)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT_PATH)
    parser.add_argument("--alphabet", choices=["eva", "v101"], default=None)
    parser.add_argument("--transcriber", type=str, default=None)
    args = parser.parse_args()

    data = write_canonical(
        args.input,
        args.output,
        alphabet=args.alphabet,
        transcriber_filter=args.transcriber,
    )
    s = data["summary"]
    print(
        f"Canonicalized {args.input.name} ({data['filter_rules']['alphabet']}) -> {args.output} | "
        f"N={s['token_count_N']} (clean={s['token_count_no_illegible']}, types={s['unique_types']}) | "
        f"Hands={s['counts_by_hand']} | Currier={s['counts_by_currier']} | "
        f"H3_A={s['h3_within_scribe_counts']['H3_A']}, H3_B={s['h3_within_scribe_counts']['H3_B']}"
    )


if __name__ == "__main__":
    main()
