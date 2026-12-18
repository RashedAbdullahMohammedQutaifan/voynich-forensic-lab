"""Reusable corpus loaders, physical-leaf helpers, and slicing built on canonical.json."""

from __future__ import annotations

import json
import re
from collections import defaultdict
from pathlib import Path
from typing import Any

import polars as pl

from prep.clean import DEFAULT_OUTPUT_PATH, get_h3_within_scribe_slices, to_polars

_LEAF_STEM_RE = re.compile(r"^(f\d+)")


def physical_folio_stem(page_folio: str) -> str:
    """Map page-level folio ID (e.g. 'f58r', 'f58v', 'f72v3') to its physical stem ('f58', 'f72')."""
    text = str(page_folio).strip()
    if text.startswith("leaf_"):
        text = text[5:]
    m = _LEAF_STEM_RE.match(text)
    return m.group(1) if m else text


def physical_leaf_id(page_folio: str) -> str:
    """Map page-level folio ID (e.g. 'f58r'/'f58v', 'f72r1'/'f72v3') to canonical 'leaf_f58'/'leaf_f72'."""
    stem = physical_folio_stem(page_folio)
    return stem if stem.startswith("leaf_") else f"leaf_{stem}"


def add_physical_leaf_column(df: pl.DataFrame) -> pl.DataFrame:
    """Append canonical `physical_leaf_id` and `physical_folio` string columns using native Polars expressions."""
    return df.with_columns(
        pl.col("folio").str.extract(r"^(f\d+)", 1).fill_null(pl.col("folio")).alias("physical_folio")
    ).with_columns(
        (pl.lit("leaf_") + pl.col("physical_folio")).alias("physical_leaf_id")
    )


def summarize_hands_pages_and_leaves(
    canonical_data: dict[str, Any],
    *,
    running_text_only: bool = False,
    exclude_illegible: bool = False,
) -> dict[str, dict[str, Any]]:
    """Return exact page counts and physical-leaf counts per Davis hand (and H3_A vs H3_B split)."""
    by_group: dict[str, dict[str, Any]] = defaultdict(
        lambda: {"pages": set(), "leaves": set(), "leaf_stems": set(), "tokens": 0}
    )

    def _leaf_sort_key(leaf_str: str) -> tuple[int, str]:
        stem = physical_folio_stem(leaf_str)
        return (int(stem[1:]) if stem.startswith("f") and stem[1:].isdigit() else 99999, leaf_str)

    for t in canonical_data["tokens"]:
        if running_text_only and not t["is_running_text"]:
            continue
        if exclude_illegible and t["has_illegible"]:
            continue
        hand = str(t["hand"])
        folio = str(t["folio"])
        leaf = physical_leaf_id(folio)
        stem = physical_folio_stem(folio)
        for key in (hand,):
            d = by_group[key]
            d["pages"].add(folio)
            d["leaves"].add(leaf)
            d["leaf_stems"].add(stem)
            d["tokens"] += 1
        if hand == "H3":
            cur = str(t["currier"])
            subkey = f"H3_{cur}"
            d = by_group[subkey]
            d["pages"].add(folio)
            d["leaves"].add(leaf)
            d["leaf_stems"].add(stem)
            d["tokens"] += 1

    out: dict[str, dict[str, Any]] = {}
    for k in sorted(by_group.keys()):
        d = by_group[k]
        out[k] = {
            "n_tokens": int(d["tokens"]),
            "n_pages": len(d["pages"]),
            "n_physical_leaves": len(d["leaves"]),
            "pages": sorted(d["pages"], key=_leaf_sort_key),
            "physical_leaves": sorted(d["leaves"], key=_leaf_sort_key),
            "physical_folio_stems": sorted(d["leaf_stems"], key=_leaf_sort_key),
        }
    return out


def load_canonical(path: str | Path = DEFAULT_OUTPUT_PATH) -> dict[str, Any]:
    """Load data/processed/canonical.json."""
    return json.loads(Path(path).read_text(encoding="utf-8"))


def load_canonical_polars(path: str | Path = DEFAULT_OUTPUT_PATH) -> pl.DataFrame:
    """Load canonical.json directly into a typed Polars DataFrame with `physical_leaf_id`."""
    return add_physical_leaf_column(to_polars(load_canonical(path)))


__all__ = [
    "physical_folio_stem",
    "physical_leaf_id",
    "add_physical_leaf_column",
    "summarize_hands_pages_and_leaves",
    "load_canonical",
    "load_canonical_polars",
    "get_h3_within_scribe_slices",
    "to_polars",
]
