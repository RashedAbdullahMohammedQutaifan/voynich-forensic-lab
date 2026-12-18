"""Reusable corpus loaders and slicing helpers built on canonical.json."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import polars as pl

from prep.clean import DEFAULT_OUTPUT_PATH, get_h3_within_scribe_slices, to_polars


def load_canonical(path: str | Path = DEFAULT_OUTPUT_PATH) -> dict[str, Any]:
    """Load data/processed/canonical.json."""
    return json.loads(Path(path).read_text(encoding="utf-8"))


def load_canonical_polars(path: str | Path = DEFAULT_OUTPUT_PATH) -> pl.DataFrame:
    """Load canonical.json directly into a typed Polars DataFrame."""
    return to_polars(load_canonical(path))


__all__ = [
    "load_canonical",
    "load_canonical_polars",
    "get_h3_within_scribe_slices",
    "to_polars",
]
