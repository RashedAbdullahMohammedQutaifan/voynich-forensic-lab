"""Hunter Mode Stage 4 ("The Final Showdown") — Isolated Package Core.

Strictly isolated under `experiments/hunter_sprints/sprint4_showdown/`.
Zero modifications to `claims/ledger.csv`, `registry/*`, `corpus/*`, `tests/*`,
or any locked E1–E4 / Sprint 1–3 files.
"""

from __future__ import annotations

import csv
import math
from pathlib import Path
from typing import Any

import numpy as np

from experiments.e2_decisive_controls.common import (
    CANONICAL_V101_PATH,
    CANONICAL_ZL_PATH,
    load_canonical,
)
from experiments.e4_cryptanalysis.controls_e4 import LabeledCorpus

SPRINT4_DIR = Path(__file__).resolve().parent
REPO_ROOT = SPRINT4_DIR.parents[2]
DATA_DIR = SPRINT4_DIR / "data"
LOGS_DIR = SPRINT4_DIR / "logs"
FIGURES_DIR = SPRINT4_DIR / "figures"
LEDGER_CSV_PATH = LOGS_DIR / "sprint4_metrics_ledger.csv"
SOURCES_MANIFEST_PATH = LOGS_DIR / "sources_manifest.json"

# Deterministic pre-registered seed schedules
SEED_PRIMARY: int = 42
SEEDS_FOLLOWUP_5: tuple[int, ...] = tuple(range(42, 47))  # 42..46
SEEDS_10: tuple[int, ...] = tuple(range(42, 52))          # 42..51

LEDGER_COLUMNS: tuple[str, ...] = (
    "Claim_ID",
    "Track",
    "Metric",
    "Value",
    "CI_or_SD",
    "p_value",
    "q_BH_FDR",
    "Script_Path",
    "Seed",
    "Raw_Stdout_File",
)


def sanitize_json(obj: Any) -> Any:
    """Recursively convert NumPy types & non-finite floats into strict JSON-safe primitives."""
    if isinstance(obj, (float, np.floating)):
        v = float(obj)
        return None if (math.isnan(v) or math.isinf(v)) else v
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, Path):
        return str(obj).replace("\\", "/")
    if isinstance(obj, dict):
        return {str(k): sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [sanitize_json(v) for v in obj]
    return obj


def append_sprint4_ledger_rows(rows: list[dict[str, Any]], *, replace_track: str | None = None) -> None:
    """Write or update isolated Sprint 4 metrics ledger without touching locked claims/ledger.csv."""
    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    existing: list[dict[str, str]] = []
    if LEDGER_CSV_PATH.exists():
        with LEDGER_CSV_PATH.open("r", encoding="utf-8", newline="") as fh:
            reader = csv.DictReader(fh)
            for r in reader:
                if replace_track is not None and r.get("Track") == replace_track:
                    continue
                existing.append(r)

    with LEDGER_CSV_PATH.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(LEDGER_COLUMNS))
        writer.writeheader()
        for r in existing:
            writer.writerow({k: r.get(k, "") for k in LEDGER_COLUMNS})
        for r in rows:
            clean = {k: str(r.get(k, "")) for k in LEDGER_COLUMNS}
            for pcol in ("p_value", "q_BH_FDR"):
                if clean[pcol].strip() in ("0", "0.0", "0.0000", "p = 0.0000", "p=0.0000"):
                    raise ValueError(
                        f"Forbidden zero p-value string in ledger row {clean['Claim_ID']}: {clean[pcol]!r}"
                    )
            writer.writerow(clean)


def load_voynich_units_sprint4(alphabet: str = "ZL3b") -> dict[str, LabeledCorpus]:
    """Load clean running Voynich units with per-line folio IDs (`ZL3b` or `v101`).

    Units loaded:
      - `CurrierB_full` (all Currier B running text)
      - `CurrierA_full` (all Currier A running text)
      - `H2_B` (Currier B, Hand H2)
      - `H3_B` (Currier B, Hand H3)
      - `H1_A` (Currier A, Hand H1)
      - `Q20_Starred_B` (Currier B, quire=T, hand=H3)
      - `Q13_Bio_B` (Currier B, quire=M, hand=H2)
    """
    assert alphabet in ("ZL3b", "v101"), f"Unsupported alphabet: {alphabet}"
    canon_path = CANONICAL_ZL_PATH if alphabet == "ZL3b" else CANONICAL_V101_PATH
    canon = load_canonical(canon_path)
    src_sha = str(canon["source_sha256"])
    tok_alpha = "eva" if alphabet == "ZL3b" else "v101"

    def _extract_filtered_lines(
        *,
        currier: str | None = None,
        quire: str | None = None,
        hand: str | None = None,
    ) -> tuple[list[list[str]], list[str]]:
        by_line: dict[int, list[dict[str, Any]]] = {}
        order: list[int] = []
        for t in canon["tokens"]:
            if not t["is_running_text"] or t["has_illegible"] or not t["token"]:
                continue
            if currier is not None and t["currier"] != currier:
                continue
            if quire is not None and str(t["quire"]) != quire:
                continue
            if hand is not None and str(t["hand"]) != hand:
                continue
            ls = int(t["line_seq"])
            if ls not in by_line:
                by_line[ls] = []
                order.append(ls)
            by_line[ls].append(t)
        lines: list[list[str]] = []
        folios: list[str] = []
        for ls in order:
            items = by_line[ls]
            lines.append([str(x["token"]) for x in items])
            folios.append(str(items[0]["folio"]))
        return lines, folios

    specs: list[tuple[str, dict[str, str | None], str]] = [
        ("CurrierB_full", {"currier": "B"}, "Full Currier B clean running text"),
        ("CurrierA_full", {"currier": "A"}, "Full Currier A clean running text"),
        ("H2_B", {"currier": "B", "hand": "H2"}, "Currier B Hand H2"),
        ("H3_B", {"currier": "B", "hand": "H3"}, "Currier B Hand H3"),
        ("H1_A", {"currier": "A", "hand": "H1"}, "Currier A Hand H1"),
        ("Q20_Starred_B", {"currier": "B", "quire": "T", "hand": "H3"}, "Q20 Starred-B (quire=T, hand=H3, Currier B)"),
        ("Q13_Bio_B", {"currier": "B", "quire": "M", "hand": "H2"}, "Q13 Bio-B (quire=M, hand=H2, Currier B)"),
    ]

    units: dict[str, LabeledCorpus] = {}
    for slug, flt, desc in specs:
        lns, fols = _extract_filtered_lines(**flt)
        nt = sum(len(l) for l in lns)
        uid = f"Voy_{alphabet}_{slug}"
        units[uid] = LabeledCorpus(
            corpus_id=uid,
            ground_truth_has_language=None,
            language="UNKNOWN_VOYNICH",
            seed=0,
            n_tokens=nt,
            lines=lns,
            metadata={
                "alphabet": tok_alpha,
                "transcription": alphabet,
                "unit_slug": slug,
                "n_lines": len(lns),
                "line_folios": fols,
                "n_folios": len(set(fols)),
                "description": f"{desc} ({alphabet})",
                "source_sha256": src_sha,
            },
        )
    return units


__all__ = [
    "DATA_DIR",
    "FIGURES_DIR",
    "LEDGER_COLUMNS",
    "LEDGER_CSV_PATH",
    "LOGS_DIR",
    "REPO_ROOT",
    "SEED_PRIMARY",
    "SEEDS_10",
    "SEEDS_FOLLOWUP_5",
    "SOURCES_MANIFEST_PATH",
    "SPRINT4_DIR",
    "append_sprint4_ledger_rows",
    "load_voynich_units_sprint4",
    "sanitize_json",
]
