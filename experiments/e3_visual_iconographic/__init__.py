"""Experiment E3 — Consistency Patch, External RZ Codicology, Blind Iconography & Full-MS Physical CV."""

from __future__ import annotations

from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
E3_DIR = Path(__file__).resolve().parent
RAW_STDOUT_DIR = REPO_ROOT / "reports" / "raw_stdout"
FIGURES_E3_DIR = REPO_ROOT / "reports" / "figures" / "e3"
CV_QA_DIR = REPO_ROOT / "data" / "processed" / "e3_cv_qa"
BLIND_IMG_DIR = REPO_ROOT / "data" / "processed" / "e3_blind_visual"
IIIF_SCANS_DIR = REPO_ROOT / "data" / "raw" / "iiif_scans"

PAYLOAD_PATH = E3_DIR / "e3_agent_a_payload.json"
RZ_TABLE_PATH = REPO_ROOT / "corpus" / "rz_dialect_table.csv"
BLIND_ICONOGRAPHY_PATH = REPO_ROOT / "corpus" / "blind_iconography.csv"
PDF_FOLIO_MAP_PATH = REPO_ROOT / "corpus" / "pdf_folio_map.json"
SLOANE_MS3188_PATH = REPO_ROOT / "corpus" / "controls" / "sloane_ms3188_enochian.csv"
MANIFEST_PATH = REPO_ROOT / "corpus" / "manifest.json"

E3_SEEDS_10: tuple[int, ...] = tuple(range(42, 52))
E3_SEEDS_50: tuple[int, ...] = tuple(range(42, 92))
E3_N_PERMS: int = 1000
E3_N_MATCH: int = 6000

CP_UPPER95_MAX: float = 0.10
S6_MEAN_Z_MAX: float = 1.0
ICC_HARD_GATE: float = 0.80
