"""Experiment E4 — Validity Patch (E4-Val: Tracks E4.1–E4.2) &
Calibrated Active Cryptanalytic Solver (E4-Crypt: Tracks E4.3–E4.4).
"""

from __future__ import annotations

from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
E4_DIR = Path(__file__).resolve().parent
RAW_STDOUT_DIR = REPO_ROOT / "reports" / "raw_stdout"
FIGURES_E4_DIR = REPO_ROOT / "reports" / "figures" / "e4"
E4_CV_QA_DIR = REPO_ROOT / "data" / "processed" / "e4_cv_qa"
IIIF_SCANS_DIR = REPO_ROOT / "data" / "raw" / "iiif_scans"
IIIF_VOYNICH_DIR = IIIF_SCANS_DIR / "voynich"
IIIF_LATIN_14_15C_DIR = IIIF_SCANS_DIR / "latin_control_14_15c"

PAYLOAD_PATH = E4_DIR / "e4_agent_a_payload.json"
E3_PAYLOAD_PATH = REPO_ROOT / "experiments" / "e3_visual_iconographic" / "e3_agent_a_payload.json"
RZ_TABLE_PATH = REPO_ROOT / "corpus" / "rz_dialect_table.csv"
BLIND_ICONOGRAPHY_PATH = REPO_ROOT / "corpus" / "blind_iconography.csv"
ZODIAC_ZAND_PATH = REPO_ROOT / "corpus" / "zandbergen_zodiac_iconography.csv"
PDF_FOLIO_MAP_PATH = REPO_ROOT / "corpus" / "pdf_folio_map.json"
SLOANE_MS3188_PATH = REPO_ROOT / "corpus" / "controls" / "sloane_ms3188_enochian.csv"
MANIFEST_PATH = REPO_ROOT / "corpus" / "manifest.json"
ZL_RAW_PATH = REPO_ROOT / "corpus" / "ZL3b-n.txt"
V101_RAW_PATH = REPO_ROOT / "corpus" / "v101.txt"

HYP_REG_PATH = REPO_ROOT / "registry" / "hypothesis_registry.json"
REG_BASELINE_PATH = REPO_ROOT / "registry" / "regularities_baseline.json"
STATE_HASH_PATH = REPO_ROOT / "registry" / "state_hash.json"
HYP_REG_EXPECTED_SHA = "b3df1ed248832527421f0cffde814f6a0b5e3ae4f69342f8c8d9ae73e94d49c1"

E4_SEEDS_10: tuple[int, ...] = tuple(range(42, 52))
E4_SEEDS_50: tuple[int, ...] = tuple(range(42, 92))
E4_N_PERMS: int = 1000
E4_N_BOOT: int = 2000
E4_N_NULL_SOLVER: int = 200

ICC_HARD_GATE: float = 0.80
UNIFIED_BOX_FILTER: tuple[int, int, int] = (10, 9, 45)
LEGACY_E2_BOX_FILTER: tuple[int, int, int] = (5, 5, 14)

SOLVER_POS_RECOVERY_GATE: float = 0.50
SOLVER_PROMOTION_Z_GATE: float = 4.0
SOLVER_PROMOTION_Q_GATE: float = 0.01

# Strict Italian 14c disjoint split (matching E1 run_e1.py:115)
IT14_HEAD_END: int = 6000
IT14_TAIL_START: int = 6500

# Target sample sizes for E4.3 calibration
SOLVER_SCALES: tuple[int, ...] = (6000, 1200)
