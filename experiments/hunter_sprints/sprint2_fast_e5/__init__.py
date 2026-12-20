"""Hunter Mode Stage 2 — Fast E5 Turbo (Strictly Isolated from Locked E1–E4 Baseline).

All scripts, logs, caches, and 300 DPI figures live under:
  experiments/hunter_sprints/sprint2_fast_e5/
Zero modifications to claims/ledger.csv, registry/*, corpus/*, tests/*, or E1–E4 scripts.
"""

from __future__ import annotations

from pathlib import Path

SPRINT2_DIR = Path(__file__).resolve().parent
REPO_ROOT = SPRINT2_DIR.parents[2]
LOGS_DIR = SPRINT2_DIR / "logs"
FIGURES_DIR = SPRINT2_DIR / "figures"

# Deterministic seed schedules
SEED_SMOKE: int = 42
SEEDS_POS_10: tuple[int, ...] = tuple(range(42, 52))   # 10 positive-power seeds (42..51)
SEEDS_NEG_30: tuple[int, ...] = tuple(range(42, 72))   # 30 negative anti-hallucination seeds (42..71)
SEEDS_VOY_FOLLOWUP: tuple[int, ...] = tuple(range(42, 47))  # 5 follow-up seeds on elevated Voynich hits

# Evaluation & Hard Qualification Gate thresholds (pre-registered)
N_NULL_EVAL: int = 200
POS_POWER_GATE: float = 0.50
POS_CHAR_ACC_GATE: float = 0.50
POS_BIGRAM_F1_GATE: float = 0.35
FP_UPPER95_GATE: float = 0.10     # Exact 1-sided 95% Clopper-Pearson upper bound: 0/30 -> 0.095034 < 0.10
Z_GATE: float = 4.0
CHAR_COV_GE4_GATE: float = 0.15
LEN_RATIO_GATE: float = 0.70
MIN_DISTINCT_LETTERS: int = 10
MIN_GE4_LARGE: int = 100          # For N >= 3,000 (6,000, N_large, Sloane 4,079, Currier/Scribe)
MIN_GE4_SMALL: int = 25           # For N < 3,000 (1,200, bifolios 1,521..2,432)
MIN_UNIQ_GE4_LARGE: int = 15      # Word-mode anti-memorization type diversity guard (N >= 3,000)
MIN_UNIQ_GE4_SMALL: int = 8       # Word-mode anti-memorization type diversity guard (N < 3,000)
MODEB_MIN_DSHF: float = 0.50      # Cross-boundary delta-bpc floor for Mode B Guard C
VOYNICH_Q_GATE: float = 0.01

# Trigger thresholds for 5-seed Voynich replication
VOY_FOLLOWUP_Z_DSHF: float = 2.5
VOY_FOLLOWUP_CHAR_COV: float = 0.08
