"""Hunter Mode Sprint 4.5 — Technical Closure & Publication Data Export.

Strictly isolated under `experiments/hunter_sprints/sprint4_5_closure/`.
Zero modifications to `claims/ledger.csv`, `registry/*`, `corpus/*`, `src/*`,
`prep/*`, `tests/*`, or any locked E1–E4 / Sprint 1–4 files.
"""

from __future__ import annotations

import csv
import math
import re
from pathlib import Path
from typing import Any, Sequence

import numpy as np
from scipy.stats import t as student_t

SPRINT45_DIR = Path(__file__).resolve().parent
REPO_ROOT = SPRINT45_DIR.parents[2]
LOGS_DIR = SPRINT45_DIR / "logs"
FIGURES_DIR = SPRINT45_DIR / "figures"
LEDGER_CSV_PATH = LOGS_DIR / "sprint4_5_metrics_ledger.csv"

# Deterministic pre-registered seed schedule
SEED_PRIMARY: int = 42
SEED_TUNE: int = 100  # Strictly separated tuning/ablation seed (never reported in 5-seed eval!)
SEEDS_5: tuple[int, ...] = tuple(range(42, 47))  # 42..46 out-of-sample evaluation seeds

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

_FORBIDDEN_ZERO_P_RE = re.compile(r"^\s*(?:p\s*=\s*)?0(?:\.0+)?\s*$", re.IGNORECASE)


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


def mean_ci95_t(values: Sequence[float]) -> dict[str, float]:
    """Compute raw mean, sample SD (ddof=1), and exact 95% Student-t CI."""
    arr = np.asarray(values, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    n = int(len(arr))
    if n == 0:
        return {
            "n": 0,
            "mean": float("nan"),
            "sd": float("nan"),
            "se": float("nan"),
            "ci95_lo": float("nan"),
            "ci95_hi": float("nan"),
            "ci95_half": float("nan"),
        }
    mu = float(np.mean(arr))
    if n == 1:
        return {
            "n": 1,
            "mean": mu,
            "sd": float("nan"),
            "se": float("nan"),
            "ci95_lo": mu,
            "ci95_hi": mu,
            "ci95_half": 0.0,
        }
    sd = float(np.std(arr, ddof=1))
    se = sd / math.sqrt(n)
    t_crit = float(student_t.ppf(0.975, df=n - 1))
    hw = t_crit * se
    return {
        "n": n,
        "mean": mu,
        "sd": sd,
        "se": se,
        "ci95_lo": mu - hw,
        "ci95_hi": mu + hw,
        "ci95_half": hw,
    }


def append_sprint45_ledger_rows(
    rows: list[dict[str, Any]],
    *,
    replace_track: str | None = None,
) -> None:
    """Write or update isolated Sprint 4.5 metrics ledger without touching locked claims/ledger.csv."""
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
                val_s = clean[pcol].strip()
                if val_s and val_s.upper() != "NA" and _FORBIDDEN_ZERO_P_RE.match(val_s):
                    raise ValueError(
                        f"Forbidden zero p-value string in Sprint 4.5 ledger row {clean['Claim_ID']}: {val_s!r}"
                    )
            writer.writerow(clean)


__all__ = [
    "FIGURES_DIR",
    "LEDGER_COLUMNS",
    "LEDGER_CSV_PATH",
    "LOGS_DIR",
    "REPO_ROOT",
    "SEED_PRIMARY",
    "SEED_TUNE",
    "SEEDS_5",
    "SPRINT45_DIR",
    "append_sprint45_ledger_rows",
    "mean_ci95_t",
    "sanitize_json",
]
