"""Experiment E2.5 — Targeted Forensic Hardening & S6 Negative-Control Calibration.

Pre-registered dual-agent hardening pass (Agent A: Breaker -> Agent B: Executioner)
closing four methodological gaps uncovered in post-E2 peer review before launching E3:
  - Track E2.5A: Structured non-linguistic negative control (S6_markov_affix_drift),
                 Dual-Negative Hard Gate (S4 FP == 0 & S6 FP == 0), D2f/D2g candidates,
                 and v101 Currier A D2e space-divergence decomposition.
  - Track E2.5B: E2.1 codicological fix (f58 = 1 physical folio / 2 pages), HC3 OLS
                 deprecation in favor of randomization inference, and Quire 8 / 7 / 17 / 20 / 13
                 section-vs-hand control.
  - Track E2.5C: E2.2 REG_02B matched-line decomposition (glyph-splitting vs word-space
                 divergence), v101 iN/in/iy/Iy/iz compound sensitivity, missing type-L
                 label audit ahead of E3.1, and blindMin null-of-minimum + a<->c audit.
  - Track E2.5D: E2.3 PROVISIONAL MDL status downgrade, N=1,000 folio-level bootstrap
                 95% CIs, and explicit channel-capacity-bound framing.
"""

from __future__ import annotations

from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
E2_5_DIR = Path(__file__).resolve().parent
RAW_STDOUT_DIR = REPO_ROOT / "reports" / "raw_stdout"
FIGURES_E2_5_DIR = REPO_ROOT / "reports" / "figures" / "e2_5"
PAYLOAD_PATH = E2_5_DIR / "e2_5_agent_a_payload.json"

E2_5_SEEDS: tuple[int, ...] = tuple(range(42, 52))
E2_5_N_MATCH: int = 6000
E2_5_N_PERMS: int = 1000
E2_5_BOOT_N: int = 1000
E2_5_STANDARD_PAGE_TOKENS: int = 165
