"""Experiment E2: Decisive Low-Cost Controls & Naibbe-vs-Cardan Discriminator Search.

Implements the calibrated dual-agent adversarial protocol (Agent A -> Agent B):
  - Track E2.1: Within-Scribe Control (H3_A vs H3_B) & Full 5-Hand Audit (H1..H5)
  - Track E2.2: Non-EVA Dual-Transcription Replication (v101 vs ZL3b-n)
  - Track E2.3: Residual Information Capacity Ceiling (Bits/Page & MDL vs 5g KN)
  - Track E2.4: Hard-Gated Naibbe-vs-Cardan Discriminator Search
"""

from __future__ import annotations

E2_SEEDS: tuple[int, ...] = tuple(range(42, 52))
E2_N_PERMS: int = 1000
E2_N_MATCH: int = 6000
E2_N_FOLDS: int = 5
E2_STANDARD_PAGE_TOKENS: int = 165

__all__ = [
    "E2_SEEDS",
    "E2_N_PERMS",
    "E2_N_MATCH",
    "E2_N_FOLDS",
    "E2_STANDARD_PAGE_TOKENS",
]
