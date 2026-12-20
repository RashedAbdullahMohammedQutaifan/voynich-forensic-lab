"""Hunter Sprint 1: Probe H1 (Gallows Key), Probe H2 (FSA Bit-Slicing), and HW Accel Benchmark."""

from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
SPRINT1_DIR = Path(__file__).resolve().parent
LOGS_DIR = SPRINT1_DIR / "logs"
LOGS_DIR.mkdir(parents=True, exist_ok=True)
