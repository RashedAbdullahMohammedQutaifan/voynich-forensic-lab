"""Verify Experiment E1 determinism, graph invariants, official/proxy Naibbe labeling, and power table output."""

from __future__ import annotations

import re
from pathlib import Path

from experiments.e1_calibration.control_texts import load_control_corpus
from experiments.e1_calibration.diagnostics import build_one_edit_adjacency
from experiments.e1_calibration.run_e1 import run_e1_calibration
from experiments.e1_calibration.schemes import generate_s3_naibbe
from voynich_lab.ledger import DEFAULT_LEDGER_PATH, DEFAULT_RAW_STDOUT_DIR, read_ledger


def _levenshtein_1_oracle(a: str, b: str) -> bool:
    if a == b:
        return False
    if abs(len(a) - len(b)) > 1:
        return False
    if len(a) == len(b):
        return sum(x != y for x, y in zip(a, b)) == 1
    shorter, longer = (a, b) if len(a) < len(b) else (b, a)
    i = j = diffs = 0
    while i < len(shorter) and j < len(longer):
        if shorter[i] == longer[j]:
            i += 1
            j += 1
        else:
            diffs += 1
            j += 1
            if diffs > 1:
                return False
    return True


def test_one_edit_fast_indexer_matches_bruteforce_oracle() -> None:
    words = ["chedy", "shedy", "cheey", "chey", "qokedy", "okedy", "daiin", "dain", "aiin", "ol", "or", "al", "ar", "a"]
    fast_adj = build_one_edit_adjacency(words)
    for i in range(len(words)):
        expected = {j for j in range(len(words)) if _levenshtein_1_oracle(words[i], words[j])}
        assert fast_adj[i] == expected, f"Mismatch for {words[i]}: {fast_adj[i]} != {expected}"


def test_naibbe_official_vs_proxy_explicit_labeling() -> None:
    pliny = load_control_corpus("latin_herbal_pliny_nh20")
    off = generate_s3_naibbe(pliny.tokens, n_match=400, seed=42, force_proxy=False)
    prx = generate_s3_naibbe(pliny.tokens, n_match=400, seed=42, force_proxy=True)
    assert off.scheme_id == "S3_naibbe_2025_official"
    assert off.is_official_naibbe is True
    assert prx.scheme_id == "S3_naibbe_2025_proxy"
    assert prx.is_official_naibbe is False


def test_e1_deterministic_repeatability_and_control_sanity(tmp_path: Path) -> None:
    # Fast 2-seed deterministic repeatability check at matched N=1500
    r1 = run_e1_calibration(
        seeds=(42, 43),
        n_match=1500,
        n_perms=100,
        sa_steps=400,
        raw_stdout_dir=tmp_path,
        stdout_filename="e1_det_1.txt",
        figure_path=None,
        write_ledger=False,
    )
    r2 = run_e1_calibration(
        seeds=(42, 43),
        n_match=1500,
        n_perms=100,
        sa_steps=400,
        raw_stdout_dir=tmp_path,
        stdout_filename="e1_det_2.txt",
        figure_path=None,
        write_ledger=False,
    )
    assert r1["summary_rows"] == r2["summary_rows"], "E1 metrics drifted between identical-seed runs"

    by_id = {row["scheme_id"]: row for row in r1["summary_rows"]}
    # True negative control must NOT trigger false positive solver recovery
    assert by_id["S4_cardan_slot_table"]["power_solver"] == 0.0
    # Diplomatic Latin (unencrypted positive control) must achieve high blind solver recovery
    assert by_id["S5_diplomatic_latin"]["power_solver"] >= 0.5


def test_e1_full_10_seed_power_table_and_ledger_verified() -> None:
    power_file = DEFAULT_RAW_STDOUT_DIR / "e1_power_table.txt"
    assert power_file.exists(), "reports/raw_stdout/e1_power_table.txt must exist"
    txt = power_file.read_text(encoding="utf-8")

    # All 5 core schemes + Voynich reference present
    for expected in (
        "S1_monoalphabetic",
        "S2_verbose_homophonic",
        "S3_naibbe_2025_official",
        "S4_cardan_slot_table",
        "S5_diplomatic_latin",
        "REF_voynich_currier_b",
    ):
        assert expected in txt, f"Missing {expected} in e1_power_table.txt"

    # Zero forbidden p = 0.0000 strings
    assert not re.search(r"p\s*=\s*0\.0000\b", txt), "Found forbidden p = 0.0000 in e1_power_table.txt"

    # Ledger populated with E1 claims pointing to e1_power_table.txt
    rows = read_ledger(DEFAULT_LEDGER_PATH)
    e1_rows = [r for r in rows if r["experiment"].startswith("E1:")]
    assert len(e1_rows) >= 36
    assert all(r["raw_stdout_path"] == "reports/raw_stdout/e1_power_table.txt" for r in e1_rows)
    assert all("p = 0.0000" not in r["ci_or_p"] for r in e1_rows)
