"""Experiment E2 — Phase A: AGENT A (THE BREAKER).

Pre-registers all pass/fail gates across Tracks E2.1..E2.4, executes deterministic
10-seed (42..51) analyses with N >= 1,000 permutations and family-wide BH-FDR
correction via statsmodels, writes verbatim raw stdout artifacts to
reports/raw_stdout/, generates 4 publication-grade figures in reports/figures/e2/,
and persists e2_agent_a_payload.json for independent audit by Agent B (e2_agent_b.py).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Sequence

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from experiments.e2_decisive_controls import E2_N_FOLDS, E2_N_MATCH, E2_N_PERMS, E2_SEEDS
from experiments.e2_decisive_controls.figures import generate_all_e2_figures
from experiments.e2_decisive_controls.track_e2_1_hands import format_e2_1_report, run_track_e2_1
from experiments.e2_decisive_controls.track_e2_2_v101 import format_e2_2_report, run_track_e2_2
from experiments.e2_decisive_controls.track_e2_3_mdl_capacity import format_e2_3_report, run_track_e2_3
from experiments.e2_decisive_controls.track_e2_4_naibbe_discriminator import format_e2_4_report, run_track_e2_4
from voynich_lab.ledger import DEFAULT_RAW_STDOUT_DIR, apply_bh_fdr, write_stdout_artifact

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_FIGURES_DIR = REPO_ROOT / "reports" / "figures" / "e2"
DEFAULT_PAYLOAD_PATH = REPO_ROOT / "experiments" / "e2_decisive_controls" / "e2_agent_a_payload.json"

PRE_REGISTERED_GATES: dict[str, str] = {
    "E2.1_WITHIN_SCRIBE": (
        "Dialect decoupled from scribe iff H3_B > H3_A on ed_ratio (delta>0.30, p<0.01, >=90% matched rand & "
        "contiguous seeds), V_E->CODA_DY rises (>+2pp, p<0.01), v101 ed proxy replicates (>0.25, p<0.01), "
        "and a<->e Right-Cos < 0.05 across all 5 hands H1..H5."
    ),
    "E2.2_V101_REPLICATION": (
        "Classify each regularity TRANSCRIPTION_INVARIANT iff v101 replicates with BH-FDR q<0.05 and threshold "
        "(RightCos<0.05 & LeftCos>0.25; final jump>=+5pp; len_delta<=-0.10g; U-Ex>=+0.10b; 1-Edit GCC>=0.65 & MeanDeg>=3.0; 5gKN OR>=1.5); "
        "else EVA_ARTIFACT."
    ),
    "E2.3_MDL_CAPACITY": (
        "Zero train/test folio overlap on every fold/seed; 10-State Slot-FSA and Learned 10-State FSA must beat "
        "within-word char-shuffled baseline by >=0.25 bpc (BH-FDR q<0.05) to rule out raw coverage inflation."
    ),
    "E2.4_HARD_GATE": (
        "STRICT AND GATE: Evaluate a discriminator on Voynich (ZL3b-n & v101) ONLY IF power(S3_naibbe_pliny)>=0.80 "
        "AND power(S3_naibbe_it14)>=0.80 AND false_positive(S4_cardan)==0.00 (0/10 seeds). All others GATE_BLOCKED."
    ),
}


def run_agent_a(
    *,
    seeds: Sequence[int] = E2_SEEDS,
    n_match: int = E2_N_MATCH,
    n_folds: int = E2_N_FOLDS,
    n_perms: int = E2_N_PERMS,
    raw_stdout_dir: Path = DEFAULT_RAW_STDOUT_DIR,
    figures_dir: Path | None = DEFAULT_FIGURES_DIR,
    payload_path: Path | None = DEFAULT_PAYLOAD_PATH,
) -> dict[str, Any]:
    """Run all 4 E2 tracks as Agent A (The Breaker), apply family-wide BH-FDR, and persist artifacts."""
    t_start = time.perf_counter()

    t0 = time.perf_counter()
    print("[Agent A] Running Track E2.1 (H3_A vs H3_B & H1..H5)...", flush=True)
    res_1 = run_track_e2_1(seeds=seeds, n_perms=n_perms)
    t1 = time.perf_counter()
    print(f"[Agent A] Track E2.1 done in {t1 - t0:.2f}s", flush=True)

    print("[Agent A] Running Track E2.2 (v101 vs ZL3b-n)...", flush=True)
    res_2 = run_track_e2_2(seeds=seeds, n_match=n_match, n_perms=n_perms)
    t2 = time.perf_counter()
    print(f"[Agent A] Track E2.2 done in {t2 - t1:.2f}s", flush=True)

    print("[Agent A] Running Track E2.3 (10-State FSA MDL & Bits/Page)...", flush=True)
    res_3 = run_track_e2_3(seeds=seeds, n_match=n_match, n_folds=n_folds, n_perms=n_perms)
    t3 = time.perf_counter()
    print(f"[Agent A] Track E2.3 done in {t3 - t2:.2f}s", flush=True)

    print("[Agent A] Running Track E2.4 (Naibbe vs Cardan Hard-Gated Search)...", flush=True)
    res_4 = run_track_e2_4(seeds=seeds, n_match=n_match, n_perms=n_perms)
    t4 = time.perf_counter()
    print(f"[Agent A] Track E2.4 done in {t4 - t3:.2f}s", flush=True)

    # Unified Benjamini-Hochberg FDR across the complete E2 hypothesis p-value family
    family_entries: list[dict[str, Any]] = []
    for track_res in (res_1, res_2, res_3, res_4):
        family_entries.extend(track_res["p_entries"])

    p_vals = [float(e["p_val"]) for e in family_entries]
    reject_flags, q_vals = apply_bh_fdr(p_vals, alpha=0.05)
    q_lookup: dict[str, float] = {}
    bh_family_records: list[dict[str, Any]] = []
    for entry, rej, qv in zip(family_entries, reject_flags, q_vals):
        q_lookup[entry["test_id"]] = float(qv)
        bh_family_records.append(
            {
                "test_id": entry["test_id"],
                "metric": entry["metric"],
                "p_val": float(entry["p_val"]),
                "q_bh_fdr": float(qv),
                "reject_005": bool(rej),
            }
        )

    # Format & write verbatim raw stdout logs for every track + Agent A master summary
    txt_1 = format_e2_1_report(res_1, q_lookup)
    txt_2 = format_e2_2_report(res_2, q_lookup)
    txt_3 = format_e2_3_report(res_3, q_lookup)
    txt_4 = format_e2_4_report(res_4, q_lookup)

    art_1 = write_stdout_artifact("e2_1_hands_h1_h5.txt", txt_1, raw_stdout_dir=raw_stdout_dir)
    art_2 = write_stdout_artifact("e2_2_eva_vs_v101.txt", txt_2, raw_stdout_dir=raw_stdout_dir)
    art_3 = write_stdout_artifact("e2_3_bits_per_page_mdl.txt", txt_3, raw_stdout_dir=raw_stdout_dir)
    art_4 = write_stdout_artifact("e2_4_naibbe_discriminator.txt", txt_4, raw_stdout_dir=raw_stdout_dir)

    total_elapsed = time.perf_counter() - t_start
    timings = {
        "e2_1_s": round(t1 - t0, 2),
        "e2_2_s": round(t2 - t1, 2),
        "e2_3_s": round(t3 - t2, 2),
        "e2_4_s": round(t4 - t3, 2),
        "total_s": round(total_elapsed, 2),
    }

    summary_lines: list[str] = []
    summary_lines.append("=" * 124)
    summary_lines.append("EXPERIMENT E2 — AGENT A (THE BREAKER): MASTER EXECUTION SUMMARY & PRE-REGISTERED GATES")
    summary_lines.append("=" * 124)
    summary_lines.append(
        f"Config: seeds={seeds[0]}..{seeds[-1]} (n={len(seeds)}) | N_match={n_match} | Folds={n_folds} | "
        f"Perms={n_perms} | BH-FDR family m={len(bh_family_records)} | Runtime={timings}"
    )
    summary_lines.append("-" * 124)
    summary_lines.append("PRE-REGISTERED PASS/FAIL GATES:")
    for gk, gv in PRE_REGISTERED_GATES.items():
        summary_lines.append(f"  [{gk}] {gv}")
    summary_lines.append("-" * 124)
    summary_lines.append("TRACK OUTPUT ARTIFACTS:")
    summary_lines.append(f"  Track E2.1 -> {art_1.name} | checks={res_1['pre_reg_checks']}")
    summary_lines.append(f"  Track E2.2 -> {art_2.name} | verdicts={ {k: v['status'] for k, v in res_2['classifications'].items()} }")
    summary_lines.append(f"  Track E2.3 -> {art_3.name} | checks={res_3['pre_reg_checks']}")
    summary_lines.append(
        f"  Track E2.4 -> {art_4.name} | qualified_local={res_4['calibration']['qualified_local_stream']} | "
        f"qualified_macro={res_4['calibration']['qualified_macro_topical']} | blocked={len(res_4['calibration']['blocked_ids'])}"
    )
    summary_lines.append("-" * 124)
    summary_lines.append(f"COMPLETE BH-FDR FAMILY TABLE (m = {len(bh_family_records)}, alpha = 0.05):")
    for rec in bh_family_records:
        summary_lines.append(
            f"  {rec['test_id']:<48} p={rec['p_val']:.6g} | q_BH_FDR={rec['q_bh_fdr']:.6g} | reject={rec['reject_005']}"
        )
    summary_lines.append("=" * 124)
    txt_summary = "\n".join(summary_lines) + "\n"
    art_summary = write_stdout_artifact("e2_agent_a_summary.txt", txt_summary, raw_stdout_dir=raw_stdout_dir)

    fig_paths: dict[str, str] = {}
    if figures_dir is not None:
        figs = generate_all_e2_figures(res_1, res_2, res_3, res_4, figures_dir=figures_dir)
        fig_paths = {k: str(p.relative_to(REPO_ROOT).as_posix()) if p.is_relative_to(REPO_ROOT) else str(p) for k, p in figs.items()}

    payload: dict[str, Any] = {
        "schema_version": "1.0",
        "agent": "AGENT_A_BREAKER",
        "config": {
            "seeds": list(seeds),
            "n_match": n_match,
            "n_folds": n_folds,
            "n_perms": n_perms,
        },
        "pre_registered_gates": PRE_REGISTERED_GATES,
        "timings_s": timings,
        "artifacts": {
            "e2_1": art_1.name,
            "e2_2": art_2.name,
            "e2_3": art_3.name,
            "e2_4": art_4.name,
            "summary": art_summary.name,
            "figures": fig_paths,
        },
        "bh_fdr_family": bh_family_records,
        "q_lookup": q_lookup,
        "tracks": {
            "e2_1": res_1,
            "e2_2": res_2,
            "e2_3": res_3,
            "e2_4": res_4,
        },
    }

    if payload_path is not None:
        payload_path.parent.mkdir(parents=True, exist_ok=True)
        payload_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Experiment E2 — Agent A (The Breaker)")
    parser.add_argument("--n-match", type=int, default=E2_N_MATCH)
    parser.add_argument("--n-perms", type=int, default=E2_N_PERMS)
    parser.add_argument("--n-folds", type=int, default=E2_N_FOLDS)
    parser.add_argument("--num-seeds", type=int, default=10)
    parser.add_argument("--start-seed", type=int, default=42)
    args = parser.parse_args()

    seeds = tuple(range(args.start_seed, args.start_seed + args.num_seeds))
    payload = run_agent_a(
        seeds=seeds,
        n_match=args.n_match,
        n_folds=args.n_folds,
        n_perms=args.n_perms,
    )
    print(f"Agent A finished in {payload['timings_s']['total_s']:.2f}s | Timings={payload['timings_s']}")
    print(f"BH-FDR family size m={len(payload['bh_fdr_family'])} | Artifacts={payload['artifacts']}")


if __name__ == "__main__":
    main()
