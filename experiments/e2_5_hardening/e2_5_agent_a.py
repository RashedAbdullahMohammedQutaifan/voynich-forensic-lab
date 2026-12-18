"""Experiment E2.5 — Agent A (The Breaker): Execute All 4 Forensic Hardening Tracks.

Executes Tracks E2.5A, E2.5B, E2.5C, and E2.5D sequentially, applies unified BH-FDR via
statsmodels across the E2.5 hypothesis family, writes raw stdout logs to reports/raw_stdout/,
saves structured payload JSON for independent Agent B audit, and renders the summary figure.
"""

from __future__ import annotations

import argparse
import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from experiments.e2_5_hardening import (
    E2_5_BOOT_N,
    E2_5_N_MATCH,
    E2_5_N_PERMS,
    E2_5_SEEDS,
    FIGURES_E2_5_DIR,
    PAYLOAD_PATH,
    RAW_STDOUT_DIR,
)
from experiments.e2_5_hardening.figures_e2_5 import generate_e2_5_figure
from experiments.e2_5_hardening.track_e2_5a_s6_and_d2e import run_track_e2_5a
from experiments.e2_5_hardening.track_e2_5b_codicology import run_track_e2_5b
from experiments.e2_5_hardening.track_e2_5c_v101_hygiene import run_track_e2_5c
from experiments.e2_5_hardening.track_e2_5d_mdl_bootstrap import run_track_e2_5d
from voynich_lab.ledger import apply_bh_fdr, write_stdout_artifact


def _collect_e2_5_bh_family(
    e2_5a: dict[str, Any],
    e2_5b: dict[str, Any],
    e2_5c: dict[str, Any],
    e2_5d: dict[str, Any],
) -> list[dict[str, Any]]:
    """Collect all E2.5 inferential p-values into one unified family for statsmodels BH-FDR."""
    fam: list[dict[str, Any]] = []

    def _add(fid: str, track: str, p_val: float, desc: str) -> None:
        if p_val != p_val:  # skip NaN
            return
        p_clamped = max(1e-300, min(1.0, float(p_val)))
        fam.append({"id": fid, "track": track, "p_val": p_clamped, "desc": desc})

    # E2.5A: Dual-Negative qualified Voynich evaluations (if any) + matched/disputed D2e space-divergence audits
    voy_a = e2_5a["voynich_dual_gated"]["voynich_results"]
    for sname, dmap in voy_a.items():
        for did, vals in dmap.items():
            _add(f"E2_5A_DUAL_{sname}_{did}", "E2.5A", vals["perm_p_seed42"], f"Dual-gated {did} on {sname}")

    for cur in ("A", "B"):
        ev = e2_5a["v101_d2e_space_divergence_audit"][f"currier_{cur}"]["evaluations"]
        for k_sub in (
            "exact_matched_6k_zl",
            "exact_matched_6k_v101",
            "space_disputed_matched_n_zl",
            "space_disputed_matched_n_v101",
        ):
            _add(
                f"E2_5A_D2E_CUR{cur}_{k_sub}",
                "E2.5A",
                ev[k_sub]["D2e_TokenBigram_Spectral_CA3"]["perm_p"],
                f"D2e raw on Currier {cur} {k_sub}",
            )

    # E2.5B: Randomization inference + Quire 8 / 7 / 17 / 20 / 13 pairwise permutation tests
    rb = e2_5b["h3_randomization"]
    _add("E2_5B_H3_PHYS_FOLIO_RANK", "E2.5B", rb["exact_phys_folio_rank_p"], "Exact physical-folio rank f58 vs H3_B")
    _add("E2_5B_H3_NONOVERLAP_RANK", "E2.5B", rb["nonoverlap_exact_rank_p"], "Exact disjoint 752-tok block rank f58 vs H3_B")
    for tname, tr in e2_5b["quire_section_controls"]["zl3b"]["pairwise_tests"].items():
        _add(f"E2_5B_ZL_{tname}", "E2.5B", tr["perm_p"], f"ZL3b ed_ratio perm test: {tname}")
    for tname, tr in e2_5b["quire_section_controls"]["v101"]["pairwise_tests"].items():
        _add(f"E2_5B_V101_{tname}", "E2.5B", tr["perm_p"], f"v101 ed_proxy perm test: {tname}")

    # E2.5C: REG_02B matched/disputed permutation tests + primary a<->c / a<->e & blindMin tests
    sl_c = e2_5c["reg02b_decomposition"]["slices"]
    for sname in ("exact_matched_all", "space_disputed_all", "exact_matched_currier_a", "exact_matched_currier_b"):
        _add(f"E2_5C_REG02B_ZL_{sname}", "E2.5C", sl_c[sname]["zl3b"]["len_perm_p"], f"ZL REG_02B perm: {sname}")
        _add(f"E2_5C_REG02B_V101_{sname}", "E2.5C", sl_c[sname]["v101"]["len_perm_p"], f"v101 REG_02B perm: {sname}")
    bm = e2_5c["blindmin_and_primary_pair_audit"]
    _add("E2_5C_ZL_BLINDMIN_MINNULL", "E2.5C", bm["zl3b_primary_ae"]["blind_min"]["perm_p"], "ZL blindMin vs true min-of-105 null")
    _add("E2_5C_ZL_PRIMARY_AE", "E2.5C", bm["zl3b_primary_ae"]["preregistered_primary_pair"]["perm_p"], "ZL primary a<->e fixed-pair null")
    _add("E2_5C_V101_BLINDMIN_MINNULL", "E2.5C", bm["v101_primary_ac"]["blind_min"]["perm_p"], "v101 blindMin vs true min-of-105 null")
    _add("E2_5C_V101_PRIMARY_AC", "E2.5C", bm["v101_primary_ac"]["preregistered_primary_pair"]["perm_p"], "v101 primary a<->c fixed-pair null")

    # E2.5D: Paired folio-level sign-flip permutation tests on Currier B
    pt_d = e2_5d["paired_folio_bootstrap_currier_b"]
    _add(
        "E2_5D_PAIRED_SHUF_VS_SLOTFSA_B",
        "E2.5D",
        pt_d["Shuffled_minus_SlotFSA_bpc_CurrierB"]["sign_flip_perm_p"],
        "Paired 82-folio sign-flip: Shuffled vs SlotFSA OOS bpc",
    )
    _add(
        "E2_5D_PAIRED_SLOTFSA_VS_5GKN_DATA_B",
        "E2.5D",
        pt_d["SlotFSA_minus_5gKN_data_bpc_CurrierB"]["sign_flip_perm_p"],
        "Paired 82-folio sign-flip: SlotFSA vs 5gKN data OOS bpc",
    )

    rejects, q_vals = apply_bh_fdr([r["p_val"] for r in fam], alpha=0.05)
    for rec, rej, qv in zip(fam, rejects, q_vals):
        rec["q_bh_fdr"] = float(qv)
        rec["bh_reject_05"] = bool(rej)
    return fam


def run_agent_a(
    *,
    seeds: tuple[int, ...] = E2_5_SEEDS,
    n_match: int = E2_5_N_MATCH,
    n_perms: int = E2_5_N_PERMS,
    n_boot: int = E2_5_BOOT_N,
    payload_path: Path = PAYLOAD_PATH,
    raw_stdout_dir: Path = RAW_STDOUT_DIR,
    figures_dir: Path = FIGURES_E2_5_DIR,
) -> dict[str, Any]:
    """Run all 4 E2.5 Agent A tracks, write raw stdout artifacts, compute BH-FDR, and render summary figure."""
    t0 = time.perf_counter()

    e2_5a, txt_a = run_track_e2_5a(seeds=seeds, n_match=n_match, n_perms=n_perms)
    art_a = write_stdout_artifact("e2_5_a_s6_and_d2e.txt", txt_a, raw_stdout_dir=raw_stdout_dir)

    e2_5b, txt_b = run_track_e2_5b(seeds=seeds, n_perms=n_perms)
    art_b = write_stdout_artifact("e2_5_b_codicology.txt", txt_b, raw_stdout_dir=raw_stdout_dir)

    e2_5c, txt_c = run_track_e2_5c(seeds=seeds, n_match=n_match, n_perms=n_perms)
    art_c = write_stdout_artifact("e2_5_c_v101_hygiene.txt", txt_c, raw_stdout_dir=raw_stdout_dir)

    e2_5d, txt_d = run_track_e2_5d(n_boot=n_boot, n_match=n_match, seed=seeds[0])
    art_d = write_stdout_artifact("e2_5_d_mdl_bootstrap.txt", txt_d, raw_stdout_dir=raw_stdout_dir)

    bh_family = _collect_e2_5_bh_family(e2_5a, e2_5b, e2_5c, e2_5d)
    elapsed_s = time.perf_counter() - t0

    payload: dict[str, Any] = {
        "agent": "AGENT_A_BREAKER",
        "experiment": "E2.5_FORENSIC_HARDENING",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "elapsed_seconds": round(elapsed_s, 2),
        "config": {
            "seeds": list(seeds),
            "n_match": n_match,
            "n_perms": n_perms,
            "n_boot": n_boot,
        },
        "raw_stdout_artifacts": {
            "e2_5a": str(art_a),
            "e2_5b": str(art_b),
            "e2_5c": str(art_c),
            "e2_5d": str(art_d),
        },
        "e2_5a": e2_5a,
        "e2_5b": e2_5b,
        "e2_5c": e2_5c,
        "e2_5d": e2_5d,
        "bh_fdr_family": bh_family,
    }

    fig_path = generate_e2_5_figure(payload, out_dir=figures_dir)
    payload["figure_path"] = str(fig_path)

    sum_lines = [
        "========================================================================================",
        "EXPERIMENT E2.5 — AGENT A (THE BREAKER) UNIFIED SUMMARY & BH-FDR FAMILY",
        f"Generated UTC: {payload['generated_utc']} | Runtime: {elapsed_s:.2f}s",
        f"Seeds: {seeds[0]}..{seeds[-1]} (n={len(seeds)}) | N_match={n_match} | N_perms={n_perms} | N_boot={n_boot}",
        "========================================================================================",
        f"  Track E2.5A Qualified Dual-Negative Discriminators: {e2_5a['calibration']['qualified_ids']}",
        f"  Track E2.5A Blocked by S6 (FP > 0)                : {e2_5a['calibration']['blocked_by_s6_ids']}",
        f"  Track E2.5A Downgrade E2.4 Required?              : {e2_5a['calibration']['downgrade_e2_4_required']}",
        f"  Track E2.5B f58 Physical Folio Rank p             : {e2_5b['h3_randomization']['exact_phys_folio_rank_p_str']}",
        f"  Track E2.5C REG_02B Reclassification              : {e2_5c['reg02b_decomposition']['decomposition_summary']['reclassification']}",
        f"  Track E2.5C E3.1 (@Lz/@Ln/@Lt) Zero Missing v101? : {e2_5c['missing_label_loci_audit']['e3_1_targets_zero_missing_in_v101']}",
        f"  Track E2.5D E2_3_02 MDL New Status                : {e2_5d['mdl_downgrade']['new_status']}",
        f"  Summary Figure                                    : {fig_path}",
        "",
        f"--- UNIFIED E2.5 BH-FDR FAMILY (m = {len(bh_family)}, statsmodels Benjamini-Hochberg alpha = 0.05) ---",
        f"{'Test ID':<42} | {'Track':<5} | {'raw p':>11} | {'q_bh_fdr':>11} | {'Rej@0.05'}",
        "-" * 88,
    ]
    for rec in bh_family:
        sum_lines.append(
            f"{rec['id']:<42} | {rec['track']:<5} | {rec['p_val']:11.4g} | {rec['q_bh_fdr']:11.4g} | {rec['bh_reject_05']}"
        )

    art_sum = write_stdout_artifact("e2_5_agent_a_summary.txt", "\n".join(sum_lines) + "\n", raw_stdout_dir=raw_stdout_dir)
    payload["raw_stdout_artifacts"]["summary"] = str(art_sum)

    payload_path.parent.mkdir(parents=True, exist_ok=True)
    payload_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Experiment E2.5 — Agent A (The Breaker)")
    parser.add_argument("--fast", action="store_true", help="Quick smoke-test mode (2 seeds, 200 perms/boot)")
    parser.add_argument("--payload", type=Path, default=PAYLOAD_PATH)
    args = parser.parse_args()

    if args.fast:
        payload = run_agent_a(seeds=(42, 43), n_match=6000, n_perms=200, n_boot=200, payload_path=args.payload)
    else:
        payload = run_agent_a(payload_path=args.payload)
    print(Path(payload["raw_stdout_artifacts"]["summary"]).read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
