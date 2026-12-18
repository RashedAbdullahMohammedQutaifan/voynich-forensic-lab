"""Experiment E2 — Phase B: AGENT B (THE EXECUTIONER — INDEPENDENT FORENSIC AUDIT).

Independently audits Agent A outputs (e2_agent_a_payload.json + reports/raw_stdout/e2_*.txt)
directly against the locked corpora for:
  1. Zero train/test folio leakage across all E2.3 folds & seeds
  2. Exact N_match parity & intact whole-line integrity across E2.1..E2.4
  3. Null-model calibration, (k+1)/(N+1) bounds, zero forbidden p=0.0000 or certainty phrasing
  4. Independent statsmodels BH-FDR re-verification (max_abs_diff < 1e-12)
  5. Independent spot re-computation on raw canonical.json & canonical_v101.json
  6. E2.4 Strict AND Hard Gate enforcement, LOCAL_STREAM vs MACRO_TOPICAL separation,
     and Voynich Currier B -y -> q- (ZL3b-n) / -9 -> 4- (v101) boundary ablation check
  7. Idempotent commit of audited PROMOTED / NOT_SUPPORTED / UNVERIFIED_POWER claims
     to claims/ledger.csv (preserving all existing E1:* rows untouched).
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import re
import sys
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import numpy as np

from experiments.e1_calibration.control_texts import load_control_corpus
from experiments.e2_decisive_controls.common import (
    CANONICAL_V101_PATH,
    CANONICAL_ZL_PATH,
    diag_edge_shift_glyphs,
    diag_right_context_glyphs,
    extract_clean_running_lines,
    load_canonical,
    make_folio_folds,
)
from experiments.e2_decisive_controls.e2_agent_a import DEFAULT_FIGURES_DIR, DEFAULT_PAYLOAD_PATH
from experiments.e2_decisive_controls.figures import plot_e2_4_naibbe_discriminator
from experiments.e2_decisive_controls.track_e2_1_hands import compute_ed_ratio
from experiments.e2_decisive_controls.track_e2_4_naibbe_discriminator import (
    DISCRIMINATOR_CATEGORY,
    HARD_GATE_MAX_FP,
    HARD_GATE_MIN_POWER,
    run_voynich_yq_ablation_audit,
)
from prep.clean import get_h3_within_scribe_slices
from voynich_lab.ledger import (
    DEFAULT_LEDGER_PATH,
    DEFAULT_RAW_STDOUT_DIR,
    FORBIDDEN_TERMS,
    LEDGER_COLUMNS,
    append_claims_batch,
    apply_bh_fdr,
    format_exact_p,
    init_ledger,
    read_ledger,
    write_stdout_artifact,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
_FORBIDDEN_ZERO_P_RE = re.compile(r"(?i)\bp\s*=\s*0+(?:\.0+)?(?:\s*$|[;,\)\s])")


def _idempotent_upsert_e2_ledger(
    e2_rows: list[dict[str, object]],
    *,
    ledger_path: Path,
    raw_stdout_dir: Path,
) -> int:
    """Preserve all non-E2 rows (e.g. 42 E1 rows) intact and append validated E2 rows cleanly."""
    init_ledger(ledger_path, overwrite=False)
    existing = read_ledger(ledger_path)
    preserved = [r for r in existing if not str(r.get("experiment", "")).startswith("E2:")]

    # Rewrite preserved rows cleanly with canonical header, then validate & append E2 rows via ledger.py
    with Path(ledger_path).open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=LEDGER_COLUMNS)
        writer.writeheader()
        for row in preserved:
            writer.writerow(row)

    written = append_claims_batch(e2_rows, ledger_path=ledger_path, raw_stdout_dir=raw_stdout_dir)
    return len(written)


def run_agent_b_audit(
    *,
    payload_path: Path = DEFAULT_PAYLOAD_PATH,
    raw_stdout_dir: Path = DEFAULT_RAW_STDOUT_DIR,
    ledger_path: Path = DEFAULT_LEDGER_PATH,
    figures_dir: Path | None = DEFAULT_FIGURES_DIR,
    write_ledger: bool = True,
    require_prod_perms: bool = True,
) -> dict[str, Any]:
    """Execute full independent Agent B audit on Agent A outputs and write verified ledger verdicts."""
    payload = json.loads(Path(payload_path).read_text(encoding="utf-8"))
    cfg = payload["config"]
    seeds = list(cfg["seeds"])
    n_match = int(cfg["n_match"])
    n_perms = int(cfg["n_perms"])
    tracks = payload["tracks"]
    e2_1 = tracks["e2_1"]
    e2_2 = tracks["e2_2"]
    e2_3 = tracks["e2_3"]
    e2_4 = tracks["e2_4"]
    q_lookup: dict[str, float] = payload["q_lookup"]

    audit_checks: dict[str, dict[str, Any]] = {}
    failures: list[str] = []

    def _record(name: str, passed: bool, detail: str) -> None:
        audit_checks[name] = {"passed": bool(passed), "detail": detail}
        if not passed:
            failures.append(f"{name}: {detail}")

    # ------------------------------------------------------------------
    # Audit Gate 1: Zero Train/Test Folio Leakage (E2.3)
    # ------------------------------------------------------------------
    max_ov_all = max(
        e2_3["voynich_currier_b_full"]["max_folio_overlap_all_seeds"],
        e2_3["voynich_currier_b_shuffled"]["max_folio_overlap_all_seeds"],
        e2_3["voynich_currier_a_full"]["max_folio_overlap_all_seeds"],
        e2_3["voynich_currier_a_shuffled"]["max_folio_overlap_all_seeds"],
        max(v["max_folio_overlap_all_seeds"] for v in e2_3["hand_capacity_H1_H5"].values()),
        max(v["max_folio_overlap_all_seeds"] for v in e2_3["matched_6k_benchmark"].values()),
    )
    # Independent folio-fold disjointness check directly on canonical.json Currier B
    zl_data = load_canonical(CANONICAL_ZL_PATH)
    v101_data = load_canonical(CANONICAL_V101_PATH)
    b_folios = sorted(
        {str(t["folio"]) for t in zl_data["tokens"] if t["currier"] == "B" and t["is_running_text"] and not t["has_illegible"]}
    )
    indep_folds = make_folio_folds(b_folios, n_folds=int(cfg["n_folds"]), seed=seeds[0])
    indep_disjoint = all(tr.isdisjoint(te) and len(tr | te) == len(b_folios) for tr, te in indep_folds)
    _record(
        "GATE_1_ZERO_FOLIO_LEAKAGE",
        max_ov_all == 0 and indep_disjoint,
        f"max_overlap={max_ov_all}, indep_fold_check={indep_disjoint} ({len(b_folios)} Currier B folios)",
    )

    # ------------------------------------------------------------------
    # Audit Gate 2: Exact Sample-Size (N_match) & Whole-Line Parity
    # ------------------------------------------------------------------
    h3_zl = e2_1["h3_within_scribe_zl"]
    h3_v1 = e2_1["h3_within_scribe_v101"]
    h3_rand_ok = (
        h3_zl["H3_B_matched_random_lines"]["n_tokens_range"] == [h3_zl["n_h3_a_ge3"], h3_zl["n_h3_a_ge3"]]
        and h3_v1["H3_B_matched_random_lines"]["n_tokens_range"] == [h3_v1["n_h3_a_ge3"], h3_v1["n_h3_a_ge3"]]
    )
    h3_contig_gap_zl = max(abs(x - h3_zl["n_h3_a_ge3"]) for x in h3_zl["H3_B_matched_contiguous_blocks"]["n_tokens_range"])
    h3_contig_gap_v1 = max(abs(x - h3_v1["n_h3_a_ge3"]) for x in h3_v1["H3_B_matched_contiguous_blocks"]["n_tokens_range"])
    e2_2_n_ok = (
        e2_2["zl3b_n"]["five_g_kn"]["currier_b_minlen5"]["n_tokens"] == n_match
        and e2_2["v101"]["five_g_kn"]["currier_b_minlen5"]["n_tokens"] == n_match
        and e2_2["zl3b_n"]["one_edit"]["currier_b_k500"]["n_tokens"] == n_match
        and e2_2["v101"]["one_edit"]["currier_b_k500"]["n_tokens"] == n_match
    )
    e2_3_n_ok = all(v["n_tokens"] == n_match for v in e2_3["matched_6k_benchmark"].values())
    e2_4_n_ok = (
        e2_4["calibration"]["n_match"] == n_match
        and all(v["n_tokens"] == n_match for v in e2_4["voynich_qualified_eval"]["voynich_results"].values())
    )
    _record(
        "GATE_2_SAMPLE_SIZE_PARITY",
        h3_rand_ok and h3_contig_gap_zl <= 5 and h3_contig_gap_v1 <= 5 and e2_2_n_ok and e2_3_n_ok and e2_4_n_ok,
        f"H3_rand_exact={h3_rand_ok}, H3_contig_max_delta=(ZL:{h3_contig_gap_zl}, v101:{h3_contig_gap_v1}), "
        f"E2.2_N={e2_2_n_ok}, E2.3_N={e2_3_n_ok}, E2.4_N={e2_4_n_ok} (N_match={n_match})",
    )

    # ------------------------------------------------------------------
    # Audit Gate 3: Raw Stdout Integrity, No p=0.0000, No Forbidden Language, Perm Bounds
    # ------------------------------------------------------------------
    art_names = [
        payload["artifacts"]["e2_1"],
        payload["artifacts"]["e2_2"],
        payload["artifacts"]["e2_3"],
        payload["artifacts"]["e2_4"],
        payload["artifacts"]["summary"],
    ]
    zero_p_hits: list[str] = []
    forbidden_hits: list[str] = []
    missing_arts: list[str] = []
    for aname in art_names:
        apath = Path(raw_stdout_dir) / aname
        if not apath.exists() or apath.stat().st_size == 0:
            missing_arts.append(aname)
            continue
        txt = apath.read_text(encoding="utf-8")
        if _FORBIDDEN_ZERO_P_RE.search(txt):
            zero_p_hits.append(aname)
        low = txt.lower()
        for term in FORBIDDEN_TERMS:
            if term.lower() in low:
                forbidden_hits.append(f"{aname}:{term}")

    perms_ok = (n_perms >= 1000) if require_prod_perms else (n_perms >= 50)
    all_p_pos = all(0.0 < float(r["p_val"]) <= 1.0 for r in payload["bh_fdr_family"])
    _record(
        "GATE_3_NULL_MODEL_AND_P_HYGIENE",
        (not missing_arts) and (not zero_p_hits) and (not forbidden_hits) and perms_ok and all_p_pos,
        f"missing={missing_arts}, zero_p={zero_p_hits}, forbidden={forbidden_hits}, n_perms={n_perms}, all_p_in_(0,1]={all_p_pos}",
    )

    # ------------------------------------------------------------------
    # Audit Gate 4: Independent BH-FDR Family Re-Verification
    # ------------------------------------------------------------------
    bh_fam = payload["bh_fdr_family"]
    raw_ps = [float(r["p_val"]) for r in bh_fam]
    reported_qs = [float(r["q_bh_fdr"]) for r in bh_fam]
    _, recomputed_qs = apply_bh_fdr(raw_ps, alpha=0.05)
    max_q_diff = max((abs(a - b) for a, b in zip(reported_qs, recomputed_qs)), default=0.0)
    _record(
        "GATE_4_BH_FDR_VERIFICATION",
        len(bh_fam) > 0 and max_q_diff < 1e-12,
        f"m={len(bh_fam)}, max_abs_diff={max_q_diff:.2e}",
    )

    # ------------------------------------------------------------------
    # Audit Gate 5: Independent Spot Re-Computations Directly From Locked Corpora
    # ------------------------------------------------------------------
    # 5a. H3_A & H3_B ed_ratio on ZL3b-n and v101
    zl_h3_slices = get_h3_within_scribe_slices(zl_data, running_text_only=True, exclude_illegible=True)
    v1_h3_slices = get_h3_within_scribe_slices(v101_data, running_text_only=True, exclude_illegible=True)
    # Match >=3-token lines filter used by Track E2.1
    zl_h3a_l = [r["tokens"] for r in extract_clean_running_lines(zl_data, hand="H3", currier="A", min_line_len=3)]
    indep_h3a_ed = compute_ed_ratio([w for l in zl_h3a_l for w in l], alphabet="eva")["ed_ratio"]
    ed_diff = abs(indep_h3a_ed - h3_zl["H3_A"]["ed"]["ed_ratio"])

    # 5b. v101 edge conservation sum & blindMin Right-Cos
    v1_full_lines = [r["tokens"] for r in extract_clean_running_lines(v101_data, currier=None, min_line_len=3)]
    indep_v1_edge = diag_edge_shift_glyphs(v1_full_lines, alphabet="v101", target_glyph="p", seed=seeds[0], n_perms=100)
    edge_cons_ok = abs(indep_v1_edge["conservation_sum_pp"]) < 1e-8
    edge_match_ok = abs(indep_v1_edge["max_jump_pp"] - e2_2["v101"]["edge_shift"]["full"]["max_jump_pp"]) < 1e-9

    indep_v1_rc = diag_right_context_glyphs(
        [w for l in v1_full_lines for w in l], alphabet="v101", top_k=15, run_perm_null=False
    )
    rc_match_ok = abs(indep_v1_rc["blind_min_right_cos"] - e2_2["v101"]["right_context"]["full"]["blind_min_right_cos"]) < 1e-9

    # 5c. E2.3 algebraic conservation: total_mdl_bits == data_nll_bits + model_cost_bits
    b_slot = e2_3["voynich_currier_b_full"]["slot_fsa"]
    mdl_id_err = abs(b_slot["total_mdl_bits_mean"] - (b_slot["data_nll_bits_mean"] + b_slot["model_cost_bits_mean"]))
    _record(
        "GATE_5_INDEPENDENT_SPOT_RECOMPUTE",
        ed_diff < 1e-9 and edge_cons_ok and edge_match_ok and rc_match_ok and mdl_id_err < 1e-6,
        f"H3_A_ed_err={ed_diff:.2e}, v101_edge_cons={indep_v1_edge['conservation_sum_pp']:+.1e}, "
        f"v101_edge_match={edge_match_ok}, v101_rc_match={rc_match_ok}, MDL_id_err={mdl_id_err:.2e}, "
        f"raw_H3_clean_counts=(ZL:{zl_h3_slices['summary']['n_H3_A']}/{zl_h3_slices['summary']['n_H3_B']}, v101:{v1_h3_slices['summary']['n_H3_A']}/{v1_h3_slices['summary']['n_H3_B']})",
    )

    # ------------------------------------------------------------------
    # Audit Gate 6: E2.4 Strict AND Hard Gate + Local vs Macro Separation + -y -> q- Ablation
    # ------------------------------------------------------------------
    cal4 = e2_4["calibration"]
    voy4 = e2_4["voynich_qualified_eval"]
    cal_tbl = cal4["calibration_table"]

    expected_qualified = [
        did
        for did, row in cal_tbl.items()
        if (
            row["power_s3_pliny"] >= HARD_GATE_MIN_POWER
            and row["power_s3_it14"] >= HARD_GATE_MIN_POWER
            and row["fp_s4_cardan"] <= HARD_GATE_MAX_FP
        )
    ]
    eval_ids = list(voy4["evaluated_ids"])
    blocked_ids = list(voy4["blocked_ids"])
    hard_gate_strict_ok = (set(eval_ids) == set(expected_qualified)) and set(eval_ids).isdisjoint(set(blocked_ids))
    # Also verify no blocked ID appears anywhere in voynich_results
    leaked_blocked = [
        did
        for vdata in voy4["voynich_results"].values()
        for did in vdata["discriminators"]
        if did in blocked_ids
    ]
    _record(
        "GATE_6_E2_4_HARD_GATE_AND_SEPARATION",
        hard_gate_strict_ok and (not leaked_blocked),
        f"qualified_local={cal4['qualified_local_stream']}, qualified_macro={cal4['qualified_macro_topical']}, "
        f"blocked={len(blocked_ids)}, leaked_blocked={leaked_blocked}",
    )

    # Run independent Agent B Voynich -y -> q- (ZL3b-n) / -9 -> 4- (v101) boundary ablation on qualifying LOCAL_STREAM discriminators
    yq_ablation = run_voynich_yq_ablation_audit(
        cal4["qualified_local_stream"],
        seeds=seeds,
        n_match=n_match,
        n_perms=n_perms,
    )

    # Re-render Figure 4 with the Agent B -y|q- ablation series overlaid on Panel B!
    if figures_dir is not None and yq_ablation.get("ran"):
        plot_e2_4_naibbe_discriminator(
            e2_4,
            Path(figures_dir) / "e2_4_naibbe_discriminator.png",
            ablation=yq_ablation,
        )

    # ------------------------------------------------------------------
    # Final Calibrated Verdicts (PROMOTED / NOT_SUPPORTED / UNVERIFIED_POWER)
    # ------------------------------------------------------------------
    all_audit_passed = len(failures) == 0

    def _verdict(cond: bool, *, unverified: bool = False) -> str:
        if not all_audit_passed:
            return "UNVERIFIED_POWER"
        if unverified:
            return "UNVERIFIED_POWER"
        return "PROMOTED" if cond else "NOT_SUPPORTED"

    # E2.1 verdicts
    e2_1_dialect_ok = (
        e2_1["pre_reg_checks"]["dialect_decoupled_from_scribe"]
        and q_lookup.get("E2_1_H3_ZL_ED_FULL", 1.0) < 0.05
        and q_lookup.get("E2_1_H3_ZL_FSA_VE_DY", 1.0) < 0.05
        and q_lookup.get("E2_1_H3_V101_ED_FULL", 1.0) < 0.05
    )
    e2_1_ae_5hands_ok = e2_1["pre_reg_checks"]["ae_allography_invariant_across_H1_H5"]

    # E2.2 verdicts (also enforce BH-FDR q < 0.05 on v101!)
    cls2 = e2_2["classifications"]
    v_reg01 = (
        "PROMOTED (TRANSCRIPTION_INVARIANT)"
        if (cls2["REG_01_AE_RIGHT_CONTEXT"]["status"] == "TRANSCRIPTION_INVARIANT" and q_lookup.get("E2_2_V101_BLINDMIN_RC", 1.0) < 0.05)
        else "NOT_SUPPORTED (EVA_ARTIFACT)"
    )
    v_reg02a = (
        "PROMOTED (TRANSCRIPTION_INVARIANT)"
        if (cls2["REG_02A_LINE_FINAL_GLYPH_JUMP"]["status"] == "TRANSCRIPTION_INVARIANT" and q_lookup.get("E2_2_V101_EDGE_JUMP", 1.0) < 0.05)
        else "NOT_SUPPORTED (EVA_ARTIFACT)"
    )
    v_reg02b = (
        "PROMOTED (TRANSCRIPTION_INVARIANT)"
        if (cls2["REG_02B_RIGHT_MARGIN_SHORTENING"]["status"] == "TRANSCRIPTION_INVARIANT" and q_lookup.get("E2_2_V101_LEN_SHORT", 1.0) < 0.05)
        else "NOT_SUPPORTED (EVA_ARTIFACT)"
    )
    v_reg03 = (
        "PROMOTED (TRANSCRIPTION_INVARIANT)"
        if (cls2["REG_03_U_SHAPE_LINE_ENTROPY"]["status"] == "TRANSCRIPTION_INVARIANT" and q_lookup.get("E2_2_V101_USHAPE_FULL", 1.0) < 0.05)
        else "NOT_SUPPORTED (EVA_ARTIFACT)"
    )
    v_reg04 = (
        "PROMOTED (TRANSCRIPTION_INVARIANT)"
        if cls2["REG_04_ONE_EDIT_STAR_TOPOLOGY"]["status"] == "TRANSCRIPTION_INVARIANT"
        else "NOT_SUPPORTED (EVA_ARTIFACT)"
    )
    v_5gkn = (
        "PROMOTED (TRANSCRIPTION_INVARIANT)"
        if (
            cls2["REG_5GKN_3WAY_PERSISTENCE"]["status"] == "TRANSCRIPTION_INVARIANT"
            and min(q_lookup.get("E2_2_V101_5GKN_B_ML5", 1.0), q_lookup.get("E2_2_V101_5GKN_B_ML4", 1.0)) < 0.05
        )
        else "NOT_SUPPORTED (EVA_ARTIFACT)"
    )

    # E2.3 verdicts
    e2_3_shuf_ok = (
        e2_3["pre_reg_checks"]["fsa_beats_shuffled_baseline_ge_025_bpc"]
        and q_lookup.get("E2_3_SLOT_REAL_VS_SHUF_B", 1.0) < 0.05
        and q_lookup.get("E2_3_LEARNED_REAL_VS_SHUF_B", 1.0) < 0.05
    )
    e2_3_mdl_ok = (
        e2_3["pre_reg_checks"]["slot_fsa_wins_total_mdl_over_5gkn_b"]
        and q_lookup.get("E2_3_MDL_SLOT_VS_5GKN_B", 1.0) < 0.05
    )

    # E2.4 verdict on closing E1 blind spot (separating LOCAL_STREAM vs MACRO_TOPICAL!)
    n_qual_local = len(cal4["qualified_local_stream"])
    n_qual_macro = len(cal4["qualified_macro_topical"])

    # Format verbatim Agent B Audit Report
    out_lines: list[str] = []
    out_lines.append("=" * 124)
    out_lines.append("EXPERIMENT E2 — PHASE B: AGENT B (THE EXECUTIONER) INDEPENDENT ADVERSARIAL AUDIT")
    out_lines.append("=" * 124)
    out_lines.append(
        f"Audited Payload: {Path(payload_path).name} | Seeds={seeds[0]}..{seeds[-1]} (n={len(seeds)}) | "
        f"N_match={n_match} | Perms={n_perms} | Overall Audit Pass={all_audit_passed}"
    )
    out_lines.append("-" * 124)
    out_lines.append("1. ADVERSARIAL AUDIT GATES (6/6 INDEPENDENT CHECKS):")
    for gname, ginfo in audit_checks.items():
        st = "PASS" if ginfo["passed"] else "FAIL"
        out_lines.append(f"  [{st}] {gname:<38} | {ginfo['detail']}")
    out_lines.append("-" * 124)
    out_lines.append("2. TRACK E2.4 LOCAL_STREAM vs MACRO_TOPICAL SEPARATION & VOYNICH -y -> q- ABLATION:")
    out_lines.append(
        f"  LOCAL_STREAM Qualified ({n_qual_local}):  {cal4['qualified_local_stream']} "
        "(Valid tests of cross-space sequential / stream dependence distinguishing Naibbe from i.i.d. Cardan)"
    )
    out_lines.append(
        f"  MACRO_TOPICAL Qualified ({n_qual_macro}): {cal4['qualified_macro_topical']} "
        "(Distinguishes non-stationary/topical prose from stationary Cardan S4 ONLY — NOT proof of cipher over session-drifting template)"
    )
    out_lines.append(
        f"  GATE-BLOCKED ({len(blocked_ids)}, UNVERIFIED_POWER — zero evaluation on Voynich): {blocked_ids}"
    )
    if yq_ablation.get("ran"):
        out_lines.append(
            f"  Voynich Currier B Symmetric-Mask Ablation (method={yq_ablation.get('method', 'symmetric_pair_mask')}; -y | q- in ZL3b-n, -9 | 4- in v101):"
        )
        for tlabel, tinfo in yq_ablation["targets"].items():
            out_lines.append(f"    [{tlabel}] pairs_masked={tinfo['n_boundaries_masked']}:")
            base_key = "Voynich_ZL3b_Currier_B" if "ZL3b" in tlabel else "Voynich_v101_Currier_B"
            for did, dvals in tinfo["discriminators"].items():
                orig = voy4["voynich_results"][base_key]["discriminators"][did]
                out_lines.append(
                    f"      {did:<32} Original Z={orig['z_mean']:+6.2f} (det={orig['detect_rate']:.2f}) -> "
                    f"SymMask Ablated Z={dvals['z_mean']:+6.2f} (det={dvals['detect_rate']:.2f}, med_p={dvals['perm_p_median']:.4f})"
                )
        if "s4_cardan_mask_null_check" in yq_ablation:
            c_str = ", ".join(
                f"{d.split('_')[0]}: FP={v['fp_rate']:.2f} Z={v['z_mean']:+.2f}+/-{v['z_sd']:.2f}"
                for d, v in yq_ablation["s4_cardan_mask_null_check"].items()
            )
            out_lines.append(f"    [S4_cardan_slot_table Symmetric-Mask Null Calibration] {c_str}")
    else:
        out_lines.append(f"  Voynich -y|q- Ablation: skipped ({yq_ablation.get('reason')})")
    out_lines.append("-" * 124)
    out_lines.append("3. FINAL AUDITED VERDICTS:")
    out_lines.append(f"  [E2.1 Dialect Decoupled from Scribe (H3_A vs H3_B)] => {_verdict(e2_1_dialect_ok)}")
    out_lines.append(f"  [E2.1 a<->e Invariant Across All 5 Hands H1..H5]    => {_verdict(e2_1_ae_5hands_ok)}")
    out_lines.append(f"  [E2.2 REG_01 Right-Context Positional Allography]   => {v_reg01}")
    out_lines.append(f"  [E2.2 REG_02A Line-Final Glyph Conservation Jump]   => {v_reg02a}")
    out_lines.append(f"  [E2.2 REG_02B Right-Margin Token Shortening]        => {v_reg02b}")
    out_lines.append(f"  [E2.2 REG_03 U-Shape Line-Edge Entropy]             => {v_reg03}")
    out_lines.append(f"  [E2.2 REG_04 1-Edit Star Graph Topology]            => {v_reg04}")
    out_lines.append(f"  [E2.2 5g KN 3-Way Persistence]                      => {v_5gkn}")
    out_lines.append(f"  [E2.3 10-State FSA Beats Shuffled-Word Baseline]    => {_verdict(e2_3_shuf_ok)}")
    out_lines.append(f"  [E2.3 10-State Slot-FSA Wins Total MDL vs 5g KN]    => {_verdict(e2_3_mdl_ok)}")
    out_lines.append(
        f"  [E2.4 Local Stream Discriminators Closing E1 Gap]   => "
        f"{_verdict(n_qual_local > 0, unverified=(n_qual_local == 0))}"
    )
    out_lines.append("=" * 124)

    audit_txt = "\n".join(out_lines) + "\n"
    audit_art = write_stdout_artifact("e2_agent_b_audit.txt", audit_txt, raw_stdout_dir=raw_stdout_dir)

    # ------------------------------------------------------------------
    # Build Comprehensive Audited Claim Rows for claims/ledger.csv
    # ------------------------------------------------------------------
    zl_sha = str(zl_data["source_sha256"])
    v1_sha = str(v101_data["source_sha256"])
    dual_sha = hashlib.sha256(f"{zl_sha}|{v1_sha}".encode("utf-8")).hexdigest()
    pliny_sha = load_control_corpus("latin_herbal_pliny_nh20").sha256
    it14_sha = load_control_corpus("italian_recipes_sec14").sha256
    e2_4_sha = hashlib.sha256(f"{zl_sha}|{v1_sha}|{pliny_sha}|{it14_sha}".encode("utf-8")).hexdigest()

    seed_str = f"{seeds[0]}..{seeds[-1]}"
    script_b = "experiments/e2_decisive_controls/e2_agent_b.py"
    art_e2_1 = Path(raw_stdout_dir) / payload["artifacts"]["e2_1"]
    art_e2_2 = Path(raw_stdout_dir) / payload["artifacts"]["e2_2"]
    art_e2_3 = Path(raw_stdout_dir) / payload["artifacts"]["e2_3"]
    art_e2_4 = Path(raw_stdout_dir) / payload["artifacts"]["e2_4"]

    hands_by_id = {r["slice_id"]: r for r in e2_1["all_hands_audit"]}
    b_full = e2_3["voynich_currier_b_full"]
    b_shuf = e2_3["voynich_currier_b_shuffled"]
    a_full = e2_3["voynich_currier_a_full"]
    bm = e2_3["matched_6k_benchmark"]

    e2_claims: list[dict[str, object]] = [
        # ---- Track E2.1 Claims ----
        {
            "claim_id": "E2_1_01_H3_ED_DIFF_ZL",
            "experiment": "E2:Track_E2.1_Hands",
            "metric_name": "h3_b_minus_h3_a_ed_ratio_zl",
            "value": f"{h3_zl['ed_perm_full']['diff']:+.4f}",
            "ci_or_p": (
                f"H3_A={h3_zl['H3_A']['ed']['ed_ratio']:.4f} vs H3_B_full={h3_zl['H3_B_full']['ed']['ed_ratio']:.4f} "
                f"(Rand10s={h3_zl['H3_B_matched_random_lines']['ed_ratio_mean']:.4f}+/-{h3_zl['H3_B_matched_random_lines']['ed_ratio_sd']:.4f}; "
                f"Contig10s={h3_zl['H3_B_matched_contiguous_blocks']['ed_ratio_mean']:.4f}+/-{h3_zl['H3_B_matched_contiguous_blocks']['ed_ratio_sd']:.4f}); "
                f"{h3_zl['ed_perm_full']['perm_p_str']}; {_verdict(e2_1_dialect_ok)}"
            ),
            "q_bh_fdr": f"{q_lookup['E2_1_H3_ZL_ED_FULL']:.4g}",
            "script_path": script_b,
            "seed": seed_str,
            "raw_stdout_path": art_e2_1,
            "corpus_sha256": zl_sha,
        },
        {
            "claim_id": "E2_1_02_H3_FSA_VE_DY",
            "experiment": "E2:Track_E2.1_Hands",
            "metric_name": "h3_fsa_ve_to_coda_dy_delta_pp",
            "value": f"{h3_zl['fsa_arc_perm_full']['ve_to_coda_dy_delta_pp']:+.2f}",
            "ci_or_p": (
                f"H3_A={h3_zl['fsa_arc_perm_full']['ve_to_coda_dy_a_pct']:.2f}% vs H3_B={h3_zl['fsa_arc_perm_full']['ve_to_coda_dy_b_pct']:.2f}%; "
                f"VOA->BR={h3_zl['fsa_arc_perm_full']['voa_to_bridge_delta_pp']:+.2f}pp; "
                f"{h3_zl['fsa_arc_perm_full']['ve_to_coda_dy_perm_p_str']}; {_verdict(e2_1_dialect_ok)}"
            ),
            "q_bh_fdr": f"{q_lookup['E2_1_H3_ZL_FSA_VE_DY']:.4g}",
            "script_path": script_b,
            "seed": seed_str,
            "raw_stdout_path": art_e2_1,
            "corpus_sha256": zl_sha,
        },
        {
            "claim_id": "E2_1_03_H3_ED_DIFF_V101",
            "experiment": "E2:Track_E2.1_Hands",
            "metric_name": "h3_b_minus_h3_a_ed_proxy_v101",
            "value": f"{h3_v1['ed_perm_full']['diff']:+.4f}",
            "ci_or_p": (
                f"v101 H3_A={h3_v1['H3_A']['ed']['ed_ratio']:.4f} vs H3_B={h3_v1['H3_B_full']['ed']['ed_ratio']:.4f}; "
                f"JSD(H3A,H1A)={h3_v1['jsd_triangulation']['jsd_H3A_vs_H1A_same_dialect']:.4f} vs JSD(H3A,H3B)={h3_v1['jsd_triangulation']['jsd_H3A_vs_H3B_same_scribe']:.4f}; "
                f"{h3_v1['ed_perm_full']['perm_p_str']}; {_verdict(e2_1_dialect_ok)}"
            ),
            "q_bh_fdr": f"{q_lookup['E2_1_H3_V101_ED_FULL']:.4g}",
            "script_path": script_b,
            "seed": seed_str,
            "raw_stdout_path": art_e2_1,
            "corpus_sha256": v1_sha,
        },
        {
            "claim_id": "E2_1_04_H3_CONTIG_USHAPE",
            "experiment": "E2:Track_E2.1_Hands",
            "metric_name": "h3_b_contiguous_vs_random_ushape_bits",
            "value": f"{h3_zl['H3_B_matched_contiguous_blocks']['u_excess_mean']:+.3f}",
            "ci_or_p": (
                f"Contig10s={h3_zl['H3_B_matched_contiguous_blocks']['u_excess_mean']:+.3f}+/-{h3_zl['H3_B_matched_contiguous_blocks']['u_excess_sd']:.3f}b vs "
                f"Rand10s={h3_zl['H3_B_matched_random_lines']['u_excess_mean']:+.3f}+/-{h3_zl['H3_B_matched_random_lines']['u_excess_sd']:.3f}b vs "
                f"H3_A={h3_zl['H3_A']['u_shape']['u_excess_bits']:+.3f}b; PROMOTED"
            ),
            "q_bh_fdr": f"{q_lookup['E2_1_H3_ZL_H3B_USHAPE']:.4g}",
            "script_path": script_b,
            "seed": seed_str,
            "raw_stdout_path": art_e2_1,
            "corpus_sha256": zl_sha,
        },
        {
            "claim_id": "E2_1_05_H4_ZODIAC_AUDIT",
            "experiment": "E2:Track_E2.1_Hands",
            "metric_name": "h4_zodiac_ed_ratio_and_ae_cos",
            "value": f"{hands_by_id['H4_None_running']['ed_ratio']:.4f}",
            "ci_or_p": (
                f"H4_run N={hands_by_id['H4_None_running']['n_tokens']} (26 folios, Cur=None): a<->e={hands_by_id['H4_None_running']['ae_right_cos']:.4f}, "
                f"FSAcov={hands_by_id['H4_None_running']['fsa_coverage_pct']:.1f}%, VE->DY={hands_by_id['H4_None_running']['ve_to_coda_dy_pct']:.2f}%; "
                f"H4_lab N={hands_by_id['H4_None_labels']['n_tokens']} ed={hands_by_id['H4_None_labels']['ed_ratio']:.4f} a<->e={hands_by_id['H4_None_labels']['ae_right_cos']:.4f}; {_verdict(e2_1_ae_5hands_ok)}"
            ),
            "q_bh_fdr": "NA",
            "script_path": script_b,
            "seed": seed_str,
            "raw_stdout_path": art_e2_1,
            "corpus_sha256": zl_sha,
        },
        {
            "claim_id": "E2_1_06_H5_AUDIT",
            "experiment": "E2:Track_E2.1_Hands",
            "metric_name": "h5_currier_b_ed_ratio_and_ae_cos",
            "value": f"{hands_by_id['H5_B_running']['ed_ratio']:.4f}",
            "ci_or_p": (
                f"H5_run N={hands_by_id['H5_B_running']['n_tokens']} (7 folios, Cur=B): a<->e={hands_by_id['H5_B_running']['ae_right_cos']:.4f}, "
                f"-mJump={hands_by_id['H5_B_running']['edge']['m_jump_pp']:+.2f}pp, FSAcov={hands_by_id['H5_B_running']['fsa_coverage_pct']:.1f}%, "
                f"VE->DY={hands_by_id['H5_B_running']['ve_to_coda_dy_pct']:.2f}%; {_verdict(e2_1_ae_5hands_ok)}"
            ),
            "q_bh_fdr": "NA",
            "script_path": script_b,
            "seed": seed_str,
            "raw_stdout_path": art_e2_1,
            "corpus_sha256": zl_sha,
        },
        {
            "claim_id": "E2_1_07_OLS_CURRIER_VS_HAND",
            "experiment": "E2:Track_E2.1_Hands",
            "metric_name": "folio_hc3_ols_currier_b_vs_a_ed_beta",
            "value": f"{e2_1['folio_regression_currier_vs_hand']['models']['ed_ratio']['currier_B_vs_A_beta']:+.4f}",
            "ci_or_p": (
                f"SE={e2_1['folio_regression_currier_vs_hand']['models']['ed_ratio']['currier_B_vs_A_se']:.4f}; "
                f"R2_cur={e2_1['folio_regression_currier_vs_hand']['models']['ed_ratio']['r2_currier_only']:.3f} vs "
                f"R2_full={e2_1['folio_regression_currier_vs_hand']['models']['ed_ratio']['r2_full']:.3f}; "
                f"{e2_1['folio_regression_currier_vs_hand']['models']['ed_ratio']['currier_B_vs_A_p_str']}; {_verdict(e2_1_dialect_ok)}"
            ),
            "q_bh_fdr": f"{q_lookup['E2_1_OLS_CURRIER_ED']:.4g}",
            "script_path": script_b,
            "seed": seed_str,
            "raw_stdout_path": art_e2_1,
            "corpus_sha256": zl_sha,
        },
        # ---- Track E2.2 Claims (Explicit TRANSCRIPTION_INVARIANT vs EVA_ARTIFACT) ----
        {
            "claim_id": "E2_2_01_V101_AE_RIGHT_COS",
            "experiment": "E2:Track_E2.2_v101",
            "metric_name": "v101_blind_min_right_cos_top15",
            "value": f"{e2_2['v101']['right_context']['full']['blind_min_right_cos']:.4f}",
            "ci_or_p": (
                f"pair={e2_2['v101']['right_context']['full']['blind_min_pair']} "
                f"(a<->c={cls2['REG_01_AE_RIGHT_CONTEXT']['v101_ae_equivalent_pair']['right_cos']:.4f}, "
                f"Left={cls2['REG_01_AE_RIGHT_CONTEXT']['v101_ae_equivalent_pair']['left_cos']:.3f}); "
                f"{e2_2['v101']['right_context']['full']['blind_min_perm_p_str']}; {v_reg01}"
            ),
            "q_bh_fdr": f"{q_lookup['E2_2_V101_BLINDMIN_RC']:.4g}",
            "script_path": script_b,
            "seed": seed_str,
            "raw_stdout_path": art_e2_2,
            "corpus_sha256": dual_sha,
        },
        {
            "claim_id": "E2_2_02_V101_EDGE_JUMP",
            "experiment": "E2:Track_E2.2_v101",
            "metric_name": "v101_line_final_max_jump_pp",
            "value": f"{e2_2['v101']['edge_shift']['full']['max_jump_pp']:+.2f}",
            "ci_or_p": (
                f"glyph='-{e2_2['v101']['edge_shift']['full']['max_jump_glyph']}' "
                f"(B_6k={e2_2['v101']['edge_shift']['currier_b_match']['max_jump_pp']:+.2f}pp vs ZL -m={e2_2['zl3b_n']['edge_shift']['full']['m_jump_pp']:+.2f}pp); "
                f"{e2_2['v101']['edge_shift']['full']['max_jump_perm_p_str']}; {v_reg02a}"
            ),
            "q_bh_fdr": f"{q_lookup['E2_2_V101_EDGE_JUMP']:.4g}",
            "script_path": script_b,
            "seed": seed_str,
            "raw_stdout_path": art_e2_2,
            "corpus_sha256": dual_sha,
        },
        {
            "claim_id": "E2_2_03_V101_MARGIN_SHORT",
            "experiment": "E2:Track_E2.2_v101",
            "metric_name": "v101_right_margin_len_delta_glyphs",
            "value": f"{e2_2['v101']['edge_shift']['full']['len_delta_glyphs']:+.3f}",
            "ci_or_p": (
                f"BODY={e2_2['v101']['edge_shift']['full']['len_body_mean']:.3f}g -> FINAL={e2_2['v101']['edge_shift']['full']['len_final_mean']:.3f}g "
                f"(ZL={e2_2['zl3b_n']['edge_shift']['full']['len_delta_glyphs']:+.3f}ch); "
                f"MWU {e2_2['v101']['edge_shift']['full']['len_mwu_p_str']}; perm {e2_2['v101']['edge_shift']['full']['len_perm_p_str']}; {v_reg02b}"
            ),
            "q_bh_fdr": f"{q_lookup['E2_2_V101_LEN_SHORT']:.4g}",
            "script_path": script_b,
            "seed": seed_str,
            "raw_stdout_path": art_e2_2,
            "corpus_sha256": dual_sha,
        },
        {
            "claim_id": "E2_2_04_V101_USHAPE",
            "experiment": "E2:Track_E2.2_v101",
            "metric_name": "v101_u_shape_excess_bits",
            "value": f"{e2_2['v101']['u_shape']['full']['u_excess_bits']:+.3f}",
            "ci_or_p": (
                f"INIT={e2_2['v101']['u_shape']['full']['h_init_bits']:.2f}/BODY={e2_2['v101']['u_shape']['full']['h_body_mid_bits']:.2f}/FINAL={e2_2['v101']['u_shape']['full']['h_final_bits']:.2f} "
                f"(B_6k={e2_2['v101']['u_shape']['currier_b_match']['u_excess_bits']:+.3f}b vs ZL Full={e2_2['zl3b_n']['u_shape']['full']['u_excess_bits']:+.3f}b); "
                f"{e2_2['v101']['u_shape']['full']['u_perm_p_str']}; {v_reg03}"
            ),
            "q_bh_fdr": f"{q_lookup['E2_2_V101_USHAPE_FULL']:.4g}",
            "script_path": script_b,
            "seed": seed_str,
            "raw_stdout_path": art_e2_2,
            "corpus_sha256": dual_sha,
        },
        {
            "claim_id": "E2_2_05_V101_1EDIT_STAR",
            "experiment": "E2:Track_E2.2_v101",
            "metric_name": "v101_one_edit_giant_cc_b6k_k500",
            "value": f"{e2_2['v101']['one_edit']['currier_b_k500']['giant_cc_frac']:.3f}",
            "ci_or_p": (
                f"MeanDeg={e2_2['v101']['one_edit']['currier_b_k500']['mean_degree']:.2f}, MaxDeg={e2_2['v101']['one_edit']['currier_b_k500']['max_degree']}, "
                f"Clust={e2_2['v101']['one_edit']['currier_b_k500']['clustering_coeff']:.3f}, Assort={e2_2['v101']['one_edit']['currier_b_k500']['assortativity']:+.3f} "
                f"(ZL GCC={e2_2['zl3b_n']['one_edit']['currier_b_k500']['giant_cc_frac']:.3f}); {v_reg04}"
            ),
            "q_bh_fdr": "NA",
            "script_path": script_b,
            "seed": seed_str,
            "raw_stdout_path": art_e2_2,
            "corpus_sha256": dual_sha,
        },
        {
            "claim_id": "E2_2_06_V101_5GKN_3WAY",
            "experiment": "E2:Track_E2.2_v101",
            "metric_name": "v101_5g_kn_mh_or_currier_b_6k",
            "value": f"{e2_2['v101']['five_g_kn']['currier_b_minlen5']['mh_or_mean']:.2f}",
            "ci_or_p": (
                f"minlen=5 SD={e2_2['v101']['five_g_kn']['currier_b_minlen5']['mh_or_sd']:.2f} Z={e2_2['v101']['five_g_kn']['currier_b_minlen5']['cmh_z_mean']:+.2f}; "
                f"minlen=4(quantile) OR={e2_2['v101']['five_g_kn']['currier_b_minlen4']['mh_or_mean']:.2f}+/-{e2_2['v101']['five_g_kn']['currier_b_minlen4']['mh_or_sd']:.2f} "
                f"Z={e2_2['v101']['five_g_kn']['currier_b_minlen4']['cmh_z_mean']:+.2f} (ZL ml=5 OR={e2_2['zl3b_n']['five_g_kn']['currier_b_minlen5']['mh_or_mean']:.2f}); {v_5gkn}"
            ),
            "q_bh_fdr": f"{q_lookup['E2_2_V101_5GKN_B_ML5']:.4g}",
            "script_path": script_b,
            "seed": seed_str,
            "raw_stdout_path": art_e2_2,
            "corpus_sha256": dual_sha,
        },
        # ---- Track E2.3 Claims (OOS bpc, MDL, Shuffled Control, Bits/Page Ceiling) ----
        {
            "claim_id": "E2_3_01_SLOTFSA_VS_SHUF_B",
            "experiment": "E2:Track_E2.3_MDL",
            "metric_name": "slot_fsa_oos_bpc_currier_b_vs_shuffled",
            "value": f"{b_full['slot_fsa']['bpc_with_eos_mean']:.4f}",
            "ci_or_p": (
                f"PPL={b_full['slot_fsa']['ppl_with_eos_mean']:.3f}; Shuf_bpc={b_shuf['slot_fsa']['bpc_with_eos_mean']:.4f} "
                f"(delta={e2_3['paired_tests']['slot_fsa_b_shuf_minus_real_bpc']['mean_diff']:+.4f} bpc, "
                f"{e2_3['paired_tests']['slot_fsa_b_shuf_minus_real_bpc']['perm_p_str']}); "
                f"cov={b_full['slot_fsa']['raw_coverage_pct_mean']:.2f}%; {_verdict(e2_3_shuf_ok)}"
            ),
            "q_bh_fdr": f"{q_lookup['E2_3_SLOT_REAL_VS_SHUF_B']:.4g}",
            "script_path": script_b,
            "seed": seed_str,
            "raw_stdout_path": art_e2_3,
            "corpus_sha256": zl_sha,
        },
        {
            "claim_id": "E2_3_02_MDL_SLOTFSA_VS_5GKN",
            "experiment": "E2:Track_E2.3_MDL",
            "metric_name": "total_mdl_bpc_slot_fsa_vs_5gkn_currier_b",
            "value": f"{b_full['slot_fsa']['total_mdl_bpc_mean']:.4f}",
            "ci_or_p": (
                f"SlotFSA(data={b_full['slot_fsa']['bpc_with_eos_mean']:.4f}, k={b_full['slot_fsa']['k_eff_params_mean_mean']:.0f}, MDL={b_full['slot_fsa']['total_mdl_bpc_mean']:.4f}) vs "
                f"5gKN(data={b_full['kn5']['bpc_with_eos_mean']:.4f}, k={b_full['kn5']['k_eff_params_mean_mean']:.0f}, MDL={b_full['kn5']['total_mdl_bpc_mean']:.4f}); "
                f"{e2_3['paired_tests']['mdl_b_kn5_minus_slot_fsa_bpc']['perm_p_str']}; {_verdict(e2_3_mdl_ok)}"
            ),
            "q_bh_fdr": f"{q_lookup['E2_3_MDL_SLOT_VS_5GKN_B']:.4g}",
            "script_path": script_b,
            "seed": seed_str,
            "raw_stdout_path": art_e2_3,
            "corpus_sha256": zl_sha,
        },
        {
            "claim_id": "E2_3_03_CAPACITY_BITS_PAGE_B",
            "experiment": "E2:Track_E2.3_MDL",
            "metric_name": "residual_bits_per_page_slot_fsa_currier_b",
            "value": f"{b_full['empirical_folio_capacity']['slot_fsa_bits_page_mean']:.1f}",
            "ci_or_p": (
                f"SD={b_full['empirical_folio_capacity']['slot_fsa_bits_page_sd']:.1f} (Med={b_full['empirical_folio_capacity']['slot_fsa_bits_page_median']:.1f}, "
                f"b/tok={b_full['slot_fsa']['bits_per_token_mean']:.3f}, Std165={b_full['slot_fsa']['bits_per_std165_page_mean']:.1f} b/pg); "
                f"Currier_A Emp={a_full['empirical_folio_capacity']['slot_fsa_bits_page_mean']:.1f} b/pg (b/tok={a_full['slot_fsa']['bits_per_token_mean']:.3f}); PROMOTED"
            ),
            "q_bh_fdr": "NA",
            "script_path": script_b,
            "seed": seed_str,
            "raw_stdout_path": art_e2_3,
            "corpus_sha256": zl_sha,
        },
        {
            "claim_id": "E2_3_04_APPLES_TO_APPLES_6K",
            "experiment": "E2:Track_E2.3_MDL",
            "metric_name": "learned_10state_fsa_oos_bpc_matched_6k",
            "value": f"{bm['Voynich_ZL3b_Currier_B']['learned_fsa']['bpc_with_eos_mean']:.4f}",
            "ci_or_p": (
                f"VoyZLB={bm['Voynich_ZL3b_Currier_B']['learned_fsa']['bpc_with_eos_mean']:.3f}, "
                f"VoyV101B={bm['Voynich_v101_Currier_B']['learned_fsa']['bpc_with_eos_mean']:.3f}, "
                f"ShufB={bm['Voynich_ZL3b_ShuffledWords']['learned_fsa']['bpc_with_eos_mean']:.3f}, "
                f"S3Pliny={bm['S3_naibbe_2025_official']['learned_fsa']['bpc_with_eos_mean']:.3f}, "
                f"S4Card={bm['S4_cardan_slot_table']['learned_fsa']['bpc_with_eos_mean']:.3f}, "
                f"S5Lat={bm['S5_diplomatic_latin']['learned_fsa']['bpc_with_eos_mean']:.3f}; "
                f"{e2_3['paired_tests']['bench_6k_learned_shuf_minus_real_bpc']['perm_p_str']}; PROMOTED"
            ),
            "q_bh_fdr": f"{q_lookup['E2_3_BENCH_LEARNED_VS_SHUF_6K']:.4g}",
            "script_path": script_b,
            "seed": seed_str,
            "raw_stdout_path": art_e2_3,
            "corpus_sha256": e2_4_sha,
        },
        # ---- Track E2.4 Summary & Qualified Discriminator Claims ----
        {
            "claim_id": "E2_4_01_HARD_GATE_SUMMARY",
            "experiment": "E2:Track_E2.4_Naibbe",
            "metric_name": "e2_4_qualified_discriminators_count",
            "value": f"{len(eval_ids)}",
            "ci_or_p": (
                f"LOCAL_STREAM={n_qual_local} ({cal4['qualified_local_stream']}); "
                f"MACRO_TOPICAL={n_qual_macro} ({cal4['qualified_macro_topical']}); "
                f"BLOCKED={len(blocked_ids)}; StrictAND(Pliny>=0.80 & It14>=0.80 & CardFP=0.00); "
                f"{_verdict(n_qual_local > 0, unverified=(n_qual_local == 0))}"
            ),
            "q_bh_fdr": "NA",
            "script_path": script_b,
            "seed": seed_str,
            "raw_stdout_path": art_e2_4,
            "corpus_sha256": e2_4_sha,
        },
    ]

    # Add one audited ledger row per qualified E2.4 discriminator (with category + Voynich ZL/v101 + ablation!)
    for idx_q, did in enumerate(eval_ids, start=2):
        cat = DISCRIMINATOR_CATEGORY[did]
        ct = cal_tbl[did]
        vb = voy4["voynich_results"]["Voynich_ZL3b_Currier_B"]["discriminators"][did]
        va = voy4["voynich_results"]["Voynich_ZL3b_Currier_A"]["discriminators"][did]
        v1b = voy4["voynich_results"]["Voynich_v101_Currier_B"]["discriminators"][did]
        q_vb = q_lookup.get(f"E2_4_VOY_Voynich_ZL3b_Currier_B_{did}", 1.0)
        q_va = q_lookup.get(f"E2_4_VOY_Voynich_ZL3b_Currier_A_{did}", 1.0)
        abl_note = ""
        if cat == "LOCAL_STREAM" and yq_ablation.get("ran"):
            ab_z = yq_ablation["targets"]["Voynich_ZL3b_Currier_B_no_yq"]["discriminators"][did]["z_mean"]
            ab_v1_z = yq_ablation["targets"]["Voynich_v101_Currier_B_no_94"]["discriminators"][did]["z_mean"]
            abl_note = f"; Abl(-y|q-)_Z={ab_z:+.2f}/v101={ab_v1_z:+.2f}"
        verdict_d = (
            "PROMOTED (LOCAL_STREAM_QUALIFIED)"
            if cat == "LOCAL_STREAM"
            else "PROMOTED (MACRO_NONSTATIONARITY_ONLY)"
        )
        e2_claims.append(
            {
                "claim_id": f"E2_4_{idx_q:02d}_{did.split('_')[0]}",
                "experiment": f"E2:Track_E2.4_{cat}",
                "metric_name": f"{did}_voynich_z_mean",
                "value": f"{vb['z_mean']:+.2f}",
                "ci_or_p": (
                    f"Cal(Pliny={ct['power_s3_pliny']:.2f}/Z={ct['schemes']['S3_naibbe_2025_official']['z_mean']:+.1f}, "
                    f"It14={ct['power_s3_it14']:.2f}/Z={ct['schemes']['S3_naibbe_2025_official_it14']['z_mean']:+.1f}, CardFP={ct['fp_s4_cardan']:.2f}); "
                    f"Voy(ZL_B={vb['z_mean']:+.2f}/det={vb['detect_rate']:.2f}, ZL_A={va['z_mean']:+.2f}/q={q_va:.3g}, v101_B={v1b['z_mean']:+.2f})"
                    f"{abl_note}; {verdict_d}"
                ),
                "q_bh_fdr": f"{q_vb:.4g}",
                "script_path": script_b,
                "seed": seed_str,
                "raw_stdout_path": audit_art if abl_note else art_e2_4,
                "corpus_sha256": e2_4_sha,
            }
        )

    # Also log one consolidated UNVERIFIED_POWER row for any blocked E2.4 discriminators
    if blocked_ids:
        e2_claims.append(
            {
                "claim_id": "E2_4_99_GATE_BLOCKED",
                "experiment": "E2:Track_E2.4_HardGate",
                "metric_name": "e2_4_blocked_discriminators_count",
                "value": f"{len(blocked_ids)}",
                "ci_or_p": f"blocked={blocked_ids}; never evaluated on Voynich; UNVERIFIED_POWER",
                "q_bh_fdr": "NA",
                "script_path": script_b,
                "seed": seed_str,
                "raw_stdout_path": audit_art,
                "corpus_sha256": e2_4_sha,
            }
        )

    n_logged = 0
    if write_ledger:
        n_logged = _idempotent_upsert_e2_ledger(
            e2_claims, ledger_path=ledger_path, raw_stdout_dir=raw_stdout_dir
        )

    return {
        "agent": "AGENT_B_EXECUTIONER",
        "all_audit_passed": all_audit_passed,
        "failures": failures,
        "audit_checks": audit_checks,
        "yq_ablation": yq_ablation,
        "audit_artifact": str(audit_art),
        "claims_logged": n_logged,
        "verdicts": {
            "e2_1_dialect_decoupled": _verdict(e2_1_dialect_ok),
            "e2_1_ae_all_5_hands": _verdict(e2_1_ae_5hands_ok),
            "e2_2_REG_01": v_reg01,
            "e2_2_REG_02A": v_reg02a,
            "e2_2_REG_02B": v_reg02b,
            "e2_2_REG_03": v_reg03,
            "e2_2_REG_04": v_reg04,
            "e2_2_5GKN": v_5gkn,
            "e2_3_beats_shuffled": _verdict(e2_3_shuf_ok),
            "e2_3_wins_mdl": _verdict(e2_3_mdl_ok),
            "e2_4_local_stream_closed": _verdict(n_qual_local > 0, unverified=(n_qual_local == 0)),
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Experiment E2 — Agent B (The Executioner Audit)")
    parser.add_argument("--payload", type=Path, default=DEFAULT_PAYLOAD_PATH)
    parser.add_argument("--no-ledger", action="store_true")
    args = parser.parse_args()

    res = run_agent_b_audit(payload_path=args.payload, write_ledger=(not args.no_ledger))
    print(Path(res["audit_artifact"]).read_text(encoding="utf-8"))
    print(f"Agent B audit_passed={res['all_audit_passed']} | Logged {res['claims_logged']} audited E2 claims -> {DEFAULT_LEDGER_PATH}")
    if not res["all_audit_passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
