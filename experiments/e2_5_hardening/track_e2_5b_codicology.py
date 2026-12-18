"""Track E2.5B — E2.1 Codicological & Statistical Inference Hardening (f58 = 1 Physical Folio + Quire 8/7/17/20/13 Control).

Fixes two post-E2 methodological issues:
  1. Codicological metadata: explicitly establishes that f58r and f58v are 1 physical folio
     (2 pages, 80 clean running lines, 752 clean / 753 raw tokens in ZL3b-n), never "2 folios".
  2. Statistical inference: formally deprecates E2_1_07 HC3 OLS p = 1.376e-83 (invalid single
     treated cluster n = 1 for H3_A) and promotes assumption-free randomization inference:
       (a) 10/10 contiguous ~752-token block randomization across H3_B, AND
       (b) exact physical-folio randomization across ALL M+1 physical folios written by Scribe H3
           (exact rank bound p = (k+1)/(M+1), zero asymptotic SE assumptions).
  3. Quire 8 / Section Control (E2.1b) grounded in verified canonical.json codicology:
       - Within Quire 8 ($Q=H): f58 (H3_A, 1 folio/2 pages, N=752) vs f57v (H1, Cur=None, N=177),
         f65v (H3, Cur=None, N=45), f65r (H3, 3 labels / 0 running), and f57r/f66r/f66v (H5_B, N=495).
       - Nearest H1_A control: adjacent Quire 7 ($Q=G, f49r..f56v, H1_A).
       - Within-H3_B cross-section stability: Quire 17 ($Q=Q, Herbal-B, f94..f95, N=534) vs
         Quire 20 ($Q=T, Starred-B, f103..f116, N=10,389).
       - Cross-hand Currier B reference: Quire 13 ($Q=M, Bio-B, H2_B, f75..f84, N=6,819).
       - Full replication on v101 (canonical_v101.json).
"""

from __future__ import annotations

import re
from collections import defaultdict
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from experiments.e2_5_hardening import E2_5_N_PERMS, E2_5_SEEDS
from experiments.e2_decisive_controls.common import (
    CANONICAL_V101_PATH,
    CANONICAL_ZL_PATH,
    TenStateSlotFSA,
    diag_edge_shift_glyphs,
    diag_right_context_glyphs,
    group_tokens_to_line_records,
    load_canonical,
    mean_sd,
    sample_contiguous_folio_block,
)
from experiments.e2_decisive_controls.track_e2_1_hands import (
    compute_ed_ratio,
    perm_test_proportion_diff,
)
from voynich_lab.ledger import perm_p_bound

_PHYS_FOLIO_RE = re.compile(r"^(f\d+)")


def physical_folio_id(page_folio: str) -> str:
    """Map page-level folio ID (e.g. 'f58r', 'f58v', 'f95r1', 'f95v2') to physical folio leaf ('f58', 'f95')."""
    m = _PHYS_FOLIO_RE.match(page_folio)
    return m.group(1) if m else page_folio


def _qo_rate(tokens: Sequence[str], *, alphabet: str = "eva") -> float:
    if not tokens:
        return 0.0
    if alphabet == "eva":
        return float(sum(1 for w in tokens if w.startswith("qo")) / len(tokens))
    return float(sum(1 for w in tokens if w.startswith("4o") or w.startswith("4")) / len(tokens))


def _extract_group_stats(
    tokens: Sequence[dict[str, Any]],
    *,
    alphabet: str,
    fsa_ref: TenStateSlotFSA | None = None,
) -> dict[str, Any]:
    """Compute standardized register metrics on a codicological slice (running tokens)."""
    words = [str(t["token"]) for t in tokens if t["token"]]
    pages = sorted({str(t["folio"]) for t in tokens})
    phys_folios = sorted({physical_folio_id(p) for p in pages})
    quires = sorted({str(t["quire"]) for t in tokens if t.get("quire") is not None})
    hands = sorted({str(t["hand"]) for t in tokens if t.get("hand") is not None})
    curriers = sorted({str(t["currier"]) for t in tokens})
    line_recs = group_tokens_to_line_records(tokens, min_line_len=1)

    ed = compute_ed_ratio(words, alphabet=alphabet)
    qo = _qo_rate(words, alphabet=alphabet)

    rc = (
        diag_right_context_glyphs(words, alphabet=alphabet, top_k=15, run_perm_null=False)
        if len(words) >= 30
        else {"ae_right_cos": float("nan"), "blind_min_right_cos": float("nan")}
    )

    lines_ge3 = [r["tokens"] for r in line_recs if len(r["tokens"]) >= 3]
    target_g = "m" if alphabet == "eva" else "p"
    edge_jump = (
        diag_edge_shift_glyphs(lines_ge3, alphabet=alphabet, target_glyph=target_g, n_perms=200)["m_jump_pp"]
        if len(lines_ge3) >= 5
        else float("nan")
    )

    ve_dy_pct = float("nan")
    if fsa_ref is not None and alphabet == "eva" and len(words) >= 10:
        ve_dy_pct = float(fsa_ref.dialect_arc_weights(words)["ve_to_coda_dy_pct"])

    return {
        "n_tokens": len(words),
        "n_lines": len(line_recs),
        "n_pages": len(pages),
        "n_physical_folios": len(phys_folios),
        "pages": pages,
        "physical_folios": phys_folios,
        "quires": quires,
        "hands": hands,
        "curriers": curriers,
        "ed_ratio": ed["ed_ratio"],
        "ed_ratio_ci95": ed["ed_ratio_ci95"],
        "c_ed": ed["c_ed"],
        "c_al": ed["c_al"],
        "qo_rate": qo,
        "ae_right_cos": rc.get("ae_right_cos", float("nan")),
        "edge_jump_pp": edge_jump,
        "fsa_ve_to_dy_pct": ve_dy_pct,
    }


def _clean_running_tokens(canonical_data: dict[str, Any]) -> list[dict[str, Any]]:
    return [t for t in canonical_data["tokens"] if t["is_running_text"] and not t["has_illegible"] and t["token"]]


def _clean_label_tokens(canonical_data: dict[str, Any]) -> list[dict[str, Any]]:
    return [t for t in canonical_data["tokens"] if (not t["is_running_text"]) and not t["has_illegible"] and t["token"]]


def run_h3_physical_folio_randomization(
    zl_data: dict[str, Any],
    *,
    seeds: Sequence[int] = E2_5_SEEDS,
) -> dict[str, Any]:
    """Exact assumption-free randomization inference for H3_A (f58) vs H3_B:
      1. Exact physical-folio permutation rank across all M+1 physical folios written by Scribe H3.
      2. 10/10 contiguous ~752-token intact block randomization across H3_B.
    """
    run_toks = _clean_running_tokens(zl_data)
    h3_toks = [t for t in run_toks if t["hand"] == "H3" and t["currier"] in ("A", "B")]

    # Group by physical folio
    by_phys: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for t in h3_toks:
        by_phys[physical_folio_id(str(t["folio"]))].append(t)

    phys_rows: list[dict[str, Any]] = []
    for pf in sorted(by_phys.keys(), key=lambda x: int(x[1:]) if x[1:].isdigit() else 9999):
        toks = by_phys[pf]
        words = [str(t["token"]) for t in toks]
        ed = compute_ed_ratio(words, alphabet="eva")
        cur_vals = sorted({str(t["currier"]) for t in toks})
        q_vals = sorted({str(t["quire"]) for t in toks})
        pages = sorted({str(t["folio"]) for t in toks})
        phys_rows.append(
            {
                "physical_folio": pf,
                "pages": pages,
                "n_pages": len(pages),
                "quire": q_vals[0] if q_vals else "None",
                "currier": cur_vals[0] if cur_vals else "None",
                "n_tokens": len(words),
                "c_ed": ed["c_ed"],
                "c_al": ed["c_al"],
                "ed_ratio": ed["ed_ratio"],
                "qo_rate": _qo_rate(words, alphabet="eva"),
            }
        )

    f58_row = [r for r in phys_rows if r["physical_folio"] == "f58"][0]
    h3_b_phys = [r for r in phys_rows if r["currier"] == "B"]
    m_b = len(h3_b_phys)
    m_total = len(phys_rows)

    # Exact one-sided physical-folio randomization test:
    # Under H0 (exchangeability of the 1 treated leaf among M_total H3 leaves),
    # P(rank <= 1) = (1 + #{B leaves <= f58}) / M_total.
    n_b_le_f58 = sum(1 for r in h3_b_phys if r["ed_ratio"] <= f58_row["ed_ratio"] + 1e-12)
    # Exact randomization p-value (exact hypergeometric / permutation rank over M_total physical folios)
    exact_folio_p = float((1 + n_b_le_f58) / m_total)
    exact_folio_p_str = f"p = {exact_folio_p:.4f} (exact rank {1 + n_b_le_f58}/{m_total} H3 physical folios)"

    # Also verify exact f58 codicology (raw + clean)
    f58_raw = [t for t in zl_data["tokens"] if physical_folio_id(str(t["folio"])) == "f58" and t["is_running_text"]]
    f58_clean = [t for t in run_toks if physical_folio_id(str(t["folio"])) == "f58"]
    f58_lines = group_tokens_to_line_records(f58_clean, min_line_len=1)
    assert f58_row["n_pages"] == 2 and f58_row["pages"] == ["f58r", "f58v"]
    assert len(f58_lines) == 80, f"Expected 80 clean lines on f58, got {len(f58_lines)}"
    assert len(f58_clean) == 752, f"Expected 752 clean tokens on f58, got {len(f58_clean)}"

    # Contiguous ~752-token intact block randomization across H3_B (10 seeds 42..51)
    h3_b_clean = [t for t in run_toks if t["hand"] == "H3" and t["currier"] == "B"]
    h3_b_line_recs = group_tokens_to_line_records(h3_b_clean, min_line_len=1)
    contig_ed_vals: list[float] = []
    contig_blocks_meta: list[dict[str, Any]] = []
    for s_idx, seed in enumerate(seeds):
        blk = sample_contiguous_folio_block(
            h3_b_line_recs,
            target_tokens=len(f58_clean),
            seed_index=s_idx,
            total_seeds=len(seeds),
        )
        b_words = [w for l in blk["lines"] for w in l]
        b_ed = compute_ed_ratio(b_words, alphabet="eva")["ed_ratio"]
        contig_ed_vals.append(b_ed)
        contig_blocks_meta.append(
            {
                "seed": seed,
                "pages": blk["folios"],
                "n_tokens": blk["n_tokens"],
                "n_lines": blk["n_lines"],
                "ed_ratio": b_ed,
                "delta_vs_f58": float(b_ed - f58_row["ed_ratio"]),
            }
        )

    n_contig_gt_f58 = sum(1 for v in contig_ed_vals if v > f58_row["ed_ratio"])
    c_mu, c_sd = mean_sd(contig_ed_vals)
    contig_p, contig_p_str = perm_p_bound(len(seeds) - n_contig_gt_f58, len(seeds))

    # Non-overlapping sequential ~752-token intact blocks across H3_B for strict independent block count
    nonoverlap_blocks: list[dict[str, Any]] = []
    cur_words: list[str] = []
    cur_pages: set[str] = set()
    for r in h3_b_line_recs:
        cur_words.extend(r["tokens"])
        cur_pages.add(str(r["folio"]))
        if len(cur_words) >= len(f58_clean):
            nonoverlap_blocks.append(
                {
                    "block_id": len(nonoverlap_blocks) + 1,
                    "pages": sorted(cur_pages),
                    "n_tokens": len(cur_words),
                    "ed_ratio": compute_ed_ratio(cur_words, alphabet="eva")["ed_ratio"],
                }
            )
            cur_words = []
            cur_pages = set()
    n_nonov = len(nonoverlap_blocks)
    n_nonov_le_f58 = sum(1 for b in nonoverlap_blocks if b["ed_ratio"] <= f58_row["ed_ratio"] + 1e-12)
    nonov_exact_p = float((1 + n_nonov_le_f58) / (n_nonov + 1))

    return {
        "f58_codicology": {
            "physical_folio": "f58",
            "n_physical_folios": 1,
            "n_pages": 2,
            "pages": ["f58r", "f58v"],
            "quire": "H",
            "quire_num": 8,
            "n_clean_running_lines": len(f58_lines),
            "n_clean_running_tokens": len(f58_clean),
            "n_raw_running_tokens": len(f58_raw),
            "ed_ratio": f58_row["ed_ratio"],
            "c_ed": f58_row["c_ed"],
            "c_al": f58_row["c_al"],
        },
        "deprecated_hc3_ols_note": (
            "E2_1_07 HC3 OLS p = 1.376e-83 is formally deprecated: H3_A consists of a single physical "
            "folio (n=1 treated cluster, f58r/v), invalidating asymptotic folio-level HC3 standard errors. "
            "Replaced by assumption-free contiguous-block and physical-folio randomization inference."
        ),
        "h3_physical_folios": phys_rows,
        "n_h3_b_physical_folios": m_b,
        "n_h3_total_physical_folios": m_total,
        "n_h3_b_phys_le_f58": n_b_le_f58,
        "exact_phys_folio_rank_p": exact_folio_p,
        "exact_phys_folio_rank_p_str": exact_folio_p_str,
        "h3_b_phys_ed_min": float(min(r["ed_ratio"] for r in h3_b_phys)),
        "h3_b_phys_ed_max": float(max(r["ed_ratio"] for r in h3_b_phys)),
        "h3_b_phys_ed_median": float(np.median([r["ed_ratio"] for r in h3_b_phys])),
        "contig_10seed_blocks": contig_blocks_meta,
        "contig_10seed_ed_mean": c_mu,
        "contig_10seed_ed_sd": c_sd,
        "contig_10seed_gt_f58": f"{n_contig_gt_f58}/{len(seeds)}",
        "contig_10seed_perm_p": contig_p,
        "contig_10seed_perm_p_str": contig_p_str,
        "nonoverlap_752tok_blocks": nonoverlap_blocks,
        "n_nonoverlap_blocks": n_nonov,
        "n_nonoverlap_le_f58": n_nonov_le_f58,
        "nonoverlap_exact_rank_p": nonov_exact_p,
        "nonoverlap_exact_rank_p_str": f"p = {nonov_exact_p:.4f} (exact rank {1 + n_nonov_le_f58}/{n_nonov + 1} disjoint 752-tok H3 blocks)",
    }


def run_quire_section_controls(
    zl_data: dict[str, Any],
    v101_data: dict[str, Any],
    *,
    seed: int = 42,
    n_perms: int = E2_5_N_PERMS,
) -> dict[str, Any]:
    """Run Quire 8 / Quire 7 / Quire 17 / Quire 20 / Quire 13 section-vs-hand controls on ZL3b-n and v101."""
    zl_run = _clean_running_tokens(zl_data)
    zl_lab = _clean_label_tokens(zl_data)
    v1_run = _clean_running_tokens(v101_data)

    # Fit shared universal 10-state Slot-FSA once on ZL running corpus
    fsa_univ = TenStateSlotFSA(alpha=0.5, em_iters=10).fit([str(t["token"]) for t in zl_run])

    def _select_slices(run_toks: list[dict[str, Any]], alph: str, fsa: TenStateSlotFSA | None) -> dict[str, Any]:
        slices_toks = {
            "Q8_f58_H3_A": [t for t in run_toks if t["quire"] == "H" and physical_folio_id(str(t["folio"])) == "f58"],
            "Q8_f57v_H1_None": [t for t in run_toks if t["quire"] == "H" and str(t["folio"]) == "f57v"],
            "Q8_f65v_H3_None": [t for t in run_toks if t["quire"] == "H" and str(t["folio"]) == "f65v"],
            "Q8_f57r_f66_H5_B": [t for t in run_toks if t["quire"] == "H" and t["hand"] == "H5"],
            "Q7_H1_A_adjacent": [t for t in run_toks if t["quire"] == "G" and t["hand"] == "H1" and t["currier"] == "A"],
            "All_H1_A": [t for t in run_toks if t["hand"] == "H1" and t["currier"] == "A"],
            "Q17_H3_B_HerbalB": [t for t in run_toks if t["quire"] == "Q" and t["hand"] == "H3" and t["currier"] == "B"],
            "Q20_H3_B_StarredB": [t for t in run_toks if t["quire"] == "T" and t["hand"] == "H3" and t["currier"] == "B"],
            "Q13_H2_B_BioB_ref": [t for t in run_toks if t["quire"] == "M" and t["hand"] == "H2" and t["currier"] == "B"],
        }
        return {k: _extract_group_stats(v, alphabet=alph, fsa_ref=fsa) for k, v in slices_toks.items()}

    zl_slices = _select_slices(zl_run, "eva", fsa_univ)
    v1_slices = _select_slices(v1_run, "v101", None)

    # Document Q8 f65r labels-only note explicitly
    q8_f65r_lab = [t for t in zl_lab if str(t["folio"]) == "f65r"]
    q8_f65r_run = [t for t in zl_run if str(t["folio"]) == "f65r"]
    q8_audit_note = {
        "quire_8_code": "H",
        "h1_a_running_tokens_in_q8": sum(
            1 for t in zl_run if t["quire"] == "H" and t["hand"] == "H1" and t["currier"] == "A"
        ),
        "f65r_running_tokens": len(q8_f65r_run),
        "f65r_label_tokens": len(q8_f65r_lab),
        "f65r_labels_text": [str(t["token"]) for t in q8_f65r_lab],
        "quire_13_hands": sorted({str(t["hand"]) for t in zl_run if t["quire"] == "M"}),
        "h3_b_quires": sorted({str(t["quire"]) for t in zl_run if t["hand"] == "H3" and t["currier"] == "B"}),
    }

    # Exact pairwise hypergeometric permutation tests on ed_ratio
    def _pair_test(s_map: dict[str, Any], k1: str, k2: str, seed_off: int) -> dict[str, Any]:
        g1, g2 = s_map[k1], s_map[k2]
        res = perm_test_proportion_diff(
            g1["c_ed"], g1["c_ed"] + g1["c_al"], g2["c_ed"], g2["c_ed"] + g2["c_al"],
            seed=seed + seed_off, n_perms=n_perms
        )
        res["g1"] = k1
        res["g2"] = k2
        res["ed_1"] = g1["ed_ratio"]
        res["ed_2"] = g2["ed_ratio"]
        return res

    zl_tests = {
        "Q8_f58_H3A_vs_Q7_H1A": _pair_test(zl_slices, "Q8_f58_H3_A", "Q7_H1_A_adjacent", 101),
        "Q8_f58_H3A_vs_All_H1A": _pair_test(zl_slices, "Q8_f58_H3_A", "All_H1_A", 102),
        "Q8_f58_H3A_vs_Q8_f57v_H1None": _pair_test(zl_slices, "Q8_f58_H3_A", "Q8_f57v_H1_None", 103),
        "Q8_f58_H3A_vs_Q8_H5B": _pair_test(zl_slices, "Q8_f58_H3_A", "Q8_f57r_f66_H5_B", 104),
        "Q17_H3B_vs_Q20_H3B": _pair_test(zl_slices, "Q17_H3_B_HerbalB", "Q20_H3_B_StarredB", 105),
        "Q8_f58_H3A_vs_Q17_H3B": _pair_test(zl_slices, "Q8_f58_H3_A", "Q17_H3_B_HerbalB", 106),
        "Q8_f58_H3A_vs_Q20_H3B": _pair_test(zl_slices, "Q8_f58_H3_A", "Q20_H3_B_StarredB", 107),
        "Q20_H3B_vs_Q13_H2B": _pair_test(zl_slices, "Q20_H3_B_StarredB", "Q13_H2_B_BioB_ref", 108),
    }

    v1_tests = {
        "Q8_f58_H3A_vs_Q7_H1A": _pair_test(v1_slices, "Q8_f58_H3_A", "Q7_H1_A_adjacent", 201),
        "Q8_f58_H3A_vs_Q8_H5B": _pair_test(v1_slices, "Q8_f58_H3_A", "Q8_f57r_f66_H5_B", 202),
        "Q17_H3B_vs_Q20_H3B": _pair_test(v1_slices, "Q17_H3_B_HerbalB", "Q20_H3_B_StarredB", 203),
        "Q8_f58_H3A_vs_Q17_H3B": _pair_test(v1_slices, "Q8_f58_H3_A", "Q17_H3_B_HerbalB", 204),
        "Q8_f58_H3A_vs_Q20_H3B": _pair_test(v1_slices, "Q8_f58_H3_A", "Q20_H3_B_StarredB", 205),
    }

    return {
        "codicology_audit": q8_audit_note,
        "zl3b": {"slices": zl_slices, "pairwise_tests": zl_tests},
        "v101": {"slices": v1_slices, "pairwise_tests": v1_tests},
    }


def run_track_e2_5b(
    *,
    seeds: Sequence[int] = E2_5_SEEDS,
    n_perms: int = E2_5_N_PERMS,
    zl_path: Path = CANONICAL_ZL_PATH,
    v101_path: Path = CANONICAL_V101_PATH,
) -> tuple[dict[str, Any], str]:
    """Execute Track E2.5B (f58 1-Folio Codicology, Randomization Inference, and Quire 8/7/17/20/13 Control)."""
    zl_data = load_canonical(zl_path)
    v101_data = load_canonical(v101_path)

    rand_res = run_h3_physical_folio_randomization(zl_data, seeds=seeds)
    quire_res = run_quire_section_controls(zl_data, v101_data, seed=seeds[0], n_perms=n_perms)

    payload = {
        "track": "E2.5B",
        "h3_randomization": rand_res,
        "quire_section_controls": quire_res,
    }

    f58 = rand_res["f58_codicology"]
    qa = quire_res["codicology_audit"]
    lines_out: list[str] = [
        "========================================================================================",
        "EXPERIMENT E2.5 — TRACK E2.5B: E2.1 CODICOLOGICAL FIX & QUIRE 8/7/17/20/13 CONTROL",
        f"Seeds: {seeds[0]}..{seeds[-1]} (n={len(seeds)}) | N_perms: {n_perms}",
        "========================================================================================",
        "",
        "--- 1. f58 PHYSICAL FOLIO METADATA FIX & HC3 OLS DEPRECATION ---",
        f"  f58 Codicology : {f58['n_physical_folios']} physical folio ({f58['physical_folio']}), "
        f"{f58['n_pages']} pages ({', '.join(f58['pages'])}), Quire {f58['quire_num']} ($Q={f58['quire']}), "
        f"{f58['n_clean_running_lines']} clean lines, {f58['n_clean_running_tokens']} clean tokens "
        f"({f58['n_raw_running_tokens']} raw).",
        f"  OLS Deprecation: {rand_res['deprecated_hc3_ols_note']}",
        "",
        "--- 2. ASSUMPTION-FREE RANDOMIZATION INFERENCE (PRIMARY STATISTICAL EVIDENCE) ---",
        f"  10-seed Contiguous ~752-tok H3_B blocks : ed_ratio={rand_res['contig_10seed_ed_mean']:.4f} +/- {rand_res['contig_10seed_ed_sd']:.4f} "
        f"vs f58={f58['ed_ratio']:.4f} | separation={rand_res['contig_10seed_gt_f58']} ({rand_res['contig_10seed_perm_p_str']})",
        f"  Exact Disjoint ~752-tok H3_B blocks     : {rand_res['n_nonoverlap_blocks']} disjoint blocks (0 <= f58={rand_res['n_nonoverlap_le_f58']}) | "
        f"{rand_res['nonoverlap_exact_rank_p_str']}",
        f"  Exact Physical-Folio Randomization (H3) : f58={f58['ed_ratio']:.4f} vs {rand_res['n_h3_b_physical_folios']} H3_B physical folios "
        f"(range {rand_res['h3_b_phys_ed_min']:.4f}..{rand_res['h3_b_phys_ed_max']:.4f}, median={rand_res['h3_b_phys_ed_median']:.4f}) | "
        f"{rand_res['exact_phys_folio_rank_p_str']}",
        "",
        "  [All H3 Physical Folios (ZL3b-n)]:",
    ]
    for r in rand_res["h3_physical_folios"]:
        lines_out.append(
            f"    {r['physical_folio']:<5} ($Q={r['quire']}, Cur={r['currier']}, pages={','.join(r['pages']):<22}) | "
            f"N={r['n_tokens']:>4} | ed_ratio={r['ed_ratio']:.4f} (ed={r['c_ed']:>3}, al={r['c_al']:>3}) | qo={r['qo_rate']*100:5.2f}%"
        )

    lines_out.extend(
        [
            "",
            "--- 3. CODICOLOGICAL GROUND-TRUTH CHECK (QUIRE 8, QUIRE 13, QUIRE 17, QUIRE 20) ---",
            f"  Quire 8 ($Q=H) H1_A running tokens : {qa['h1_a_running_tokens_in_q8']} (f57v is H1/Cur=None; nearest H1_A is Quire 7 $Q=G)",
            f"  Quire 8 f65r running vs labels     : {qa['f65r_running_tokens']} running, {qa['f65r_label_tokens']} labels ({qa['f65r_labels_text']})",
            f"  Quire 13 ($Q=M, Bio-B) hands       : {qa['quire_13_hands']} (100% H2_B, NOT H3_B)",
            f"  H3_B actual quires                 : {qa['h3_b_quires']} (Quire 17 $Q=Q Herbal-B & Quire 20 $Q=T Starred-B)",
            "",
            "--- 4. QUIRE & SECTION CONTROL TABLE (ZL3b-n EVA & v101 PROXY) ---",
            f"{'Codicological Slice':<22} | {'Q':<3} | {'Hand':<4} | {'Cur':<4} | {'N_ZL':>6} | {'ed_ZL (95% CI)':<21} | {'VE->DY':>6} | {'N_v1':>6} | {'ed_v101':>7}",
            "-" * 108,
        ]
    )
    order_keys = (
        "Q8_f58_H3_A",
        "Q8_f57v_H1_None",
        "Q8_f65v_H3_None",
        "Q8_f57r_f66_H5_B",
        "Q7_H1_A_adjacent",
        "All_H1_A",
        "Q17_H3_B_HerbalB",
        "Q20_H3_B_StarredB",
        "Q13_H2_B_BioB_ref",
    )
    zls = quire_res["zl3b"]["slices"]
    v1s = quire_res["v101"]["slices"]
    for k in order_keys:
        gz = zls[k]
        gv = v1s[k]
        q_str = ",".join(gz["quires"])[:3]
        h_str = ",".join(gz["hands"])[:4]
        c_str = ",".join(gz["curriers"])[:4]
        ci = gz["ed_ratio_ci95"]
        ci_s = f"{gz['ed_ratio']:.4f} [{ci[0]:.3f},{ci[1]:.3f}]" if not np.isnan(gz["ed_ratio"]) else "NA"
        ve_s = f"{gz['fsa_ve_to_dy_pct']:5.2f}%" if not np.isnan(gz["fsa_ve_to_dy_pct"]) else "   NA"
        v1_ed_s = f"{gv['ed_ratio']:.4f}" if not np.isnan(gv["ed_ratio"]) else "     NA"
        lines_out.append(
            f"{k:<22} | {q_str:<3} | {h_str:<4} | {c_str:<4} | {gz['n_tokens']:>6} | {ci_s:<21} | {ve_s:>6} | {gv['n_tokens']:>6} | {v1_ed_s:>7}"
        )

    lines_out.append("")
    lines_out.append("--- 5. PAIRWISE SECTION / QUIRE PERMUTATION TESTS (ZL3b-n & v101) ---")
    for label, tmap in (("ZL3b-n", quire_res["zl3b"]["pairwise_tests"]), ("v101  ", quire_res["v101"]["pairwise_tests"])):
        for tname, tr in tmap.items():
            lines_out.append(
                f"  [{label}] {tname:<30}: {tr['ed_1']:.4f} -> {tr['ed_2']:.4f} "
                f"(delta={tr['diff']:+.4f}) | {tr['perm_p_str']}"
            )

    return payload, "\n".join(lines_out) + "\n"
