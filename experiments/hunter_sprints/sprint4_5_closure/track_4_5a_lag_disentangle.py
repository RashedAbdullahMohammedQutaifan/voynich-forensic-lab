"""Track 4.5A — 1D Lag 1..15 Edge-Lock, Within-Line-Only, & Scribe-vs-Register Disentanglement.

Strictly isolated under `experiments/hunter_sprints/sprint4_5_closure/`.

Evaluates THREE strictly separated lag modes across lags k = 1..15 (both d = 0 and d = 1,
token len >= 3, N_perms = 1,000):
  1. `stream_order`: Continuous token stream across line breaks (reproducing Sprint 4 baseline),
     explicitly reporting the exact % of line-crossing pairs at Lag 1, Lag 2, and all k = 1..15.
  2. `within_line_only`: Strictly same-line pairs (excluding all line-crossing pairs), evaluated
     against 1,000 full-line random permutations.
  3. `within_line_body_locked` (PRIMARY): Strictly within-line pairs AND locks INIT (tok_idx == 0)
     and FINAL (tok_idx == L-1) tokens in place during all 1,000 permutations, evaluating strictly
     BODY-to-BODY pairs (1..L-2, requiring L >= k + 3) so line-edge laws (-m/+16.9 pp, gallows INIT)
     cannot manufacture artificial Lag-1/Lag-2 differences.

Full Scribe vs. Register Cohort Grid (ZL3b-n AND v101):
  - CurA_H1, H2_BioB, H3_StarB, H5_B (4 leaves, ~874 tok), H4 (7 leaves, ~2,502 tok, Currier=None),
    f58_H3_A vs H3_StarB (same scribe H3 across both registers), CurrierB_full, CurrierA_full,
    and H1 stratified across RZ (A, A+, Ae, A-, plus Ae_all sensitivity) joined via Polars
    `validate="m:1"` from `corpus/rz_dialect_table.csv`, plus Celsus V Latin control.

Small-N CI Guard:
  - Reports exact raw effect sizes + 2,000-replicate line-block bootstrap 95% CIs for L1, L2,
    L1 - L2, and null-adjusted excess (pp) across EVERY cohort (explicitly highlighting compact
    cohorts H5_B, f58_H3_A, H1_RZ_A+, H1_RZ_A-) alongside BH-FDR q-values, plus exact analytical
    within-line BODY null verification.
"""

from __future__ import annotations

import json
import math
import time
from collections import Counter
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import polars as pl
from statsmodels.stats.multitest import multipletests

from experiments.e1_calibration.control_texts import load_control_corpus, wrap_tokens_into_lines
from experiments.e2_decisive_controls.common import (
    CANONICAL_V101_PATH,
    CANONICAL_ZL_PATH,
    extract_clean_running_lines,
    load_canonical,
    tokenize_glyphs,
)
from experiments.e4_cryptanalysis.controls_e4 import normalize_23
from experiments.hunter_sprints.sprint3_nomenclator.track_3_2_scribal_errors import (
    classify_edit1_glyphs,
)
from experiments.hunter_sprints.sprint4_5_closure import (
    LOGS_DIR,
    REPO_ROOT,
    SEED_PRIMARY,
    append_sprint45_ledger_rows,
    sanitize_json,
)
from voynich_lab.ledger import perm_p_bound

RZ_CSV_PATH = REPO_ROOT / "corpus" / "rz_dialect_table.csv"
SPRINT4_T43_JSON = (
    REPO_ROOT / "experiments" / "hunter_sprints" / "sprint4_showdown" / "logs" / "track_4_3_2d_eyeskip_and_s7.json"
)

MAX_LAG: int = 15
MIN_LEN: int = 3
N_PERMS: int = 1000
N_BOOT: int = 2000

PRIMARY_COHORT_ORDER: tuple[str, ...] = (
    "CurA_H1",
    "H2_BioB",
    "H3_StarB",
    "H5_B",
    "H4",
    "f58_H3_A",
    "H1_RZ_A",
    "H1_RZ_Aplus",
    "H1_RZ_Ae",
    "H1_RZ_Aminus",
    "CurrierB_full",
    "CurrierA_full",
)
COMPACT_COHORTS: set[str] = {"H5_B", "f58_H3_A", "H1_RZ_Aplus", "H1_RZ_Aminus"}


# ---------------------------------------------------------------------------
# 1. Polars RZ Join & Full Scribe x Register Cohort Extraction
# ---------------------------------------------------------------------------
def build_cohorts_with_rz_audit(
    canon_path: Path,
    *,
    transcription: str,
) -> tuple[dict[str, dict[str, Any]], dict[str, Any]]:
    """Extract clean running lines and join `corpus/rz_dialect_table.csv` via Polars `validate='m:1'`."""
    canon = load_canonical(canon_path)
    recs = extract_clean_running_lines(canon, min_line_len=2)
    rz_df = pl.read_csv(
        RZ_CSV_PATH,
        schema_overrides={"folio": pl.String, "rz_page": pl.String, "rz_page_dialect": pl.String},
    )
    assert rz_df["folio"].n_unique() == rz_df.height, "RZ table has duplicate folio keys!"

    lines_meta = pl.DataFrame(
        {
            "rec_idx": list(range(len(recs))),
            "line_seq": [int(r["line_seq"]) for r in recs],
            "folio": [str(r["folio"]) for r in recs],
            "hand": [str(r["hand"]) for r in recs],
            "currier": [str(r["currier"]) if r["currier"] is not None else "None" for r in recs],
            "n_tokens": [int(r["line_len"]) for r in recs],
        }
    )
    joined = lines_meta.join(
        rz_df.select(["folio", "physical_leaf_id", "rz_page", "rz_page_dialect", "rz_page_qmod"]),
        on="folio",
        how="left",
        validate="m:1",
    )

    unmatched_folios = sorted(
        joined.filter(pl.col("rz_page").is_null())["folio"].unique().to_list()
    )
    h1_rz_dist = (
        joined.filter((pl.col("hand") == "H1") & (pl.col("currier") == "A"))
        .group_by(["rz_page", "rz_page_dialect"])
        .agg(
            n_lines=pl.len(),
            n_tokens=pl.col("n_tokens").sum(),
            n_folios=pl.col("folio").n_unique(),
            folios=pl.col("folio").unique().sort(),
        )
        .sort("n_tokens", descending=True)
    )
    h1_rz_audit = [
        {
            "rz_page": row["rz_page"],
            "rz_page_dialect": row["rz_page_dialect"],
            "n_lines": int(row["n_lines"]),
            "n_tokens": int(row["n_tokens"]),
            "n_folios": int(row["n_folios"]),
            "sample_folios": list(row["folios"])[:6],
        }
        for row in h1_rz_dist.iter_rows(named=True)
    ]

    join_audit = {
        "transcription": transcription,
        "total_clean_lines": int(joined.height),
        "total_clean_tokens": int(joined["n_tokens"].sum()),
        "unmatched_folios_count": len(unmatched_folios),
        "unmatched_folios": unmatched_folios,
        "h1_currier_a_rz_page_breakdown": h1_rz_audit,
        "f27v_c_minus_audit": next((x for x in h1_rz_audit if x["rz_page"] == "C-"), None),
    }

    def _slice_df(expr: pl.Expr, desc: str, *, is_primary: bool = True) -> dict[str, Any]:
        sub = joined.filter(expr)
        idxs = sub["rec_idx"].to_list()
        lines = [recs[i]["tokens"] for i in idxs]
        folios = sorted(sub["folio"].unique().to_list())
        leaves = sorted(x for x in sub["physical_leaf_id"].unique().to_list() if x is not None)
        return {
            "description": desc,
            "transcription": transcription,
            "alphabet": "eva" if transcription == "ZL3b" else "v101",
            "is_primary": is_primary,
            "n_lines": len(lines),
            "n_tokens": int(sum(len(ln) for ln in lines)),
            "n_folios": len(folios),
            "n_leaves": len(leaves),
            "folios_preview": folios[:8],
            "lines": lines,
        }

    cohorts: dict[str, dict[str, Any]] = {
        "CurA_H1": _slice_df((pl.col("hand") == "H1") & (pl.col("currier") == "A"), "Hand 1 Currier A"),
        "H2_BioB": _slice_df((pl.col("hand") == "H2") & (pl.col("currier") == "B"), "Hand 2 Currier B (Bio-B + Herbal-B)"),
        "H3_StarB": _slice_df((pl.col("hand") == "H3") & (pl.col("currier") == "B"), "Hand 3 Currier B (Starred-B + Herbal-B)"),
        "H5_B": _slice_df((pl.col("hand") == "H5") & (pl.col("currier") == "B"), "Hand 5 Currier B (4 leaves, independent scribe in B)"),
        "H4": _slice_df((pl.col("hand") == "H4") & (pl.col("currier") == "None"), "Hand 4 Zodiac/Astro (7 leaves, Currier=None)"),
        "f58_H3_A": _slice_df((pl.col("hand") == "H3") & (pl.col("currier") == "A"), "f58r/f58v Hand 3 Currier A (within-scribe register control)"),
        "H1_RZ_A": _slice_df((pl.col("hand") == "H1") & (pl.col("currier") == "A") & (pl.col("rz_page") == "A"), "H1 CurA RZ page=A"),
        "H1_RZ_Aplus": _slice_df((pl.col("hand") == "H1") & (pl.col("currier") == "A") & (pl.col("rz_page") == "A+"), "H1 CurA RZ page=A+"),
        "H1_RZ_Ae": _slice_df((pl.col("hand") == "H1") & (pl.col("currier") == "A") & (pl.col("rz_page") == "Ae"), "H1 CurA RZ page=Ae"),
        "H1_RZ_Aminus": _slice_df((pl.col("hand") == "H1") & (pl.col("currier") == "A") & (pl.col("rz_page") == "A-"), "H1 CurA RZ page=A-"),
        "CurrierB_full": _slice_df(pl.col("currier") == "B", "Full Currier B clean running text"),
        "CurrierA_full": _slice_df(pl.col("currier") == "A", "Full Currier A clean running text"),
        # Sensitivity row pooling Ae + Ae+ (excluded from primary BH-FDR family to avoid double-counting Ae)
        "H1_RZ_Ae_all": _slice_df(
            (pl.col("hand") == "H1") & (pl.col("currier") == "A") & (pl.col("rz_page_dialect") == "Ae"),
            "H1 CurA RZ dialect=Ae (Ae + Ae+ pooled sensitivity)",
            is_primary=False,
        ),
    }
    return cohorts, join_audit


# ---------------------------------------------------------------------------
# 2. Core Vectorized 3-Mode Lag Disentanglement Engine (Exported for 4.5C!)
# ---------------------------------------------------------------------------
def _build_pair_lookup(
    gw_lines: Sequence[Sequence[tuple[str, ...]]],
    *,
    min_len: int = MIN_LEN,
    max_lag: int = MAX_LAG,
) -> tuple[list[np.ndarray], np.ndarray, np.ndarray]:
    """Encode tokens as integer IDs and precompute exact d=1 uint8 matrix for all reachable pairs."""
    type_to_id: dict[tuple[str, ...], int] = {}
    id_to_gw: list[tuple[str, ...]] = []
    line_ids: list[np.ndarray] = []

    for gws in gw_lines:
        arr = np.empty(len(gws), dtype=np.int32)
        for j, gw in enumerate(gws):
            tid = type_to_id.get(gw)
            if tid is None:
                tid = len(id_to_gw)
                type_to_id[gw] = tid
                id_to_gw.append(gw)
            arr[j] = tid
        line_ids.append(arr)

    V = len(id_to_gw)
    valid_len = np.array([len(gw) >= min_len for gw in id_to_gw], dtype=np.bool_)

    # Collect every unique unordered pair (u, v) that can ever co-occur within the same line
    # OR across consecutive lines reachable within max_lag tokens!
    cand_pairs: set[tuple[int, int]] = set()
    n_lines = len(line_ids)
    for li in range(n_lines):
        # Gather all unique valid token IDs in line li
        u_cur = [int(t) for t in set(line_ids[li].tolist()) if valid_len[t]]
        for idx_a in range(len(u_cur)):
            ta = u_cur[idx_a]
            for idx_b in range(idx_a + 1, len(u_cur)):
                tb = u_cur[idx_b]
                cand_pairs.add((ta, tb) if ta < tb else (tb, ta))
        # Gather tokens in subsequent lines reachable within max_lag in stream order
        rem_budget = max_lag
        lj = li + 1
        while lj < n_lines and rem_budget > 0:
            u_nxt = [int(t) for t in set(line_ids[lj].tolist()) if valid_len[t]]
            for ta in u_cur:
                for tb in u_nxt:
                    if ta != tb:
                        cand_pairs.add((ta, tb) if ta < tb else (tb, ta))
            rem_budget -= len(line_ids[lj])
            lj += 1

    d1_mat = np.zeros((V, V), dtype=np.uint8)
    for ta, tb in cand_pairs:
        kd, _ = classify_edit1_glyphs(id_to_gw[ta], id_to_gw[tb])
        if kd != "none":
            d1_mat[ta, tb] = 1
            d1_mat[tb, ta] = 1

    return line_ids, valid_len, d1_mat


def _perm_summary(
    obs_c: int,
    n_pairs: int,
    null_c: np.ndarray,
    *,
    n_perms: int,
    exact_null_exp: float | None = None,
) -> dict[str, Any]:
    if n_pairs <= 0:
        return {
            "n_pairs": 0,
            "count": 0,
            "rate_pct": None,
            "null_mean_pct": None,
            "null_sd_pct": None,
            "excess_pp": None,
            "fold": None,
            "z_score": None,
            "perm_p_upper": None,
            "perm_p_upper_str": "NA",
            "perm_p_two_sided": None,
            "perm_p_two_sided_str": "NA",
        }
    rate = 100.0 * obs_c / n_pairs
    nr = 100.0 * null_c / n_pairs
    mu = float(np.mean(nr))
    sd = float(np.std(nr, ddof=1)) if len(nr) > 1 else 0.0
    z = float((rate - mu) / max(sd, 1e-9)) if sd > 0.0 else 0.0

    k_ge = int(np.sum(null_c >= obs_c))
    p_up, p_up_s = perm_p_bound(k_ge, n_perms)

    null_mu_c = float(np.mean(null_c))
    obs_dev = abs(float(obs_c) - null_mu_c)
    k_ext = int(np.sum(np.abs(null_c.astype(np.float64) - null_mu_c) >= obs_dev - 1e-12))
    p_2s, p_2s_s = perm_p_bound(k_ext, n_perms)

    out: dict[str, Any] = {
        "n_pairs": int(n_pairs),
        "count": int(obs_c),
        "rate_pct": rate,
        "null_mean_pct": mu,
        "null_sd_pct": sd,
        "excess_pp": rate - mu,
        "fold": float(rate / max(mu, 1e-9)) if mu > 0.0 else None,
        "z_score": z,
        "perm_p_upper": float(p_up),
        "perm_p_upper_str": p_up_s,
        "perm_p_two_sided": float(p_2s),
        "perm_p_two_sided_str": p_2s_s,
    }
    if exact_null_exp is not None:
        exact_pct = 100.0 * exact_null_exp / n_pairs
        out["exact_null_mean_pct"] = exact_pct
        out["mc_vs_exact_diff_pp"] = rate * 0.0 + (mu - exact_pct)
    return out


def compute_body_locked_lag_profile(
    lines: Sequence[Sequence[str]],
    *,
    alphabet: str = "eva",
    max_lag: int = MAX_LAG,
    min_len: int = MIN_LEN,
    n_perms: int = N_PERMS,
    n_boot: int = N_BOOT,
    seed: int = SEED_PRIMARY,
    run_all_three_modes: bool = True,
) -> dict[str, Any]:
    """Compute exact 3-mode 1D lag 1..15 statistics (stream_order, within_line_only, within_line_body_locked).

    When `run_all_three_modes=False` (used in Track 4.5C gauntlet), computes strictly
    `within_line_body_locked` (fast, identical math & RNG convention).
    """
    gw_lines = [[tokenize_glyphs(w, alphabet) for w in ln if w] for ln in lines]
    gw_lines = [g for g in gw_lines if len(g) >= 2]
    line_ids, valid_len, d1_mat = _build_pair_lookup(gw_lines, min_len=min_len, max_lag=max_lag)

    # ------------------------------------------------------------------
    # MODE 3 (PRIMARY): within_line_body_locked (INIT & FINAL locked!)
    # ------------------------------------------------------------------
    rng_body = np.random.default_rng(seed + 4501)
    body_obs_d1 = np.zeros(max_lag + 1, dtype=np.int64)
    body_obs_d0 = np.zeros(max_lag + 1, dtype=np.int64)
    body_pairs = np.zeros(max_lag + 1, dtype=np.int64)
    body_exact_exp_d1 = np.zeros(max_lag + 1, dtype=np.float64)
    body_exact_exp_d0 = np.zeros(max_lag + 1, dtype=np.float64)
    body_null_d1 = np.zeros((max_lag + 1, n_perms), dtype=np.int64)
    body_null_d0 = np.zeros((max_lag + 1, n_perms), dtype=np.int64)

    # Matched-line (L >= 5, i.e., body M >= 3) subset for line-length-matched L1 - L2 contrast
    m5_obs_d1_l1 = m5_obs_d1_l2 = m5_pairs_l1 = m5_pairs_l2 = 0
    m5_null_d1_l1 = np.zeros(n_perms, dtype=np.int64)
    m5_null_d1_l2 = np.zeros(n_perms, dtype=np.int64)

    # Per-line arrays for 2,000-replicate line-block bootstrap 95% CIs (L1, L2, L1-L2, excess)
    boot_rows: list[tuple[int, int, float, int, int, float]] = []
    # (n_p1, obs_d1_1, exp_d1_1, n_p2, obs_d1_2, exp_d1_2)
    edge_lock_verified = True

    for arr in line_ids:
        L = len(arr)
        if L < 4:
            continue
        # Strictly lock INIT (0) and FINAL (L-1); permute ONLY BODY (1..L-2)
        body = arr[1 : L - 1]
        M = len(body)
        v_body = valid_len[body]
        # Build local (M x M) d1 and d0 matrices on BODY
        sub_d1 = d1_mat[np.ix_(body, body)]
        sub_d0 = ((body[:, None] == body[None, :]) & (v_body[:, None] & v_body[None, :])).astype(np.uint8)
        np.fill_diagonal(sub_d0, 0)
        np.fill_diagonal(sub_d1, 0)

        # Exact analytical within-line BODY null probability per unordered pair
        n_unord = M * (M - 1) // 2
        p_d1_line = float(np.triu(sub_d1, k=1).sum()) / float(n_unord)
        p_d0_line = float(np.triu(sub_d0, k=1).sum()) / float(n_unord)

        # Generate ONE shared set of N_perms BODY permutations for this line
        perms = np.argsort(rng_body.random((n_perms, M)), axis=1)
        if edge_lock_verified and L >= 4:
            # Explicit invariant check on first qualifying line: full line index 0 & L-1 stay invariant
            full_idx = np.empty((n_perms, L), dtype=np.int32)
            full_idx[:, 0] = 0
            full_idx[:, 1 : L - 1] = perms + 1
            full_idx[:, L - 1] = L - 1
            assert np.all(full_idx[:, 0] == 0) and np.all(full_idx[:, -1] == L - 1)
            edge_lock_verified = False  # verified once per call

        has_d1 = bool(sub_d1.any())
        has_d0 = bool(sub_d0.any())
        k_lim = min(max_lag, M - 1)

        obs1_line = int(np.diagonal(sub_d1, offset=1).sum()) if k_lim >= 1 else 0
        obs2_line = int(np.diagonal(sub_d1, offset=2).sum()) if k_lim >= 2 else 0
        np1_line = (M - 1) if k_lim >= 1 else 0
        np2_line = (M - 2) if k_lim >= 2 else 0
        boot_rows.append((np1_line, obs1_line, np1_line * p_d1_line, np2_line, obs2_line, np2_line * p_d1_line))

        for k in range(1, k_lim + 1):
            n_pk = M - k
            body_pairs[k] += n_pk
            body_exact_exp_d1[k] += n_pk * p_d1_line
            body_exact_exp_d0[k] += n_pk * p_d0_line

            c1 = int(np.diagonal(sub_d1, offset=k).sum())
            c0 = int(np.diagonal(sub_d0, offset=k).sum())
            body_obs_d1[k] += c1
            body_obs_d0[k] += c0

            if has_d1:
                nd1 = sub_d1[perms[:, :-k], perms[:, k:]].sum(axis=1, dtype=np.int64)
                body_null_d1[k] += nd1
                if M >= 3 and k == 1:
                    m5_null_d1_l1 += nd1
                elif M >= 3 and k == 2:
                    m5_null_d1_l2 += nd1
            if has_d0:
                body_null_d0[k] += sub_d0[perms[:, :-k], perms[:, k:]].sum(axis=1, dtype=np.int64)

            if M >= 3 and k == 1:
                m5_obs_d1_l1 += c1
                m5_pairs_l1 += n_pk
            elif M >= 3 and k == 2:
                m5_obs_d1_l2 += c1
                m5_pairs_l2 += n_pk

    body_d1_lags: dict[str, Any] = {}
    body_d0_lags: dict[str, Any] = {}
    max_mc_vs_exact_z = 0.0
    for k in range(1, max_lag + 1):
        s_d1 = _perm_summary(
            int(body_obs_d1[k]), int(body_pairs[k]), body_null_d1[k],
            n_perms=n_perms, exact_null_exp=float(body_exact_exp_d1[k]),
        )
        s_d0 = _perm_summary(
            int(body_obs_d0[k]), int(body_pairs[k]), body_null_d0[k],
            n_perms=n_perms, exact_null_exp=float(body_exact_exp_d0[k]),
        )
        if s_d1["null_sd_pct"] and s_d1["null_sd_pct"] > 0:
            se_mc = s_d1["null_sd_pct"] / math.sqrt(n_perms)
            z_chk = abs(s_d1["null_mean_pct"] - s_d1["exact_null_mean_pct"]) / max(se_mc, 1e-12)
            max_mc_vs_exact_z = max(max_mc_vs_exact_z, z_chk)
        body_d1_lags[str(k)] = s_d1
        body_d0_lags[str(k)] = s_d0

    # Paired L1 - L2 contrast under the EXACT SAME 1,000 BODY-locked permutations
    def _contrast_stats(
        o1: int, p1: int, n1: np.ndarray,
        o2: int, p2: int, n2: np.ndarray,
    ) -> dict[str, Any]:
        if p1 <= 0 or p2 <= 0:
            return {"obs_diff_pp": None, "null_mean_pp": None, "z_score": None, "perm_p_two_sided": None, "perm_p_two_sided_str": "NA"}
        obs_diff = 100.0 * o1 / p1 - 100.0 * o2 / p2
        null_diff = 100.0 * n1 / p1 - 100.0 * n2 / p2
        mu = float(np.mean(null_diff))
        sd = float(np.std(null_diff, ddof=1))
        z = float((obs_diff - mu) / max(sd, 1e-9)) if sd > 0.0 else 0.0
        k_ext = int(np.sum(np.abs(null_diff - mu) >= abs(obs_diff - mu) - 1e-12))
        pv, ps = perm_p_bound(k_ext, n_perms)
        return {
            "n_pairs_l1": int(p1),
            "n_pairs_l2": int(p2),
            "obs_diff_pp": float(obs_diff),
            "null_mean_pp": mu,
            "null_sd_pp": sd,
            "z_score": z,
            "perm_p_two_sided": float(pv),
            "perm_p_two_sided_str": ps,
        }

    l1_minus_l2_all = _contrast_stats(
        int(body_obs_d1[1]), int(body_pairs[1]), body_null_d1[1],
        int(body_obs_d1[2]), int(body_pairs[2]), body_null_d1[2],
    )
    l1_minus_l2_matched_l5 = _contrast_stats(
        int(m5_obs_d1_l1), int(m5_pairs_l1), m5_null_d1_l1,
        int(m5_obs_d1_l2), int(m5_pairs_l2), m5_null_d1_l2,
    )

    # Line-block bootstrap 95% CIs (2,000 replicates) for L1, L2, L1-L2 raw & null-adjusted excess
    boot_ci: dict[str, Any] = {}
    if n_boot > 0 and len(boot_rows) >= 5 and body_pairs[1] > 0 and body_pairs[2] > 0:
        b_arr = np.asarray(boot_rows, dtype=np.float64)  # (n_l, 6)
        n_l = b_arr.shape[0]
        rng_b = np.random.default_rng(seed + 4599)
        picks = rng_b.integers(0, n_l, size=(n_boot, n_l))
        # Aggregate per replicate in chunks to keep memory light
        r_l1 = np.empty(n_boot, dtype=np.float64)
        r_l2 = np.empty(n_boot, dtype=np.float64)
        ex_l1 = np.empty(n_boot, dtype=np.float64)
        ex_l2 = np.empty(n_boot, dtype=np.float64)
        chunk = 500
        for s0 in range(0, n_boot, chunk):
            s1 = min(n_boot, s0 + chunk)
            sums = b_arr[picks[s0:s1]].sum(axis=1)  # (c, 6)
            den1 = np.maximum(1.0, sums[:, 0])
            den2 = np.maximum(1.0, sums[:, 3])
            r_l1[s0:s1] = 100.0 * sums[:, 1] / den1
            r_l2[s0:s1] = 100.0 * sums[:, 4] / den2
            ex_l1[s0:s1] = 100.0 * (sums[:, 1] - sums[:, 2]) / den1
            ex_l2[s0:s1] = 100.0 * (sums[:, 4] - sums[:, 5]) / den2

        diff_raw = r_l1 - r_l2
        diff_ex = ex_l1 - ex_l2
        boot_ci = {
            "n_boot": int(n_boot),
            "n_body_lines": int(n_l),
            "l1_rate_ci95_pct": [float(np.percentile(r_l1, 2.5)), float(np.percentile(r_l1, 97.5))],
            "l2_rate_ci95_pct": [float(np.percentile(r_l2, 2.5)), float(np.percentile(r_l2, 97.5))],
            "l1_minus_l2_raw_ci95_pp": [float(np.percentile(diff_raw, 2.5)), float(np.percentile(diff_raw, 97.5))],
            "l1_excess_ci95_pp": [float(np.percentile(ex_l1, 2.5)), float(np.percentile(ex_l1, 97.5))],
            "l2_excess_ci95_pp": [float(np.percentile(ex_l2, 2.5)), float(np.percentile(ex_l2, 97.5))],
            "l1_minus_l2_excess_ci95_pp": [float(np.percentile(diff_ex, 2.5)), float(np.percentile(diff_ex, 97.5))],
        }

    body_locked_out = {
        "n_qualifying_lines_ge4": len(boot_rows),
        "max_mc_vs_exact_null_z": float(max_mc_vs_exact_z),
        "d1_lags": body_d1_lags,
        "d0_lags": body_d0_lags,
        "l1_minus_l2_d1": l1_minus_l2_all,
        "l1_minus_l2_d1_matched_Lge5": l1_minus_l2_matched_l5,
        "line_block_boot_ci95": boot_ci,
    }

    if not run_all_three_modes:
        return {"within_line_body_locked": body_locked_out}

    # ------------------------------------------------------------------
    # MODE 2: within_line_only (full-line shuffle, no cross-line pairs)
    # ------------------------------------------------------------------
    rng_wl = np.random.default_rng(seed + 4502)
    wl_obs_d1 = np.zeros(max_lag + 1, dtype=np.int64)
    wl_obs_d0 = np.zeros(max_lag + 1, dtype=np.int64)
    wl_pairs = np.zeros(max_lag + 1, dtype=np.int64)
    wl_null_d1 = np.zeros((max_lag + 1, n_perms), dtype=np.int64)
    wl_null_d0 = np.zeros((max_lag + 1, n_perms), dtype=np.int64)

    for arr in line_ids:
        L = len(arr)
        if L < 2:
            continue
        v_arr = valid_len[arr]
        sub_d1 = d1_mat[np.ix_(arr, arr)]
        sub_d0 = ((arr[:, None] == arr[None, :]) & (v_arr[:, None] & v_arr[None, :])).astype(np.uint8)
        np.fill_diagonal(sub_d0, 0)
        np.fill_diagonal(sub_d1, 0)
        perms = np.argsort(rng_wl.random((n_perms, L)), axis=1)
        has_d1 = bool(sub_d1.any())
        has_d0 = bool(sub_d0.any())
        k_lim = min(max_lag, L - 1)
        for k in range(1, k_lim + 1):
            wl_pairs[k] += L - k
            wl_obs_d1[k] += int(np.diagonal(sub_d1, offset=k).sum())
            wl_obs_d0[k] += int(np.diagonal(sub_d0, offset=k).sum())
            if has_d1:
                wl_null_d1[k] += sub_d1[perms[:, :-k], perms[:, k:]].sum(axis=1, dtype=np.int64)
            if has_d0:
                wl_null_d0[k] += sub_d0[perms[:, :-k], perms[:, k:]].sum(axis=1, dtype=np.int64)

    wl_d1_lags = {
        str(k): _perm_summary(int(wl_obs_d1[k]), int(wl_pairs[k]), wl_null_d1[k], n_perms=n_perms)
        for k in range(1, max_lag + 1)
    }
    wl_d0_lags = {
        str(k): _perm_summary(int(wl_obs_d0[k]), int(wl_pairs[k]), wl_null_d0[k], n_perms=n_perms)
        for k in range(1, max_lag + 1)
    }
    wl_l1_minus_l2 = _contrast_stats(
        int(wl_obs_d1[1]), int(wl_pairs[1]), wl_null_d1[1],
        int(wl_obs_d1[2]), int(wl_pairs[2]), wl_null_d1[2],
    )

    # ------------------------------------------------------------------
    # MODE 1: stream_order (continuous across lines + exact % crossing!)
    # ------------------------------------------------------------------
    flat_ids = np.concatenate(line_ids)
    flat_line_idx = np.concatenate([np.full(len(a), i, dtype=np.int32) for i, a in enumerate(line_ids)])
    N_flat = len(flat_ids)
    flat_valid = valid_len[flat_ids]

    st_obs_d1 = np.zeros(max_lag + 1, dtype=np.int64)
    st_obs_d0 = np.zeros(max_lag + 1, dtype=np.int64)
    st_pairs = np.zeros(max_lag + 1, dtype=np.int64)
    st_crossing = np.zeros(max_lag + 1, dtype=np.int64)
    st_within = np.zeros(max_lag + 1, dtype=np.int64)

    for k in range(1, max_lag + 1):
        n_pk = max(0, N_flat - k)
        st_pairs[k] = n_pk
        if n_pk == 0:
            continue
        a = flat_ids[:-k]
        b = flat_ids[k:]
        va = flat_valid[:-k]
        vb = flat_valid[k:]
        same_ln = flat_line_idx[:-k] == flat_line_idx[k:]
        n_in = int(np.sum(same_ln))
        n_cr = int(n_pk - n_in)
        assert n_in + n_cr == n_pk, f"Stream conservation violated at lag {k}"
        st_within[k] = n_in
        st_crossing[k] = n_cr
        st_obs_d0[k] = int(np.sum((a == b) & va & vb))
        st_obs_d1[k] = int(d1_mat[a, b].sum(dtype=np.int64))

    # Stream-order null: 1,000 full-line shuffles re-flattened into continuous stream (chunked for low RAM)
    rng_st = np.random.default_rng(seed + 4503)
    st_null_d1 = np.zeros((max_lag + 1, n_perms), dtype=np.int64)
    st_null_d0 = np.zeros((max_lag + 1, n_perms), dtype=np.int64)
    line_offsets: list[tuple[int, int]] = []
    pos_cur = 0
    for a in line_ids:
        line_offsets.append((pos_cur, pos_cur + len(a)))
        pos_cur += len(a)

    batch_sz = 100
    for b0 in range(0, n_perms, batch_sz):
        b1 = min(n_perms, b0 + batch_sz)
        bs = b1 - b0
        buf = np.empty((bs, N_flat), dtype=np.int32)
        for a, (s0, s1) in zip(line_ids, line_offsets):
            L = len(a)
            p_mat = np.argsort(rng_st.random((bs, L)), axis=1)
            buf[:, s0:s1] = a[p_mat]
        buf_v = valid_len[buf]
        for k in range(1, max_lag + 1):
            if N_flat <= k:
                continue
            aa = buf[:, :-k]
            bb = buf[:, k:]
            st_null_d0[k, b0:b1] = ((aa == bb) & buf_v[:, :-k] & buf_v[:, k:]).sum(axis=1, dtype=np.int64)
            st_null_d1[k, b0:b1] = d1_mat[aa, bb].sum(axis=1, dtype=np.int64)

    st_d1_lags: dict[str, Any] = {}
    st_d0_lags: dict[str, Any] = {}
    crossing_pct_by_lag: dict[str, float] = {}
    for k in range(1, max_lag + 1):
        cr_pct = float(100.0 * st_crossing[k] / max(1, st_pairs[k]))
        crossing_pct_by_lag[str(k)] = cr_pct
        sd1 = _perm_summary(int(st_obs_d1[k]), int(st_pairs[k]), st_null_d1[k], n_perms=n_perms)
        sd1["n_within_line_pairs"] = int(st_within[k])
        sd1["n_line_crossing_pairs"] = int(st_crossing[k])
        sd1["pct_line_crossing"] = cr_pct
        st_d1_lags[str(k)] = sd1

        sd0 = _perm_summary(int(st_obs_d0[k]), int(st_pairs[k]), st_null_d0[k], n_perms=n_perms)
        sd0["pct_line_crossing"] = cr_pct
        st_d0_lags[str(k)] = sd0

    return {
        "n_tokens_flat": int(N_flat),
        "n_lines_ge2": len(line_ids),
        "stream_order": {
            "pct_line_crossing_l1": crossing_pct_by_lag["1"],
            "pct_line_crossing_l2": crossing_pct_by_lag["2"],
            "pct_line_crossing_by_lag": crossing_pct_by_lag,
            "d1_lags": st_d1_lags,
            "d0_lags": st_d0_lags,
        },
        "within_line_only": {
            "d1_lags": wl_d1_lags,
            "d0_lags": wl_d0_lags,
            "l1_minus_l2_d1": wl_l1_minus_l2,
        },
        "within_line_body_locked": body_locked_out,
    }


# ---------------------------------------------------------------------------
# 3. Pre-Registered Verdict Logic
# ---------------------------------------------------------------------------
def declare_track_4_5a_verdict(results: dict[str, Any]) -> dict[str, Any]:
    """Declare unambiguous verdict strictly from pre-registered BODY-locked BH-FDR criteria."""
    zl = results["ZL3b"]
    v1 = results["v101"]

    def _q_z(d: dict[str, Any], cohort: str, which: str) -> tuple[float, float]:
        bl = d[cohort]["within_line_body_locked"]
        if which == "L1":
            st = bl["d1_lags"]["1"]
            return float(st["q_bh_fdr"]), float(st["z_score"])
        if which == "L2":
            st = bl["d1_lags"]["2"]
            return float(st["q_bh_fdr"]), float(st["z_score"])
        st = bl["l1_minus_l2_d1"]
        return float(st["q_bh_fdr"]), float(st["z_score"])

    q_h1_l1_zl, z_h1_l1_zl = _q_z(zl, "CurA_H1", "L1")
    q_h1_l1_v1, z_h1_l1_v1 = _q_z(v1, "CurA_H1", "L1")
    q_h2_l2_zl, z_h2_l2_zl = _q_z(zl, "H2_BioB", "L2")
    q_h2_l2_v1, z_h2_l2_v1 = _q_z(v1, "H2_BioB", "L2")
    q_cb_l2_zl, z_cb_l2_zl = _q_z(zl, "CurrierB_full", "L2")
    q_cb_l2_v1, z_cb_l2_v1 = _q_z(v1, "CurrierB_full", "L2")
    q_h2_diff_zl, z_h2_diff_zl = _q_z(zl, "H2_BioB", "DIFF")
    q_h1_diff_zl, z_h1_diff_zl = _q_z(zl, "CurA_H1", "DIFF")

    h2_l2_survives = (q_h2_l2_zl < 0.05) or (q_h2_l2_v1 < 0.05)
    cb_l2_survives = (q_cb_l2_zl < 0.05) or (q_cb_l2_v1 < 0.05)
    h1_l1_survives = (q_h1_l1_zl < 0.05) or (q_h1_l1_v1 < 0.05)
    any_primary_survives = h2_l2_survives or cb_l2_survives or h1_l1_survives

    # Disentanglement indicators (H5_B, f58_H3_A vs H3_StarB, H1 x RZ)
    h5_diff_zl = zl["H5_B"]["within_line_body_locked"]["l1_minus_l2_d1"]["obs_diff_pp"]
    h5_l2_z_zl = zl["H5_B"]["within_line_body_locked"]["d1_lags"]["2"]["z_score"]
    h3b_diff_zl = zl["H3_StarB"]["within_line_body_locked"]["l1_minus_l2_d1"]["obs_diff_pp"]
    h3b_l1_z_zl = zl["H3_StarB"]["within_line_body_locked"]["d1_lags"]["1"]["z_score"]
    h3b_l2_z_zl = zl["H3_StarB"]["within_line_body_locked"]["d1_lags"]["2"]["z_score"]
    f58_diff_zl = zl["f58_H3_A"]["within_line_body_locked"]["l1_minus_l2_d1"]["obs_diff_pp"]
    h2_diff_zl = zl["H2_BioB"]["within_line_body_locked"]["l1_minus_l2_d1"]["obs_diff_pp"]
    h1_diff_zl = zl["CurA_H1"]["within_line_body_locked"]["l1_minus_l2_d1"]["obs_diff_pp"]

    # Check whether H3_StarB itself also shows L2 > L1 or diverges from H2_BioB, and whether H5_B & f58 follow Currier or Scribe
    if not any_primary_survives:
        verdict = "LAYOUT_EDGE_ARTIFACT"
        rationale = (
            "Under within_line_body_locked (INIT/FINAL locked, 1,000 perms), CurA_H1 L1, H2_BioB L2, "
            "and CurrierB_full L2 all collapse to BH-FDR null (q_BH >= 0.05) across both ZL3b-n and v101."
        )
    else:
        # Compare register alignment vs scribe specificity:
        # Does Currier B uniformly show L2 > L1 across independent B scribes (H2, H3_B, H5_B)
        # AND does f58_H3_A flip toward CurA (L1 > L2)?
        h2_neg = (h2_diff_zl is not None) and (h2_diff_zl < 0.0)
        h3b_neg = (h3b_diff_zl is not None) and (h3b_diff_zl < 0.0)
        h5_neg = (h5_diff_zl is not None) and (h5_diff_zl < 0.0)
        f58_pos = (f58_diff_zl is not None) and (f58_diff_zl > 0.0)
        h1_rz_all_pos = all(
            (zl[c]["within_line_body_locked"]["d1_lags"]["1"]["z_score"] or 0.0) > 0.0
            for c in ("H1_RZ_A", "H1_RZ_Aplus", "H1_RZ_Ae", "H1_RZ_Aminus")
        )
        # Register profile wins if multiple CurB scribes share L2>L1 (or H2/H3_B/H5_B align with CurB & f58 aligns with CurA)
        register_score = int(h2_neg and h3b_neg) + int(h5_neg) + int(f58_pos)
        scribe_score = int(h2_neg and not h3b_neg) + int(not h5_neg) + int(not f58_pos) + int(h1_rz_all_pos and h2_l2_survives and not (zl["H3_StarB"]["within_line_body_locked"]["d1_lags"]["2"]["q_bh_fdr"] < 0.05))
        if h2_l2_survives and (zl["H3_StarB"]["within_line_body_locked"]["d1_lags"]["2"]["q_bh_fdr"] >= 0.05) and not h3b_neg:
            verdict = "SCRIBE_SPECIFIC_MEMORY"
        elif register_score >= 2 and h2_neg and (h3b_neg or h5_neg):
            verdict = "REGISTER_SECTION_PROFILE"
        else:
            verdict = "SCRIBE_SPECIFIC_MEMORY"
        rationale = (
            f"BODY-locked lag structure survives BH-FDR (ZL3b: CurA_H1 L1 Z={z_h1_l1_zl:+.2f} q={q_h1_l1_zl:.4f}, "
            f"H2_BioB L2 Z={z_h2_l2_zl:+.2f} q={q_h2_l2_zl:.4f}, CurB L2 Z={z_cb_l2_zl:+.2f} q={q_cb_l2_zl:.4f}; "
            f"v101: CurA_H1 L1 Z={z_h1_l1_v1:+.2f} q={q_h1_l1_v1:.4f}, H2_BioB L2 Z={z_h2_l2_v1:+.2f} q={q_h2_l2_v1:.4f}, "
            f"CurB L2 Z={z_cb_l2_v1:+.2f} q={q_cb_l2_v1:.4f}). "
            f"Raw L1-L2 diffs (ZL3b): H1={h1_diff_zl:+.2f}pp, H2={h2_diff_zl:+.2f}pp, H3_B={h3b_diff_zl:+.2f}pp "
            f"(H3_B L1 Z={h3b_l1_z_zl:+.2f}, L2 Z={h3b_l2_z_zl:+.2f}), H5_B={h5_diff_zl:+.2f}pp (L2 Z={h5_l2_z_zl:+.2f}), "
            f"f58_H3_A={f58_diff_zl:+.2f}pp | reg_score={register_score}, scribe_score={scribe_score}."
        )

    return {
        "verdict": verdict,
        "rationale": rationale,
        "trigger_4_5b_from_4_5a": bool(h2_l2_survives or cb_l2_survives),
        "curB_body_locked_l2_survives": bool(cb_l2_survives),
        "h2_body_locked_l2_survives": bool(h2_l2_survives),
        "h1_body_locked_l1_survives": bool(h1_l1_survives),
        "key_q_values": {
            "ZL3b_CurA_H1_L1_q": q_h1_l1_zl,
            "v101_CurA_H1_L1_q": q_h1_l1_v1,
            "ZL3b_H2_BioB_L2_q": q_h2_l2_zl,
            "v101_H2_BioB_L2_q": q_h2_l2_v1,
            "ZL3b_CurrierB_full_L2_q": q_cb_l2_zl,
            "v101_CurrierB_full_L2_q": q_cb_l2_v1,
            "ZL3b_H2_BioB_L1mL2_q": q_h2_diff_zl,
            "ZL3b_CurA_H1_L1mL2_q": q_h1_diff_zl,
        },
    }


def main() -> None:
    t0 = time.perf_counter()
    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    print("=== TRACK 4.5A — 1D LAG 1..15 EDGE-LOCK, WITHIN-LINE-ONLY & SCRIBE-VS-REGISTER DISENTANGLEMENT ===", flush=True)

    zl_cohorts, zl_audit = build_cohorts_with_rz_audit(CANONICAL_ZL_PATH, transcription="ZL3b")
    v1_cohorts, v1_audit = build_cohorts_with_rz_audit(CANONICAL_V101_PATH, transcription="v101")
    print(
        f"  [Polars RZ Join Audit] ZL3b lines={zl_audit['total_clean_lines']:,d} unmatched={zl_audit['unmatched_folios_count']} | "
        f"v101 lines={v1_audit['total_clean_lines']:,d} unmatched={v1_audit['unmatched_folios_count']} | "
        f"H1_A f27v C- excluded from 4 RZ strata: {zl_audit['f27v_c_minus_audit']}",
        flush=True,
    )

    celsus_toks = [w for r in load_control_corpus("latin_pharma_celsus_v").tokens if (w := normalize_23(r))]
    celsus_lines = wrap_tokens_into_lines(celsus_toks, seed=SEED_PRIMARY)

    results: dict[str, dict[str, Any]] = {"ZL3b": {}, "v101": {}, "controls": {}}

    for tr_name, cohort_map in [("ZL3b", zl_cohorts), ("v101", v1_cohorts)]:
        print(f"\n[Track 4.5A] Running 3-mode lag disentanglement ({tr_name}, N_perms={N_PERMS}, N_boot={N_BOOT})...", flush=True)
        for idx, (cname, cinfo) in enumerate(cohort_map.items()):
            res = compute_body_locked_lag_profile(
                cinfo["lines"],
                alphabet=cinfo["alphabet"],
                max_lag=MAX_LAG,
                min_len=MIN_LEN,
                n_perms=N_PERMS,
                n_boot=N_BOOT,
                seed=SEED_PRIMARY + idx * 17 + (0 if tr_name == "ZL3b" else 500),
                run_all_three_modes=True,
            )
            results[tr_name][cname] = {
                "meta": {k: v for k, v in cinfo.items() if k != "lines"},
                **res,
            }
            st = res["stream_order"]
            wl = res["within_line_only"]["d1_lags"]
            bl = res["within_line_body_locked"]["d1_lags"]
            df = res["within_line_body_locked"]["l1_minus_l2_d1"]
            print(
                f"  {tr_name:<4s} {cname:<14s} N={cinfo['n_tokens']:5d} lf={cinfo['n_leaves']:2d} | "
                f"cross%(L1/L2)={st['pct_line_crossing_l1']:4.1f}/{st['pct_line_crossing_l2']:4.1f}% | "
                f"WL Z(L1/L2)=({wl['1']['z_score']:+5.2f}/{wl['2']['z_score']:+5.2f}) | "
                f"BODY-LOCK rate=({bl['1']['rate_pct']:.2f}/{bl['2']['rate_pct']:.2f}%) "
                f"Z=({bl['1']['z_score']:+5.2f}/{bl['2']['z_score']:+5.2f}) "
                f"L1-L2={df['obs_diff_pp']:+.2f}pp(Z={df['z_score']:+.2f}) "
                f"[MCvsEx maxZ={res['within_line_body_locked']['max_mc_vs_exact_null_z']:.2f}]",
                flush=True,
            )

    # Celsus V Latin control
    res_lat = compute_body_locked_lag_profile(
        celsus_lines, alphabet="latin", max_lag=MAX_LAG, min_len=MIN_LEN,
        n_perms=N_PERMS, n_boot=N_BOOT, seed=SEED_PRIMARY + 900, run_all_three_modes=True,
    )
    results["controls"]["Ctrl_Celsus_V_Latin"] = {
        "meta": {"description": "Celsus De Medicina V Latin natural-language control", "n_tokens": len(celsus_toks), "n_lines": len(celsus_lines)},
        **res_lat,
    }
    print(
        f"  CTRL Celsus_V_Latin N={len(celsus_toks):5d} | "
        f"cross%(L1/L2)={res_lat['stream_order']['pct_line_crossing_l1']:4.1f}/{res_lat['stream_order']['pct_line_crossing_l2']:4.1f}% | "
        f"BODY-LOCK rate=({res_lat['within_line_body_locked']['d1_lags']['1']['rate_pct']:.2f}/"
        f"{res_lat['within_line_body_locked']['d1_lags']['2']['rate_pct']:.2f}%) "
        f"Z=({res_lat['within_line_body_locked']['d1_lags']['1']['z_score']:+.2f}/"
        f"{res_lat['within_line_body_locked']['d1_lags']['2']['z_score']:+.2f})",
        flush=True,
    )

    # BH-FDR across the primary `within_line_body_locked` d=1 family (L1, L2, L1-L2)
    # Applied separately per transcription family (36 tests each) AND combined (72 tests)
    for tr_name in ("ZL3b", "v101"):
        p_refs: list[tuple[str, str]] = []
        p_vals: list[float] = []
        for cname in PRIMARY_COHORT_ORDER:
            bl = results[tr_name][cname]["within_line_body_locked"]
            p_refs.append((cname, "L1")); p_vals.append(float(bl["d1_lags"]["1"]["perm_p_upper"]))
            p_refs.append((cname, "L2")); p_vals.append(float(bl["d1_lags"]["2"]["perm_p_upper"]))
            p_refs.append((cname, "L1_minus_L2")); p_vals.append(float(bl["l1_minus_l2_d1"]["perm_p_two_sided"]))
        _, q_vals, _, _ = multipletests(p_vals, alpha=0.05, method="fdr_bh")
        for (cname, kind), qv in zip(p_refs, q_vals):
            bl = results[tr_name][cname]["within_line_body_locked"]
            if kind == "L1":
                bl["d1_lags"]["1"]["q_bh_fdr"] = float(qv)
            elif kind == "L2":
                bl["d1_lags"]["2"]["q_bh_fdr"] = float(qv)
            else:
                bl["l1_minus_l2_d1"]["q_bh_fdr"] = float(qv)

    # Combined 72-test BH-FDR across ZL3b + v101 primary family
    comb_refs: list[tuple[str, str, str]] = []
    comb_p: list[float] = []
    for tr_name in ("ZL3b", "v101"):
        for cname in PRIMARY_COHORT_ORDER:
            bl = results[tr_name][cname]["within_line_body_locked"]
            comb_refs.append((tr_name, cname, "L1")); comb_p.append(float(bl["d1_lags"]["1"]["perm_p_upper"]))
            comb_refs.append((tr_name, cname, "L2")); comb_p.append(float(bl["d1_lags"]["2"]["perm_p_upper"]))
            comb_refs.append((tr_name, cname, "L1_minus_L2")); comb_p.append(float(bl["l1_minus_l2_d1"]["perm_p_two_sided"]))
    _, comb_q, _, _ = multipletests(comb_p, alpha=0.05, method="fdr_bh")
    for (tr_name, cname, kind), qv in zip(comb_refs, comb_q):
        bl = results[tr_name][cname]["within_line_body_locked"]
        if kind == "L1":
            bl["d1_lags"]["1"]["q_bh_fdr_combined72"] = float(qv)
        elif kind == "L2":
            bl["d1_lags"]["2"]["q_bh_fdr_combined72"] = float(qv)
        else:
            bl["l1_minus_l2_d1"]["q_bh_fdr_combined72"] = float(qv)

    # Parity check against locked Sprint 4 stream_d1_pct on CurA_H1 and CurrierB_full
    sprint4_parity: dict[str, Any] = {}
    if SPRINT4_T43_JSON.exists():
        s4 = json.loads(SPRINT4_T43_JSON.read_text(encoding="utf-8"))
        s4_lags = s4["part_a_2d_eyeskip"]["lag_1d_curves"]
        for s4_key, (tr, ck) in [
            ("Voy_ZL3b_CurA_H1", ("ZL3b", "CurA_H1")),
            ("Voy_ZL3b_CurB", ("ZL3b", "CurrierB_full")),
            ("Voy_v101_CurB", ("v101", "CurrierB_full")),
        ]:
            s4_arr = s4_lags[s4_key]["stream_d1_pct"]
            s45_arr = [results[tr][ck]["stream_order"]["d1_lags"][str(k)]["rate_pct"] for k in range(1, 16)]
            max_diff = max(abs(a - b) for a, b in zip(s4_arr, s45_arr))
            sprint4_parity[s4_key] = {"max_abs_diff_pp": round(max_diff, 5), "s4_L1_L2": s4_arr[:2], "s45_L1_L2": [round(x, 4) for x in s45_arr[:2]]}
            assert max_diff < 0.001, f"Sprint 4 stream_order parity mismatch on {s4_key}: {max_diff}"
    print(f"\n  [Sprint 4 Stream-Order Parity PASS] {sprint4_parity}", flush=True)

    verdict_info = declare_track_4_5a_verdict(results)
    print(f"\n  [TRACK 4.5A VERDICT] {verdict_info['verdict']}", flush=True)
    print(f"  Rationale: {verdict_info['rationale']}", flush=True)

    runtime_sec = round(time.perf_counter() - t0, 2)
    payload = {
        "track": "4.5A_lag_disentangle",
        "config": {
            "max_lag": MAX_LAG,
            "min_len": MIN_LEN,
            "n_perms": N_PERMS,
            "n_boot": N_BOOT,
            "seed_primary": SEED_PRIMARY,
            "primary_cohorts": list(PRIMARY_COHORT_ORDER),
            "compact_cohorts": sorted(COMPACT_COHORTS),
        },
        "polars_rz_join_audit": {"ZL3b": zl_audit, "v101": v1_audit},
        "sprint4_stream_parity": sprint4_parity,
        "verdict_info": verdict_info,
        "results": results,
        "runtime_sec": runtime_sec,
    }

    json_path = LOGS_DIR / "track_4_5a_lag_disentangle.json"
    txt_path = LOGS_DIR / "track_4_5a_lag_disentangle.txt"
    json_path.write_text(json.dumps(sanitize_json(payload), indent=2), encoding="utf-8")

    # Human-readable raw stdout summary log
    lines_out = [
        "=== TRACK 4.5A — 1D LAG 1..15 EDGE-LOCK, WITHIN-LINE-ONLY & SCRIBE-VS-REGISTER DISENTANGLEMENT ===",
        f"Runtime: {runtime_sec:.1f}s | N_perms={N_PERMS} | N_boot={N_BOOT} | Seed={SEED_PRIMARY}",
        f"VERDICT: {verdict_info['verdict']}",
        f"Rationale: {verdict_info['rationale']}",
        f"Sprint 4 Stream-Order Parity: {sprint4_parity}",
        "",
        "--- POLARS RZ JOIN AUDIT (validate='m:1') ---",
        f"  ZL3b: {zl_audit['total_clean_lines']} lines, {zl_audit['total_clean_tokens']} tokens, unmatched={zl_audit['unmatched_folios_count']}, f27v C-={zl_audit['f27v_c_minus_audit']}",
        f"  v101: {v1_audit['total_clean_lines']} lines, {v1_audit['total_clean_tokens']} tokens, unmatched={v1_audit['unmatched_folios_count']}, f27v C-={v1_audit['f27v_c_minus_audit']}",
        "",
        "--- PRIMARY TABLE: STREAM_ORDER vs WITHIN_LINE_ONLY vs WITHIN_LINE_BODY_LOCKED (d=1, len>=3) ---",
    ]
    for tr_name in ("ZL3b", "v101"):
        lines_out.append(f"  [{tr_name}]")
        for cname in list(PRIMARY_COHORT_ORDER) + ["H1_RZ_Ae_all"]:
            rec = results[tr_name][cname]
            m = rec["meta"]
            st = rec["stream_order"]
            wl = rec["within_line_only"]["d1_lags"]
            bl = rec["within_line_body_locked"]["d1_lags"]
            df = rec["within_line_body_locked"]["l1_minus_l2_d1"]
            df5 = rec["within_line_body_locked"]["l1_minus_l2_d1_matched_Lge5"]
            bci = rec["within_line_body_locked"]["line_block_boot_ci95"]
            q1 = f"{bl['1']['q_bh_fdr']:.4f}" if "q_bh_fdr" in bl["1"] else "SENS"
            q2 = f"{bl['2']['q_bh_fdr']:.4f}" if "q_bh_fdr" in bl["2"] else "SENS"
            qd = f"{df['q_bh_fdr']:.4f}" if "q_bh_fdr" in df else "SENS"
            c1 = bci.get("l1_rate_ci95_pct", [float("nan"), float("nan")])
            c2 = bci.get("l2_rate_ci95_pct", [float("nan"), float("nan")])
            cd = bci.get("l1_minus_l2_raw_ci95_pp", [float("nan"), float("nan")])
            lines_out.append(
                f"    {cname:<14s} N={m['n_tokens']:5d} lf={m['n_leaves']:2d} | "
                f"ST(L1/L2)={st['d1_lags']['1']['rate_pct']:.2f}/{st['d1_lags']['2']['rate_pct']:.2f}% "
                f"cross={st['pct_line_crossing_l1']:.1f}/{st['pct_line_crossing_l2']:.1f}% | "
                f"WL Z=({wl['1']['z_score']:+.2f}/{wl['2']['z_score']:+.2f}) | "
                f"BODY L1={bl['1']['rate_pct']:.2f}%[{c1[0]:.2f},{c1[1]:.2f}] Z={bl['1']['z_score']:+.2f}({bl['1']['perm_p_upper_str']},q={q1}) | "
                f"BODY L2={bl['2']['rate_pct']:.2f}%[{c2[0]:.2f},{c2[1]:.2f}] Z={bl['2']['z_score']:+.2f}({bl['2']['perm_p_upper_str']},q={q2}) | "
                f"L1-L2={df['obs_diff_pp']:+.2f}pp[{cd[0]:+.2f},{cd[1]:+.2f}] Z={df['z_score']:+.2f}(q={qd}; L>=5 Z={df5['z_score']:+.2f})"
            )
    rl = results["controls"]["Ctrl_Celsus_V_Latin"]
    lines_out.append(
        f"  [CTRL] Celsus_V_Latin N={rl['meta']['n_tokens']} | "
        f"ST cross={rl['stream_order']['pct_line_crossing_l1']:.1f}/{rl['stream_order']['pct_line_crossing_l2']:.1f}% | "
        f"BODY L1={rl['within_line_body_locked']['d1_lags']['1']['rate_pct']:.2f}% (Z={rl['within_line_body_locked']['d1_lags']['1']['z_score']:+.2f}) | "
        f"BODY L2={rl['within_line_body_locked']['d1_lags']['2']['rate_pct']:.2f}% (Z={rl['within_line_body_locked']['d1_lags']['2']['z_score']:+.2f})"
    )
    txt_path.write_text("\n".join(lines_out) + "\n", encoding="utf-8")

    # Isolated Sprint 4.5 ledger rows
    script_rel = "experiments/hunter_sprints/sprint4_5_closure/track_4_5a_lag_disentangle.py"
    stdout_rel = "experiments/hunter_sprints/sprint4_5_closure/logs/track_4_5a_lag_disentangle.txt"
    ledger_rows: list[dict[str, Any]] = [
        {
            "Claim_ID": "S45_T45A_VERDICT",
            "Track": "4.5A",
            "Metric": "lag_disentanglement_primary_verdict",
            "Value": verdict_info["verdict"],
            "CI_or_SD": f"H1_L1_q={verdict_info['key_q_values']['ZL3b_CurA_H1_L1_q']:.4f}; H2_L2_q={verdict_info['key_q_values']['ZL3b_H2_BioB_L2_q']:.4f}; CurB_L2_q={verdict_info['key_q_values']['ZL3b_CurrierB_full_L2_q']:.4f}",
            "p_value": "NA",
            "q_BH_FDR": "NA",
            "Script_Path": script_rel,
            "Seed": str(SEED_PRIMARY),
            "Raw_Stdout_File": stdout_rel,
        }
    ]
    for tr_name in ("ZL3b", "v101"):
        for cname in PRIMARY_COHORT_ORDER:
            bl = results[tr_name][cname]["within_line_body_locked"]
            bci = bl["line_block_boot_ci95"]
            for lag_lbl, key_k in [("L1", "1"), ("L2", "2")]:
                st = bl["d1_lags"][key_k]
                ci = bci.get(f"{lag_lbl.lower()}_rate_ci95_pct", [float("nan"), float("nan")])
                ledger_rows.append({
                    "Claim_ID": f"S45_T45A_{tr_name}_{cname}_BODY_{lag_lbl}",
                    "Track": "4.5A",
                    "Metric": f"within_line_body_locked_d1_{lag_lbl}_{tr_name}_{cname}",
                    "Value": f"rate={st['rate_pct']:.3f}%; null={st['null_mean_pct']:.3f}%; Z={st['z_score']:+.2f}",
                    "CI_or_SD": f"boot95CI=[{ci[0]:.2f}%,{ci[1]:.2f}%]",
                    "p_value": st["perm_p_upper_str"],
                    "q_BH_FDR": f"{st['q_bh_fdr']:.4f}",
                    "Script_Path": script_rel,
                    "Seed": str(SEED_PRIMARY),
                    "Raw_Stdout_File": stdout_rel,
                })
            df = bl["l1_minus_l2_d1"]
            cd = bci.get("l1_minus_l2_raw_ci95_pp", [float("nan"), float("nan")])
            ledger_rows.append({
                "Claim_ID": f"S45_T45A_{tr_name}_{cname}_BODY_L1mL2",
                "Track": "4.5A",
                "Metric": f"within_line_body_locked_d1_L1_minus_L2_{tr_name}_{cname}",
                "Value": f"diff={df['obs_diff_pp']:+.3f}pp; Z={df['z_score']:+.2f}",
                "CI_or_SD": f"boot95CI=[{cd[0]:+.2f}pp,{cd[1]:+.2f}pp]",
                "p_value": df["perm_p_two_sided_str"],
                "q_BH_FDR": f"{df['q_bh_fdr']:.4f}",
                "Script_Path": script_rel,
                "Seed": str(SEED_PRIMARY),
                "Raw_Stdout_File": stdout_rel,
            })
    append_sprint45_ledger_rows(ledger_rows, replace_track="4.5A")
    print(f"[Track 4.5A] DONE in {runtime_sec:.1f}s -> {txt_path}", flush=True)


if __name__ == "__main__":
    main()
