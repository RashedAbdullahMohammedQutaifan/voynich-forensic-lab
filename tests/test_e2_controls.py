"""Unit and integration tests for Experiment E2 (Decisive Controls & Hard-Gated Discriminators).

Verifies:
  1. v101 atomic glyph tokenizer (@NNN; = 1 glyph; safe against literal '^' and '$')
  2. TenStateSlotFSA & LearnedTenStateFSA probability conservation and MDL algebraic identities
  3. Zero train/test folio leakage across all K-fold partitions
  4. Exact N_match parity & intact whole-line preservation (random & contiguous H3_B blocks)
  5. Track E2.4 Strict AND Hard Gate structural barrier & -y -> q- ablation hygiene
  6. Seed determinism across repeated fast runs
  7. Production E2 raw stdout artifacts, BH-FDR q_bh_fdr validity, zero p=0.0000,
     Agent B 6/6 audit pass, and claims/ledger.csv sync (preserving all 42 E1 rows).
"""

from __future__ import annotations

import itertools
import json
import math
import re
from pathlib import Path

import pytest

from experiments.e2_decisive_controls.common import (
    CANONICAL_V101_PATH,
    CANONICAL_ZL_PATH,
    GlyphKneserNeyLM,
    LearnedTenStateFSA,
    TenStateSlotFSA,
    extract_clean_running_lines,
    load_canonical,
    make_folio_folds,
    sample_contiguous_folio_block,
    sample_matched_whole_lines,
    tokenize_glyphs,
)
from experiments.e2_decisive_controls.e2_agent_a import DEFAULT_PAYLOAD_PATH, run_agent_a
from experiments.e2_decisive_controls.e2_agent_b import run_agent_b_audit
from experiments.e1_calibration.schemes import generate_s4_cardan_slot_table
from experiments.e2_decisive_controls.track_e2_4_naibbe_discriminator import (
    apply_yq_boundary_ablation,
    evaluate_local_discriminators_symmetric_mask,
    evaluate_qualified_on_voynich,
)
from voynich_lab.ledger import (
    DEFAULT_LEDGER_PATH,
    DEFAULT_RAW_STDOUT_DIR,
    apply_bh_fdr,
    read_ledger,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
FIGURES_E2_DIR = REPO_ROOT / "reports" / "figures" / "e2"


def test_v101_atomic_glyph_tokenizer_and_collision_free_sentinels() -> None:
    assert tokenize_glyphs("@253;scs", "v101") == ("@253;", "s", "c", "s")
    assert tokenize_glyphs("8ai@253;9", "v101") == ("8", "a", "i", "@253;", "9")
    assert tokenize_glyphs("4okC9", "v101") == ("4", "o", "k", "C", "9")
    # Literal '^' and '$' in v101 must never crash or collide with BOS/EOS in GlyphKneserNeyLM
    v101_weird = [tokenize_glyphs(w, "v101") for w in ("^4ok$", "9$a", "@253;^9", "4ok9", "8ae$")]
    lm = GlyphKneserNeyLM(order=5, discount=0.75)
    lm.fit(v101_weird)
    ev = lm.evaluate_words(v101_weird)
    assert ev["bpc_with_eos"] > 0.0
    assert math.isfinite(ev["total_mdl_bits"])


def test_ten_state_slot_fsa_and_learned_fsa_normalization_and_mdl_identities() -> None:
    train_words = ["chedy", "shedy", "qokedy", "qokain", "daiin", "okal", "otar", "chol", "shol", "dal"] * 12
    test_words = ["chedy", "qokain", "okal", "zzzz_oov"]  # includes deliberate OOV token!

    fsa = TenStateSlotFSA(alpha=0.5, em_iters=8).fit(train_words)
    # Every word including OOV must have strictly positive probability < 1
    for w in test_words:
        p = fsa.prob_word(w)
        assert 0.0 < p <= 1.0

    # Verify exact probability normalization over small toy alphabet for LearnedTenStateFSA
    toy_words = [tuple(w) for w in ("a", "b", "ab", "ba", "aa", "bb", "aba", "bab") * 5]
    lfsa = LearnedTenStateFSA(n_emit_states=4, em_iters=10, alpha=0.5, seed=42).fit(toy_words)
    # Sum probabilities over all strings of length 1..6 over {'a', 'b'} must be <= 1.0 + eps
    prob_sum = 0.0
    for L in range(1, 7):
        for tup in itertools.product(("a", "b"), repeat=L):
            prob_sum += 2.0 ** lfsa.log2_prob_word(tup)
    assert 0.5 < prob_sum <= 1.0 + 1e-6, f"Improper probability distribution: sum={prob_sum}"

    # Verify algebraic identities for TenStateSlotFSA, LearnedTenStateFSA, and GlyphKneserNeyLM
    ev_slot = fsa.evaluate_words(test_words)
    mean_ev_per_tok = ev_slot["n_events_with_eos"] / ev_slot["n_tokens"]
    assert abs(ev_slot["bits_per_token"] - ev_slot["bpc_with_eos"] * mean_ev_per_tok) < 1e-9
    assert abs(ev_slot["total_mdl_bits"] - (ev_slot["data_nll_bits"] + ev_slot["model_cost_bits"])) < 1e-9

    ev_l = lfsa.evaluate_words([tuple(w) for w in ("ab", "ba", "aba")])
    assert abs(ev_l["total_mdl_bits"] - (ev_l["data_nll_bits"] + ev_l["model_cost_bits"])) < 1e-9


def test_folio_fold_disjointness_zero_leakage() -> None:
    folios = [f"f{i}r" for i in range(1, 31)]
    for seed in range(42, 52):
        folds = make_folio_folds(folios, n_folds=5, seed=seed)
        assert len(folds) == 5
        seen_test: set[str] = set()
        for tr, te in folds:
            assert tr.isdisjoint(te), f"Train/test folio leakage on seed {seed}"
            assert len(tr | te) == len(folios)
            seen_test |= te
        assert seen_test == set(folios)


def test_exact_n_whole_line_and_contiguous_h3_b_samplers() -> None:
    zl = load_canonical(CANONICAL_ZL_PATH)
    h3a_recs = extract_clean_running_lines(zl, hand="H3", currier="A", min_line_len=3)
    h3b_recs = extract_clean_running_lines(zl, hand="H3", currier="B", min_line_len=3)
    target_n = sum(r["line_len"] for r in h3a_recs)
    target_l = len(h3a_recs)
    h3b_lines = [r["tokens"] for r in h3b_recs]
    h3b_set = {tuple(l) for l in h3b_lines}

    for s_idx, seed in enumerate(range(42, 47)):
        sampled = sample_matched_whole_lines(h3b_lines, target_tokens=target_n, seed=seed, target_lines=target_l)
        assert sum(len(l) for l in sampled) == target_n
        assert len(sampled) == target_l
        # Every sampled line must be an intact un-truncated manuscript line from H3_B
        assert all(tuple(l) in h3b_set for l in sampled)

        blk = sample_contiguous_folio_block(h3b_recs, target_tokens=target_n, seed_index=s_idx, total_seeds=10)
        assert abs(blk["token_delta_vs_target"]) <= 3
        assert all(tuple(l) in h3b_set for l in blk["lines"])
        # Must sit cleanly in physically contiguous Quire 20 leaves (f103..f116)
        assert all(int(re.match(r"^f(\d+)", f).group(1)) >= 103 for f in blk["folios"])  # type: ignore[union-attr]


def test_e2_4_hard_gate_blocks_unqualified_and_yq_ablation_preserves_tokens() -> None:
    fake_cal = {
        "seeds": [42],
        "n_match": 100,
        "n_perms": 50,
        "qualified_ids": ["D2c_CrossBoundary_SlotAffix_MI"],
        "blocked_ids": ["D4a_WordLen_Autocorr_Lag1"],
    }
    # Attempting to evaluate a blocked discriminator on Voynich MUST hard-raise RuntimeError
    with pytest.raises(RuntimeError, match="HARD GATE VIOLATION"):
        evaluate_qualified_on_voynich(fake_cal, requested_ids=["D4a_WordLen_Autocorr_Lag1"])

    # -y | q- boundary ablation preserves exact token sequence while splitting strictly at y -> q
    sample_lines = [
        ["chedy", "qokedy", "shedy", "qokain", "dal"],
        ["okal", "qotar", "shol", "chol"],
    ]
    abl, n_splits = apply_yq_boundary_ablation(sample_lines, alphabet="eva")
    assert n_splits == 2
    assert [w for l in abl for w in l] == [w for l in sample_lines for w in l]
    for seg in abl:
        for a, b in zip(seg, seg[1:]):
            assert not (a.endswith("y") and b.startswith("q"))

    # Symmetric-mask ablation on S4 Cardan negative control must remain calibrated (no structural-zero inflation)
    s4 = generate_s4_cardan_slot_table(n_match=1500, seed=42)
    sym_res = evaluate_local_discriminators_symmetric_mask(
        s4.lines,
        alphabet="eva",
        discriminator_ids=["D2a_SlotNorm_Bigram_MI", "D2e_TokenBigram_Spectral_CA3"],
        seed=42,
        n_perms=100,
    )
    assert sym_res["n_pairs_masked"] > 0
    for did in ("D2a_SlotNorm_Bigram_MI", "D2e_TokenBigram_Spectral_CA3"):
        assert not sym_res["discriminators"][did]["detected"], f"Symmetric-mask false positive on S4 Cardan: {did}"


def test_e2_fast_deterministic_repeatability(tmp_path: Path) -> None:
    # Fast 2-seed deterministic repeatability check across the full Agent A -> Agent B pipeline
    p1 = tmp_path / "payload1.json"
    p2 = tmp_path / "payload2.json"
    out1 = tmp_path / "stdout1"
    out2 = tmp_path / "stdout2"

    r1 = run_agent_a(
        seeds=(42, 43),
        n_match=1200,
        n_folds=3,
        n_perms=60,
        raw_stdout_dir=out1,
        figures_dir=None,
        payload_path=p1,
    )
    r2 = run_agent_a(
        seeds=(42, 43),
        n_match=1200,
        n_folds=3,
        n_perms=60,
        raw_stdout_dir=out2,
        figures_dir=None,
        payload_path=p2,
    )
    assert r1["bh_fdr_family"] == r2["bh_fdr_family"], "BH-FDR p/q drifted across identical seeds"
    assert r1["tracks"]["e2_1"]["h3_within_scribe_zl"]["H3_B_matched_random_lines"] == (
        r2["tracks"]["e2_1"]["h3_within_scribe_zl"]["H3_B_matched_random_lines"]
    )
    assert r1["tracks"]["e2_3"]["voynich_currier_b_full"]["slot_fsa"] == (
        r2["tracks"]["e2_3"]["voynich_currier_b_full"]["slot_fsa"]
    )

    # Run Agent B audit on tmp ledger without touching production claims/ledger.csv
    tmp_ledger = tmp_path / "ledger.csv"
    audit = run_agent_b_audit(
        payload_path=p1,
        raw_stdout_dir=out1,
        ledger_path=tmp_ledger,
        figures_dir=None,
        write_ledger=True,
        require_prod_perms=False,
    )
    assert audit["all_audit_passed"] is True, f"Agent B audit failed: {audit['failures']}"
    assert audit["claims_logged"] >= 15


def test_e2_production_artifacts_bh_fdr_figures_and_ledger_sync() -> None:
    """Verify completed production E2 raw stdout logs, 4 figures, BH-FDR, and claims/ledger.csv sync."""
    assert DEFAULT_PAYLOAD_PATH.exists(), "e2_agent_a_payload.json must exist"
    payload = json.loads(DEFAULT_PAYLOAD_PATH.read_text(encoding="utf-8"))
    assert payload["config"]["seeds"] == list(range(42, 52))
    assert payload["config"]["n_match"] == 6000
    assert payload["config"]["n_perms"] >= 1000

    # Verify all raw stdout artifacts exist, non-empty, zero forbidden p = 0.0000
    expected_logs = [
        "e2_1_hands_h1_h5.txt",
        "e2_2_eva_vs_v101.txt",
        "e2_3_bits_per_page_mdl.txt",
        "e2_4_naibbe_discriminator.txt",
        "e2_agent_a_summary.txt",
        "e2_agent_b_audit.txt",
    ]
    for fname in expected_logs:
        fpath = DEFAULT_RAW_STDOUT_DIR / fname
        assert fpath.exists() and fpath.stat().st_size > 200, f"Missing or empty raw stdout: {fpath}"
        txt = fpath.read_text(encoding="utf-8")
        assert not re.search(r"(?i)\bp\s*=\s*0\.0000\b", txt), f"Forbidden p = 0.0000 in {fname}"

    # Verify independent BH-FDR recomputation matches exact values
    bh_fam = payload["bh_fdr_family"]
    assert len(bh_fam) >= 30
    _, q_recomp = apply_bh_fdr([float(r["p_val"]) for r in bh_fam], alpha=0.05)
    for rec, qr in zip(bh_fam, q_recomp):
        assert 0.0 < rec["q_bh_fdr"] <= 1.0
        assert abs(rec["q_bh_fdr"] - qr) < 1e-12

    # Verify all 4 publication-grade figures exist and are non-trivial PNGs
    for fig_name in (
        "e2_1_hands_h1_h5.png",
        "e2_2_eva_vs_v101.png",
        "e2_3_bits_per_page_mdl.png",
        "e2_4_naibbe_discriminator.png",
    ):
        fig_p = FIGURES_E2_DIR / fig_name
        assert fig_p.exists() and fig_p.stat().st_size > 20_000, f"Missing or tiny figure: {fig_p}"

    # Verify claims/ledger.csv preserves ALL 42 E1 rows + synced E2 rows with valid verdicts
    rows = read_ledger(DEFAULT_LEDGER_PATH)
    e1_rows = [r for r in rows if r["experiment"].startswith("E1:")]
    e2_rows = [r for r in rows if r["experiment"].startswith("E2:")]
    assert len(e1_rows) == 42, f"Expected 42 preserved E1 rows, found {len(e1_rows)}"
    assert len(e2_rows) >= 15, f"Expected >= 15 audited E2 rows, found {len(e2_rows)}"
    valid_verdict_tokens = ("PROMOTED", "NOT_SUPPORTED", "UNVERIFIED_POWER")
    for r in e2_rows:
        assert "p = 0.0000" not in r["ci_or_p"]
        assert any(tok in r["ci_or_p"] for tok in valid_verdict_tokens), f"Missing verdict token in {r['claim_id']}"
        assert (REPO_ROOT / r["raw_stdout_path"]).exists(), f"Dangling raw_stdout_path: {r['raw_stdout_path']}"
        if r["q_bh_fdr"] != "NA":
            qv = float(r["q_bh_fdr"])
            assert 0.0 < qv <= 1.0
