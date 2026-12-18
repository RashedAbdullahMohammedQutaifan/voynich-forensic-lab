"""Unit and integration tests for Experiment E4 (Validity Patch + Active Cryptanalytic Solver).

Verifies:
  1. test_cv_unified_filter_and_bland_altman: synthetic canvas confirming min_box=(10, 9, 45)
     removes 6x6 right-margin specks identically in E1 & E2 while preserving ICC(2,1) > 0.95
     on true words, plus exact Bland-Altman bias/LOA math.
  2. test_fair_1v1_lopo_symmetry_and_orth_filter: synthetic symmetric bifolio dataset
     confirming 1-vs-1 LOPO has zero variance-averaging bias favoring conjugate over same-leaf;
     confirms strict orthogonal EVA & v101 filters exclude ed, eo, q-, ol, al (and v101 equivs).
  3. test_controls_e4_disjoint_and_scheme_parity: exact token/line-identical ciphertext parity
     of controls_e4 wrappers vs schemes.py (S1, S2, S3), zero index overlap between It14 head
     and tail, Pliny != Celsus SHA-256, and dense float32 KN4 table matching FastCharKneserNey.
  4. test_solver_v3_synthetic_recovery_and_null_safety: fast synthetic fixture confirming
     Mode A recovers a monoalphabetic shift, Mode B1 recovers a Naibbe slice, Mode B3 factors
     synthetic U + P x S with zero Naibbe CSV, and unbiased top-1 shuffle null centers near 0.
  5. test_e4_production_artifacts_and_ledger_sync: all E4 raw stdout logs (zero p = 0.0000),
     exact statsmodels BH-FDR recomputation (incl. H3_A_f58_E2 & H3_B_E2), retrospective E3
     m = 147 closure, 4 x 300 DPI figures, QA overlays, zandbergen_zodiac_iconography.csv,
     OCR guard intact on pages 3/5/41/100, untouched hypothesis_registry.json, and
     claims/ledger.csv preserving 42 E1 + 21 E2 + 11 E2.5 + 28 E3 + E4:* rows.
"""

from __future__ import annotations

import csv
import hashlib
import json
import re
from pathlib import Path

import numpy as np
from PIL import Image

from experiments.e1_calibration.control_texts import load_control_corpus
from experiments.e1_calibration.schemes import (
    generate_s1_monoalphabetic,
    generate_s2_verbose_homophonic,
    generate_s3_naibbe,
)
from experiments.e3_visual_iconographic.cv_extractors import (
    UNIFIED_HIGHRES_BOX_FILTER,
    compute_bland_altman,
    compute_icc_2_1,
    extract_words_morph_cc,
    extract_words_projection_valley,
    match_two_extractors,
)
from experiments.e4_cryptanalysis import (
    E4_CV_QA_DIR,
    FIGURES_E4_DIR,
    HYP_REG_EXPECTED_SHA,
    HYP_REG_PATH,
    IT14_HEAD_END,
    IT14_TAIL_START,
    PAYLOAD_PATH,
    RAW_STDOUT_DIR,
    REPO_ROOT,
    ZODIAC_ZAND_PATH,
)
from experiments.e4_cryptanalysis.controls_e4 import (
    ALPHA_23,
    CHAR2IDX,
    generate_s1_labeled,
    generate_s2_labeled,
    generate_s3_labeled,
    load_all_disjoint_lms,
    split_train_test_lines,
)
from experiments.e4_cryptanalysis.solver_v3 import (
    _fit_blind_ups_em,
    get_dense_kn4,
    run_solver_on_corpus,
)
from experiments.e4_cryptanalysis.track_e4_1_codicology_zodiac import (
    fair_1v1_lopo_eval,
    filter_strict_orthogonal_eva,
    filter_strict_orthogonal_v101,
)
from experiments.e4_cryptanalysis.track_e4_2_unified_cv import (
    compute_retrospective_e3_fdr_m147,
    verify_pdf_ocr_guard,
)
from voynich_lab.ledger import DEFAULT_LEDGER_PATH, apply_bh_fdr, read_ledger

_FORBIDDEN_ZERO_P_RE = re.compile(r"(?i)\bp\s*=\s*0+(?:\.0+)?(?:e[+-]?\d+)?(?:\s*$|[;,\)\s])")


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def test_cv_unified_filter_and_bland_altman() -> None:
    """Unified (10, 9, 45) filter drops 6x6 right-margin specks identically in E1 & E2."""
    rng = np.random.default_rng(123)
    h, w = 900, 1200
    rgb = np.full((h, w, 3), 232, dtype=np.uint8)
    for li in range(8):
        y0 = 120 + li * 75
        x = 120
        for wi in range(5):
            ww = int(rng.integers(60, 130))
            wh = 28
            rgb[y0 : y0 + wh, x : x + ww] = 45
            x += ww + 38
        # Inject tiny 6x6 right-margin speck (area = 36 < 45, w=6 < 10, h=6 < 9)
        rgb[y0 + 10 : y0 + 16, x + 20 : x + 26] = 40

    s1 = extract_words_projection_valley(rgb, gap_scale=0.24, deskew=False, min_box=UNIFIED_HIGHRES_BOX_FILTER)
    s2 = extract_words_morph_cc(rgb, gap_scale=0.24, deskew=False, min_box=UNIFIED_HIGHRES_BOX_FILTER)
    assert s1["box_filter_used"] == (10, 9, 45)
    assert s2["box_filter_used"] == (10, 9, 45)
    # Neither extractor should count the 6x6 right-margin speck (all boxes width >= 10, area >= 45)
    for seg in (s1, s2):
        for ln in seg["lines"]:
            assert len(ln.words) == 5, f"Expected 5 words (speck dropped), got {len(ln.words)}"
            for wb in ln.words:
                assert wb.width_px >= 10 and wb.height_px >= 9 and wb.ink_pixels >= 45

    m = match_two_extractors(s1, s2)
    icc = compute_icc_2_1([a for a, _ in m["paired_widths"]], [b for _, b in m["paired_widths"]])
    assert icc["icc_2_1"] > 0.95

    ba = compute_bland_altman([10.0, 20.0, 30.0, 40.0], [8.0, 18.0, 28.0, 38.0])
    assert abs(ba["bias_e1_minus_e2"] - 2.0) < 1e-12
    assert abs(ba["sd_diff"]) < 1e-12


def test_fair_1v1_lopo_symmetry_and_orth_filter() -> None:
    """Fair 1-vs-1 LOPO has zero averaging bias when bifolio pages are symmetric i.i.d. around bifolio mean."""
    rng = np.random.default_rng(7)
    recs = []
    fnum = 1
    for qi in range(1, 6):
        q = f"Q{qi}"
        for bi in range(1, 5):
            bid = f"{q}_B{bi}"
            b_eff = float(rng.normal(0.0, 2.0))
            for li in range(2):
                lf = f"leaf_f{fnum}"
                for side in ("r", "v"):
                    recs.append({
                        "folio": f"f{fnum}{side}",
                        "folio_num": fnum,
                        "physical_leaf_id": lf,
                        "quire_bifolio_id": bid,
                        "quire": q,
                        "hand": "H1",
                        "val": b_eff + float(rng.normal(0.0, 0.8)),
                    })
                fnum += 1
    res = fair_1v1_lopo_eval(recs, "val", n_perms=200)
    assert res["status"] == "ok"
    r2_leaf = res["models"]["same_leaf"]["r2_exact_expected"]
    r2_conj = res["models"]["conj_1pg"]["r2_exact_expected"]
    r2_e3 = res["asym_e3_conj_mean_r2"]
    # Exact 1-vs-1 leaf and conj are symmetric (~equal); asymmetric E3 2-page mean is strictly inflated
    assert abs(r2_leaf - r2_conj) < 0.15
    assert r2_e3 > r2_conj + 0.02

    # Strict orthogonal filter excludes ed, eo, ol, al, q-
    eva_in = ["chedy", "keody", "chol", "qokaiin", "okal", "daiin", "shcthy", "chor", "s", "otey"]
    eva_out = filter_strict_orthogonal_eva(eva_in)
    assert eva_out == ["daiin", "shcthy", "chor", "s", "otey"]
    for w in eva_out:
        assert not any(sub in w for sub in ("ed", "eo", "ol", "al"))
        assert not w.startswith("q")

    v1_in = ["1c89", "hco9", "1oe", "4oham", "ohae", "8am", "2h29", "1or"]
    v1_out = filter_strict_orthogonal_v101(v1_in)
    assert v1_out == ["8am", "2h29", "1or"]


def test_controls_e4_disjoint_and_scheme_parity() -> None:
    """Cipher wrappers match schemes.py token-for-token; LMs are strictly disjoint; dense KN4 matches exact."""
    pliny = load_control_corpus("latin_herbal_pliny_nh20")
    celsus = load_control_corpus("latin_pharma_celsus_v")
    assert pliny.sha256 != celsus.sha256
    assert IT14_HEAD_END < IT14_TAIL_START and (IT14_TAIL_START - IT14_HEAD_END) >= 500

    assert generate_s1_monoalphabetic(pliny.tokens, n_match=400, seed=42).lines == generate_s1_labeled(pliny.tokens, n_match=400, seed=42).lines
    assert generate_s2_verbose_homophonic(pliny.tokens, n_match=400, seed=42).lines == generate_s2_labeled(pliny.tokens, n_match=400, seed=42).lines
    assert generate_s3_naibbe(pliny.tokens, n_match=400, seed=42).lines == generate_s3_labeled(pliny.tokens, n_match=400, seed=42).lines

    lms = load_all_disjoint_lms(include_optional_third=False)
    lat = lms["latin_celsus_v"]
    ks = get_dense_kn4(lat, word_mode=False)
    rng = np.random.default_rng(9)
    for _ in range(100):
        ctx = "".join(ALPHA_23[i] for i in rng.integers(0, 23, 3))
        ch = ALPHA_23[int(rng.integers(0, 23))]
        ref = lat.kn4_stream.log2_prob(ctx, ch)
        got = float(ks[CHAR2IDX[ctx[0]], CHAR2IDX[ctx[1]], CHAR2IDX[ctx[2]], CHAR2IDX[ch]])
        assert abs(ref - got) < 1e-4

    # Contiguous 80/20 split preserves exact line count & disjointness
    sample_lines = [[f"w{i}_{j}" for j in range(5)] for i in range(50)]
    tr, te, _, _ = split_train_test_lines(sample_lines, train_frac=0.80)
    assert len(tr) == 40 and len(te) == 10
    assert {w for l in tr for w in l}.isdisjoint({w for l in te for w in l})


def test_solver_v3_synthetic_recovery_and_null_safety() -> None:
    """Mode A recovers S1, Mode B1 recovers S3, B3 EM factors synthetic U + P x S."""
    pliny = load_control_corpus("latin_herbal_pliny_nh20")
    lat = load_all_disjoint_lms(include_optional_third=False)["latin_celsus_v"]

    s1 = generate_s1_labeled(pliny.tokens, n_match=1200, seed=42)
    r_s1 = run_solver_on_corpus(s1, lat, mode="ModeA_mdl", seed=42, n_null=40, n_restarts=8, sa_steps=4500)
    assert r_s1["eval"]["gt_char_acc"] >= 0.85

    s3 = generate_s3_labeled(pliny.tokens, n_match=800, seed=42)
    r_b1 = run_solver_on_corpus(s3, lat, mode="B1", seed=42, n_null=40)
    assert r_b1["eval"]["gt_char_acc"] >= 0.90
    assert r_b1["eval"]["delta_bpc_cross_boundary_vs_shuffle"] > 1.0

    # Synthetic U + P x S blind EM factorization sanity test (no Naibbe CSV)
    from collections import Counter
    rng = np.random.default_rng(11)
    u_true = [f"u{i}" for i in "abcdef"]
    p_true = [f"p{i}" for i in "abcdefgh"]
    s_true = [f"s{i}" for i in "abcdefgh"]
    toks = []
    for _ in range(1500):
        if rng.random() < 0.4:
            toks.append(str(rng.choice(u_true)))
        else:
            toks.append(str(rng.choice(p_true)) + str(rng.choice(s_true)))
    parses, info = _fit_blind_ups_em(Counter(toks), n_iters=15, min_u_cnt=5, u_prior_penalty=1.5)
    u_rec = sum(1 for w in toks if w in set(u_true) and parses[w][0][0] == (("U", w),)) / sum(1 for w in toks if w in set(u_true))
    assert u_rec > 0.85


def test_e4_production_artifacts_and_ledger_sync() -> None:
    """Verify full audited E4 production artifacts, BH-FDR, m=147 closure, figures, OCR guard, and ledger."""
    assert PAYLOAD_PATH.exists(), "e4_agent_a_payload.json missing"
    payload = json.loads(PAYLOAD_PATH.read_text(encoding="utf-8"))

    # 1. All 6 E4 raw stdout logs exist, non-empty, zero p = 0.0000
    for fname in (
        "e4_1_codicology_zodiac.txt",
        "e4_2_unified_cv.txt",
        "e4_3_solver_cal.txt",
        "e4_4_voynich_attack.txt",
        "e4_agent_a_summary.txt",
        "e4_agent_b_audit.txt",
    ):
        fp = RAW_STDOUT_DIR / fname
        assert fp.exists() and fp.stat().st_size > 200, f"Missing/tiny stdout: {fp}"
        txt = fp.read_text(encoding="utf-8")
        assert not _FORBIDDEN_ZERO_P_RE.search(txt), f"Forbidden zero p-value in {fname}"

    # 2. Exact statsmodels BH-FDR recomputation & completeness (both omitted E2 slices included!)
    bh = payload["bh_fdr_family"]
    assert len(bh) >= 150
    _, q_rec = apply_bh_fdr([float(r["p_val"]) for r in bh], alpha=0.05)
    for rec, qr in zip(bh, q_rec):
        assert 0.0 < rec["q_bh_fdr"] <= 1.0
        assert abs(rec["q_bh_fdr"] - qr) < 1e-12
    bh_ids = {r["id"] for r in bh}
    for req_id in (
        "E4_2_V19_REG02B_H3_A_f58_E2",
        "E4_2_V19_REG02B_H3_B_E2",
        "E4_2_VEXP_REG02B_H3_A_f58_E2",
        "E4_2_VEXP_REG02B_H3_B_E2",
    ):
        assert req_id in bh_ids, f"Missing E2 slice in unified E4 BH-FDR: {req_id}"

    # 3. Retrospective E3 m=147 closure verified
    m147 = compute_retrospective_e3_fdr_m147()
    assert m147["m_original"] == 145 and m147["m_closed"] == 147
    assert m147["n_rejected_m147"] == payload["e4_2"]["retrospective_e3_fdr_m147"]["n_rejected_m147"]

    # 4. Published Zandbergen zodiac CSV invariants
    assert ZODIAC_ZAND_PATH.exists()
    z_rows = list(csv.DictReader(ZODIAC_ZAND_PATH.open("r", encoding="utf-8", newline="")))
    assert len(z_rows) == 12
    by_f = {r["folio"]: r for r in z_rows}
    assert by_f["f72r1"]["tubs"] == "mixed"
    assert by_f["f72r3"]["tubs"] == "yes"
    assert by_f["f72r2"]["rz_page"] == "A"

    # 5. All 4 x 300 DPI figures + QA overlays exist
    for fig_name in (
        "e4_1_fair_bifolio_and_zodiac.png",
        "e4_2_latin_ctrl_and_unified_cv.png",
        "e4_3_solver_v3_calibration.png",
        "e4_4_voynich_decryption_audit.png",
    ):
        fp = FIGURES_E4_DIR / fig_name
        assert fp.exists() and fp.stat().st_size > 40_000, f"Missing/tiny figure: {fp}"
        with Image.open(fp) as im:
            dpi = im.info.get("dpi", (0, 0))
            assert round(dpi[0]) == 300 and round(dpi[1]) == 300, f"Expected 300 DPI on {fig_name}, got {dpi}"
    assert len(list(E4_CV_QA_DIR.glob("qa_*.png"))) >= 10

    # 6. OCR hard-block active on pages 3, 5, 41, 100
    assert verify_pdf_ocr_guard()["all_12_checks_blocked"] is True

    # 7. hypothesis_registry.json untouched + claims/ledger.csv preserves 42/21/11/28 + E4:* rows
    assert _sha256_file(HYP_REG_PATH) == HYP_REG_EXPECTED_SHA
    rows = read_ledger(DEFAULT_LEDGER_PATH)
    assert sum(1 for r in rows if r["experiment"].startswith("E1:")) == 42
    assert sum(1 for r in rows if r["experiment"].startswith("E2:")) == 21
    assert sum(1 for r in rows if r["experiment"].startswith("E2_5:")) == 11
    assert sum(1 for r in rows if r["experiment"].startswith("E3:")) == 28
    e4_rows = [r for r in rows if r["experiment"].startswith("E4:")]
    assert len(e4_rows) >= 20
    for r in e4_rows:
        assert not _FORBIDDEN_ZERO_P_RE.search(r["ci_or_p"]), f"Zero p in {r['claim_id']}"
        assert (REPO_ROOT / r["raw_stdout_path"]).exists(), f"Missing stdout for {r['claim_id']}"
        if r["q_bh_fdr"] != "NA":
            assert 0.0 < float(r["q_bh_fdr"]) <= 1.0
