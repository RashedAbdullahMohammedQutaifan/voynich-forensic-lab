# Voynich Forensic Lab (`v1.0.0`)

[![DOI](https://zenodo.org/badge/github/1504518637.svg)](https://doi.org/10.5281/zenodo.25455728)

Calibrated computational cryptanalysis, dual-transcription (`ZL3b-n` EVA & `v101`) physical/computer-vision controls, and mechanistic generative boundary testing on Beinecke MS 408 (the Voynich Manuscript). Every cryptanalytic and structural claim is gated by positive-control recovery calibration (`power = 0.90–1.00` on known historical ciphers), multi-null negative-control false-positive guards (`S4` Cardan, `S6` Markov-affix drift, and historical glossolalia `Sloane MS 3188`), exact `(k + 1) / (N + 1)` permutation bounds with Benjamini–Hochberg FDR, and SHA-256-tracked JSON/CSV artifacts across all five scribal hands (`H1–H5`).

For the full engineering synthesis of the locked **E1–E4 baseline** and **Hunter Sprints 1–4.5**, see [`docs/TECHNICAL_SUMMARY.md`](docs/TECHNICAL_SUMMARY.md).

---

## Headline Findings & Mirage Table (`8` Verified Rows)

Programmatically harvested via `polars` directly from [`experiments/hunter_sprints/sprint4_5_closure/logs/mirage_master_table.csv`](experiments/hunter_sprints/sprint4_5_closure/logs/mirage_master_table.csv) (`0` nulls, `0` manual edits):

| Mirage ID | Cipher / Claim Class | Positive-Control Power | Negative-Control Mirage | Guarded FP Rate | Voynich Result | Explicit Scope Qualifiers | Source Artifact(s) |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `MIRAGE_01_PASSIVE_BULK_DISCRIMINATORS` | Passive bulk cipher-vs-gibberish statistical discriminators (14 candidates, Dual-Negative Guard) | UNVERIFIED_POWER (0/14 pass 50-seed Dual-Negative Guard: 1s_Up95 <= 0.10 & \|mean Z\| < 1.0 on both S4 and S6) | D2e_SymMask on S6_markov: FP=6/50 (12.0%, 1s_Up95=22.32%, Z=+1.69±0.96); Sloane MS 3188 D2e_raw Z=+3.06 | Strict guard survivors=0/14 (S4 FP=0/50, S6 FP=6/50) | GATE_BLOCKED_BY_GUARD (UNVERIFIED_POWER; passive bulk feature-mining closed as non-identifiable) | EVA ZL3b-n word boundaries; N_match=6,000; static S4 Cardan & S6 Markov-affix controls; rules out bulk statistical classification without a mechanism-specific decoder. | [`step0_cache.json`](experiments/e3_visual_iconographic/step0_cache.json) |
| `MIRAGE_02_GUARD_B_KEY_SWITCHING` | Key-switched / multi-key Naibbe-class cipher pooled across sheets (Guard B) | Single-key N=1,200 bifolio B2a power=1.00 (chAcc=0.998) -> Pooled 5-key N=6,000 power=0.00 (chAcc=0.023) | Pooling 5 distinct keys collapses B2a key recovery by delta=+0.975 (0.998 -> 0.023); B1 drops 0.076 -> 0.029 | 0/180 FP on B2a static gate (Guard B proves pooling destroys power rather than inflating FP) | Mandatory Guard B scope boundary: single-key negative closures apply strictly to homogeneous static-key units (bifolios/hands/sections), NOT rapidly switching polyalphabetic/running-key ciphers | Static-key vs 5-key sheet-switched S3 Naibbe (space-destroying); EVA word tokens; N=1,200 single-key vs N=6,000 pooled; dynamic/running-key ciphers remain UNVERIFIED_POWER. | [`e4_3_cache.json`](experiments/e4_cryptanalysis/e4_3_cache.json) |
| `MIRAGE_03_V101_GAPS_AND_PHOTOMETRIC_INK` | v101 fine-split word boundaries & raw photometric ink-density hand discrimination (CV E4.2) | Medieval Latin high-res CV positive control passed primary 4-page gate=False & pooled 7-page gate=False; E1/E2 gap ICC=0.931 | v101 disputed boundaries (n=530): 39.1% <= 2 px (mean=7.45 px vs consensus 20.99 px, ratio=0.355); Ink density Hand R^2 collapses 0.0672 -> 0.0138 (-79.4%) -> 0.0029 (-95.7%) after photo4 normalization; LOPLO Hand BalAcc 0.600 -> 0.331 | OCR-zone contamination guard 12/12 blocked; photo4 double-residualization eliminates exposure FP (p=0.2727) | NOT_SUPPORTED (ink-density hand signal is a photography/exposure artifact, -95.7% collapse; v101 disputed spaces sit at narrow intra-word/intermediate valleys) | 67 Yale IIIF scans (44 physical leaves; 39 H1-H3 leaves for exposure OLS, H5 excluded); unified high-res box filter across EVA ZL3b-n and v101 word boundaries. | [`e4_2_cache.json`](experiments/e4_cryptanalysis/e4_2_cache.json) |
| `MIRAGE_04_STATIC_NAIBBE_AND_CHAR_SOLVERS` | Static character, verbose homophonic (S1/S2), and Naibbe-2025 (S3) ciphers over European LMs (B1, B2a, B2b_v4, B3_v4, ModeA_mdl_v4) | B1/B2a power=1.00/1.00 (E4.3); B2b_v4 power=1.00 (Nlarge Lat/It14/Abbrev); B3_v4 power=0.90-1.00 (Nlarge Lat=1.00, It14=1.00, Abbrev=0.90); ModeA_mdl_v4 (N>=6,000) power=1.00 on S1/S2 Lat & Abbrev | Small-N=1,200 ModeA_mdl_v4 suffered 3/600 FP (blocked at N=1,200; 0/360 FP at N>=6,000); unconstrained dKey on S4/S6/Sloane reaches +5.72 bpc without Guard C | E4.3 B1/B2a: 0/180 & 0/180 FP; Sprint 2 B2b_v4+B3_v4: 0/1,200 FP; Sprint 3.0 ModeA (N>=6,000): 0/360 FP | NOT_SUPPORTED (0/48 E4.4 B1/B2a, 0/60 Sprint 2 B2b_v4/B3_v4, 0/40 Sprint 3.0 ModeA_mdl_v4 N>=6,000 escalations across ZL3b-n & v101) | Static-key only; European LMs (Latin Celsus V, 14c Italian, 1490 ENHG, Abbrev Latin); EVA ZL3b-n & v101 tokenization; B2b_v4/B3_v4 space-destroying (N>=6,000/Nlarge), ModeA space-preserving (N>=6,000); non-European B3 remains UNVERIFIED_POWER. | [`cal_sprint2_full.json`](experiments/hunter_sprints/sprint2_fast_e5/logs/cal_sprint2_full.json), [`attack_voynich_sprint2.json`](experiments/hunter_sprints/sprint2_fast_e5/logs/attack_voynich_sprint2.json), [`track_3_0_modea_large.json`](experiments/hunter_sprints/sprint3_nomenclator/logs/track_3_0_modea_large.json), [`e4_4_cache.json`](experiments/e4_cryptanalysis/e4_4_cache.json) |
| `MIRAGE_05_GWOT_NOMENCLATOR_MODULARITY` | Whole-word Nomenclator (1:1 & 2:1, LTR & RTL, 6 European/Non-European LMs) & GWOT community-modularity mirage | Sprint 3.1 Euro 1:1/2:1 power=1.00-1.00 (100% across all positive cells); Sprint 4.1A RTL It14 + Arabic/Hebrew/Turkish power=16/16 (100%) | Currier B exhibits Z_GW=+3.6..+7.4 (Sprint 3.1 Euro LTR: +4.8..+7.8) equally across ALL 6 languages & BOTH reading orders (LTR/RTL); S6_markov alone hits Z_GW=+5.1..+5.5 purely from macro-section/folio modularity with flat syntax | Sprint 3.1: 0/90 FP; Sprint 4.1A: 0/30 FP (3-gate guard: Z_P, Z_S, Z_GW all exceeding S4/S6/Sloane ceilings) | NOT_SUPPORTED (0/24 Sprint 3.1 LTR Euro escalations; 0/36 Sprint 4.1A RTL Euro & LTR/RTL Non-Euro primary escalations) | Static-key whole-word nomenclator; top M <= 150 word types; EVA ZL3b-n & v101 word boundaries; space-preserving word tokenization; 6 tested LMs (Lat, It14, ENHG, Arabic, Hebrew, Turkish). | [`track_3_1_gwot_nomenclator.json`](experiments/hunter_sprints/sprint3_nomenclator/logs/track_3_1_gwot_nomenclator.json), [`track_4_1_rtl_and_non_euro.json`](experiments/hunter_sprints/sprint4_showdown/logs/track_4_1_rtl_and_non_euro.json) |
| `MIRAGE_06_ABJAD_ROOT_COV3` | Semitic/Abjad triliteral root-coverage (cov3) mirage & non-European character/lattice ciphers (Arabic K=28, Hebrew K=22, Turkish K=23) | Space-preserving ModeA_mdl_v4_K: 3/3 non-Euro (+1/1 rev-word Lat) recovered (chAcc=0.853-0.985, gate=True); Space-destroying non-Euro B3_v4_K: 0/3 recovered at N=6,000 (chAcc=0.107-0.166) -> UNVERIFIED_POWER | Unconstrained Viterbi segmentation (B3_v4_K) on zero-language S6_markov hits cov3=0.282 (Arabic), 0.343 (Hebrew), 0.258 (Turkish) by slicing gibberish into dense 2-3 consonant roots | 0/3 ModeA_mdl_v4_K S6 FP & 0/3 B3_v4_K S6 FP under explicit S6 cov4+cov3+shuffle guard | ModeA_mdl_v4_K: NOT_SUPPORTED (0/40 escalations across ZL3b-n & v101, LTR & RTL); Non-Euro B3_v4_K: UNVERIFIED_POWER (0/40 escalations, non-Euro S3 pos failed recovery) | Static-key; EVA ZL3b-n & v101 tokenization; ModeA_mdl_v4_K space-preserving (calibrated, NOT_SUPPORTED); non-European space-destroying B3_v4_K explicitly UNVERIFIED_POWER. | [`track_4_1_rtl_and_non_euro.json`](experiments/hunter_sprints/sprint4_showdown/logs/track_4_1_rtl_and_non_euro.json) |
| `MIRAGE_07_ANAGRAM_LEXICON_COV4` | Within-word anagram / sorted-letter cipher (anagram_glyph & anagram_mdl across 6 LMs) | 30/30 (power=1.00; bagAcc=0.947-1.000 across Mono/Homo Latin & It14) | S4/S6/Sloane under anagram_glyph hit cov4=0.325-0.616 (max Z_hit4=+46.8) solely by mapping frequent ciphertext types onto high-yield anagram bags, while cross-word bigram syntax stays flat (max Z_bi=+4.30) | 0/150 FP (dual Z_hit4 + cross-word Z_bi guard) | NOT_SUPPORTED (0/84 escalations across ZL3b-n & v101 x 6 LMs x glyph/mdl) | Static-key within-word letter permutation (space-preserving word boundaries); EVA ZL3b-n & v101 tokenization; 6 tested LMs (Lat, It14, ENHG, Arabic, Hebrew, Turkish). | [`track_4_2_anagram_cipher.json`](experiments/hunter_sprints/sprint4_showdown/logs/track_4_2_anagram_cipher.json) |
| `MIRAGE_08_EDGE_LAG_AND_ALT2_KEY_CLOSURE` | Un-locked line-edge 1D lag artifact (CurA_H1 L1), periodic k=2 alternating-key cipher, & S7 bucket-recycling overshoot | Pos_Alt2_S2_Latin continuous k=2: pooled chAcc=0.666 -> Even=0.977, Odd=0.985 (cal_pass=False) | Locking INIT/FINAL collapses CurA_H1 L1 from WL Z=+4.44 -> BODY-locked Z=+0.90 (q=0.5826); S7 fixed-bucket generator overshoots CurB S2 r_vis=+0.533 (MISS_OVERSHOOT) & S4 MH-OR=4.91 while collapsing GCC=0.579 | Neg_S6_Markov demux FP=0/2; ModeA N>=6,000 0/360 FP; B3_v4 0/600 FP | Alternating 2-key: ALTERNATING_2KEY_NOT_SUPPORTED (0/32 CurB Even/Odd escalations); H2_BioB BODY-locked Lag-2 survives (Z=+3.71, q=0.0180, SCRIBE_SPECIFIC_MEMORY); M_SlotFSA_v4_comb scores 2/4 (CurB) & 2/4 (CurA) | Period-2 alternating static-key S2/S3 over Latin Celsus V & It14 (continuous & line-local parity, EVA ZL3b-n & v101); higher-order aperiodic/running-key ciphers remain UNVERIFIED_POWER. | [`track_4_5a_lag_disentangle.json`](experiments/hunter_sprints/sprint4_5_closure/logs/track_4_5a_lag_disentangle.json), [`track_4_5b_periodic_gate.json`](experiments/hunter_sprints/sprint4_5_closure/logs/track_4_5b_periodic_gate.json), [`track_4_5c_combinatorial_gauntlet.json`](experiments/hunter_sprints/sprint4_5_closure/logs/track_4_5c_combinatorial_gauntlet.json) |

> **Explicit Scope Guard (`UNVERIFIED_POWER`):** Negative closures above apply strictly to static-key (and period-2 alternating-key) schemes under `EVA ZL3b-n` / `v101` tokenization and `M <= 150` nomenclators. Rapidly key-switching / polyalphabetic (`k > 2`) / running-key ciphers (`Guard B`), non-European space-destroying `B3_v4_K` lattice ciphers, large `M >> 150` nomenclators, and alternative non-`EVA`/`v101` segmentations remain explicitly **`UNVERIFIED_POWER`**.

---

## Key Visual Highlights (`300 DPI`)

![Sprint 2 Voynich Strike Audit](docs/figures/sprint2_voynich_strike_audit.png)
*Figure 1 — Sprint 2 `B2b_v4` (unknown 413-glyph Naibbe) and 100% blind `B3_v4` (`ZL3b-n` & `v101` × 4 European LMs): `0/60` Voynich escalations (`power = 0.90–1.00`, `0/1,200` negative FPs).*

![Sprint 3 GWOT Nomenclator Audit](docs/figures/sprint3_gwot_nomenclator.png)
*Figure 2 — Sprint 3 GPU multi-view entropic Gromov-Wasserstein nomenclator alignment (`M <= 150`): `100%` positive recovery with `0/90` FPs vs. `0/24` Voynich escalations, exposing Currier B's language-agnostic `Z_GW` modularity mirage.*

![Sprint 4.5 Lag Disentanglement & Period-2 Gate](docs/figures/sprint4_5_lag_edge_and_scribes.png)
*Figure 3 — Sprint 4.5 `BODY`-locked `1D Lag` disentanglement and `k = 2..8` periodicity gate: `CurA_H1` and `H3_StarB` collapse as line-edge artifacts while `H2_BioB` `Lag-2` survives across both transcriptions (`SCRIBE_SPECIFIC_MEMORY`, non-cryptographic `0/32` demux).*

![Sprint 4.5 Combinatorial Equivalence Gauntlet](docs/figures/sprint4_5_combinatorial_equivalence.png)
*Figure 4 — Sprint 4.5 out-of-sample `Currier B` and `Currier A` 4-signature equivalence gauntlet: `M_SlotFSA_v4_comb` solves `S1` & `S4` lattice/persistence bounds (`2/4`) while exposing the exact `S3 dGW` macro-modularity vs. `S4 GCC/MH-OR` Pareto gap against `S7` (`1/4`).*

Additional archived `300 DPI` figures in `docs/figures/`:
- [`docs/figures/e4_4_voynich_decryption_audit.png`](docs/figures/e4_4_voynich_decryption_audit.png) — E4.4 `B1`/`B2a` Guard C blind Voynich decryption audit (`0/48` escalations).
- [`docs/figures/sprint3_errors_and_margin_pairs.png`](docs/figures/sprint3_errors_and_margin_pairs.png) — Sprint 3 `d = 1` visual-stroke slip Partial Mantel (`r = +0.205`) and uniform Currier B right-margin suffix truncation (`0/585` / `0/512`).
- [`docs/figures/sprint4_rtl_non_euro_and_anagram.png`](docs/figures/sprint4_rtl_non_euro_and_anagram.png) — Sprint 4 `RTL` & non-European (Arabic/Hebrew/Turkish) GWOT/character audit and within-word anagram closure (`0/84`).

---

## Repository Map

```text
voynich-forensic-lab/
├── README.md                                 # Project overview, Polars-verified mirage table & setup
├── CITATION.cff                              # Zenodo / CFF 1.2.0 archival citation metadata
├── LICENSE                                   # MIT License
├── pyproject.toml                            # Core Python 3.10+ package & pytest configuration
├── claims/
│   └── ledger.csv                            # Locked E1–E4 claims ledger (134 audited rows)
├── corpus/                                   # ZL3b-n, v101, manifests, RZ/zodiac tables, European controls, official Naibbe 2025
├── docs/
│   ├── TECHNICAL_SUMMARY.md                  # Consolidated E1–E4 & Sprint 1–4.5 engineering archive
│   ├── CYCLES_0_24_FORENSIC_BASELINE.md      # Pre-calibration baseline inventory (21 hypothesis classes)
│   └── figures/                              # 7 copied 300 DPI headline summary PNGs
├── experiments/
│   ├── e1_calibration/                       # Gate E1 positive-control calibration & schemes
│   ├── e2_decisive_controls/                 # Gate E2 H1–H5, v101 replication, Slot-FSA MDL, discriminators
│   ├── e2_5_hardening/                       # Gate E2.5 S6 Markov-affix hardening & codicology fixes
│   ├── e3_visual_iconographic/               # Gate E3 50-seed Dual-Neg guard, RZ, blind iconography, Yale IIIF CV
│   ├── e4_cryptanalysis/                     # Gate E4 validity patch, 67-scan unified CV, solver_v3 & Guard B/C
│   └── hunter_sprints/                       # Isolated Sprints 1–4.5 code, JSON/TXT/Parquet logs, isolated ledgers, figures
│       ├── sprint1/                          # Alberti gallows & Slot-FSA bitstream probes + Numba parity
│       ├── sprint2_fast_e5/                  # Numba turbo B2b_v4, blind B3_v4, ModeA_mdl_v4 calibration & strike
│       ├── sprint3_nomenclator/              # ModeA N>=6k, GPU GWOT Nomenclator, d=1 slips, margin pairs
│       ├── sprint4_showdown/                 # RTL/non-European (Ar/He/Tr) ciphers, anagram solver, 2D eye-skip & S7
│       └── sprint4_5_closure/                # BODY-locked Lag 1..15, k=2 demux gate, combinatorial gauntlet, mirage export
├── prep/                                     # Corpus fetchers, deterministic IVTFF cleaner, registry builder
├── registry/                                 # hypothesis_registry.json, regularities_baseline.json, state_hash.json
├── reports/                                  # Locked E1–E4 raw stdout artifacts & 300 DPI figures
├── src/voynich_lab/                          # Core library (corpus, ledger, OCR-guarded pdf_raster)
└── tests/                                    # Locked 53-test pytest suite
```

---

## Quick Reproducibility (Windows PowerShell)

### 1. Environment Setup
The locked **`53/53 pytest`** suite runs directly from [`pyproject.toml`](pyproject.toml) plus `pytest` (and `pillow` for `300 DPI` figure assertions). Re-running optional **Hunter Sprints 1–4.5** additionally uses `numba` (and `torch` CUDA `cu126` for GPU GWOT in Tracks 3.1, 4.1, and 4.5C):

```powershell
py -3.10 -m venv .venv
.venv\Scripts\python.exe -m pip install -e . pytest pillow

# Optional: only needed to re-execute Hunter Sprints 1–4.5 from scratch
# .venv\Scripts\python.exe -m pip install numba
# .venv\Scripts\python.exe -m pip install torch --index-url https://download.pytorch.org/whl/cu126
```

### 2. Verify the Locked Test Suite
```powershell
.venv\Scripts\python.exe -m pytest -v
```

> **Excluded Raw Assets:** Large binary downloads (`data/raw/*.pdf`, Yale IIIF `.jpg` scans in `data/raw/iiif_scans/`, intermediate E3/E4 CV QA `.png` overlays, and third-party non-European raw texts in `experiments/hunter_sprints/sprint4_showdown/data/`) are intentionally excluded via [`.gitignore`](.gitignore). On a clean clone without the local raw PDF/QA overlays, run the non-PDF unit/ledger/calibration/control tests directly, or re-fetch external assets using [`prep/fetch_e3_sources.py`](prep/fetch_e3_sources.py), [`prep/fetch_e4_sources.py`](prep/fetch_e4_sources.py), and [`experiments/hunter_sprints/sprint4_showdown/non_euro_corpora.py`](experiments/hunter_sprints/sprint4_showdown/non_euro_corpora.py) (URLs and SHA-256 hashes are recorded in [`corpus/manifest.json`](corpus/manifest.json) and [`experiments/hunter_sprints/sprint4_showdown/logs/sources_manifest.json`](experiments/hunter_sprints/sprint4_showdown/logs/sources_manifest.json)).

---

## AI & Software Workflow Disclosure

Experimental scripts, test harnesses, and technical documentation in this repository were developed using AI-assisted engineering workflows drawing on procedural agent-skill routines from Kassis, T., Agarwal, V., He, Y., Patel, D., & Brueckner, A. M. (2026), *Scientific Agent Skills: A Library of Procedural Knowledge for Research Agents* (`arXiv:2609.00065`, https://doi.org/10.48550/arXiv.2609.00065), used strictly as a software/workflow tool and not as a statistical standard. All quantitative claims, calibration gates, and mirage metrics are independently verified by reproducible Python scripts, the locked `53/53` `pytest` suite, and SHA-256-recorded JSON/CSV artifacts.

---

## Citation & License

- **Citation Metadata:** [`CITATION.cff`](CITATION.cff) (`v1.0.0`, MIT)
- **License:** [`LICENSE`](LICENSE) (MIT License, Copyright 2026 Rashed Abdullah Qutaifan)
- **Third-Party Notices & License Scope:** [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md) — The MIT License in [`LICENSE`](LICENSE) applies exclusively to the original Python scripts, tests, derived experimental logs, figures, and documentation authored in this repository. All third-party transcriptions (`ZL3b-n`, `v101`), cipher reference tables (`Naibbe 2025`), historical control texts (including `CC-BY-NC-3.0-DE` DTAE *Kuchemaistrey 1490*), and manuscript thumbnails remain the property of their respective authors/institutions under their original attributions and terms detailed in [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md).
- **Full Technical Archive:** [`docs/TECHNICAL_SUMMARY.md`](docs/TECHNICAL_SUMMARY.md)
