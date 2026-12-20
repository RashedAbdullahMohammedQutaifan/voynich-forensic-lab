# Voynich Forensic Lab — Consolidated Technical Summary (`v1.0.0`)

Engineering archive summarizing the locked **E1–E4 baseline** and isolated **Hunter Sprints 1–4.5** on Beinecke MS 408 (Voynich Manuscript). All statistics trace directly to SHA-256-recorded JSON/CSV artifacts and locked ledgers; permutation p-values strictly use `(k + 1) / (N + 1)` bounds with Benjamini–Hochberg FDR (`statsmodels`).

---

## 1. E1–E4 Locked Baseline

- **Verification & Governance:** **`53/53 pytest` PASSED** (`tests/`), **`134` audited claims** in [`claims/ledger.csv`](../claims/ledger.csv) (`E1=42`, `E2=21`, `E2_5=11`, `E3=28`, `E4=32`), SHA-256 checkpoint in [`registry/state_hash.json`](../registry/state_hash.json), and `21` prior hypothesis classes maintained as `UNVERIFIED_POWER` until explicitly calibrated in [`registry/hypothesis_registry.json`](../registry/hypothesis_registry.json).
- **Dual-Transcription Corpus Hygiene (`ZL3b-n` EVA & `v101`):**
  - Deterministic IVTFF preprocessing ([`prep/clean.py`](../prep/clean.py)) produces `data/processed/canonical.json` (`N = 38,438` `ZL3b-n` tokens) and `data/processed/canonical_v101.json` (`N = 40,175` `v101` tokens), preserving all five hands (`H1–H5`), Currier `A/B/None`, quires, line slots (`INIT/BODY/FINAL`), and label tags (`@Lz/@Ln/@Lt/@Cc`).
  - **5/6 baseline regularities confirmed transcription-invariant** across `ZL3b-n` and `v101` (`E2.2`): right-context positional allography (`a <-> e` / `a <-> c`, `Right-Cos = 0.0098`, `blindMin = 0.0008`), line-final `-m`/`-p` conservation jump (`+14.46 pp` `ZL` / `+13.60 pp` `v101`), U-shaped line-edge entropy (`+0.491 b` `ZL` / `+0.456 b` `v101`), 1-edit star graph topology (`GCC = 0.906` `ZL` / `0.976` `v101`), and `5g KN` 3-way persistence (`v101 OR = 3.25`, `Z = +6.32`). Right-margin shortening (`REG_02B`) proved **segmentation-dependent** across pooled text (`v101 +0.033 g` pooled vs `-0.1247 g` on matched Currier B lines; `E2.5C`).
  - Within-scribe Currier dialect decoupling confirmed on `H3` (`f58r/v` = 1 physical leaf, `H3_A` vs `H3_B`: `ed_ratio` `0.0280 -> 0.6835` in `ZL3b-n`, `0.0278 -> 0.6731` in `v101`; `10/10` contiguous blocks, exact folio permutation `p = 1/15 = 0.0667` logged with `n = 1` leaf caveat; `E2.1` / `E2.5B`), and fair `1-page vs 1-page` bifolio LOPO (`E4.1`) confirmed non-centerfold conjugate coupling on `V_E -> CODA_DY` (`within-(Q,H) p = 0.001998, q = 0.01228`) and `orth_chsh_prefix` (`p < 1/1001, q = 0.007466`), while strictly orthogonal `RZ` tests yielded `0/68` BH-FDR rejections (`E4_1_04`, `E4_1_05`).
- **Closure of Passive Bulk Discriminators (`0/14` Survivors, `MIRAGE_01`):**
  - Upgrading calibration to 50 seeds against zero-language `S4` (Cardan slot table), `S6` (Markov-affix drift), and real historical glossolalia (`Sloane MS 3188` Enochian, `D2e_raw Z = +3.06`, `q = 0.02897`) showed **`0/14` passive statistical discriminators** survive the strict Dual-Negative Guard (`D2e_SymMask` hit `6/50 = 12.0%` FP on `S6`, `1s_Up95 = 22.32%`, `Z = +1.69 ± 0.96`; [`step0_cache.json`](../experiments/e3_visual_iconographic/step0_cache.json)).
- **67-Scan Yale IIIF Computer-Vision Audit (`E4.2`, `MIRAGE_03`):**
  - Active `SafeVoynichPDF` OCR-zone guard blocked **`12/12`** text-extraction calls on corrupted pages `3–100` (`E4_2_13_OCR_GUARD_AND_BOX_FILTER`).
  - Unified high-resolution box filtering `(10, 9, 45)` across `67` Yale IIIF scans (`44` physical leaves, `E1/E2` word-width `ICC = 0.9218`, gap `ICC = 0.9313`, per-leaf `FINAL - BODY ICC = 0.5871`) established:
    - **`v101` disputed word boundaries (`n = 530`, `E4_2_08`):** **`39.1% <= 2 px`**, mean width **`7.45 px` vs `20.99 px`** on consensus spaces (`ratio = 0.355`, `q = 1.824e-152`) — sitting in narrow intra-word/intermediate valleys.
    - **Photometric ink-density collapse (`39` `H1–H3` leaves, `E4_2_11`):** Raw Hand `R² = 0.0672` (`q = 0.007466`) collapses by **`-79.4%`** to `0.0138` (`photo2`) and **`-95.7%`** to `0.0029` (`p = 0.2727`, `q = 0.6057`) under `photo4` double-residualization; LOPLO Hand Balanced Accuracy drops `0.600 -> 0.331` (`q = 0.7942`).
    - **Physical Currier B right-margin shortening (`E4_2_06`, `E4_2_07`):** `CurB_Aligned` (`182` lines, `26` leaves) shortens by **`-24.07 px [-32.14, -16.75]` (`-2.07 mm`, `q = 0.007466`)** and `H3_B_Aligned` (`78` lines, `13` leaves) by **`-26.82 px` (`-2.23 mm`, `q = 0.007466`)**, whereas `CurA_Aligned` is null (`-2.38 px`, `q = 0.7795`).
    - Published Zandbergen zodiac coding (`E4_1_06`–`E4_1_08`) separates tubbed vs. non-tubbed panels on `ZL_Lz` (`0.699` vs `0.340`, exact `1/462`, `q = 0.01301`), but remains **`INCONCLUSIVE`** due to the exact 4-leaf permutation ceiling (`p = 0.3333`) and null/underpowered within-page `f72r1` control (`0.750` vs `0.800`, Fisher `p = 1.0000`).
- **Active Cryptanalytic Solver v3 & `Guard B` / `Guard C` (`E4.3`–`E4.4`, `MIRAGE_02` & `MIRAGE_04`):**
  - Calibrated [`solver_v3.py`](../experiments/e4_cryptanalysis/solver_v3.py) across `1,420` runs: `B1` and `B2a` reached **`power = 1.00 / 1.00`** (`chAcc = 0.990–0.997` on official Naibbe `S3` Latin/It14) with **`0/180` FPs** each.
  - **`Guard B` Key-Switching Collapse (`E4_3_05`):** Pooling 5 distinct keys across `N = 6,000` collapses `B2a` recovery from **`0.998` (`power = 1.00` on single-key `N = 1,200`) to `0.023` (`power = 0.00`, `delta = +0.975`)**, formally bounding all static-key closures to homogeneous static-key units.
  - Blind Voynich strike (`E4.4`, `Guard C`): **`0/48`** targets escalated ([`e4_4_voynich_decryption_audit.png`](figures/e4_4_voynich_decryption_audit.png)).

---

## 2. Hunter Sprints 1–4.5 Closure

All Hunter Sprints executed in isolated subdirectories under `experiments/hunter_sprints/` with independent isolated CSV ledgers and zero edits to the locked E1–E4 baseline.

### Sprint 1 — Gallows Key-Indicator, Slot-FSA Bitstream & Numba Readiness
- **Probe H1 (Alberti Gallows Key Demultiplexing):** Calibrated at `power = 1.00` (`Alberti-Naibbe LOPO = 0.929`, `Alberti-Mono = 1.000`, `S6 null = 0.250`). Blind Voynich (`ZL3b-n` & `v101`, `strip_line1`): **`0/80` BH-FDR rejected** (lowest `q = 0.0799`; within-folio permutation & single-bifolio controls `QT_B6`/`QM_B2` flat) → **`NOT_SUPPORTED`**.
- **Probe H2 (Slot-FSA Bitstream Carrier):** `0/69` arithmetic-stream BH-FDR hits (`1s = 0.497–0.503`) and `0/24` branch-Huffman FFT periodicity hits (`dH/dMI` mirrors `S6_markov`) → **`NOT_SUPPORTED`** for fixed-width framing.
- **Numba Engine Verification:** `@njit` SA & 4-gram polish matched locked `solver_v3` (`max|diff| <= 5.09e-11`, bit-exact maps) at **`60x–100x`** CPU speedup.

### Sprint 2 — Turbo `B2b_v4` (Unknown 413-Glyph Naibbe) & 100% Blind `B3_v4` (`MIRAGE_04`)
- Calibrated [`solver_v4_turbo.py`](../experiments/hunter_sprints/sprint2_fast_e5/solver_v4_turbo.py) across `2,000` runs (`10` positive seeds `42..51`; `30` negative seeds × `S4`/`S6`/`Sloane` × `4` European LMs: Latin `Celsus V`, 14c Italian, 1490 ENHG `Kuchemaistrey`, Abbreviated/Consonantal Latin):
  - **`B2b_v4`** (unknown 413-glyph independent tables): **`power = 1.00`** (`chAcc = 0.894–0.984` at `N = 15,000`), **`0/600` FP**.
  - **`B3_v4`** (100% blind `U + P×S`, zero Greshko CSV — natively supporting `v101`): **`power = 0.90–1.00`** (`chAcc = 0.767–0.902` at `N = 15,000`), **`0/600` FP**.
  - **Blind Voynich Strike (`ZL3b-n` & `v101` × 4 LMs × 5 units):** **`0/60` escalations** (`0/20` `B2b_v4`, `0/40` `B3_v4`) → **`NOT_SUPPORTED`** ([`sprint2_voynich_strike_audit.png`](figures/sprint2_voynich_strike_audit.png)).

### Sprint 3 — Large `ModeA`, GPU GWOT Nomenclator, Scribal Slips & Margin Pairs (`MIRAGE_04`–`05`)
- **Track 3.0 (`ModeA_mdl_v4`, `N >= 6,000`):** Reusing Sprint 2's `N >= 4,079` `0/360`-FP gate (`power = 1.00` on `S1`/`S2`/`S2_abbrev`): **`0/40` escalations** across `ZL3b-n` & `v101` × 4 European LMs → **`NOT_SUPPORTED`**.
- **Track 3.1 (GPU Multi-View Entropic GWOT Nomenclator, `M <= 150`):** `30/30` (`power = 1.00`) positive recovery (`1:1` & `2:1` with `5%` noise) and `0/90` FPs; blind Voynich yielded **`0/24` escalations** (`NOT_SUPPORTED`), exposing Currier B's language-agnostic macro-section modularity (`Z_GW = +4.8..+7.8` with flat syntax `Z_S = -0.9..+2.1`; [`sprint3_gwot_nomenclator.png`](figures/sprint3_gwot_nomenclator.png)).
- **Track 3.2 (Scribal Errors & Adjacent `d = 1` Stutters):** PMI Partial Mantel shows Voynich adjacent `d = 1` substitutions track **Visual Stroke Similarity (`r = +0.205, q = 0.016`)** beyond Slot-FSA, whereas Naibbe cipher-table slips collapse (`r = +0.061, q = 0.444`).
- **Track 3.3 (Currier B Right-Margin Pairs):** **`0/585` (`ZL3b`)** and **`0/512` (`v101`)** FDR-significant context-specific lexical homophones (`Spec_Z = +0.69 / +1.58`); right-margin substitution is **uniform global suffix truncation** (`-m/+16.94 pp` `ZL3b`, `-p/+15.72 pp` `v101`; [`sprint3_errors_and_margin_pairs.png`](figures/sprint3_errors_and_margin_pairs.png)).

### Sprint 4 — `RTL` & Non-European Ciphers, Anagrams, 2D Eye-Skip & `S7` (`MIRAGE_05`–`07`)
- **Track 4.1 (`RTL` & Classical Arabic `K=28`, Medieval Hebrew `K=22`, Turkish `K=23`):**
  - **4.1A GWOT Nomenclator (`M <= 150`):** `16/16` (`100%`) positive recovery, `0/30` FP; **`0/36` primary Voynich escalations** (`NOT_SUPPORTED`). Currier B `Z_GW = +3.6..+7.4` appears identically across all 6 languages and both `LTR`/`RTL` directions.
  - **4.1B Character Solvers (`ModeA_mdl_v4_K` & `B3_v4_K`):** Space-preserving `ModeA_mdl_v4_K` achieved `4/4` positive recovery (`chAcc = 0.853–0.985`, `0/3` `S6` FP) and **`0/40` Voynich escalations (`NOT_SUPPORTED`)**. Space-destroying non-European `B3_v4_K` failed positive recovery (`0/3`, `chAcc = 0.107–0.166` at `N = 6,000`) while exposing the Semitic `cov3` slicing mirage (`S6` hits `cov3 = 0.282` Arabic, `0.343` Hebrew, `0.258` Turkish) → **`UNVERIFIED_POWER`**.
- **Track 4.2 (Within-Word Anagram / Sorted-Letter Cipher, 6 LMs):** `30/30` (`power = 1.00`, `bagAcc = 0.947–1.000`), `0/150` FP under dual `Z_hit4 + Z_bi` guard (unconstrained `anagram_glyph` inflates `S4`/`S6`/`Sloane` to `cov4 = 0.325–0.616`, `max Z_hit4 = +46.8`, while cross-word `Z_bi <= +4.30`); **`0/84` Voynich escalations** → **`NOT_SUPPORTED`** ([`sprint4_rtl_non_euro_and_anagram.png`](figures/sprint4_rtl_non_euro_and_anagram.png)).
- **Track 4.3A (2D Physical Vertical Eye-Skip on 67 Yale IIIF Scans):** **`0/8` primary tests** (`Z = -1.21..+1.57`, `q >= 0.581`) → **`NOT_SUPPORTED`**.

### Sprint 4.5 — `BODY`-Locked Lag Disentanglement, Period-2 Gate & Combinatorial Pareto Gap (`MIRAGE_08`)
- **Track 4.5A (`1D Lag 1..15` Edge-Lock & All 5 Hands + `H1 × RZ`):** Removing `10.1–30.1%` line-crossing pairs and locking `INIT`/`FINAL` edges collapsed Sprint 4's `CurA_H1` `L1` (`WL Z = +4.44 -> BODY Z = +0.90, q = 0.583`) and `H3_StarB` (`+2.79 -> +1.17, q = 0.583`) to null (line-edge artifacts). In contrast, **`H2_BioB` `BODY`-locked `Lag-2` survived decisively across BOTH transcriptions**:
  - `ZL3b-n`: `L2 = 3.80% [3.33, 4.28]` (`Z = +3.71`, `p < 1/1001`, `q = 0.0180`); `L1 - L2 = -0.94 pp [-1.51, -0.39]` (`Z = -3.20`, `q = 0.0180`).
  - `v101`: `L2 = 3.73%` (`Z = +4.14`, `p < 1/1001`, `q = 0.0120`); `L1 - L2 = -1.07 pp [-1.66, -0.48]` (`Z = -3.89`, `q = 0.0120`).
  - Absent in Currier B peers `H3_StarB` (`+0.06 pp`) and `H5_B` (`+0.57 pp`, wide small-`N` CI) → **`SCRIBE_SPECIFIC_MEMORY`**.
- **Track 4.5B (`k = 2..8` Periodicity & Conditional Alternating-2-Key Gate):** `Pos_Alt2_S2_Latin` continuous `k = 2` failed pooled decoding (`cov4 = 0.113, chAcc = 0.666, gate = False`) and recovered fluently upon Even/Odd demux (`chAcc = 0.977 / 0.985, gate = True`, `0/2` `S6` FP). Blind `CurrierB_full` demux (`ModeA_mdl_v4` & `B3_v4`, `ZL3b-n` & `v101`, Latin & It14, both `continuous` and `line_local` phases): **`0/32` escalations** → **`ALTERNATING_2KEY_NOT_SUPPORTED`** ([`sprint4_5_lag_edge_and_scribes.png`](figures/sprint4_5_lag_edge_and_scribes.png)).
- **Track 4.5C (Out-of-Sample `CurB` & `CurA` Combinatorial Equivalence Gauntlet, 5 Seeds `42..46`):**
  - **No tested zero-language generator reaches `4/4` (`0/10` generator-register pairs)** ([`sprint4_5_combinatorial_equivalence.png`](figures/sprint4_5_combinatorial_equivalence.png)):
    - **`M_SlotFSA_v4_comb` (`2/4` on `CurB`, `2/4` on `CurA`):** Solves `CurB` `S1` (`3.33%`) and all three `S4` lattice/persistence bounds (`MH-OR = 1.72`, `GCC = 0.968`, `deg = 8.22`), eliminating `S7`'s collapse, but loses **`~77%` of `CurB` macro-section modularity** (`dGW = +0.045` vs Voynich `+0.193`, `[MISS_UNDERSHOOT]`) and marginally overshoots `S2` (`+0.311` vs band upper `+0.303`).
    - **`S7_copy_mutate_visual` (`1/4` on `CurB`, `1/4` on `CurA`):** Hits `CurB` `S3 dGW = +0.152 [PASS]` only by using static buckets that fracture the 1-edit lattice (`GCC = 0.579`, `deg = 2.84`) and overshoot `S2 r_vis = +0.533` and `S4 MH-OR = 4.91`.
  - **Mechanistic Boundary (`QUANTITATIVE_RESIDUAL_GAP_REMAINS`):** Real `Currier B` sits outside both naive regimes — combining strong section-level modularity (`dGW = +0.193`, flat `Z_S = +1.19`) with an unbroken global 1-edit lattice (`GCC = 0.924`, `deg = 6.50`) and moderate cross-split persistence (`MH-OR = 2.05`).

---

## 3. Explicit Open Boundaries (`UNVERIFIED_POWER`)

Negative closures in this archive do **not** extend to the following untested or underpowered regimes:
1. **Rapidly Key-Switching, Polyalphabetic (`k > 2`), Aperiodic, or Running-Key Ciphers:** `Guard B` (`MIRAGE_02`) proves pooling 5 distinct keys collapses single-key `B2a` recovery from `0.998` to `0.023` (`power = 0.00`). Only static-key units and period-2 alternating ciphers (`k = 2`) have calibrated power.
2. **Non-European Space-Destroying Lattice Ciphers (`B3_v4_K`):** Failed positive-control recovery (`0/3`, `chAcc = 0.107–0.166` at `N = 6,000`) over Classical Arabic, Medieval Hebrew, and Turkish (`MIRAGE_06`).
3. **Large Nomenclator Codebooks (`M >> 150`):** GPU GWOT nomenclator calibration (`Tracks 3.1 & 4.1A`) covers only top `M <= 150` frequent word types (`1:1` and `2:1`).
4. **Alternative Non-`EVA` / Non-`v101` Glyph & Word Segmentations:** All cryptanalytic runs assume `ZL3b-n` or `v101` transcriptions and their word/line boundaries (except European space-destroying `B2b_v4`/`B3_v4`).
5. **Untested Languages & Multi-Regime Combinatorial Generators:** Natural languages outside the 6 tested LMs (Latin, 14c Italian, 1490 ENHG, Abbreviated Latin, Classical Arabic, Medieval Hebrew, Agglutinative Turkish) and multi-regime combinatorial sub-grammars capable of jointly closing the `S3 dGW` vs. `S4 GCC/MH-OR` Pareto gap remain open.

---

## 4. Artifact Index

### Locked Baseline Ledgers, Registries & Manifests
- [`claims/ledger.csv`](../claims/ledger.csv) — Locked E1–E4 claims ledger (`134` rows, 10-column schema).
- [`registry/state_hash.json`](../registry/state_hash.json) — SHA-256 provenance checkpoint for locked E1–E4 artifacts.
- [`registry/hypothesis_registry.json`](../registry/hypothesis_registry.json) — 21 prior hypothesis classes (`UNVERIFIED_POWER`).
- [`registry/regularities_baseline.json`](../registry/regularities_baseline.json) — Baseline structural regularities and open frontiers.
- [`corpus/manifest.json`](../corpus/manifest.json) — Corpus, control text, and Yale/e-codices IIIF scan provenance manifest.
- [`experiments/hunter_sprints/sprint4_showdown/logs/sources_manifest.json`](../experiments/hunter_sprints/sprint4_showdown/logs/sources_manifest.json) — URLs and SHA-256 hashes for re-fetching Sprint 4 Arabic, Hebrew, and Turkish corpora.

### Master Mirage Export & Isolated Hunter Sprint Ledgers
- [`experiments/hunter_sprints/sprint4_5_closure/logs/mirage_master_table.csv`](../experiments/hunter_sprints/sprint4_5_closure/logs/mirage_master_table.csv) & [`mirage_master_table.json`](../experiments/hunter_sprints/sprint4_5_closure/logs/mirage_master_table.json) — 8-row programmatic master mirage & closure table (including Guard #4 rounding audit).
- [`experiments/hunter_sprints/sprint3_nomenclator/logs/sprint3_metrics_ledger.csv`](../experiments/hunter_sprints/sprint3_nomenclator/logs/sprint3_metrics_ledger.csv) — Sprint 3 isolated ledger (`18` rows).
- [`experiments/hunter_sprints/sprint4_showdown/logs/sprint4_metrics_ledger.csv`](../experiments/hunter_sprints/sprint4_showdown/logs/sprint4_metrics_ledger.csv) — Sprint 4 isolated ledger (`36` rows).
- [`experiments/hunter_sprints/sprint4_5_closure/logs/sprint4_5_metrics_ledger.csv`](../experiments/hunter_sprints/sprint4_5_closure/logs/sprint4_5_metrics_ledger.csv) — Sprint 4.5 isolated ledger (`98` rows).

### Primary Quantitative JSON Caches & Logs
- E3–E4: [`step0_cache.json`](../experiments/e3_visual_iconographic/step0_cache.json), [`e4_1_cache.json`](../experiments/e4_cryptanalysis/e4_1_cache.json), [`e4_2_cache.json`](../experiments/e4_cryptanalysis/e4_2_cache.json), [`e4_3_cache.json`](../experiments/e4_cryptanalysis/e4_3_cache.json), [`e4_4_cache.json`](../experiments/e4_cryptanalysis/e4_4_cache.json).
- Sprint 1: [`probe_h1_gallows_key.json`](../experiments/hunter_sprints/sprint1/logs/probe_h1_gallows_key.json), [`probe_h2_fsa_bitslicing.json`](../experiments/hunter_sprints/sprint1/logs/probe_h2_fsa_bitslicing.json), [`bench_hw_accel.json`](../experiments/hunter_sprints/sprint1/logs/bench_hw_accel.json).
- Sprint 2: [`cal_sprint2_full.json`](../experiments/hunter_sprints/sprint2_fast_e5/logs/cal_sprint2_full.json), [`attack_voynich_sprint2.json`](../experiments/hunter_sprints/sprint2_fast_e5/logs/attack_voynich_sprint2.json).
- Sprint 3: [`track_3_0_modea_large.json`](../experiments/hunter_sprints/sprint3_nomenclator/logs/track_3_0_modea_large.json), [`track_3_1_gwot_nomenclator.json`](../experiments/hunter_sprints/sprint3_nomenclator/logs/track_3_1_gwot_nomenclator.json), [`track_3_2_scribal_errors.json`](../experiments/hunter_sprints/sprint3_nomenclator/logs/track_3_2_scribal_errors.json), [`track_3_3_margin_homophones.json`](../experiments/hunter_sprints/sprint3_nomenclator/logs/track_3_3_margin_homophones.json).
- Sprint 4: [`track_4_1_rtl_and_non_euro.json`](../experiments/hunter_sprints/sprint4_showdown/logs/track_4_1_rtl_and_non_euro.json), [`track_4_2_anagram_cipher.json`](../experiments/hunter_sprints/sprint4_showdown/logs/track_4_2_anagram_cipher.json), [`track_4_3_2d_eyeskip_and_s7.json`](../experiments/hunter_sprints/sprint4_showdown/logs/track_4_3_2d_eyeskip_and_s7.json).
- Sprint 4.5: [`track_4_5a_lag_disentangle.json`](../experiments/hunter_sprints/sprint4_5_closure/logs/track_4_5a_lag_disentangle.json), [`track_4_5b_periodic_gate.json`](../experiments/hunter_sprints/sprint4_5_closure/logs/track_4_5b_periodic_gate.json), [`track_4_5c_combinatorial_gauntlet.json`](../experiments/hunter_sprints/sprint4_5_closure/logs/track_4_5c_combinatorial_gauntlet.json).

### Headline `300 DPI` Figures (`docs/figures/`)
- [`figures/e4_4_voynich_decryption_audit.png`](figures/e4_4_voynich_decryption_audit.png)
- [`figures/sprint2_voynich_strike_audit.png`](figures/sprint2_voynich_strike_audit.png)
- [`figures/sprint3_gwot_nomenclator.png`](figures/sprint3_gwot_nomenclator.png)
- [`figures/sprint3_errors_and_margin_pairs.png`](figures/sprint3_errors_and_margin_pairs.png)
- [`figures/sprint4_rtl_non_euro_and_anagram.png`](figures/sprint4_rtl_non_euro_and_anagram.png)
- [`figures/sprint4_5_lag_edge_and_scribes.png`](figures/sprint4_5_lag_edge_and_scribes.png)
- [`figures/sprint4_5_combinatorial_equivalence.png`](figures/sprint4_5_combinatorial_equivalence.png)
