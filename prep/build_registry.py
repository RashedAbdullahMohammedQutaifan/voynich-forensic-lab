"""Parse docs/CYCLES_0_24_FORENSIC_BASELINE.md into calibrated registry JSON files.

All 21 prior KILLED hypothesis classes are downgraded to 'UNVERIFIED_POWER'
(NOT hard-banned) until Experiment E1 verifies solver detection power.
"""

from __future__ import annotations

import hashlib
import json
import re
from datetime import datetime, timezone
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
BASELINE_DOC = REPO_ROOT / "docs" / "CYCLES_0_24_FORENSIC_BASELINE.md"
HYPOTHESIS_REGISTRY_PATH = REPO_ROOT / "registry" / "hypothesis_registry.json"
REGULARITIES_REGISTRY_PATH = REPO_ROOT / "registry" / "regularities_baseline.json"

ENGLISH_CLASS_NAMES: dict[int, str] = {
    1: "1:1 Monoalphabetic Substitution / Medieval Latin Shorthand",
    2: "Homophonic / Verbose Many-to-One Substitution Cipher",
    3: "Random Cardan Grille (Independent Prefix/Suffix)",
    4: "Naibbe / SVD-Cluster / Sub-Word Substitution Tables",
    5: "Non-Latin Natural Languages (Arabic, Hebrew, Turkic, Czech, Occitan, Tibetan, Vietnamese, Korean, Sinitic Pinyin, MHG)",
    6: "Internal Word Alphagramming (Sorted Letters / Bag-of-Letters)",
    7: "Hierarchical Taxonomic Prefix-Tree",
    8: "Periodic Polyalphabetic Cipher",
    9: "Steganographic Shell-Stripping Streams",
    10: "Consonant/Vowel Half-Split & 3-Slot FSA",
    11: "Local Self-Citation Hoax (Torsten Timm)",
    12: "EVA Stroke Over-Segmentation (BPE) & Fake Word Spaces",
    13: "Proclitic-Fused Latin & Non-Prose Latin Genres",
    14: "Direct Visual Grounding of Illustrations & Color/Pool Labels",
    15: "Sequential Conditional Root-to-Root Syntax (Lag-1, Lag-2, Stopwords, Whole-Word)",
    16: "Grid / Stride & Columnar Transposition",
    17: "Within-Folio Paragraph & Interior-Line Semantic Coherence",
    18: "Context-Sensitive Root-Level Homophonic Cipher (H-Enc)",
    19: "Closed Slot-Table Grille & Blind Mechanical Tool",
    20: "Continuous Memory Drift, Bifolio Rare-Root Sharing & Page Fatigue",
    21: "Fixed Open Semantic Lexicon (Currier A & B, 5g KN 3-Way)",
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def parse_prior_classes(md_text: str) -> list[dict[str, object]]:
    """Extract all 21 numbered rows from Section 3 of CYCLES_0_24_FORENSIC_BASELINE.md."""
    section_match = re.search(
        r"##\s*3\.\s*المصفوفة الختامية.*?\n(.*?)\n---",
        md_text,
        flags=re.DOTALL,
    )
    if not section_match:
        raise ValueError("Could not locate Section 3 (21 prior classes table) in baseline document")

    table_block = section_match.group(1)
    entries: list[dict[str, object]] = []
    row_pattern = re.compile(r"^\|\s*(\d+)\s*\|\s*(.*?)\s*\|\s*(.*?)\s*\|\s*(.*?)\s*\|$")

    for line in table_block.splitlines():
        m = row_pattern.match(line.strip())
        if not m:
            continue
        num = int(m.group(1))
        name_ar = m.group(2).strip()
        cycles_raw = m.group(3).strip()
        evidence_raw = m.group(4).strip()
        cycles = [c.strip() for c in cycles_raw.split(",") if c.strip()]
        entries.append(
            {
                "class_id": f"H{num:02d}",
                "prior_number": num,
                "name_en": ENGLISH_CLASS_NAMES.get(num, f"Prior Class {num}"),
                "name_ar": name_ar,
                "original_cycles": cycles,
                "original_status_archived": "PRIOR_REJECTED_UNCALIBRATED",
                "calibrated_status": "UNVERIFIED_POWER",
                "hard_banned": False,
                "requires_e1_power_gate": True,
                "original_metrics_and_evidence": evidence_raw,
                "calibration_note": (
                    "Downgraded from prior uncalibrated rejection to UNVERIFIED_POWER pending "
                    "Gate E1 positive-control detection-power verification. Not hard-banned."
                ),
            }
        )

    if len(entries) != 21:
        raise ValueError(f"Expected 21 prior hypothesis classes in Section 3, found {len(entries)}")
    return entries


def build_regularities_baseline(source_sha256: str) -> dict[str, object]:
    """Build registry/regularities_baseline.json with replicated regularities & open frontiers."""
    return {
        "schema_version": "1.0",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "source_baseline_doc": "docs/CYCLES_0_24_FORENSIC_BASELINE.md",
        "source_baseline_sha256": source_sha256,
        "status_policy": (
            "All prior regularities are subject to dual-transcription verification (ZL3b-n + v101) "
            "and diplomatic medieval manuscript controls before promotion."
        ),
        "replicated_structural_regularities": [
            {
                "id": "REG_01_AE_RIGHT_CONTEXT",
                "name": "Right-Context Positional Allography (a <-> e)",
                "cycles_observed": ["7C", "8B", "18B", "20C", "22C"],
                "eva_baseline_metrics": {
                    "right_cosine_all": 0.0099,
                    "right_cosine_currier_a": 0.0077,
                    "right_cosine_currier_b": 0.0082,
                    "left_cosine_all": 0.4337,
                    "a_right_class_pct": 97.3,
                    "a_right_class_chars": ["i", "l", "r", "m", "n"],
                    "e_right_class_pct": 88.5,
                    "e_right_class_chars": ["d", "e", "y", "o", "k"],
                    "hapax_ae_cos_range": [0.028, 0.034],
                    "label_ae_cos_range": [0.016, 0.029],
                },
                "calibration_status": "REPLICATED_IN_EVA_PENDING_V101_AND_VISUAL_CV",
                "required_controls": ["v101_cross_check", "direct_pymupdf_glyph_cv"],
            },
            {
                "id": "REG_02_LINE_FINAL_M_CONSERVATION",
                "name": "Right-Margin Edge Law (-m Conservation & Shortening)",
                "cycles_observed": ["3", "4", "5", "20C"],
                "eva_baseline_metrics": {
                    "m_mid_pct_c5": 2.11,
                    "m_final_pct_c5": 15.57,
                    "m_delta_pp_c5": 13.47,
                    "compensatory_drop_sum_pp": -19.17,
                    "compensatory_rise_sum_pp": 19.56,
                    "bio_b_m_jump_pct": [0.04, 8.32],
                    "rec_b_m_jump_pct": [0.54, 24.77],
                    "bio_b_final_length_drop": [5.177, 4.469],
                    "rec_b_final_length_drop": [5.377, 4.904],
                },
                "calibration_status": "REPLICATED_IN_EVA_PENDING_V101_AND_DIPLOMATIC_CONTROL",
                "required_controls": ["v101_cross_check", "diplomatic_abbreviated_latin"],
            },
            {
                "id": "REG_03_U_SHAPE_EDGE_ENTROPY",
                "name": "U-Shaped Line-Edge Entropy Architecture",
                "cycles_observed": ["16A", "17A", "20B", "24A"],
                "eva_baseline_metrics": {
                    "init_root_entropy_bits": 6.438,
                    "body_root_entropy_bits": 5.724,
                    "final_root_entropy_bits": 6.524,
                    "init_topic_exmi_bits": 0.1288,
                    "body_topic_exmi_bits": 0.0707,
                },
                "calibration_status": "REPLICATED_IN_EVA_PENDING_V101_AND_DIPLOMATIC_CONTROL",
                "required_controls": ["v101_cross_check", "diplomatic_abbreviated_latin"],
            },
            {
                "id": "REG_04_ONE_EDIT_STAR_TOPOLOGY",
                "name": "1-Edit Star Graph & Mandelbrot Plateau",
                "cycles_observed": ["18B", "20A", "21A", "24A"],
                "eva_baseline_metrics": {
                    "giant_cc_pct_b_a": [89.8, 87.8],
                    "mean_degree_b_a": [6.83, 6.26],
                    "max_degree_b_a": [33, 38],
                    "clustering_b_a": [0.2885, 0.3004],
                    "assortativity_b_a": [0.339, 0.335],
                    "zm_beta_b_a": [16.78, 10.48],
                    "hapax_pct_b_a": [66.9, 67.1],
                },
                "calibration_status": "REPLICATED_IN_EVA_PENDING_E1_NAIBBE_AND_V101",
                "required_controls": ["e1_naibbe_control", "v101_cross_check"],
            },
            {
                "id": "REG_05_TEN_STATE_SLOT_FSA",
                "name": "10-State Slot Structure (Evaluate via Perplexity/MDL/Bits-per-Page Only)",
                "cycles_observed": ["21A", "22B"],
                "eva_baseline_metrics": {
                    "states": 10,
                    "active_arcs_bio_b": 37,
                    "arc_jaccard_a_vs_b": 0.8372,
                    "oos_bpc_rec_b": 2.173,
                    "oos_bpc_herb_b": 2.342,
                },
                "calibration_status": "PENDING_MDL_AND_BITS_PER_PAGE_CEILING",
                "required_controls": ["held_out_perplexity", "mdl_vs_5g_kn", "bits_per_page_ceiling"],
            },
            {
                "id": "REG_06_CODICOLOGICAL_SESSION_COUPLING",
                "name": "Same-Leaf (r -> v) & Quire ($Q) Affix Coupling + Scribe Monotonicity",
                "cycles_observed": ["14C", "19A", "20C"],
                "eva_baseline_metrics": {
                    "quire13_icc_folio": 0.3832,
                    "r_to_v_corr_q13": 0.645,
                    "scribe_ovr_pct": {"H1": 15.77, "H2": 12.52, "H3": 13.14},
                },
                "calibration_status": "PENDING_H4_H5_INCLUSION_AND_H3_AB_SPLIT",
                "required_controls": ["h1_to_h5_full_split", "h3_a_vs_h3_b"],
            },
        ],
        "open_frontiers": [
            {
                "id": "FRONTIER_01_E1_CALIBRATION",
                "gate": "E1",
                "name": "Positive-Control Power Calibration (5 Schemes x 10 Seeds)",
                "description": (
                    "Blind calibration of Right-Cos, -m/edge shift, U-shape entropy, 1-edit graph, "
                    "5g KN 3-way split, and solver recovery rate across 1:1 monoalphabetic, verbose "
                    "homophonic, Naibbe 2025, Cardan slot-table negative control, and diplomatic Latin."
                ),
                "status": "ACTIVE",
            },
            {
                "id": "FRONTIER_02_H3_WITHIN_SCRIBE_AB",
                "gate": "E2",
                "name": "Natural Within-Scribe Experiment: H3(Currier A) vs H3(Currier B)",
                "description": (
                    "Disentangle scribe-hand effects from Currier A/B dialect effects by testing "
                    "Scribe H3 writing both Currier A and Currier B folios."
                ),
                "status": "QUEUED_AFTER_E1",
            },
            {
                "id": "FRONTIER_03_V101_CROSS_CHECK",
                "gate": "E2",
                "name": "Non-EVA Dual-Transcription Cross-Check (v101 / Glen Claston)",
                "description": (
                    "Replicate a<->e right-context separation, line-final -m shift, U-shape entropy, "
                    "and 1-edit topology on non-EVA v101 to rule out EVA stroke-splitting artifacts."
                ),
                "status": "QUEUED_AFTER_E1",
            },
            {
                "id": "FRONTIER_04_BITS_PER_PAGE_CEILING",
                "gate": "E2",
                "name": "Residual Free-Choice Information Ceiling (Bits/Page after FSA)",
                "description": (
                    "Measure exact residual bits per folio/page after conditioning on the 10-state "
                    "slot FSA and 5g KN character model to bound possible hidden-message capacity."
                ),
                "status": "QUEUED_AFTER_E1",
            },
            {
                "id": "FRONTIER_05_LZ_ICONOGRAPHIC_AND_VISUAL_CV",
                "gate": "E3",
                "name": "@Lz/@Ln/@Lt Visual-Label Signals & Direct PyMuPDF Stroke CV",
                "description": (
                    "Re-open @Lz zodiac label transitions (ot->ok, a->e) with exact folio-level "
                    "permutations and held-out pages, plus direct PyMuPDF raster CV on scan pages 101-209."
                ),
                "status": "QUEUED_AFTER_E2",
            },
        ],
    }


def build_all_registries(
    baseline_doc: Path = BASELINE_DOC,
    hypothesis_out: Path = HYPOTHESIS_REGISTRY_PATH,
    regularities_out: Path = REGULARITIES_REGISTRY_PATH,
) -> tuple[dict[str, object], dict[str, object]]:
    """Parse baseline doc and write both registry JSON artifacts."""
    md_text = baseline_doc.read_text(encoding="utf-8")
    source_sha = sha256_file(baseline_doc)
    classes = parse_prior_classes(md_text)

    hypothesis_registry: dict[str, object] = {
        "schema_version": "1.0",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "source_baseline_doc": "docs/CYCLES_0_24_FORENSIC_BASELINE.md",
        "source_baseline_sha256": source_sha,
        "total_classes": len(classes),
        "global_policy": (
            "All 21 prior hypothesis classes are set to UNVERIFIED_POWER until Gate E1 "
            "verifies diagnostic detection power on positive controls. None are hard-banned."
        ),
        "classes": classes,
    }
    regularities_registry = build_regularities_baseline(source_sha)

    hypothesis_out.parent.mkdir(parents=True, exist_ok=True)
    hypothesis_out.write_text(
        json.dumps(hypothesis_registry, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    regularities_out.write_text(
        json.dumps(regularities_registry, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return hypothesis_registry, regularities_registry


if __name__ == "__main__":
    h_reg, r_reg = build_all_registries()
    print(
        f"Wrote {HYPOTHESIS_REGISTRY_PATH} ({h_reg['total_classes']} classes, all UNVERIFIED_POWER) "
        f"and {REGULARITIES_REGISTRY_PATH} ({len(r_reg['replicated_structural_regularities'])} regularities, "
        f"{len(r_reg['open_frontiers'])} open frontiers)."
    )
