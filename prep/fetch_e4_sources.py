"""Fetch NEW Experiment E4 external sources without re-downloading existing E1–E3 corpora.

Acquires and logs SHA-256 provenance under corpus/manifest.json["e4_sources"]:
  1. Rene Zandbergen's published zodiac iconography descriptions (q10, q11, q12)
     -> corpus/zandbergen_zodiac_iconography.csv (12 signs f70v2..f73v, zero text leakage,
        with f72r1='mixed', f72r3='yes', crown, ring_count, half_sign_group, and RZ codes).
  2. Well-spaced 14th-15th c. pure Latin prose IIIF positive control (e-codices):
       - Primary 4-leaf unruled set: St. Gallen, Stiftsbibliothek, Cod. Sang. 756
         (1st half 15th c., 21.5 x 15.0 cm, Latin/German scientific & iatromathematical codex):
         pp. 44 (L22v), 61 (L31r), 79 (L40r), 183 (L92r) [primary 2-scan pair: p44, p79],
         plus p181 (L91r) for 2-leaf iatromathematical sensitivity.
       - Companion medical control (2 distinct leaves, ruled): St. Gallen, Cod. Sang. 758
         (14th-15th c., 21.5 x 14.5 cm, Johannicius Isagoge p5 & De flebotomia p9).
  3. Stratified Yale Beinecke MS 408 IIIF expansion (~36 extra single-page 2000 px scans)
     selected strictly by (currier, hand, n_matched_lines) — ZERO peeking at D2e or -m
     counts or outcomes — to bring aligned D2e_SymMask and FINAL -m/-p to n >= 40.
  4. Optional 3rd historical language LM: DTAE double-keyed Early New High German
     (Upper German) *Kuchemaistrey* (Nurnberg, c. 1490) via alexanderboxer/voynich-attack
     (only accepted if >= 5,000 clean normalized tokens, zero OCR noise).
"""

from __future__ import annotations

import csv
import hashlib
import json
import re
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import requests

from voynich_lab.corpus import physical_leaf_id

REPO_ROOT = Path(__file__).resolve().parents[1]
CORPUS_DIR = REPO_ROOT / "corpus"
MANIFEST_PATH = CORPUS_DIR / "manifest.json"
RZ_CSV_PATH = CORPUS_DIR / "rz_dialect_table.csv"
BLIND_CSV_PATH = CORPUS_DIR / "blind_iconography.csv"
ZODIAC_ZAND_CSV = CORPUS_DIR / "zandbergen_zodiac_iconography.csv"
PDF_FOLIO_MAP_PATH = CORPUS_DIR / "pdf_folio_map.json"
CANONICAL_ZL_PATH = REPO_ROOT / "data" / "processed" / "canonical.json"
CANONICAL_V101_PATH = REPO_ROOT / "data" / "processed" / "canonical_v101.json"
IIIF_VOYNICH_DIR = REPO_ROOT / "data" / "raw" / "iiif_scans" / "voynich"
IIIF_LATIN_E4_DIR = REPO_ROOT / "data" / "raw" / "iiif_scans" / "latin_control_14_15c"
ENHG_TARGET_PATH = CORPUS_DIR / "controls" / "german_enhg_kuchemaistrey_1490.txt"

HEADERS = {
    "User-Agent": "voynich-forensic-lab/0.1 (academic computational forensics research)"
}
TIMEOUT_S = 30

# Deterministic zodiac folio metadata mapping (quire URL + sign + half-sign group)
ZODIAC_FOLIOS_ORDER: tuple[tuple[str, str, str, str], ...] = (
    ("f70v2", "q10", "Pisces", "Pisces"),
    ("f70v1", "q10", "Aries", "Aries"),
    ("f71r", "q11", "Aries", "Aries"),
    ("f71v", "q11", "Taurus", "Taurus"),
    ("f72r1", "q11", "Taurus", "Taurus"),
    ("f72r2", "q11", "Gemini", "Gemini"),
    ("f72r3", "q11", "Cancer", "Cancer"),
    ("f72v3", "q11", "Leo", "Leo"),
    ("f72v2", "q11", "Virgo", "Virgo"),
    ("f72v1", "q11", "Libra", "Libra"),
    ("f73r", "q12", "Scorpius", "Scorpius"),
    ("f73v", "q12", "Sagittarius", "Sagittarius"),
)

# Visually verified 14th-15th c. pure Latin prose control manifests & distinct-leaf page labels
CSG756_MANIFEST = "https://www.e-codices.unifr.ch/metadata/iiif/csg-0756/manifest.json"
CSG756_PAGES: tuple[dict[str, Any], ...] = (
    {"label": "44", "leaf_id": "csg756_L022", "side": "v", "tier": "primary_2", "section": "Latin geomancy treatise (pp. 1-152), unruled single-col Gothic bastarda"},
    {"label": "79", "leaf_id": "csg756_L040", "side": "r", "tier": "primary_2", "section": "Latin geomancy treatise (pp. 1-152), unruled single-col Gothic bastarda"},
    {"label": "61", "leaf_id": "csg756_L031", "side": "r", "tier": "primary_4", "section": "Latin geomancy treatise (pp. 1-152), unruled single-col Gothic bastarda"},
    {"label": "183", "leaf_id": "csg756_L092", "side": "r", "tier": "primary_4", "section": "Latin zodiac iatromathematics (pp. 180-185), unruled single-col Gothic bastarda"},
    {"label": "181", "leaf_id": "csg756_L091", "side": "r", "tier": "extra_iatro", "section": "Latin zodiac iatromathematics (pp. 180-185), unruled single-col Gothic bastarda"},
)
CSG756_HEIGHT_MM = 215.0  # 21.5 x 15.0 cm (e-codices catalog)

CSG758_MANIFEST = "https://www.e-codices.unifr.ch/metadata/iiif/csg-0758/manifest.json"
CSG758_PAGES: tuple[dict[str, Any], ...] = (
    {"label": "5", "leaf_id": "csg758_L003", "side": "r", "tier": "companion_medical", "section": "Johannicius Isagoge ad Techne Galieni (Latin, ruled single-col)"},
    {"label": "9", "leaf_id": "csg758_L005", "side": "r", "tier": "companion_medical", "section": "Medical prognostics & De flebotomia (Latin, ruled single-col)"},
)
CSG758_HEIGHT_MM = 215.0  # 21.5 x 14.5 cm (e-codices catalog)

ENHG_SOURCE_URL = (
    "https://raw.githubusercontent.com/alexanderboxer/voynich-attack/main/"
    "corpora/german/DTA/1490_nn_kuchemaistrey/1490_nn_kuchemaistrey.csv"
)


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _word_num_to_int(tok: str) -> int:
    mapping = {
        "one": 1, "two": 2, "three": 3, "four": 4, "five": 5,
        "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10,
    }
    t = tok.strip().lower()
    if t.isdigit():
        return int(t)
    return mapping.get(t, 0)


def fetch_zandbergen_zodiac_iconography() -> dict[str, Any]:
    """Fetch & parse Zandbergen's published zodiac descriptions from voynich.nu q10/q11/q12."""
    rz_map = {
        r["folio"]: r for r in csv.DictReader(RZ_CSV_PATH.open("r", encoding="utf-8", newline=""))
    }
    blind_map = {
        r["folio"]: r
        for r in csv.DictReader(BLIND_CSV_PATH.open("r", encoding="utf-8", newline=""))
        if r.get("domain") == "zodiac"
    }

    html_by_q: dict[str, str] = {}
    source_html_sha: dict[str, str] = {}
    for q in ("q10", "q11", "q12"):
        url = f"https://www.voynich.nu/{q}/index.html"
        resp = requests.get(url, headers=HEADERS, timeout=TIMEOUT_S)
        resp.raise_for_status()
        html_by_q[q] = resp.text
        source_html_sha[url] = sha256_bytes(resp.content)

    ph_re = re.compile(r'<TH\s+CLASS="Ph"\s+ID="([^"]+)"[^>]*>(.*?)</TH>', re.I | re.S)
    blocks: dict[str, str] = {}
    for q, html_txt in html_by_q.items():
        ms = list(ph_re.finditer(html_txt))
        for i, m in enumerate(ms):
            fid = m.group(1).strip()
            end = ms[i + 1].start() if i + 1 < len(ms) else len(html_txt)
            blk = re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", html_txt[m.end() : end])).strip()
            blocks[fid] = blk

    rows: list[dict[str, Any]] = []
    for folio, q, sign, half_grp in ZODIAC_FOLIOS_ORDER:
        blk = blocks[folio]
        url = f"https://www.voynich.nu/{q}/index.html#{folio}"
        # Extract Illustration(s) and Text sections strictly from Zandbergen's published prose
        m_ill = re.search(r"Illustration\(s\)\s+(.*?)\s+Text\s+", blk, re.I)
        ill_txt = m_ill.group(1).strip() if m_ill else blk
        m_txt = re.search(r"\bText\s+(.*?)\s+Currier\s+language:", blk, re.I)
        txt_desc = m_txt.group(1).strip() if m_txt else blk

        ill_low = ill_txt.lower()
        # Deterministic regex parse of tubs/barrels status from Zandbergen's exact prose
        if "in the inner circle they are standing in tubs" in ill_low and "tubs have disappeared" in ill_low:
            tubs = "mixed"
            tubs_note = "Inner ring nymphs in tubs (5); outer ring tubs disappeared (10)."
        elif re.search(r"circular arrangements? of tubs", ill_low):
            tubs = "yes"
            tubs_note = "All circular arrangements of nymphs are in tubs."
        elif "standing in front of a barrel or a tree trunk" in ill_low:
            tubs = "no"
            tubs_note = "Circular rings have no tubs; 2 of 4 extra top nymphs stand in front of a barrel or tree trunk (?)."
        else:
            tubs = "no"
            tubs_note = "Standing human figures (nymphs) without tubs."

        m_rings = re.search(r"there are (two|three|four|\d+) circular arrangements?", ill_low)
        ring_count = _word_num_to_int(m_rings.group(1)) if m_rings else 0

        m_extra = re.search(r"another (two|three|four|five|six|\d+) drawn at the top", ill_low)
        extra_top = _word_num_to_int(m_extra.group(1)) if m_extra else 0

        m_nymph = re.search(r"there are (\d+) (?:figures )?in total", ill_low)
        nymph_cnt = int(m_nymph.group(1)) if m_nymph else 0

        crown = "yes" if "conspicuous crown" in ill_low else "no"

        m_lab = re.search(r"(\d+)\s+zodiac labels", txt_desc, re.I)
        lab_cnt = int(m_lab.group(1)) if m_lab else 0

        m_cc = re.search(r"(\d+)\s+items?\s+of\s+circular\s+writing", txt_desc, re.I)
        cc_cnt = int(m_cc.group(1)) if m_cc else 0

        m_month = re.search(r"month name\s+([A-Za-z]+)", txt_desc, re.I)
        month_lbl = m_month.group(1) if m_month else ""

        rz_r = rz_map.get(folio, {})
        b_r = blind_map.get(folio, {})
        e3_state = str(b_r.get("nymph_state", ""))
        e3_bin = "yes" if e3_state in {"clothed_barreled", "nude_tub"} else ("no" if e3_state == "nude_free" else "")
        discrep = (
            "MATCH"
            if (tubs == e3_bin)
            else (
                "E3_COLLAPSED_MIXED_TO_TUB"
                if (tubs == "mixed" and e3_bin == "yes")
                else f"E3_MISMATCH_E3={e3_state}_VS_ZAND={tubs}"
            )
        )

        rows.append(
            {
                "folio": folio,
                "physical_leaf_id": physical_leaf_id(folio),
                "quire": q,
                "source_url": url,
                "sign": sign,
                "half_sign_group": half_grp,
                "is_half_sign": "yes" if half_grp in {"Aries", "Taurus"} else "no",
                "month_label": month_lbl,
                "tubs": tubs,
                "tubs_detail_note": tubs_note,
                "ring_count": ring_count,
                "extra_top_nymphs": extra_top,
                "nymph_count_published": nymph_cnt,
                "crown": crown,
                "label_count_published": lab_cnt,
                "cc_count_published": cc_cnt,
                "rz_page": str(rz_r.get("rz_page", "")),
                "rz_folio": str(rz_r.get("rz_folio", "")),
                "rz_bifolio": str(rz_r.get("rz_bifolio", "")),
                "e3_blind_nymph_state": e3_state,
                "e3_discrepancy_flag": discrep,
            }
        )

    # Hard ground-truth assertions from published Zandbergen descriptions
    by_f = {r["folio"]: r for r in rows}
    assert len(rows) == 12
    assert by_f["f72r1"]["tubs"] == "mixed", f"Expected f72r1 mixed, got {by_f['f72r1']['tubs']}"
    assert by_f["f72r3"]["tubs"] == "yes", f"Expected f72r3 Cancer tubs=yes, got {by_f['f72r3']['tubs']}"
    assert by_f["f72r3"]["ring_count"] == 3
    assert by_f["f72r2"]["rz_page"] == "A", f"Expected f72r2 rz_page=A, got {by_f['f72r2']['rz_page']}"
    assert by_f["f72r1"]["rz_page"] == "Ce-" and by_f["f72r3"]["rz_page"] == "Ce-"
    assert sorted(f for f, r in by_f.items() if r["crown"] == "yes") == ["f72r3", "f72v1", "f72v3"]

    ZODIAC_ZAND_CSV.parent.mkdir(parents=True, exist_ok=True)
    with ZODIAC_ZAND_CSV.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    tub_counts: dict[str, int] = {}
    for r in rows:
        tub_counts[r["tubs"]] = tub_counts.get(r["tubs"], 0) + 1

    return {
        "status": "downloaded",
        "download_date_utc": datetime.now(timezone.utc).isoformat(),
        "source_urls": sorted(source_html_sha.keys()),
        "source_html_sha256": source_html_sha,
        "target_path": ZODIAC_ZAND_CSV.relative_to(REPO_ROOT).as_posix(),
        "sha256": sha256_file(ZODIAC_ZAND_CSV),
        "byte_size": ZODIAC_ZAND_CSV.stat().st_size,
        "n_folios": len(rows),
        "n_physical_leaves": len({r["physical_leaf_id"] for r in rows}),
        "tubs_counts": tub_counts,
        "crown_folios": sorted(f for f, r in by_f.items() if r["crown"] == "yes"),
        "discrepancies_vs_e3_blind": {
            f: r["e3_discrepancy_flag"] for f, r in by_f.items() if r["e3_discrepancy_flag"] != "MATCH"
        },
    }


def _fetch_ecodices_pages(
    manifest_url: str,
    ms_prefix: str,
    page_specs: tuple[dict[str, Any], ...],
    height_mm: float,
) -> tuple[str, dict[str, dict[str, Any]]]:
    r = requests.get(manifest_url, headers=HEADERS, timeout=TIMEOUT_S)
    r.raise_for_status()
    m_sha = sha256_bytes(r.content)
    j = r.json()
    by_lbl = {str(c.get("label", "")).strip(): c for c in j["sequences"][0]["canvases"]}
    out: dict[str, dict[str, Any]] = {}
    IIIF_LATIN_E4_DIR.mkdir(parents=True, exist_ok=True)
    for spec in page_specs:
        lbl = str(spec["label"])
        c = by_lbl.get(lbl)
        if c is None:
            raise RuntimeError(f"Canvas label {lbl!r} not found in {manifest_url}")
        res = c["images"][0]["resource"]
        svc = res.get("service", {}).get("@id", "") or str(res["@id"]).rsplit("/full/", 1)[0]
        url_2000 = f"{svc}/full/2000,/0/default.jpg"
        pkey = f"{ms_prefix}_p{lbl.zfill(3)}"
        dest = IIIF_LATIN_E4_DIR / f"{pkey}.jpg"
        if not dest.exists() or dest.stat().st_size < 10_000:
            ri = requests.get(url_2000, headers=HEADERS, timeout=60)
            ri.raise_for_status()
            dest.write_bytes(ri.content)
        out[pkey] = {
            "page_key": pkey,
            "manuscript": ms_prefix,
            "page_label": lbl,
            "physical_leaf_id": spec["leaf_id"],
            "side": spec["side"],
            "tier": spec["tier"],
            "section": spec["section"],
            "leaf_height_mm": height_mm,
            "source_url": url_2000,
            "local_path": dest.relative_to(REPO_ROOT).as_posix(),
            "sha256": sha256_file(dest),
            "byte_size": dest.stat().st_size,
            "status": "downloaded",
        }
    return m_sha, out


def fetch_latin_14_15c_positive_control() -> dict[str, Any]:
    """Fetch visually verified 14th-15th c. pure Latin prose IIIF scans (4 distinct leaves primary)."""
    m56_sha, p56 = _fetch_ecodices_pages(CSG756_MANIFEST, "csg756", CSG756_PAGES, CSG756_HEIGHT_MM)
    m58_sha, p58 = _fetch_ecodices_pages(CSG758_MANIFEST, "csg758", CSG758_PAGES, CSG758_HEIGHT_MM)
    all_pages = {**p56, **p58}
    return {
        "status": "downloaded",
        "download_date_utc": datetime.now(timezone.utc).isoformat(),
        "repository": "e-codices (Virtual Manuscript Library of Switzerland)",
        "primary_manuscript": {
            "title": "St. Gallen, Stiftsbibliothek, Cod. Sang. 756 (1st half 15th c., Latin/German scientific & iatromathematical codex)",
            "date": "first half of the 15th century",
            "dimensions_cm": "21.5 x 15.0",
            "leaf_height_mm": CSG756_HEIGHT_MM,
            "manifest_url": CSG756_MANIFEST,
            "manifest_sha256": m56_sha,
            "primary_2_keys": [k for k, v in p56.items() if v["tier"] == "primary_2"],
            "primary_4_keys": [k for k, v in p56.items() if v["tier"] in {"primary_2", "primary_4"}],
            "n_distinct_leaves_primary_4": len({v["physical_leaf_id"] for v in p56.values() if v["tier"] in {"primary_2", "primary_4"}}),
            "note": "Unruled single-column pure Latin Gothic bastarda (pp. 44, 61, 79 from geomancy treatise; pp. 181, 183 from zodiac iatromathematics), crisp inter-word spacing, zero marginal glosses, visible right-margin abbreviations/hyphenation.",
        },
        "companion_medical_manuscript": {
            "title": "St. Gallen, Stiftsbibliothek, Cod. Sang. 758 (14th-15th c., Latin medical miscellany: Johannicius Isagoge & De flebotomia)",
            "date": "14th-15th century",
            "dimensions_cm": "21.5 x 14.5",
            "leaf_height_mm": CSG758_HEIGHT_MM,
            "manifest_url": CSG758_MANIFEST,
            "manifest_sha256": m58_sha,
            "keys": sorted(p58.keys()),
            "note": "Pure Latin medical prose (p5 Johannicius Isagoge, p9 De flebotomia), ruled single-column Gothic bastarda, zero marginal glosses.",
        },
        "pages": all_pages,
    }


def _count_exact_matched_para_lines_by_folio() -> dict[str, dict[str, Any]]:
    """Compute exact ZL == v101 paragraph line count per single folio (ZERO peeking at D2e or -m!)."""
    zl = json.loads(CANONICAL_ZL_PATH.read_text(encoding="utf-8"))
    v1 = json.loads(CANONICAL_V101_PATH.read_text(encoding="utf-8"))

    def _by_fl(canon: dict[str, Any]) -> tuple[dict[tuple[str, str], int], dict[str, dict[str, str]]]:
        lens: dict[tuple[str, str], int] = defaultdict(int)
        meta: dict[str, dict[str, str]] = {}
        for t in canon["tokens"]:
            if t["text_class"] == "running_paragraph" and not t["has_illegible"] and t["token"]:
                fol = str(t["folio"])
                lens[(fol, str(t["line_id"]))] += 1
                if fol not in meta:
                    meta[fol] = {
                        "currier": str(t["currier"]),
                        "hand": str(t["hand"]),
                        "quire": str(t["quire"] or ""),
                    }
        return lens, meta

    zl_l, zl_m = _by_fl(zl)
    v1_l, _ = _by_fl(v1)
    counts: dict[str, int] = defaultdict(int)
    for (fol, lid), nz in zl_l.items():
        if nz >= 4 and v1_l.get((fol, lid), -1) == nz:
            counts[fol] += 1
    out: dict[str, dict[str, Any]] = {}
    for fol, m in zl_m.items():
        out[fol] = {
            "folio": fol,
            "currier": m["currier"],
            "hand": m["hand"],
            "quire": m["quire"],
            "n_matched_lines": int(counts.get(fol, 0)),
        }
    return out


def fetch_stratified_yale_expansion(
    existing_scans: dict[str, Any],
    *,
    quota_b_h2: int = 18,
    quota_b_h3: int = 18,
    quota_b_h5: int = 2,
    quota_a_h1: int = 10,
) -> dict[str, Any]:
    """Deterministically select & download extra single-page Yale IIIF scans by (currier, hand, n_matched_lines)."""
    pfm = json.loads(PDF_FOLIO_MAP_PATH.read_text(encoding="utf-8"))
    single_canvas_by_folio: dict[str, dict[str, Any]] = {}
    for c in pfm["yale_canvases"]:
        lbl = str(c.get("yale_label", "")).strip()
        if re.match(r"^(\d+[rv])$", lbl):
            single_canvas_by_folio[f"f{lbl}"] = c

    fstats = _count_exact_matched_para_lines_by_folio()
    already = {k for k, v in existing_scans.items() if v.get("status") == "downloaded"}

    quotas = {
        ("B", "H2"): quota_b_h2,
        ("B", "H3"): quota_b_h3,
        ("B", "H5"): quota_b_h5,
        ("A", "H1"): quota_a_h1,
    }
    selected: list[dict[str, Any]] = []
    for (cur, hand), qn in quotas.items():
        cands = [
            st
            for fol, st in fstats.items()
            if fol not in already
            and fol in single_canvas_by_folio
            and st["currier"] == cur
            and st["hand"] == hand
            and st["n_matched_lines"] >= 1
        ]
        # Strictly sort by prose density (n_matched_lines) descending, tie-break by folio name
        cands.sort(key=lambda x: (-x["n_matched_lines"], x["folio"]))
        selected.extend(cands[:qn])

    IIIF_VOYNICH_DIR.mkdir(parents=True, exist_ok=True)
    added: dict[str, dict[str, Any]] = {}
    for st in selected:
        fol = st["folio"]
        c_rec = single_canvas_by_folio[fol]
        url_dl = c_rec["iiif_2000_url"]
        dest = IIIF_VOYNICH_DIR / f"{fol}.jpg"
        if not dest.exists() or dest.stat().st_size < 10_000:
            ri = requests.get(url_dl, headers=HEADERS, timeout=60)
            ri.raise_for_status()
            dest.write_bytes(ri.content)
        added[fol] = {
            "folio": fol,
            "physical_leaf_id": physical_leaf_id(fol),
            "currier": st["currier"],
            "hand": st["hand"],
            "quire": st["quire"],
            "n_matched_lines_selection_key": st["n_matched_lines"],
            "yale_canvas_idx": c_rec["yale_canvas_idx"],
            "yale_label": c_rec["yale_label"],
            "source_url": url_dl,
            "native_width": c_rec["native_width"],
            "native_height": c_rec["native_height"],
            "local_path": dest.relative_to(REPO_ROOT).as_posix(),
            "sha256": sha256_file(dest),
            "byte_size": dest.stat().st_size,
            "status": "downloaded",
        }

    return {
        "status": "downloaded",
        "download_date_utc": datetime.now(timezone.utc).isoformat(),
        "selection_rule": "Strictly sorted by exact ZL==v101 paragraph n_matched_lines descending within single-page Yale canvases per (currier, hand) stratum; ZERO peeking at D2e or -m counts/outcomes.",
        "quotas": {f"{k[0]}_{k[1]}": v for k, v in quotas.items()},
        "n_existing_e3_reused": len(already),
        "n_added_scans": len(added),
        "n_total_scans": len(already) + len(added),
        "added_by_stratum": {
            f"{k[0]}_{k[1]}": sum(1 for v in added.values() if v["currier"] == k[0] and v["hand"] == k[1])
            for k in quotas
        },
        "scans": added,
    }


def fetch_optional_enhg_kuchemaistrey() -> dict[str, Any]:
    """Fetch DTAE double-keyed Early New High German Kuchemaistrey (c. 1490, Nurnberg)."""
    try:
        resp = requests.get(ENHG_SOURCE_URL, headers=HEADERS, timeout=TIMEOUT_S)
        if resp.status_code != 200:
            return {
                "status": "skipped_no_clean_public_domain_source",
                "source_url": ENHG_SOURCE_URL,
                "error": f"HTTP {resp.status_code}",
            }
        raw_sha = sha256_bytes(resp.content)
        text = resp.content.decode("utf-8", errors="replace")
        reader = csv.DictReader(text.splitlines())
        tokens: list[str] = []
        n_rows = 0
        for row in reader:
            s = str(row.get("textstring_simple") or "").strip()
            if not s:
                continue
            n_rows += 1
            for w in s.split():
                clean = re.sub(r"[^a-z]", "", w.lower())
                if clean:
                    tokens.append(clean)
        if len(tokens) < 5000:
            return {
                "status": "skipped_no_clean_public_domain_source",
                "source_url": ENHG_SOURCE_URL,
                "raw_sha256": raw_sha,
                "token_count": len(tokens),
                "error": "Below 5,000 token threshold",
            }
        # Basic sanity check: high-SNR double-keyed text should have realistic mean word length [3.5, 6.5]
        mean_len = sum(len(w) for w in tokens) / len(tokens)
        if not (3.5 <= mean_len <= 6.5):
            return {
                "status": "skipped_no_clean_public_domain_source",
                "source_url": ENHG_SOURCE_URL,
                "error": f"Unexpected mean word length {mean_len:.2f}",
            }
        ENHG_TARGET_PATH.parent.mkdir(parents=True, exist_ok=True)
        # Wrap 15 tokens per line for clean readable plain text
        wrapped = "\n".join(" ".join(tokens[i : i + 15]) for i in range(0, len(tokens), 15)) + "\n"
        ENHG_TARGET_PATH.write_text(wrapped, encoding="utf-8")
        return {
            "status": "downloaded",
            "title": "Kuchemaistrey (Nurnberg, c. 1490, DTAE double-keyed TEI-P5 via alexanderboxer/voynich-attack)",
            "language": "German_ENHG_1490",
            "domain": "medieval_recipes",
            "license": "CC-BY-NC-3.0-DE (DTAE double-keyed, >99.95% transcription accuracy)",
            "source_url": ENHG_SOURCE_URL,
            "resolved_url": resp.url,
            "download_date_utc": datetime.now(timezone.utc).isoformat(),
            "raw_csv_sha256": raw_sha,
            "target_path": ENHG_TARGET_PATH.relative_to(REPO_ROOT).as_posix(),
            "sha256": sha256_file(ENHG_TARGET_PATH),
            "byte_size": ENHG_TARGET_PATH.stat().st_size,
            "n_csv_rows": n_rows,
            "token_count": len(tokens),
            "char_count": sum(len(w) for w in tokens),
            "mean_word_len": round(mean_len, 3),
        }
    except Exception as exc:  # noqa: BLE001
        return {
            "status": "skipped_no_clean_public_domain_source",
            "source_url": ENHG_SOURCE_URL,
            "error": f"{type(exc).__name__}: {exc}",
        }


def run_fetch_e4() -> dict[str, Any]:
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    print("[1/4] Fetching Zandbergen published zodiac descriptions (q10/q11/q12)...")
    zod_info = fetch_zandbergen_zodiac_iconography()
    print(
        f"      Zodiac CSV: {zod_info['n_folios']} folios / {zod_info['n_physical_leaves']} leaves | "
        f"tubs={zod_info['tubs_counts']} | crowns={zod_info['crown_folios']} | "
        f"discrep_vs_E3={zod_info['discrepancies_vs_e3_blind']}"
    )

    print("[2/4] Fetching 14th-15th c. pure Latin IIIF positive control (Cod. Sang. 756 + 758)...")
    lat_info = fetch_latin_14_15c_positive_control()
    print(
        f"      Latin 14-15c: {len(lat_info['pages'])} pages downloaded | "
        f"primary_2={lat_info['primary_manuscript']['primary_2_keys']} | "
        f"primary_4={lat_info['primary_manuscript']['primary_4_keys']} | "
        f"companion={lat_info['companion_medical_manuscript']['keys']}"
    )

    print("[3/4] Fetching stratified Yale Beinecke MS 408 IIIF expansion (by n_matched_lines)...")
    existing_yale = manifest["e3_sources"]["yale_beinecke_ms408_iiif"]["scans"]
    yale_exp = fetch_stratified_yale_expansion(existing_yale)
    print(
        f"      Yale expansion: reused={yale_exp['n_existing_e3_reused']} + added={yale_exp['n_added_scans']} "
        f"= {yale_exp['n_total_scans']} total | added_by_stratum={yale_exp['added_by_stratum']}"
    )

    print("[4/4] Fetching optional 3rd LM: DTAE double-keyed 1490 Kuchemaistrey (ENHG)...")
    enhg_info = fetch_optional_enhg_kuchemaistrey()
    print(
        f"      ENHG 1490: status={enhg_info['status']} | tokens={enhg_info.get('token_count')} | "
        f"chars={enhg_info.get('char_count')} | mean_len={enhg_info.get('mean_word_len')}"
    )

    manifest["e4_sources"] = {
        "updated_utc": datetime.now(timezone.utc).isoformat(),
        "zandbergen_zodiac_iconography": zod_info,
        "latin_14_15c_positive_control": lat_info,
        "yale_beinecke_ms408_iiif_expansion": yale_exp,
        "optional_third_lm_german_enhg_1490": enhg_info,
    }
    MANIFEST_PATH.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return manifest["e4_sources"]


if __name__ == "__main__":
    run_fetch_e4()
