"""Fetch NEW Experiment E3 external sources without re-downloading existing E1/E2 corpora.

Acquires and logs SHA-256 provenance into corpus/manifest.json:
  1. Rene Zandbergen's published RZ language/dialect table (page / folio / bifolio)
     from voynich.nu/q01..q20/index.html + extra/rz_lang.html -> corpus/rz_dialect_table.csv
  2. Sloane MS 3188 (John Dee's Enochian glossolalia) negative control
     from github.com/alexanderboxer/voynich-attack -> corpus/controls/sloane_ms3188_enochian.csv
  3. Yale Beinecke MS 408 IIIF manifest + local PDF 209-page mapping -> corpus/pdf_folio_map.json
     and balanced Currier A + Currier B high-res scans -> data/raw/iiif_scans/voynich/
  4. Medieval Latin manuscript positive control (St. Gallen, Cod. Sang. 751 via e-codices IIIF)
     -> data/raw/iiif_scans/latin_control/
"""

from __future__ import annotations

import csv
import hashlib
import json
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pymupdf
import requests

from voynich_lab.corpus import physical_folio_stem, physical_leaf_id

REPO_ROOT = Path(__file__).resolve().parents[1]
CORPUS_DIR = REPO_ROOT / "corpus"
MANIFEST_PATH = CORPUS_DIR / "manifest.json"
RZ_CSV_PATH = CORPUS_DIR / "rz_dialect_table.csv"
PDF_FOLIO_MAP_PATH = CORPUS_DIR / "pdf_folio_map.json"
SLOANE_CSV_PATH = CORPUS_DIR / "controls" / "sloane_ms3188_enochian.csv"
IIIF_VOYNICH_DIR = REPO_ROOT / "data" / "raw" / "iiif_scans" / "voynich"
IIIF_LATIN_DIR = REPO_ROOT / "data" / "raw" / "iiif_scans" / "latin_control"
PDF_PATH = REPO_ROOT / "data" / "raw" / "Voynich_Manuscript_copy.pdf"
ZL_RAW_PATH = CORPUS_DIR / "ZL3b-n.txt"

HEADERS = {
    "User-Agent": "voynich-forensic-lab/0.1 (academic computational forensics research)"
}
TIMEOUT_S = 30

# Balanced Currier A + Currier B high-res Yale IIIF benchmark pages (text-dense & multi-hand)
BENCHMARK_VOYNICH_FOLIOS: tuple[tuple[str, str], ...] = (
    # Currier A (H1 + H3_A f58)
    ("f1r", "1r"),
    ("f2r", "2r"),
    ("f3r", "3r"),
    ("f20r", "20r"),
    ("f25r", "25r"),
    ("f49r", "49r"),
    ("f49v", "49v"),
    ("f58r", "58r"),
    ("f58v", "58v"),
    # Currier B (H2 Bio-B, H3_B Herbal-B/Starred-B, H5_B)
    ("f66r", "66r"),
    ("f75r", "75r"),
    ("f76r", "76r"),
    ("f77r", "77r"),
    ("f82r", "82r"),
    ("f94r", "94r"),
    ("f103r", "103r"),
    ("f104r", "104r"),
    ("f107r", "107r"),
    ("f111r", "111r"),
)

# St. Gallen Cod. Sang. 751 (9th-c. Latin medical miscellany, e-codices IIIF) visually verified single-column prose pages
LATIN_CONTROL_MANIFEST = "https://www.e-codices.unifr.ch/metadata/iiif/csg-0751/manifest.json"
LATIN_CONTROL_CANVAS_LABELS: tuple[str, ...] = ("200", "300")


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _parse_zl_headers() -> dict[str, dict[str, str]]:
    """Parse exact ZL3b-n.txt folio metadata headers ($Q, $P, $F, $B, $I, $L, $H)."""
    meta: dict[str, dict[str, str]] = {}
    for ln in ZL_RAW_PATH.read_text(encoding="utf-8", errors="replace").splitlines():
        m = re.match(r"^<(f\d+[rv]\d*)>\s*<!\s*([^>]*)>", ln.strip())
        if not m:
            continue
        folio = m.group(1)
        vs = dict(re.findall(r"\$([A-Za-z])=([^\s>]+)", m.group(2)))
        q = vs.get("Q", "")
        b = vs.get("B", "")
        meta[folio] = {
            "folio": folio,
            "physical_leaf_id": physical_leaf_id(folio),
            "physical_folio": physical_folio_stem(folio),
            "quire": q,
            "page_in_quire": vs.get("P", ""),
            "folio_in_quire": vs.get("F", ""),
            "bifolio_num": b,
            "quire_bifolio_id": f"Q{q}_B{b}" if (q and b) else "",
            "illustration": vs.get("I", ""),
            "zl_currier": vs.get("L", "None"),
            "zl_hand": f"H{vs['H']}" if vs.get("H") in {"1", "2", "3", "4", "5"} else f"H_{vs.get('H', 'NONE')}",
        }
    return meta


def _split_rz_code(code: str) -> tuple[str, str, str]:
    """Decompose an RZ code like 'Ae+', 'Bb*', 'A-', 'Bs', 'C' -> (base_lang, dialect, q_mod)."""
    raw = code.strip().replace("*", "")
    if not raw or raw in {"-", "?", "none", "NA"}:
        return ("", "", "")
    q_mod = ""
    if raw.endswith("+") or raw.endswith("-"):
        q_mod = raw[-1]
        raw = raw[:-1]
    base_lang = raw[0] if raw else ""
    dialect = raw
    return (base_lang, dialect, q_mod)


def fetch_rz_dialect_table() -> dict[str, Any]:
    """Fetch published RZ language/dialect table (page/folio/bifolio) from voynich.nu."""
    zl_meta = _parse_zl_headers()
    folios_url = "https://www.voynich.nu/folios.html"
    rz_summary_url = "https://www.voynich.nu/extra/rz_lang.html"

    r_fol = requests.get(folios_url, headers=HEADERS, timeout=TIMEOUT_S)
    r_fol.raise_for_status()
    quire_rel_links = sorted(set(re.findall(r'href="(q\d+/index\.html)"', r_fol.text, re.I)))

    r_sum = requests.get(rz_summary_url, headers=HEADERS, timeout=TIMEOUT_S)
    r_sum.raise_for_status()

    source_hashes: dict[str, str] = {
        folios_url: sha256_bytes(r_fol.content),
        rz_summary_url: sha256_bytes(r_sum.content),
    }

    parsed_rows: dict[str, dict[str, Any]] = {}
    rz_line_re = re.compile(
        r"RZ\s+language:\s*([^\n]+?)(?=\s+LFD\s+hand|\s+Currier\s+language|\s+Brown\s+ink|$)",
        re.I,
    )
    rz_part_re = re.compile(r"([A-Za-z0-9+\-\*?]+)\s*\((page|folio|bifolio)\)", re.I)
    cur_re = re.compile(r"Currier\s+language:\s*([A-Za-z0-9\-?]+)", re.I)
    lfd_re = re.compile(r"LFD\s+hand:\s*([A-Za-z0-9\-?@]+)", re.I)
    ph_re = re.compile(r'<TH\s+CLASS="Ph"\s+ID="([^"]+)"[^>]*>(.*?)</TH>', re.I | re.S)

    for rel in quire_rel_links:
        q_url = f"https://www.voynich.nu/{rel}"
        rq = requests.get(q_url, headers=HEADERS, timeout=TIMEOUT_S)
        rq.raise_for_status()
        source_hashes[q_url] = sha256_bytes(rq.content)
        html_txt = rq.text
        matches = list(ph_re.finditer(html_txt))
        for idx, m in enumerate(matches):
            folio_id = m.group(1).strip()
            start = m.end()
            end = matches[idx + 1].start() if idx + 1 < len(matches) else len(html_txt)
            block = re.sub(r"<[^>]+>", " ", html_txt[start:end])
            block = re.sub(r"\s+", " ", block)
            m_rz = rz_line_re.search(block)
            if not m_rz:
                continue
            parts = rz_part_re.findall(m_rz.group(1))
            if not parts:
                continue
            by_lvl: dict[str, str] = {}
            for code, lvl in parts:
                k = lvl.lower()
                # Handle voynich.nu f52r typo: "A (folio) / A (folio) / A (bifolio)" -> first slot is page
                if k in by_lvl and "page" not in by_lvl:
                    by_lvl["page"] = by_lvl[k]
                by_lvl[k] = code.strip()
            rz_page = by_lvl.get("page", by_lvl.get("folio", ""))
            rz_folio = by_lvl.get("folio", by_lvl.get("bifolio", rz_page))
            rz_bifolio = by_lvl.get("bifolio", rz_folio)
            m_cur = cur_re.search(block)
            m_lfd = lfd_re.search(block)

            p_lang, p_dial, p_qmod = _split_rz_code(rz_page)
            f_lang, f_dial, f_qmod = _split_rz_code(rz_folio)
            b_lang, b_dial, b_qmod = _split_rz_code(rz_bifolio)

            zm = zl_meta.get(folio_id, {})
            parsed_rows[folio_id] = {
                "folio": folio_id,
                "physical_leaf_id": zm.get("physical_leaf_id", physical_leaf_id(folio_id)),
                "physical_folio": zm.get("physical_folio", physical_folio_stem(folio_id)),
                "quire": zm.get("quire", ""),
                "bifolio_num": zm.get("bifolio_num", ""),
                "quire_bifolio_id": zm.get("quire_bifolio_id", ""),
                "illustration": zm.get("illustration", ""),
                "zl_currier": zm.get("zl_currier", ""),
                "zl_hand": zm.get("zl_hand", ""),
                "voynich_nu_currier": m_cur.group(1).strip() if m_cur else "",
                "voynich_nu_lfd_hand": m_lfd.group(1).strip() if m_lfd else "",
                "rz_page": rz_page,
                "rz_page_lang": p_lang,
                "rz_page_dialect": p_dial,
                "rz_page_qmod": p_qmod,
                "rz_folio": rz_folio,
                "rz_folio_lang": f_lang,
                "rz_folio_dialect": f_dial,
                "rz_folio_qmod": f_qmod,
                "rz_bifolio": rz_bifolio,
                "rz_bifolio_lang": b_lang,
                "rz_bifolio_dialect": b_dial,
                "rz_bifolio_qmod": b_qmod,
                "source_quire_url": q_url,
            }

    # Sort deterministically in manuscript order
    def _folio_sort(f: str) -> tuple[int, int, str]:
        m = re.match(r"^f(\d+)([rv])(\d*)$", f)
        if not m:
            return (9999, 0, f)
        return (int(m.group(1)), 0 if m.group(2) == "r" else 1, m.group(3))

    ordered = [parsed_rows[k] for k in sorted(parsed_rows.keys(), key=_folio_sort)]
    fieldnames = list(ordered[0].keys()) if ordered else []
    RZ_CSV_PATH.parent.mkdir(parents=True, exist_ok=True)
    with RZ_CSV_PATH.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(ordered)

    # Quick summary counts for verification against voynich.nu/extra/rz_lang.html
    lang_counts: dict[str, int] = {}
    h1_dial_counts: dict[str, int] = {}
    h1_page_counts: dict[str, int] = {}
    for row in ordered:
        lg = row["rz_page_lang"] or "NONE"
        lang_counts[lg] = lang_counts.get(lg, 0) + 1
        if row["zl_hand"] == "H1":
            d = row["rz_page_dialect"] or "NONE"
            h1_dial_counts[d] = h1_dial_counts.get(d, 0) + 1
            pc = row["rz_page"] or "NONE"
            h1_page_counts[pc] = h1_page_counts.get(pc, 0) + 1

    return {
        "status": "downloaded",
        "download_date_utc": datetime.now(timezone.utc).isoformat(),
        "source_urls": sorted(source_hashes.keys()),
        "source_html_sha256": source_hashes,
        "target_path": RZ_CSV_PATH.relative_to(REPO_ROOT).as_posix(),
        "sha256": sha256_file(RZ_CSV_PATH),
        "byte_size": RZ_CSV_PATH.stat().st_size,
        "n_pages_parsed": len(ordered),
        "n_physical_leaves_parsed": len({r["physical_leaf_id"] for r in ordered}),
        "n_bifolios_parsed": len({r["quire_bifolio_id"] for r in ordered if r["quire_bifolio_id"]}),
        "rz_page_lang_counts": lang_counts,
        "h1_rz_page_dialect_counts": h1_dial_counts,
        "h1_rz_page_full_counts": h1_page_counts,
    }


def fetch_sloane_ms3188() -> dict[str, Any]:
    """Fetch John Dee's Sloane MS 3188 (Enochian) CSV from alexanderboxer/voynich-attack."""
    url = "https://raw.githubusercontent.com/alexanderboxer/voynich-attack/main/corpora/enochian/ms3188.csv"
    SLOANE_CSV_PATH.parent.mkdir(parents=True, exist_ok=True)
    try:
        resp = requests.get(url, headers=HEADERS, timeout=TIMEOUT_S)
        if resp.status_code != 200:
            return {
                "title": "British Library Sloane MS 3188 (John Dee Enochian Glossolalia)",
                "source_url": url,
                "target_path": SLOANE_CSV_PATH.relative_to(REPO_ROOT).as_posix(),
                "download_date_utc": datetime.now(timezone.utc).isoformat(),
                "status": "manual_control_required",
                "sha256": None,
                "error": f"HTTP {resp.status_code}",
            }
        SLOANE_CSV_PATH.write_bytes(resp.content)
        # Parse intact line and token counts
        n_lines = 0
        n_tokens = 0
        with SLOANE_CSV_PATH.open("r", encoding="utf-8", errors="replace", newline="") as fh:
            reader = csv.reader(fh)
            _hdr = next(reader, None)
            for row in reader:
                words = [re.sub(r"[^a-z]", "", c.strip().lower()) for c in row[2:]]
                words = [w for w in words if w]
                if words:
                    n_lines += 1
                    n_tokens += len(words)
        return {
            "title": "British Library Sloane MS 3188 (John Dee Enochian, 1581-1583, via alexanderboxer/voynich-attack)",
            "language": "Enochian_glossolalia",
            "domain": "historical_glossolalia_negative_control",
            "source_url": url,
            "resolved_url": resp.url,
            "target_path": SLOANE_CSV_PATH.relative_to(REPO_ROOT).as_posix(),
            "download_date_utc": datetime.now(timezone.utc).isoformat(),
            "status": "downloaded",
            "sha256": sha256_file(SLOANE_CSV_PATH),
            "byte_size": SLOANE_CSV_PATH.stat().st_size,
            "line_count": n_lines,
            "token_count": n_tokens,
            "error": None,
        }
    except Exception as exc:  # noqa: BLE001
        return {
            "title": "British Library Sloane MS 3188 (John Dee Enochian Glossolalia)",
            "source_url": url,
            "target_path": SLOANE_CSV_PATH.relative_to(REPO_ROOT).as_posix(),
            "download_date_utc": datetime.now(timezone.utc).isoformat(),
            "status": "manual_control_required",
            "sha256": None,
            "error": f"{type(exc).__name__}: {exc}",
        }


def fetch_yale_iiif_and_folio_map() -> dict[str, Any]:
    """Fetch Yale Beinecke MS 408 IIIF manifest, map all PDF pages & canvases, and download balanced scans."""
    manifest_url = "https://collections.library.yale.edu/manifests/2002046"
    r = requests.get(manifest_url, headers=HEADERS, timeout=TIMEOUT_S)
    r.raise_for_status()
    m_bytes = r.content
    manifest = r.json()
    items = manifest.get("items", [])
    zl_meta = _parse_zl_headers()

    # Build Yale canvas inventory
    canvases: list[dict[str, Any]] = []
    label_to_canvas: dict[str, dict[str, Any]] = {}
    for idx, it in enumerate(items):
        lbl_obj = it.get("label", {})
        lbl = ""
        if isinstance(lbl_obj, dict):
            vals = list(lbl_obj.values())
            if vals and isinstance(vals[0], list) and vals[0]:
                lbl = str(vals[0][0]).strip()
        elif isinstance(lbl_obj, str):
            lbl = lbl_obj.strip()
        body = it["items"][0]["items"][0]["body"]
        img_full_id = str(body.get("id", ""))
        # Convert .../full/full/0/default.jpg -> .../full/2000,/0/default.jpg (consistent ~250-300 DPI scale)
        img_2000_url = img_full_id.replace("/full/full/0/default.jpg", "/full/2000,/0/default.jpg")
        rec = {
            "yale_canvas_idx": idx,
            "yale_label": lbl,
            "native_width": int(body.get("width", 0)),
            "native_height": int(body.get("height", 0)),
            "iiif_full_url": img_full_id,
            "iiif_2000_url": img_2000_url,
        }
        canvases.append(rec)
        if lbl not in label_to_canvas:
            label_to_canvas[lbl] = rec

    # Inspect local PDF page dimensions & embedded image metadata (strictly NO get_text())
    pdf_pages_meta: list[dict[str, Any]] = []
    with pymupdf.open(str(PDF_PATH)) as doc:
        n_pdf = len(doc)
        for pno in range(1, n_pdf + 1):
            pg = doc[pno - 1]
            imgs = pg.get_images(full=True)
            best = max(imgs, key=lambda x: int(x[2]) * int(x[3])) if imgs else None
            # Map pdf page pno (1-based) to Yale canvas (0-based pno - 1) where aligned (1..209)
            yc = canvases[pno - 1] if (pno - 1) < len(canvases) else None
            y_lbl = yc["yale_label"] if yc else ""
            # Infer canonical folio string when single-folio label like '1r', '51r', '58v', '103r'
            m_f = re.match(r"^(\d+[rv])$", y_lbl)
            canon_folio = f"f{m_f.group(1)}" if m_f else ""
            zm = zl_meta.get(canon_folio, {})
            pdf_pages_meta.append(
                {
                    "pdf_page_1based": pno,
                    "in_blocked_ocr_zone": (3 <= pno <= 100),
                    "pdf_rect_w": round(float(pg.rect.width), 2),
                    "pdf_rect_h": round(float(pg.rect.height), 2),
                    "embedded_img_w": int(best[2]) if best else 0,
                    "embedded_img_h": int(best[3]) if best else 0,
                    "yale_canvas_idx": (pno - 1) if yc else None,
                    "yale_label": y_lbl,
                    "folio": canon_folio,
                    "physical_leaf_id": zm.get("physical_leaf_id", physical_leaf_id(canon_folio) if canon_folio else ""),
                    "currier": zm.get("zl_currier", ""),
                    "hand": zm.get("zl_hand", ""),
                }
            )

    # Download balanced Currier A + Currier B benchmark scans via Yale IIIF (cached locally, gitignored)
    IIIF_VOYNICH_DIR.mkdir(parents=True, exist_ok=True)
    downloaded_scans: dict[str, dict[str, Any]] = {}
    for canon_folio, y_lbl in BENCHMARK_VOYNICH_FOLIOS:
        c_rec = label_to_canvas.get(y_lbl)
        if c_rec is None:
            # Fallback substring match (e.g. '95r (part)' or '95r1')
            for c in canvases:
                if c["yale_label"].startswith(y_lbl):
                    c_rec = c
                    break
        if c_rec is None:
            downloaded_scans[canon_folio] = {"status": "canvas_not_found", "yale_label": y_lbl}
            continue
        dest = IIIF_VOYNICH_DIR / f"{canon_folio}.jpg"
        url_dl = c_rec["iiif_2000_url"]
        if not dest.exists() or dest.stat().st_size < 10_000:
            ri = requests.get(url_dl, headers=HEADERS, timeout=60)
            ri.raise_for_status()
            dest.write_bytes(ri.content)
        zm = zl_meta.get(canon_folio, {})
        downloaded_scans[canon_folio] = {
            "folio": canon_folio,
            "physical_leaf_id": zm.get("physical_leaf_id", physical_leaf_id(canon_folio)),
            "currier": zm.get("zl_currier", ""),
            "hand": zm.get("zl_hand", ""),
            "quire": zm.get("quire", ""),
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

    # Write corpus/pdf_folio_map.json
    folio_map = {
        "schema_version": "1.0",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "pdf_path": PDF_PATH.relative_to(REPO_ROOT).as_posix(),
        "pdf_total_pages": len(pdf_pages_meta),
        "ocr_blocked_zone": [3, 100],
        "yale_iiif_manifest_url": manifest_url,
        "yale_iiif_manifest_sha256": sha256_bytes(m_bytes),
        "yale_total_canvases": len(canvases),
        "pdf_pages": pdf_pages_meta,
        "yale_canvases": canvases,
        "benchmark_iiif_scans": downloaded_scans,
    }
    PDF_FOLIO_MAP_PATH.write_text(json.dumps(folio_map, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    return {
        "manifest_url": manifest_url,
        "manifest_sha256": sha256_bytes(m_bytes),
        "pdf_folio_map_path": PDF_FOLIO_MAP_PATH.relative_to(REPO_ROOT).as_posix(),
        "pdf_folio_map_sha256": sha256_file(PDF_FOLIO_MAP_PATH),
        "download_date_utc": datetime.now(timezone.utc).isoformat(),
        "status": "downloaded",
        "n_benchmark_scans": len([v for v in downloaded_scans.values() if v.get("status") == "downloaded"]),
        "scans": downloaded_scans,
    }


def fetch_medieval_latin_positive_control() -> dict[str, Any]:
    """Fetch St. Gallen, Stiftsbibliothek, Cod. Sang. 751 (9th-c. Latin medical MS) via e-codices IIIF."""
    IIIF_LATIN_DIR.mkdir(parents=True, exist_ok=True)
    try:
        r = requests.get(LATIN_CONTROL_MANIFEST, headers=HEADERS, timeout=TIMEOUT_S)
        if r.status_code != 200:
            return {
                "title": "St. Gallen, Stiftsbibliothek, Cod. Sang. 751 (Medieval Latin Medical Manuscript)",
                "manifest_url": LATIN_CONTROL_MANIFEST,
                "status": "manual_control_required",
                "error": f"HTTP {r.status_code}",
            }
        m_sha = sha256_bytes(r.content)
        j = r.json()
        canvs = j["sequences"][0]["canvases"]
        by_lbl = {str(c.get("label", "")).strip(): c for c in canvs}

        downloaded: dict[str, dict[str, Any]] = {}
        for lbl in LATIN_CONTROL_CANVAS_LABELS:
            c = by_lbl.get(lbl)
            if not c:
                continue
            full_url = str(c["images"][0]["resource"]["@id"])
            url_2000 = full_url.replace("/full/full/0/default.jpg", "/full/2000,/0/default.jpg")
            dest = IIIF_LATIN_DIR / f"csg_0751_p{lbl.zfill(3)}.jpg"
            if not dest.exists() or dest.stat().st_size < 10_000:
                ri = requests.get(url_2000, headers=HEADERS, timeout=60)
                ri.raise_for_status()
                dest.write_bytes(ri.content)
            downloaded[f"p{lbl.zfill(3)}"] = {
                "page_label": lbl,
                "source_url": url_2000,
                "local_path": dest.relative_to(REPO_ROOT).as_posix(),
                "sha256": sha256_file(dest),
                "byte_size": dest.stat().st_size,
                "status": "downloaded",
            }
        return {
            "title": "St. Gallen, Stiftsbibliothek, Cod. Sang. 751 (9th-c. Medieval Latin Medical Miscellany)",
            "repository": "e-codices (Virtual Manuscript Library of Switzerland)",
            "manifest_url": LATIN_CONTROL_MANIFEST,
            "manifest_sha256": m_sha,
            "download_date_utc": datetime.now(timezone.utc).isoformat(),
            "status": "downloaded" if downloaded else "manual_control_required",
            "pages": downloaded,
            "error": None,
        }
    except Exception as exc:  # noqa: BLE001
        return {
            "title": "St. Gallen, Stiftsbibliothek, Cod. Sang. 751",
            "manifest_url": LATIN_CONTROL_MANIFEST,
            "download_date_utc": datetime.now(timezone.utc).isoformat(),
            "status": "manual_control_required",
            "error": f"{type(exc).__name__}: {exc}",
        }


def update_manifest_with_e3_sources() -> dict[str, Any]:
    """Run all E3-only source acquisitions and update corpus/manifest.json without touching E1/E2 entries."""
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))

    print("[1/4] Fetching Rene Zandbergen RZ language/dialect table from voynich.nu...")
    rz_info = fetch_rz_dialect_table()
    print(
        f"      RZ parsed: {rz_info['n_pages_parsed']} pages / {rz_info['n_physical_leaves_parsed']} physical leaves / "
        f"{rz_info['n_bifolios_parsed']} bifolios | langs={rz_info['rz_page_lang_counts']} | H1={rz_info['h1_rz_page_dialect_counts']}"
    )

    print("[2/4] Fetching Sloane MS 3188 (John Dee Enochian) negative control...")
    sloane_info = fetch_sloane_ms3188()
    print(
        f"      Sloane MS 3188: status={sloane_info['status']} | lines={sloane_info.get('line_count')} | "
        f"tokens={sloane_info.get('token_count')} | sha256={str(sloane_info.get('sha256'))[:16]}..."
    )

    print("[3/4] Fetching Yale Beinecke MS 408 IIIF manifest + balanced benchmark scans...")
    yale_info = fetch_yale_iiif_and_folio_map()
    print(
        f"      Yale IIIF: {yale_info['n_benchmark_scans']}/{len(BENCHMARK_VOYNICH_FOLIOS)} benchmark scans cached | "
        f"pdf_folio_map={yale_info['pdf_folio_map_path']}"
    )

    print("[4/4] Fetching St. Gallen Cod. Sang. 751 medieval Latin positive control via e-codices IIIF...")
    latin_info = fetch_medieval_latin_positive_control()
    print(
        f"      Cod. Sang. 751: status={latin_info['status']} | pages={list(latin_info.get('pages', {}).keys())}"
    )

    manifest["e3_sources"] = {
        "updated_utc": datetime.now(timezone.utc).isoformat(),
        "rz_dialect_table": rz_info,
        "sloane_ms3188_enochian": sloane_info,
        "yale_beinecke_ms408_iiif": yale_info,
        "latin_manuscript_positive_control": latin_info,
    }
    MANIFEST_PATH.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return manifest


if __name__ == "__main__":
    update_manifest_with_e3_sources()
