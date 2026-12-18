"""Fetch authentic Voynich transcriptions (ZL3b-n, v101), public-domain historical
Latin/Italian herbal-recipe controls, and Greshko's official Naibbe cipher tables.

Logs exact download dates, source URLs, SHA256 hashes, and status into corpus/manifest.json.
Never fabricates prose if network access fails.
"""

from __future__ import annotations

import hashlib
import html
import json
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import requests

REPO_ROOT = Path(__file__).resolve().parents[1]
CORPUS_DIR = REPO_ROOT / "corpus"
CONTROLS_DIR = CORPUS_DIR / "controls"
NAIBBE_OFFICIAL_DIR = CONTROLS_DIR / "naibbe_2025_official"
MANIFEST_PATH = CORPUS_DIR / "manifest.json"

HEADERS = {
    "User-Agent": "voynich-forensic-lab/0.1 (academic computational forensics research)"
}
TIMEOUT_S = 30


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _fetch_url(url: str) -> tuple[bool, bytes, str, str]:
    """Attempt GET request. Returns (ok, content_bytes, final_url, error_msg)."""
    try:
        resp = requests.get(url, headers=HEADERS, timeout=TIMEOUT_S, allow_redirects=True)
        if resp.status_code != 200:
            return False, b"", resp.url, f"HTTP {resp.status_code}"
        return True, resp.content, resp.url, ""
    except Exception as exc:  # noqa: BLE001
        return False, b"", url, f"{type(exc).__name__}: {exc}"


def _looks_like_ivtff(text: str) -> bool:
    head = text[:1500].lower()
    if "<html" in head or "<!doctype html" in head:
        return False
    return ("#=ivtff" in head) or ("<f1r" in text[:8000])


def fetch_voynich_transcriptions() -> dict[str, Any]:
    """Download ZL3b-n.txt and v101 (Glen Claston) into corpus/."""
    CORPUS_DIR.mkdir(parents=True, exist_ok=True)
    results: dict[str, Any] = {}

    specs = [
        (
            "ZL3b-n",
            CORPUS_DIR / "ZL3b-n.txt",
            "EVA",
            [
                "https://www.voynich.nu/data/ZL3b-n.txt",
            ],
        ),
        (
            "v101",
            CORPUS_DIR / "v101.txt",
            "v101",
            [
                "https://www.voynich.nu/data/GC2a-n.txt",
                "https://www.voynich.nu/data/previous/GC_ivtff_1b.txt",
                "https://www.voynich.nu/data/previous/GC_ivtff_0c.txt",
            ],
        ),
    ]

    for key, target_path, alphabet, candidate_urls in specs:
        entry: dict[str, Any] = {
            "key": key,
            "alphabet": alphabet,
            "target_path": target_path.relative_to(REPO_ROOT).as_posix(),
            "candidate_urls": candidate_urls,
            "source_url": candidate_urls[0],
            "resolved_url": None,
            "download_date_utc": datetime.now(timezone.utc).isoformat(),
            "status": "unavailable_manual_required",
            "sha256": None,
            "byte_size": 0,
            "line_count": 0,
            "error": None,
        }
        errors: list[str] = []
        for url in candidate_urls:
            ok, content, final_url, err = _fetch_url(url)
            if not ok:
                errors.append(f"{url}: {err}")
                continue
            decoded = content.decode("utf-8", errors="replace")
            if not _looks_like_ivtff(decoded):
                errors.append(f"{url}: response did not look like valid IVTFF text")
                continue
            target_path.write_bytes(content)
            entry.update(
                {
                    "source_url": url,
                    "resolved_url": final_url,
                    "status": "downloaded",
                    "sha256": sha256_bytes(content),
                    "byte_size": len(content),
                    "line_count": len(decoded.splitlines()),
                    "error": None,
                }
            )
            break
        if entry["status"] != "downloaded":
            entry["error"] = "; ".join(errors)
        results[key] = entry
    return results


def _extract_lacus_curtius_latin(html_bytes: bytes) -> str:
    """Extract clean Latin prose paragraphs from LacusCurtius HTML pages (Pliny & Celsus)."""
    text = html_bytes.decode("utf-8", errors="replace")
    text = re.sub(r"(?is)<script.*?</script>", " ", text)
    text = re.sub(r"(?is)<style.*?</style>", " ", text)
    # Start after main book heading <h1> if present (skips top navigation tables)
    h1_m = re.search(r"(?is)<h1[^>]*>.*?</h1>", text)
    if h1_m:
        text = text[h1_m.end() :]
    # Stop before bottom navigation footer if present
    footer_m = re.search(r"(?is)<table[^>]+class=[\"']?footer", text)
    if footer_m:
        text = text[: footer_m.start()]
    text = re.sub(r"(?is)<span class=\"sec\".*?</span>", " ", text)
    # Split on <p ...> opening tags (handles both closed </p> and unclosed HTML4 <p>)
    chunks = re.split(r"(?is)<p\b[^>]*>", text)
    cleaned_paras: list[str] = []
    for chunk in chunks[1:]:
        chunk = re.split(r"(?is)</p>|</table>|<hr\b", chunk, maxsplit=1)[0]
        plain = re.sub(r"(?is)<[^>]+>", " ", chunk)
        plain = html.unescape(plain)
        if any(
            marker in plain.lower()
            for marker in (
                "lacuscurtius",
                "bill thayer",
                "accessibility",
                "the latin text",
                "return to",
                "this page",
                "home page",
                "navigation",
                "textus non recensitus",
                "si quemlibet errorem",
            )
        ):
            continue
        plain = re.sub(r"\[[^\]]*\]", " ", plain)
        plain = re.sub(r"\d+", " ", plain)
        words = re.findall(r"[A-Za-z]+", plain)
        if len(words) >= 8:
            cleaned_paras.append(" ".join(words))
    return "\n\n".join(cleaned_paras) + ("\n" if cleaned_paras else "")


def _extract_gutenberg_italian(raw_bytes: bytes) -> str:
    """Strip Project Gutenberg English header/footer and editorial preface from PG #33954."""
    text = raw_bytes.decode("utf-8", errors="replace")
    start_m = re.search(r"\*\*\*\s*START OF THE PROJECT GUTENBERG EBOOK.*?\*\*\*", text, flags=re.I)
    end_m = re.search(r"\*\*\*\s*END OF THE PROJECT GUTENBERG EBOOK", text, flags=re.I)
    body = text[start_m.end() : end_m.start()] if (start_m and end_m) else text

    # Locate the actual 14th-c. recipe body ("INCOMINCIASI IL LIBRO DE LA COCINA")
    recipe_start = re.search(
        r"INCOMINCIASI\s+IL\s+LIBRO\s+DE\s+LA\s+COCINA",
        body,
        flags=re.I,
    )
    if recipe_start:
        body = body[recipe_start.end() :]

    # Stop before 19th-century editorial footnotes / Tavola / Indice
    notes_start = re.search(
        r"(?:\r?\n\s*(?:NOTE|TAVOLA\s+DI\s+VOCI|INDICE\s+D'ALTRE\s+VOCI)\b|Il\s+codice\s+qui\s+legge)",
        body,
        flags=re.I,
    )
    if notes_start:
        body = body[: notes_start.start()]

    # Split into paragraphs and keep authentic 14th-c. Italian recipe prose
    raw_paras = re.split(r"\r?\n\s*\r?\n", body)
    cleaned_paras: list[str] = []
    for para in raw_paras:
        p = re.sub(r"\[[^\]]*\]", " ", para)
        words = re.findall(r"[A-Za-zÀ-ÖØ-öø-ÿ']+", p)
        words = [w.strip("'") for w in words if len(w.strip("'")) >= 1]
        if len(words) >= 6:
            cleaned_paras.append(" ".join(words))
    return "\n\n".join(cleaned_paras) + ("\n" if cleaned_paras else "")


def fetch_historical_controls() -> dict[str, Any]:
    """Fetch authentic public-domain Latin herbal/medical and 14th-c. Italian recipe texts."""
    CONTROLS_DIR.mkdir(parents=True, exist_ok=True)
    controls: dict[str, Any] = {}

    # 1. Pliny Naturalis Historia Book XX (Herbal/Garden Plant Remedies, Latin)
    pliny_url = "https://penelope.uchicago.edu/Thayer/L/Roman/Texts/Pliny_the_Elder/20*.html"
    pliny_target = CONTROLS_DIR / "latin_herbal_pliny_nh20.txt"
    ok, raw_b, final_url, err = _fetch_url(pliny_url)
    if ok:
        cleaned = _extract_lacus_curtius_latin(raw_b)
        n_tokens = len(cleaned.split())
        if n_tokens >= 5000:
            pliny_target.write_text(cleaned, encoding="utf-8")
            controls["latin_herbal_pliny_nh20"] = {
                "title": "Pliny the Elder, Naturalis Historia, Book XX (Medicinal Remedies from Garden Plants)",
                "language": "Latin",
                "domain": "herbal_medical",
                "source_url": pliny_url,
                "resolved_url": final_url,
                "target_path": pliny_target.relative_to(REPO_ROOT).as_posix(),
                "download_date_utc": datetime.now(timezone.utc).isoformat(),
                "status": "downloaded",
                "raw_html_sha256": sha256_bytes(raw_b),
                "sha256": sha256_file(pliny_target),
                "byte_size": pliny_target.stat().st_size,
                "token_count": n_tokens,
                "error": None,
            }
        else:
            ok = False
            err = f"Extracted only {n_tokens} tokens (< 5,000 minimum)"
    if not ok:
        controls["latin_herbal_pliny_nh20"] = {
            "title": "Pliny the Elder, Naturalis Historia, Book XX",
            "language": "Latin",
            "domain": "herbal_medical",
            "source_url": pliny_url,
            "target_path": pliny_target.relative_to(REPO_ROOT).as_posix(),
            "download_date_utc": datetime.now(timezone.utc).isoformat(),
            "status": "manual_control_required",
            "sha256": None,
            "token_count": 0,
            "error": err,
        }

    # 2. Celsus De Medicina Book V (Pharmacology & Compound Recipes, Latin)
    celsus_url = "https://penelope.uchicago.edu/Thayer/L/Roman/Texts/Celsus/5*.html"
    celsus_target = CONTROLS_DIR / "latin_pharma_celsus_v.txt"
    ok_c, raw_c, final_c, err_c = _fetch_url(celsus_url)
    if ok_c:
        cleaned_c = _extract_lacus_curtius_latin(raw_c)
        n_tok_c = len(cleaned_c.split())
        if n_tok_c >= 5000:
            celsus_target.write_text(cleaned_c, encoding="utf-8")
            controls["latin_pharma_celsus_v"] = {
                "title": "Aulus Cornelius Celsus, De Medicina, Book V (Pharmacology & Recipes)",
                "language": "Latin",
                "domain": "pharmacology_recipes",
                "source_url": celsus_url,
                "resolved_url": final_c,
                "target_path": celsus_target.relative_to(REPO_ROOT).as_posix(),
                "download_date_utc": datetime.now(timezone.utc).isoformat(),
                "status": "downloaded",
                "raw_html_sha256": sha256_bytes(raw_c),
                "sha256": sha256_file(celsus_target),
                "byte_size": celsus_target.stat().st_size,
                "token_count": n_tok_c,
                "error": None,
            }
        else:
            ok_c = False
            err_c = f"Extracted only {n_tok_c} tokens (< 5,000 minimum)"
    if not ok_c:
        controls["latin_pharma_celsus_v"] = {
            "title": "Aulus Cornelius Celsus, De Medicina, Book V",
            "language": "Latin",
            "domain": "pharmacology_recipes",
            "source_url": celsus_url,
            "target_path": celsus_target.relative_to(REPO_ROOT).as_posix(),
            "download_date_utc": datetime.now(timezone.utc).isoformat(),
            "status": "manual_control_required",
            "sha256": None,
            "token_count": 0,
            "error": err_c,
        }

    # 3. 14th-Century Italian Recipe Book (Project Gutenberg #33954: Il libro della cucina del sec. XIV)
    ita_urls = [
        "https://www.gutenberg.org/cache/epub/33954/pg33954.txt",
        "https://www.gutenberg.org/files/33954/33954-0.txt",
        "https://www.gutenberg.org/files/33954/33954-8.txt",
    ]
    ita_target = CONTROLS_DIR / "italian_recipes_sec14.txt"
    ita_ok = False
    ita_errs: list[str] = []
    for url in ita_urls:
        ok_i, raw_i, final_i, err_i = _fetch_url(url)
        if not ok_i:
            ita_errs.append(f"{url}: {err_i}")
            continue
        cleaned_i = _extract_gutenberg_italian(raw_i)
        n_tok_i = len(cleaned_i.split())
        if n_tok_i >= 5000:
            ita_target.write_text(cleaned_i, encoding="utf-8")
            controls["italian_recipes_sec14"] = {
                "title": "Il libro della cucina del sec. XIV (ed. Francesco Zambrini, PG #33954)",
                "language": "Italian_14c",
                "domain": "medieval_recipes",
                "source_url": url,
                "resolved_url": final_i,
                "target_path": ita_target.relative_to(REPO_ROOT).as_posix(),
                "download_date_utc": datetime.now(timezone.utc).isoformat(),
                "status": "downloaded",
                "raw_source_sha256": sha256_bytes(raw_i),
                "sha256": sha256_file(ita_target),
                "byte_size": ita_target.stat().st_size,
                "token_count": n_tok_i,
                "error": None,
            }
            ita_ok = True
            break
        ita_errs.append(f"{url}: extracted only {n_tok_i} tokens (< 5,000 minimum)")
    if not ita_ok:
        controls["italian_recipes_sec14"] = {
            "title": "Il libro della cucina del sec. XIV (PG #33954)",
            "language": "Italian_14c",
            "domain": "medieval_recipes",
            "source_url": ita_urls[0],
            "target_path": ita_target.relative_to(REPO_ROOT).as_posix(),
            "download_date_utc": datetime.now(timezone.utc).isoformat(),
            "status": "manual_control_required",
            "sha256": None,
            "token_count": 0,
            "error": "; ".join(ita_errs),
        }

    return controls


def fetch_greshko_naibbe_official() -> dict[str, Any]:
    """Fetch Greshko (Cryptologia 2025) official Naibbe cipher code and lookup tables."""
    core_files = [
        "README.md",
        "LICENSE",
        "naibbe.py",
        "naibbe_v2.py",
        "decrypt_naibbe.py",
        "references/naibbe_tables.csv",
        "references/voynichesque_alphabet_options.csv",
    ]
    entry: dict[str, Any] = {
        "repo": "https://github.com/greshko/naibbe-cipher",
        "branch": "main",
        "download_date_utc": datetime.now(timezone.utc).isoformat(),
        "status": "unavailable_using_proxy",
        "files": [],
        "error": None,
    }
    NAIBBE_OFFICIAL_DIR.mkdir(parents=True, exist_ok=True)
    downloaded_files: list[dict[str, Any]] = []
    errors: list[str] = []

    for rel_path in core_files:
        raw_url = f"https://raw.githubusercontent.com/greshko/naibbe-cipher/main/{rel_path}"
        f_ok, f_bytes, f_final, f_err = _fetch_url(raw_url)
        if not f_ok:
            errors.append(f"{rel_path}: {f_err}")
            continue
        dest = NAIBBE_OFFICIAL_DIR / rel_path
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(f_bytes)
        downloaded_files.append(
            {
                "repo_path": rel_path,
                "raw_url": f_final,
                "local_path": dest.relative_to(REPO_ROOT).as_posix(),
                "sha256": sha256_bytes(f_bytes),
                "byte_size": len(f_bytes),
            }
        )

    has_tables = any(f["repo_path"] == "references/naibbe_tables.csv" for f in downloaded_files)
    has_code = any(f["repo_path"] in {"naibbe.py", "naibbe_v2.py"} for f in downloaded_files)
    if has_tables and has_code:
        entry["status"] = "downloaded_official"
        entry["files"] = downloaded_files
    else:
        entry["files"] = downloaded_files
        entry["error"] = "; ".join(errors) or "Official tables or encoder script missing"
    return entry


def build_manifest() -> dict[str, Any]:
    """Run all fetches and persist corpus/manifest.json."""
    transcriptions = fetch_voynich_transcriptions()
    controls = fetch_historical_controls()
    naibbe_official = fetch_greshko_naibbe_official()

    manifest: dict[str, Any] = {
        "schema_version": "1.0",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "transcriptions": transcriptions,
        "historical_controls": controls,
        "naibbe_official": naibbe_official,
    }
    MANIFEST_PATH.parent.mkdir(parents=True, exist_ok=True)
    MANIFEST_PATH.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return manifest


if __name__ == "__main__":
    m = build_manifest()
    print("=== Voynich Transcriptions ===")
    for k, v in m["transcriptions"].items():
        print(f"  {k}: {v['status']} | path={v['target_path']} | bytes={v['byte_size']} | sha256={str(v['sha256'])[:16]}...")
    print("=== Historical Controls ===")
    for k, v in m["historical_controls"].items():
        print(f"  {k}: {v['status']} | tokens={v['token_count']} | sha256={str(v['sha256'])[:16]}...")
    print("=== Naibbe Official ===")
    no = m["naibbe_official"]
    print(f"  status={no['status']} | files={len(no['files'])} | error={no.get('error')}")
