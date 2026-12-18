"""Track E3.1a — Strictly Blinded Anonymized Image Extraction & Pass 1 Deterministic CV Visual Coder.

STRICT BLINDING INVARIANT:
  - ZERO imports or reads of canonical.json, canonical_v101.json, ZL3b-n.txt, or v101.txt.
  - Reads ONLY raster scans from Voynich_Manuscript_copy.pdf (pages 127..182, strictly OUTSIDE
    the blocked OCR zone 3..100!) via SafeVoynichPDF.
  - Crops individual zodiac roundels (12 panels across 4 physical leaves f70..f73), balneological
    plates (@Ln/@Lt leaves f75..f84), and pharmaceutical plates (@Lc/@Lf leaves f88..f102).
  - Masks top-left and top-right margin folio-number corners with parchment median color so
    modern folio numerals are hidden during Pass 2 blind visual coding.
  - Saves scrambled anonymized filenames (blind_z01.png..blind_z12.png, blind_b01.png..blind_b11.png,
    blind_p01.png..blind_p08.png) and stores the sealed blinding key separately in
    blinding_key_sealed.json (never opened during Pass 2 visual coding!).
  - Computes Pass 1 deterministic CV color/region features strictly from pixels and logs them
    to blind_pass1_cv.json before any Pass 2 visual audit or text join.
"""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from experiments.e3_visual_iconographic import BLIND_IMG_DIR, REPO_ROOT
from voynich_lab.corpus import physical_leaf_id
from voynich_lab.pdf_raster import DEFAULT_PDF_PATH, SafeVoynichPDF

# Exact scan page + panel crop specifications (pdf_page_1based, folio_id, crop_x_frac_range, foldout_panel)
# All pages are 127..182 (100% outside OCR-blocked zone 3..100).
ZODIAC_PANEL_SPECS: tuple[tuple[int, str, tuple[float, float], str], ...] = (
    # f70v2 (Pisces, outer foldout square p127) and f70v1 (Aries-dark, p128)
    (127, "f70v2", (0.00, 1.00), "foldout_outer"),
    (128, "f70v1", (0.00, 1.00), "single_verso"),
    # f71r (Aries-light, p129)
    (129, "f71r", (0.00, 1.00), "single_recto"),
    # p130 (71v and 72r 4-panel wide foldout cut cleanly along physical fold creases)
    (130, "f71v", (0.02, 0.34), "foldout_panel_1of4"),
    (130, "f72r1", (0.34, 0.64), "foldout_panel_2of4"),
    (130, "f72r2", (0.64, 0.88), "foldout_panel_3of4"),
    (130, "f72r3", (0.87, 0.99), "foldout_panel_4of4_partial_fold"),
    # p131 (72v part 2-panel foldout cut along center crease) and p132 (72v1)
    (131, "f72v3", (0.10, 0.44), "foldout_panel_1of2"),
    (131, "f72v2", (0.44, 0.86), "foldout_panel_2of2"),
    (132, "f72v1", (0.00, 1.00), "foldout_panel_3of3"),
    # f73r (Scorpio, p133) and f73v (Sagittarius, p134)
    (133, "f73r", (0.00, 1.00), "single_recto"),
    (134, "f73v", (0.00, 1.00), "single_verso"),
)

BIO_PANEL_SPECS: tuple[tuple[int, str, tuple[float, float], str], ...] = (
    (136, "f75v", (0.00, 1.00), "single_verso"),
    (139, "f77r", (0.00, 1.00), "single_recto"),
    (140, "f77v", (0.00, 1.00), "single_verso"),
    (141, "f78r", (0.00, 1.00), "single_recto"),
    (145, "f80r", (0.00, 1.00), "single_recto"),
    (148, "f81v", (0.00, 1.00), "single_verso"),
    (149, "f82r", (0.00, 1.00), "single_recto"),
    (150, "f82v", (0.00, 1.00), "single_verso"),
    (151, "f83r", (0.00, 1.00), "single_recto"),
    (152, "f83v", (0.00, 1.00), "single_verso"),
    (153, "f84r", (0.00, 1.00), "single_recto"),
)

PHARMA_PANEL_SPECS: tuple[tuple[int, str, tuple[float, float], str], ...] = (
    (161, "f88r", (0.00, 1.00), "single_recto"),
    (162, "f88v", (0.00, 0.35), "foldout_panel_1of3"),
    (162, "f89r1", (0.35, 0.67), "foldout_panel_2of3"),
    (162, "f89r2", (0.67, 1.00), "foldout_panel_3of3"),
    (175, "f99r", (0.00, 1.00), "single_recto"),
    (176, "f99v", (0.00, 1.00), "single_verso"),
    (177, "f100r", (0.00, 1.00), "single_recto"),
    (178, "f100v", (0.00, 0.50), "foldout_panel_1of2"),
    (179, "f101v", (0.00, 1.00), "single_verso"),
    (181, "f102v2", (0.00, 1.00), "foldout_panel_1of2"),
    (182, "f102v1", (0.00, 1.00), "foldout_panel_2of2"),
)


def _extract_pdf_page_rgb(pdf: SafeVoynichPDF, page_num_1based: int) -> np.ndarray:
    """Extract pure raw embedded RGB scan image from a PDF scan page (strictly outside pages 3..100)."""
    import io

    assert page_num_1based > 100, f"Blind visual extractor must only access scan pages > 100, got {page_num_1based}"
    pg = pdf.page(page_num_1based)
    imgs = pg._page.get_images(full=True)
    best = max(imgs, key=lambda x: int(x[2]) * int(x[3]))
    extracted = pdf._doc.extract_image(int(best[0]))  # type: ignore[union-attr]
    with Image.open(io.BytesIO(extracted["image"])) as im:
        return np.asarray(im.convert("RGB"), dtype=np.uint8)


def _mask_folio_number_corners(arr: np.ndarray) -> np.ndarray:
    """Mask top-left and top-right margin corners with local parchment median color to hide folio numbers."""
    out = arr.copy()
    h, w, _ = out.shape
    # Sample parchment median color from upper-middle strip
    strip = out[int(h * 0.04) : int(h * 0.10), int(w * 0.35) : int(w * 0.65)]
    med_rgb = np.median(strip.reshape(-1, 3), axis=0).astype(np.uint8)
    ch = int(round(h * 0.10))
    cw = int(round(w * 0.24))
    out[:ch, :cw] = med_rgb
    out[:ch, w - cw :] = med_rgb
    return out


def _compute_pass1_cv_features(arr: np.ndarray, domain: str) -> dict[str, Any]:
    """Pass 1 deterministic CV pigment/color/region feature extractor (strictly pixel-only!)."""
    h, w, _ = arr.shape
    rf = arr[:, :, 0].astype(np.float32)
    gf = arr[:, :, 1].astype(np.float32)
    bf = arr[:, :, 2].astype(np.float32)
    gray = 0.299 * rf + 0.587 * gf + 0.114 * bf
    cmax = np.maximum(np.maximum(rf, gf), bf)
    cmin = np.minimum(np.minimum(rf, gf), bf)
    sat = np.where(cmax > 1.0, (cmax - cmin) / np.maximum(cmax, 1.0), 0.0)

    # Interior parchment region (exclude dark scanner surround)
    parch = gray > 65.0
    n_p = max(1, int(parch.sum()))

    # Color pigment fractions (deterministic HSV/RGB rules)
    green_mask = parch & (gf > rf + 4.0) & (gf > bf + 4.0) & (sat > 0.12)
    blue_mask = parch & (bf > rf + 2.0) & (bf >= gf - 4.0) & (sat > 0.10)
    # Warm red/ochre/brown painted barrels/garments/tubs (distinct from pale parchment & dark ink)
    ochre_red_mask = parch & (rf > gf + 16.0) & (rf > bf + 30.0) & (sat > 0.22) & (gray > 75.0) & (gray < 195.0)
    dark_ink_mask = parch & (gray < 115.0) & (sat < 0.28)

    green_frac = float(green_mask.sum() / n_p)
    blue_frac = float(blue_mask.sum() / n_p)
    ochre_red_frac = float(ochre_red_mask.sum() / n_p)
    dark_ink_frac = float(dark_ink_mask.sum() / n_p)

    # Radial ring-band chromatic density (annulus r in [0.22, 0.44] of min(h, w) centered on panel)
    yy, xx = np.ogrid[:h, :w]
    cy, cx = 0.5 * h, 0.5 * w
    rad = np.sqrt(((yy - cy) / max(1.0, 0.5 * h)) ** 2 + ((xx - cx) / max(1.0, 0.5 * w)) ** 2)
    ring_band = (rad >= 0.35) & (rad <= 0.82) & parch
    center_disk = (rad < 0.28) & parch
    n_ring = max(1, int(ring_band.sum()))
    n_cent = max(1, int(center_disk.sum()))

    ring_chroma_frac = float((ring_band & (green_mask | blue_mask | ochre_red_mask)).sum() / n_ring)
    ring_blue_green_frac = float((ring_band & (green_mask | blue_mask)).sum() / n_ring)
    ring_ochre_frac = float((ring_band & ochre_red_mask).sum() / n_ring)
    center_ink_frac = float((center_disk & dark_ink_mask).sum() / n_cent)
    center_chroma_frac = float((center_disk & (green_mask | blue_mask | ochre_red_mask)).sum() / n_cent)

    # Left-column chromatic density (for pharmaceutical jars on left margin)
    left_col = parch.copy()
    left_col[:, int(w * 0.32) :] = False
    left_chroma = float((left_col & (green_mask | blue_mask | ochre_red_mask)).sum() / max(1, int(left_col.sum())))

    # Deterministic Pass 1 visual class estimate (strictly pixel thresholds!)
    if domain == "zodiac":
        # High blue/green/ochre solid pigment fill in the nymph annulus -> barreled/tubbed vs uncolored/lightly tinted free nymphs
        if ring_chroma_frac >= 0.18:
            cv_class = "clothed_or_barreled_pigment"
        elif ring_chroma_frac >= 0.07:
            cv_class = "nude_tub_moderate_pigment"
        else:
            cv_class = "nude_free_minimal_pigment"
    elif domain == "bio":
        if green_frac > blue_frac * 1.4 and green_frac > 0.04:
            cv_class = "green_dominant_pool"
        elif blue_frac > 0.025 and green_frac > 0.025:
            cv_class = "mixed_green_blue_pool"
        elif blue_frac > 0.02:
            cv_class = "blue_dominant_pool"
        else:
            cv_class = "minimal_pool_pigment"
    else:
        cv_class = "pharma_jar_margin_chroma" if left_chroma >= 0.06 else "pharma_roots_low_left_chroma"

    return {
        "width_px": int(w),
        "height_px": int(h),
        "aspect_ratio": round(float(w / max(1, h)), 4),
        "green_frac": round(green_frac, 5),
        "blue_frac": round(blue_frac, 5),
        "ochre_red_frac": round(ochre_red_frac, 5),
        "dark_ink_frac": round(dark_ink_frac, 5),
        "ring_chroma_frac": round(ring_chroma_frac, 5),
        "ring_blue_green_frac": round(ring_blue_green_frac, 5),
        "ring_ochre_frac": round(ring_ochre_frac, 5),
        "center_ink_frac": round(center_ink_frac, 5),
        "center_chroma_frac": round(center_chroma_frac, 5),
        "left_col_chroma_frac": round(left_chroma, 5),
        "pass1_cv_class": cv_class,
    }


def generate_blind_visual_pack(
    *,
    pdf_path: Path = DEFAULT_PDF_PATH,
    out_dir: Path = BLIND_IMG_DIR,
    seed: int = 27182,
) -> dict[str, Any]:
    """Render anonymized corner-masked images and Pass 1 CV features with sealed blinding key."""
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)
    sealed_key: dict[str, dict[str, Any]] = {}
    pass1_records: dict[str, dict[str, Any]] = {}

    domain_specs = (
        ("zodiac", "blind_z", ZODIAC_PANEL_SPECS),
        ("bio", "blind_b", BIO_PANEL_SPECS),
        ("pharma", "blind_p", PHARMA_PANEL_SPECS),
    )

    page_cache: dict[int, np.ndarray] = {}
    with SafeVoynichPDF(pdf_path) as pdf:
        for domain, prefix, specs in domain_specs:
            order = list(range(len(specs)))
            rng.shuffle(order)
            for anon_idx, spec_idx in enumerate(order, start=1):
                pno, folio, (xf0, xf1), panel_geom = specs[spec_idx]
                if pno not in page_cache:
                    page_cache[pno] = _extract_pdf_page_rgb(pdf, pno)
                full_arr = page_cache[pno]
                w = full_arr.shape[1]
                crop = full_arr[:, int(round(w * xf0)) : int(round(w * xf1))]
                masked = _mask_folio_number_corners(crop)

                anon_id = f"{prefix}{anon_idx:02d}"
                img_path = out_dir / f"{anon_id}.png"
                im = Image.fromarray(masked, mode="RGB")
                if im.width > 900:
                    sc = 900 / im.width
                    im = im.resize((900, int(round(im.height * sc))), Image.Resampling.LANCZOS)
                im.save(str(img_path))

                cv_feats = _compute_pass1_cv_features(masked, domain=domain)
                pass1_records[anon_id] = {
                    "blind_id": anon_id,
                    "domain": domain,
                    "image_path": img_path.relative_to(REPO_ROOT).as_posix(),
                    **cv_feats,
                }
                sealed_key[anon_id] = {
                    "blind_id": anon_id,
                    "domain": domain,
                    "folio": folio,
                    "physical_leaf_id": physical_leaf_id(folio),
                    "pdf_page_1based": pno,
                    "foldout_panel": panel_geom,
                }

    # Save Pass 1 CV features (unblinded metadata stripped!) AND sealed key separately
    (out_dir / "blind_pass1_cv.json").write_text(json.dumps(pass1_records, indent=2) + "\n", encoding="utf-8")
    (out_dir / "blinding_key_sealed.json").write_text(json.dumps(sealed_key, indent=2) + "\n", encoding="utf-8")

    # Also build compact contact sheets for visual inspection of blind_z01..z12, blind_b01..b11, blind_p01..p11
    for sheet_name, prefix, count in (
        ("sheet_zodiac_blind.png", "blind_z", 12),
        ("sheet_bio_blind.png", "blind_b", 11),
        ("sheet_pharma_blind.png", "blind_p", 11),
    ):
        cols = 4
        rows = (count + cols - 1) // cols
        cell_w, cell_h = 380, 440
        canvas = Image.new("RGB", (cols * cell_w, rows * cell_h), (255, 255, 255))
        from PIL import ImageDraw
        draw = ImageDraw.Draw(canvas)
        for i in range(count):
            aid = f"{prefix}{i+1:02d}"
            im = Image.open(out_dir / f"{aid}.png")
            im.thumbnail((cell_w - 20, cell_h - 40), Image.Resampling.LANCZOS)
            r_i, c_i = divmod(i, cols)
            px = c_i * cell_w + (cell_w - im.width) // 2
            py = r_i * cell_h + 30
            canvas.paste(im, (px, py))
            draw.text((c_i * cell_w + 12, r_i * cell_h + 8), aid, fill=(0, 0, 0))
        canvas.save(str(out_dir / sheet_name))

    return {
        "n_zodiac": len(ZODIAC_PANEL_SPECS),
        "n_bio": len(BIO_PANEL_SPECS),
        "n_pharma": len(PHARMA_PANEL_SPECS),
        "pass1_path": str(out_dir / "blind_pass1_cv.json"),
        "sealed_key_path": str(out_dir / "blinding_key_sealed.json"),
    }


if __name__ == "__main__":
    res = generate_blind_visual_pack()
    print(json.dumps(res, indent=2))
