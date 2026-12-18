"""OCR-blocked PyMuPDF rasterizer for Voynich_Manuscript_copy.pdf (Beinecke MS 408).

STRICT DATA HYGIENE RULE:
- NEVER extract or read the embedded OCR text layer on pages 3-100 (corrupted gibberish).
- Use PyMuPDF (pymupdf / fitz) exclusively for raster image rendering (NEVER pdftoppm).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pymupdf

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_PDF_PATH = REPO_ROOT / "data" / "raw" / "Voynich_Manuscript_copy.pdf"
DEFAULT_THUMBNAIL_DIR = REPO_ROOT / "data" / "processed" / "thumbnails"

BLOCKED_OCR_START_PAGE = 3
BLOCKED_OCR_END_PAGE = 100


def is_blocked_ocr_page(page_num_1based: int) -> bool:
    """Return True if 1-based page number falls inside the corrupted OCR zone (3..100)."""
    return BLOCKED_OCR_START_PAGE <= int(page_num_1based) <= BLOCKED_OCR_END_PAGE


def assert_text_extraction_allowed(page_num_1based: int) -> None:
    """Hard guard raising RuntimeError for any text extraction on pages 3-100."""
    if is_blocked_ocr_page(page_num_1based):
        raise RuntimeError(
            f"BLOCKED: Embedded OCR text extraction is strictly prohibited on page "
            f"{page_num_1based} (corrupted gibberish zone: pages "
            f"{BLOCKED_OCR_START_PAGE}-{BLOCKED_OCR_END_PAGE}). "
            "Use raster image rendering on scan pages 101-209 or cover pages 1-2."
        )


def extract_page_text_guarded(pdf_path: str | Path, page_num_1based: int) -> str:
    """Guarded text extractor that hard-blocks pages 3-100 with RuntimeError."""
    assert_text_extraction_allowed(page_num_1based)
    with pymupdf.open(str(pdf_path)) as doc:
        if page_num_1based < 1 or page_num_1based > len(doc):
            raise IndexError(f"Page {page_num_1based} out of bounds for {len(doc)}-page PDF")
        return doc[page_num_1based - 1].get_text("text")


class GuardedPage:
    """Proxy around a PyMuPDF Page that blocks all text extraction on pages 3-100."""

    def __init__(self, page: pymupdf.Page, page_num_1based: int) -> None:
        self._page = page
        self.page_num_1based = page_num_1based

    def get_text(self, *args: Any, **kwargs: Any) -> Any:
        assert_text_extraction_allowed(self.page_num_1based)
        return self._page.get_text(*args, **kwargs)

    def get_textpage(self, *args: Any, **kwargs: Any) -> Any:
        assert_text_extraction_allowed(self.page_num_1based)
        return self._page.get_textpage(*args, **kwargs)

    def get_text_blocks(self, *args: Any, **kwargs: Any) -> Any:
        assert_text_extraction_allowed(self.page_num_1based)
        return self._page.get_text("blocks")

    def get_text_words(self, *args: Any, **kwargs: Any) -> Any:
        assert_text_extraction_allowed(self.page_num_1based)
        return self._page.get_text("words")

    def search_for(self, *args: Any, **kwargs: Any) -> Any:
        assert_text_extraction_allowed(self.page_num_1based)
        return self._page.search_for(*args, **kwargs)

    def get_pixmap(
        self,
        *,
        dpi: int | None = None,
        matrix: pymupdf.Matrix | None = None,
        colorspace: pymupdf.Colorspace = pymupdf.csRGB,
        alpha: bool = False,
        annots: bool = False,
    ) -> pymupdf.Pixmap:
        if dpi is not None:
            return self._page.get_pixmap(dpi=dpi, colorspace=colorspace, alpha=alpha, annots=annots)
        if matrix is not None:
            return self._page.get_pixmap(matrix=matrix, colorspace=colorspace, alpha=alpha, annots=annots)
        return self._page.get_pixmap(colorspace=colorspace, alpha=alpha, annots=annots)


class SafeVoynichPDF:
    """Context-managed PyMuPDF wrapper enforcing the pages 3-100 OCR guard."""

    def __init__(self, pdf_path: str | Path = DEFAULT_PDF_PATH) -> None:
        self.pdf_path = Path(pdf_path)
        self._doc: pymupdf.Document | None = None

    def __enter__(self) -> SafeVoynichPDF:
        if not self.pdf_path.exists():
            raise FileNotFoundError(f"PDF not found: {self.pdf_path}")
        self._doc = pymupdf.open(str(self.pdf_path))
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        if self._doc is not None:
            self._doc.close()
            self._doc = None

    def __len__(self) -> int:
        if self._doc is None:
            raise RuntimeError("SafeVoynichPDF must be used inside a 'with' context")
        return len(self._doc)

    def page(self, page_num_1based: int) -> GuardedPage:
        if self._doc is None:
            raise RuntimeError("SafeVoynichPDF must be used inside a 'with' context")
        if page_num_1based < 1 or page_num_1based > len(self._doc):
            raise IndexError(
                f"Page {page_num_1based} out of bounds for {len(self._doc)}-page PDF"
            )
        return GuardedPage(self._doc[page_num_1based - 1], page_num_1based)


@dataclass(frozen=True)
class RenderResult:
    page_num_1based: int
    folio_label: str
    output_path: Path
    width_px: int
    height_px: int
    channels: int
    file_size_bytes: int
    pixel_std: float


def render_page_thumbnail(
    pdf_path: str | Path,
    page_num_1based: int,
    output_path: str | Path,
    *,
    folio_label: str = "",
    dpi: int = 120,
    max_width: int | None = 800,
    allow_ocr_zone_raster: bool = False,
    allow_raster_only_in_ocr_zone: bool = False,
) -> RenderResult:
    """Render a PDF page strictly to RGB raster PNG via PyMuPDF without reading text.

    Default behavior refuses pages 3-100 unless explicit opt-in
    `allow_raster_only_in_ocr_zone=True` (or legacy `allow_ocr_zone_raster=True`)
    is supplied. Embedded OCR text extraction remains 100% hard-blocked.
    """
    allow_raster = bool(allow_ocr_zone_raster or allow_raster_only_in_ocr_zone)
    if is_blocked_ocr_page(page_num_1based) and not allow_raster:
        raise RuntimeError(
            f"Refusing to rasterize OCR-corrupted zone page {page_num_1based} by default "
            "(scan pages are 101-209 and cover pages are 1-2). Pass allow_raster_only_in_ocr_zone=True "
            "only for explicit raster-only inspection of raw scans."
        )
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    with SafeVoynichPDF(pdf_path) as pdf:
        guarded_page = pdf.page(page_num_1based)
        if max_width is not None:
            rect = guarded_page._page.rect
            base_scale = dpi / 72.0
            scaled_w = rect.width * base_scale
            scale = min(base_scale, max_width / rect.width) if scaled_w > max_width else base_scale
            pix = guarded_page.get_pixmap(matrix=pymupdf.Matrix(scale, scale), colorspace=pymupdf.csRGB, alpha=False)
        else:
            pix = guarded_page.get_pixmap(dpi=dpi, colorspace=pymupdf.csRGB, alpha=False)

        pix.save(str(out))
        arr = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, pix.n)
        pixel_std = float(np.std(arr))

    return RenderResult(
        page_num_1based=page_num_1based,
        folio_label=folio_label,
        output_path=out,
        width_px=int(pix.width),
        height_px=int(pix.height),
        channels=int(pix.n),
        file_size_bytes=out.stat().st_size,
        pixel_std=pixel_std,
    )


def extract_raw_scan_image(
    pdf_path: str | Path,
    page_num_1based: int,
    output_path: str | Path,
    *,
    folio_label: str = "",
    allow_raster_only_in_ocr_zone: bool = False,
) -> RenderResult:
    """Extract the largest native embedded raster scan XObject via doc.extract_image(xref).

    Never calls get_text(), get_textpage(), search_for(), or text-layer rendering.
    Pages 3-100 require explicit opt-in `allow_raster_only_in_ocr_zone=True`.
    """
    if is_blocked_ocr_page(page_num_1based) and not allow_raster_only_in_ocr_zone:
        raise RuntimeError(
            f"Refusing to extract raster from OCR-corrupted zone page {page_num_1based} by default. "
            "Pass allow_raster_only_in_ocr_zone=True for explicit raster-only inspection."
        )
    from PIL import Image
    import io

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    with SafeVoynichPDF(pdf_path) as pdf:
        guarded_page = pdf.page(page_num_1based)
        imgs = guarded_page._page.get_images(full=True)
        if not imgs:
            raise RuntimeError(f"No embedded scan image found on page {page_num_1based}")
        # Pick largest embedded raster image by pixel area (width * height)
        best = max(imgs, key=lambda item: int(item[2]) * int(item[3]))
        xref = int(best[0])
        extracted = pdf._doc.extract_image(xref)  # type: ignore[union-attr]
        raw_bytes = extracted["image"]
        with Image.open(io.BytesIO(raw_bytes)) as im:
            rgb = im.convert("RGB")
            rgb.save(str(out))
            arr = np.asarray(rgb, dtype=np.uint8)
            width_px, height_px = rgb.size
            channels = int(arr.shape[2]) if arr.ndim == 3 else 1
            pixel_std = float(np.std(arr))

    return RenderResult(
        page_num_1based=page_num_1based,
        folio_label=folio_label,
        output_path=out,
        width_px=int(width_px),
        height_px=int(height_px),
        channels=channels,
        file_size_bytes=out.stat().st_size,
        pixel_std=pixel_std,
    )


def audit_ocr_zone_scan_images(
    pdf_path: str | Path = DEFAULT_PDF_PATH,
    sample_pages: tuple[tuple[int, str], ...] = ((3, "f1r"), (5, "f2r"), (41, "f20r")),
) -> list[dict[str, Any]]:
    """Verify pages 3-100 hold full-resolution non-blank scan images while OCR text stays blocked."""
    from PIL import Image
    import io

    rows: list[dict[str, Any]] = []
    with SafeVoynichPDF(pdf_path) as pdf:
        for pno, folio in sample_pages:
            pg = pdf.page(pno)
            # Actively verify OCR text extraction hard-blocks on this page
            text_blocked = False
            try:
                pg.get_text()
            except RuntimeError:
                text_blocked = True
            imgs = pg._page.get_images(full=True)
            best = max(imgs, key=lambda item: int(item[2]) * int(item[3])) if imgs else None
            if best is None:
                rows.append(
                    {
                        "page_num_1based": pno,
                        "folio": folio,
                        "text_hard_blocked": text_blocked,
                        "has_embedded_scan": False,
                        "width_px": 0,
                        "height_px": 0,
                        "pixel_std": 0.0,
                        "non_blank_verified": False,
                    }
                )
                continue
            extracted = pdf._doc.extract_image(int(best[0]))  # type: ignore[union-attr]
            with Image.open(io.BytesIO(extracted["image"])) as im:
                arr = np.asarray(im.convert("RGB"), dtype=np.uint8)
                pstd = float(np.std(arr))
                w_px, h_px = im.size
            rows.append(
                {
                    "page_num_1based": pno,
                    "folio": folio,
                    "text_hard_blocked": text_blocked,
                    "has_embedded_scan": True,
                    "n_embedded_images": len(imgs),
                    "width_px": int(w_px),
                    "height_px": int(h_px),
                    "pixel_std": round(pstd, 3),
                    "non_blank_verified": bool(pstd > 20.0 and w_px >= 800 and h_px >= 1000),
                }
            )
    return rows


def render_verification_thumbnails(
    pdf_path: str | Path = DEFAULT_PDF_PATH,
    output_dir: str | Path = DEFAULT_THUMBNAIL_DIR,
) -> list[RenderResult]:
    """Render clean thumbnails of page 101 (f51r) and page 127 (f70v2)."""
    out_dir = Path(output_dir)
    targets = [
        (101, "f51r", out_dir / "page_101_f51r.png"),
        (127, "f70v2", out_dir / "page_127_f70v2.png"),
    ]
    results: list[RenderResult] = []
    for page_num, folio, out_path in targets:
        results.append(
            render_page_thumbnail(
                pdf_path=pdf_path,
                page_num_1based=page_num,
                output_path=out_path,
                folio_label=folio,
                dpi=300,
                max_width=800,
            )
        )
    return results


if __name__ == "__main__":
    rendered = render_verification_thumbnails()
    for res in rendered:
        print(
            f"Rendered page {res.page_num_1based} ({res.folio_label}) -> {res.output_path} | "
            f"{res.width_px}x{res.height_px}x{res.channels} px | "
            f"{res.file_size_bytes:,} bytes | pixel_std={res.pixel_std:.2f}"
        )
