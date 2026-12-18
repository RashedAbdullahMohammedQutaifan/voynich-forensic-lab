"""Verify OCR hard-block on pages 3-100 and clean PyMuPDF rasterization of pages 101 & 127."""

from __future__ import annotations

from pathlib import Path
import pytest

from voynich_lab.pdf_raster import (
    DEFAULT_PDF_PATH,
    DEFAULT_THUMBNAIL_DIR,
    SafeVoynichPDF,
    assert_text_extraction_allowed,
    extract_page_text_guarded,
    render_page_thumbnail,
    render_verification_thumbnails,
)

PNG_MAGIC = b"\x89PNG\r\n\x1a\n"


@pytest.mark.parametrize("blocked_page", [3, 4, 25, 50, 99, 100])
def test_ocr_text_extraction_hard_blocked_pages_3_to_100(blocked_page: int) -> None:
    with pytest.raises(RuntimeError, match="strictly prohibited"):
        assert_text_extraction_allowed(blocked_page)

    with pytest.raises(RuntimeError, match="strictly prohibited"):
        extract_page_text_guarded(DEFAULT_PDF_PATH, blocked_page)

    with SafeVoynichPDF(DEFAULT_PDF_PATH) as pdf:
        pg = pdf.page(blocked_page)
        with pytest.raises(RuntimeError, match="strictly prohibited"):
            pg.get_text()
        with pytest.raises(RuntimeError, match="strictly prohibited"):
            pg.get_textpage()
        with pytest.raises(RuntimeError, match="strictly prohibited"):
            pg.search_for("sand")


def test_default_raster_refuses_ocr_corrupted_zone(tmp_path: Path) -> None:
    with pytest.raises(RuntimeError, match="OCR-corrupted zone"):
        render_page_thumbnail(DEFAULT_PDF_PATH, 50, tmp_path / "p50.png")


def test_clean_raster_thumbnails_page_101_and_page_127(tmp_path: Path) -> None:
    # Verify both freshly rendered thumbnails and persisted data/processed/thumbnails/
    results = render_verification_thumbnails(DEFAULT_PDF_PATH, tmp_path)
    assert len(results) == 2
    by_page = {r.page_num_1based: r for r in results}
    assert set(by_page.keys()) == {101, 127}
    assert by_page[101].folio_label == "f51r"
    assert by_page[127].folio_label == "f70v2"

    for r in results:
        assert r.output_path.exists()
        raw_head = r.output_path.read_bytes()[:8]
        assert raw_head == PNG_MAGIC
        assert r.width_px >= 200 and r.height_px >= 200
        assert r.channels == 3
        assert r.pixel_std > 10.0, "Rendered thumbnail appears blank or uniform"

    # Also verify canonical persisted thumbnails exist
    assert (DEFAULT_THUMBNAIL_DIR / "page_101_f51r.png").exists()
    assert (DEFAULT_THUMBNAIL_DIR / "page_127_f70v2.png").exists()
