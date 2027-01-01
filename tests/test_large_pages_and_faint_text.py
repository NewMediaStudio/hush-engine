"""Pages too large for the usual resolution, and small, faint text in a picture."""

import sys
from pathlib import Path

import pytest
from PIL import Image, ImageDraw, ImageFont

from hush_engine.detectors.known_words import known
from hush_engine.pdf.pdf_processor import MOST_PIXELS, PDFProcessor

FONT = "/System/Library/Fonts/Helvetica.ttc"
mac = pytest.mark.skipif(sys.platform != "darwin", reason="needs Apple's text recognition")


def _pdf(path, *inches):
    pages = []
    for w, h in inches:
        page = Image.new("RGB", (int(w * 50), int(h * 50)), "white")
        ImageDraw.Draw(page).rectangle((100, 100, 200, 150), fill="black")
        pages.append(page)
    pages[0].save(path, resolution=50, save_all=True, append_images=pages[1:])
    return str(path)


def test_a_very_large_page_is_rendered_smaller_and_keeps_its_size(tmp_path):
    from pdf2image import pdfinfo_from_path
    source, out = _pdf(tmp_path / "plan.pdf", (8.5, 11), (33.1, 46.8), (8.5, 11)), str(tmp_path / "out.pdf")
    pdf = PDFProcessor(dpi=400)
    pages = pdf.pdf_to_images(source)
    assert [p.info["dpi"][0] == 400 for p in pages] == [True, False, True]
    assert pages[0].size == (3400, 4400) and pages[1].width * pages[1].height <= MOST_PIXELS
    pdf.images_to_pdf(pages, out)
    before, after = (pdfinfo_from_path(p, first_page=1, last_page=3) for p in (source, out))
    for n in (1, 2, 3):
        a, b = (sorted(float(x) for x in i[f"Page    {n} size"].split()[:3:2]) for i in (before, after))
        assert a == pytest.approx(b, abs=1.5)


@mac
def test_private_text_on_a_very_large_page_is_covered(tmp_path):
    from hush_engine.ui.file_router import FileRouter
    page = Image.new("RGB", (3311, 4681), "white")
    ImageDraw.Draw(page).text((300, 400), "Name: Petra Quillfeather, petra.q@example.com", fill="black", font=ImageFont.truetype(FONT, 60))
    source, out = str(tmp_path / "a0.pdf"), str(tmp_path / "out.pdf")
    page.save(source, resolution=100)
    router = FileRouter()
    found = router.detect_pii_pdf(source)["detections"]
    assert any("petra.q@example.com" in d["text"] for d in found)
    router.save_scrubbed_pdf(source, out, found, list(range(len(found))))
    assert not [d for d in router.detect_pii_pdf(out)["detections"] if "petra" in d["text"].lower()]


@mac
def test_small_faint_text_is_read():
    from hush_engine.ocr.vision_ocr import VisionOCR
    picture = Path(__file__).parent / "data/samples/exports/spreadsheet.png"
    top = [d.text for d in VisionOCR().extract_text(str(picture)) if d.bbox[1] < 56]
    assert any("04/12/1988" in t for t in top)


def test_a_phone_number_cut_short_by_its_column():
    text = "(212) 555-01..."
    assert [(text[m.start:m.end], m.entity_type) for m in known(text, [])] == [("(212) 555-01", "PHONE_NUMBER")]
