"""No letter of a match may show beside its box, in images or PDFs."""

import platform

import pytest
from PIL import Image, ImageChops, ImageDraw, ImageFont

pytestmark = pytest.mark.skipif(platform.system() != "Darwin", reason="text recognition needs macOS")

FONTS = ["Helvetica.ttc", "Times.ttc", "Courier.ttc", "Menlo.ttc"]
LINES = [("Email: ", "sarah.mitchell@example.com"), ("WWW MMM email ", "lilli.fillit@example.com"),
         ("illicit little file: ", "mammoth.wowman@example.com"), ("Reach me at ", "tim.w@example.com"),
         ("Card on file is ", "4111 1111 1111 1111")]


@pytest.fixture(scope="module")
def router():
    from hush_engine.ui.file_router import FileRouter
    return FileRouter()


def draw(font_name, size):
    """The page, and a second page with only the private text on it."""
    font = ImageFont.truetype(f"/System/Library/Fonts/{font_name}", size)
    page, private = Image.new("L", (1500, 700), 255), Image.new("L", (1500, 700), 255)
    for i, (label, secret) in enumerate(LINES):
        at = (80, 60 + i * 120)
        ImageDraw.Draw(page).text(at, label + secret, fill=0, font=font)
        ImageDraw.Draw(private).text((80 + font.getlength(label), at[1]), secret, fill=0, font=font)
    return page, private


def ink(image):
    return image.convert("L").point(lambda v: 255 if v < 128 else 0)


def assert_nothing_shows(redacted, private, where):
    left = ImageChops.multiply(ink(redacted), ink(private))
    assert left.getbbox() is None, f"{where}: part of a match is still visible"


@pytest.mark.parametrize("size", [18, 36])
@pytest.mark.parametrize("font", FONTS)
def test_image(tmp_path, router, font, size):
    page, private = draw(font, size)
    page.save(tmp_path / "in.png")
    found = router.detect_pii_image(str(tmp_path / "in.png"), detect_faces=False)["detections"]
    router.save_scrubbed_image(str(tmp_path / "in.png"), str(tmp_path / "out.png"), found,
                               list(range(len(found))), redaction_color="#FFFFFF")
    assert_nothing_shows(Image.open(tmp_path / "out.png"), private, font)


@pytest.mark.parametrize("font", FONTS)
def test_every_line_is_read(tmp_path, router, font):
    """Apple's accurate mode alone reads one of these five lines in Courier."""
    draw(font, 36)[0].save(tmp_path / "in.png")
    assert len(router.ocr.extract_text(str(tmp_path / "in.png"))) == len(LINES)


@pytest.mark.parametrize("font", FONTS)
def test_pdf(tmp_path, router, font):
    pdf2image = pytest.importorskip("pdf2image")
    page, private = draw(font, 36)
    page.convert("RGB").save(tmp_path / "in.pdf", resolution=150)
    found = router.detect_pii_pdf(str(tmp_path / "in.pdf"))["detections"]
    router.save_scrubbed_pdf(str(tmp_path / "in.pdf"), str(tmp_path / "out.pdf"), found,
                             list(range(len(found))), redaction_color="#FFFFFF")
    out = pdf2image.convert_from_path(str(tmp_path / "out.pdf"))[0].resize(page.size)
    assert_nothing_shows(out, private, f"{font} PDF")


def test_text_after_the_match_stays_readable(tmp_path, router):
    font = ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", 36)
    page = Image.new("L", (1500, 200), 255)
    ImageDraw.Draw(page).text((80, 80), "Write to tim.w@example.com before the meeting", fill=0, font=font)
    page.save(tmp_path / "in.png")
    found = router.detect_pii_image(str(tmp_path / "in.png"), detect_faces=False)["detections"]
    box = next(d["bbox"] for d in found if d["entity_type"] == "EMAIL_ADDRESS")
    before, after = 80 + font.getlength("Write to"), 80 + font.getlength("Write to tim.w@example.com ")
    assert before - 4 < box[0] and box[2] < after + 4


@pytest.mark.parametrize("read, fixed", [
    ("Card 411l 111l 111l 111l", "Card 4111 1111 1111 1111"),
    ("SSN 482-9I-482|", "SSN 482-91-4821"),
    ("Call 2O1-555-O147", "Call 201-555-0147"),
    ("Il 2024 IO 12", "Il 2024 IO 12"),
    ("Ill II OO", "Ill II OO"),
])
def test_letters_misread_for_digits(read, fixed):
    from hush_engine.ocr.vision_ocr import _fix_digits
    assert _fix_digits(read) == fixed
