"""Vision misses most of a very large page, or puts text in the wrong place, and gives no error."""

import sys
from difflib import SequenceMatcher

import pytest
from PIL import Image, ImageDraw, ImageFont

pytestmark = pytest.mark.skipif(sys.platform != "darwin", reason="Apple Vision")

WORDS = ["Alpha", "Delta", "Echo", "Hotel", "Lima", "Oscar", "Sierra", "Victor"]


@pytest.mark.parametrize("size", [(9360, 13240), (10298, 14557), (14557, 10298)], ids=["A1", "A0", "A0 sideways"])
def test_text_is_read_where_it_stands(size):
    """Older macOS may get a character wrong, but every line is covered from end to end.

    The last word stands across the strip where two parts of the picture meet.
    """
    from hush_engine.ocr import VisionOCR
    image, font = Image.new("RGB", size, "white"), ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", 44)
    places = [(400 + i % 3 * (size[0] - 2000) // 2, 150 + i * (size[1] - 400) // 7) for i in range(7)] + [(3300, 4980)]
    expected = {}
    for word, place in zip(WORDS, places, strict=True):
        text = f"{word} station {1200 + len(expected)}, a line of ordinary length on a large plan"
        ImageDraw.Draw(image).text(place, text, fill="black", font=font)
        expected[text] = ImageDraw.Draw(image).textbbox(place, text, font=font)
    lines = VisionOCR().extract_text_from_image(image)
    for text, (left, top, right, bottom) in expected.items():
        assert any(SequenceMatcher(None, line.text, text).ratio() > 0.9 and line.bbox[0] <= left + 8 and line.bbox[1] <= top + 8
                   and line.bbox[2] >= right - 8 and line.bbox[3] >= bottom - 8 and line.bbox[3] - line.bbox[1] < 150
                   for line in lines), (size, text, [
                       (line.text[:22], line.confidence, [round(x) for x in line.bbox]) for line in lines
                       if abs(line.bbox[1] - top) < 60])



def test_a_line_longer_than_a_part():
    """It is cut twice, and read in one piece all the same."""
    from hush_engine.ocr import VisionOCR
    image, font = Image.new("RGB", (14557, 10298), "white"), ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", 90)
    text, place = "North wing, drawn by the office in Leeds, second floor. " * 3 + "Key held by Marta Lindqvist", (300, 5100)
    ImageDraw.Draw(image).text(place, text, fill="black", font=font)
    box = ImageDraw.Draw(image).textbbox(place, text, font=font)
    assert box[2] - box[0] > 7000
    lines = VisionOCR().extract_text_from_image(image)
    assert any("held by Marta Lindqvist" in line.text for line in lines), lines
    for x in range(int(box[0]) + 10, int(box[2]) - 10, 50):
        assert any(line.bbox[0] <= x <= line.bbox[2] and line.bbox[1] <= box[1] + 8 and line.bbox[3] >= box[3] - 8 for line in lines), x

def test_a_line_the_parts_miss_is_still_covered(monkeypatch):
    """macOS 26 drops some lines in the parts. The smaller whole picture has them, with a box a little too narrow."""
    from hush_engine.ocr import VisionOCR
    read = VisionOCR._read_area

    def forgetful(self, picture, area, height, level=None):
        lines = read(self, picture, area, height, level)
        return lines if area[2] - area[0] < 4000 else [d for d in lines if not d.text.startswith(("Hotel", "Lima"))]
    monkeypatch.setattr(VisionOCR, "_read_area", forgetful)
    test_text_is_read_where_it_stands((10298, 14557))

def test_qr_code_is_found_where_it_stands():
    from Foundation import NSData
    from Quartz import CIContext, CIFilter

    from hush_engine.detectors.qr_detector import QRDetector
    text = b"https://example.com/ticket/48213"
    drawn = CIFilter.filterWithName_("CIQRCodeGenerator")
    drawn.setValue_forKey_(NSData.dataWithBytes_length_(text, len(text)), "inputMessage")
    drawn = drawn.outputImage()
    side, pixels = int(drawn.extent().size.width), bytearray(4 * int(drawn.extent().size.width) ** 2)
    CIContext.context().render_toBitmap_rowBytes_bounds_format_colorSpace_(drawn, pixels, 4 * side, drawn.extent(), 264, None)
    code = Image.frombytes("RGBA", (side, side), bytes(pixels)).convert("L").resize((620, 620), Image.NEAREST)
    page = Image.new("RGB", (10298, 14557), "white")
    page.paste(code, (7000, 11000))
    (found,) = QRDetector().detect_qr_codes(page)
    left, top = found.bbox[:2]
    assert abs(left - 7000) < 120 and abs(top - 11000) < 120, found.bbox


def test_a_box_too_low_for_its_text_is_not_trusted():
    """macOS 15 gave this box for a line whose letters are about 45 pixels high."""
    from hush_engine.ocr.vision_ocr import TextDetection, _sure
    text = "Delta station 1201. a line of ordinary length on a large plan"
    assert not _sure(TextDetection(text, 1.0, (4046, 1991, 5230, 2018), []))
    assert _sure(TextDetection(text, 1.0, (4046, 1984, 5230, 2035), []))


def test_the_end_of_a_line_does_not_stand_for_all_of_it():
    from hush_engine.ocr.vision_ocr import _hidden_by
    line, end = (4529, 8239, 5690, 8290), (4944, 8240, 5697, 8284)
    assert _hidden_by(end, line)
    assert not _hidden_by(line, end)
