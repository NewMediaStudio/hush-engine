"""The same private text, written or placed differently."""

import platform
from concurrent.futures import ThreadPoolExecutor

import pytest
from PIL import Image, ImageDraw, ImageFont

from evaluation.documents import STRESS, stressed, synthetic
from hush_engine.detectors import PIIDetector

mac = pytest.mark.skipif(platform.system() != "Darwin", reason="needs macOS")


@pytest.fixture(scope="module")
def detector():
    return PIIDetector()


def covered(detector, text, value):
    chars = {i for e in detector.analyze_text(text) for i in range(e.start, e.end)}
    return set(range(text.index(value), text.index(value) + len(value))) <= chars


@pytest.mark.parametrize("how", sorted(STRESS))
def test_changes_keep_the_marked_text_in_place(how):
    for doc in synthetic("dev", 1):
        assert len(stressed(doc, how).text) == len(doc.text)


@pytest.mark.parametrize("text, value", [
    ("DEAR KWAME MENSAH, YOUR ORDER HAS SHIPPED.", "KWAME MENSAH"),
    ("Dear Genevieve Fernandez, your order has shipped.", "Genevieve Fernandez"),
    ("Please send the signed copies to our office at 8713 King\nRoad, Austin, TX 78727 before Friday.", "8713 King\nRoad, Austin, TX 78727"),
    ("Please send the signed copies to 120 Harbour View Drive, Boston, MA\n02143 before Friday.", "02143"),
])
def test_capitals_and_wrapped_lines(detector, text, value):
    assert covered(detector, text, value)


def test_lists_are_not_joined(detector):
    text = "Agenda for the quarterly planning meeting, room 12\nMain points\nBudget"
    assert not covered(detector, text, "Main points")


def test_pages_read_at_the_same_time_get_their_own_names(detector):
    """The pages of a PDF are scanned in parallel."""
    texts = [d.text for d in synthetic("dev", 2)]
    alone = [[(e.start, e.end, e.entity_type) for e in detector.analyze_text(t)] for t in texts]
    with ThreadPoolExecutor(4) as pool:
        together = list(pool.map(lambda t: [(e.start, e.end, e.entity_type) for e in detector.analyze_text(t)], texts * 3))
    assert together == alone * 3


@pytest.fixture(scope="module")
def router():
    from hush_engine.ui.file_router import FileRouter
    return FileRouter()


@mac
@pytest.mark.parametrize("as_pdf", [False, True])
@pytest.mark.parametrize("top", [12, 700, 1455])
def test_values_side_by_side_at_any_height(tmp_path, router, top, as_pdf):
    """A second filter looks at labels and at the top and bottom of the page."""
    page = Image.new("RGB", (1200, 1500), "white")
    font = ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", 26)
    ImageDraw.Draw(page).text((60, top), "Maria Lopez   Phone: (415) 555-0147   SSN: 482-91-4821", fill="black", font=font)
    ImageDraw.Draw(page).text((60, 400), "Some words in the middle of the page", fill="black", font=font)
    path = tmp_path / ("in.pdf" if as_pdf else "in.png")
    page.save(path)
    result = router.detect_pii_pdf(str(path)) if as_pdf else router.detect_pii_image(str(path), detect_faces=False)
    found = " | ".join(d["text"] for d in result["detections"])
    assert all(v in found for v in ("Maria Lopez", "555-0147", "482-91-4821")), found


def test_a_sure_match_keeps_its_confidence_in_a_page_header():
    from hush_engine.detectors.spatial_filter import apply_spatial_filtering, create_spatial_context
    page = create_spatial_context(600, 800, [{"text": "Maria Lopez", "bbox": (10, 5, 90, 15)}])
    sure, guess = apply_spatial_filtering([
        {"entity_type": "PERSON", "text": "Maria Lopez", "confidence": 0.85, "bbox": (10, 5, 90, 15)},
        {"entity_type": "PERSON", "text": "Quarterly", "confidence": 0.6, "bbox": (100, 5, 190, 15)}], page)
    assert sure["confidence"] == 0.85 and guess["confidence"] < 0.5
