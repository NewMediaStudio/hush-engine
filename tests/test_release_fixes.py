"""Regression tests for release-blocking bugs found in December 2026."""

import re
import socket
import subprocess
import sys
import zipfile
from pathlib import Path
from unittest import mock

import pytest
from PIL import Image

from hush_engine.anonymizers import ImageAnonymizer
from hush_engine.detection_config import VERSION
from hush_engine.detectors import PIIDetector
from hush_engine.preprocessing.text_normalizer import normalize_with_offsets
from hush_engine.ui.file_router import FileRouter, PDFPageError, without_metadata

ROOT = Path(__file__).parent.parent


@pytest.fixture(scope="module")
def detector():
    return PIIDetector()


def test_detection_makes_no_network_connection(detector):
    """A stalled download used to hang detection of any email address."""
    with mock.patch.object(socket.socket, "connect", side_effect=AssertionError("network used")):
        with mock.patch("socket.getaddrinfo", side_effect=AssertionError("network used")):
            found = detector.analyze_text("Write to maria.gonzalez@example.co.uk or see https://example.org/x")
    assert any(e.entity_type == "EMAIL_ADDRESS" for e in found)


def test_email_validation_still_rejects_fake_domains(detector):
    found = detector.analyze_text("the value is foo@bar.notarealtld")
    assert not any(e.entity_type == "EMAIL_ADDRESS" and e.pattern_name is None for e in found)


@pytest.mark.parametrize("text", [
    "Name:   Maria  Gonzalez \t maria.gonzalez@example.com",
    "\u200bMail\u200b maria.gonzalez\u200b@example.com now",
    "Mail ｍａｒｉａ．ｇｏｎｚａｌｅｚ＠example.com now",
    "Cafe\u0301   \ufb01le from maria.gonzalez@example.com",
])
def test_positions_refer_to_the_callers_text(detector, text):
    found = detector.analyze_text(text)
    emails = [e for e in found if e.entity_type == "EMAIL_ADDRESS"]
    assert emails
    for e in found:
        assert e.text == text[e.start:e.end]
    covered = text[min(e.start for e in emails):max(e.end for e in emails)]
    assert normalize_with_offsets(covered)[0] == "maria.gonzalez@example.com"


@pytest.mark.parametrize("text", ["", "plain", "a  b", "\t", "ﬁ½ — x\u200b", "각\u1100\u1161", "e\u0301e\u0301", "a\u00a0 \n  b"])
def test_offset_map_is_ordered_and_covers_the_text(text):
    normalized, offsets = normalize_with_offsets(text)
    if offsets is None:
        assert normalized == text
        return
    spans = [offsets.to_original(i, i + 1) for i in range(len(normalized))]
    assert all(0 <= s < e <= len(text) for s, e in spans)
    assert spans == sorted(spans)


def test_failed_pdf_page_is_not_silently_dropped():
    router = FileRouter()
    pages = [Image.new("RGB", (20, 20)) for _ in range(3)]
    router._pdf_processor = mock.Mock(dpi=400, pdf_to_images=mock.Mock(return_value=pages))

    def process(page_num, image, *_args):
        if page_num == 2:
            raise RuntimeError("OCR crashed")
        return page_num, [], [], (20.0, 20.0)

    with mock.patch.object(router, "_process_pdf_page", side_effect=process), \
            mock.patch("hush_engine.ui.file_router.extract_pdf_text_blocks", return_value=[]):
        with pytest.raises(PDFPageError, match=r"page\(s\) 2") as caught:
            router.detect_pii_pdf("x.pdf")
        assert caught.value.failed_pages == [{"page": 2, "error": "OCR crashed"}]
        report = router.detect_pii_pdf("x.pdf", on_page_error="report")
    assert [f["page"] for f in report["failed_pages"]] == [2]


@pytest.mark.parametrize("mode", ["RGB", "RGBA", "L", "P"])
def test_redaction_color_is_opaque(mode):
    image = Image.new("RGB", (10, 10), "white").convert(mode)
    result = ImageAnonymizer().redact_regions(image, [(2, 2, 6, 6)], color="#1A2B3C10")
    assert result.convert("RGBA").getpixel((4, 4)) == (0x1A, 0x2B, 0x3C, 255)


def test_saved_image_has_no_metadata():
    image = Image.new("RGB", (4, 4))
    image.info.update(exif=b"Exif\x00\x00author", xmp=b"<x/>", Author="Jane Doe")
    assert without_metadata(image).info == {}


def test_documented_imports_work():
    from hush_engine import DetectionConfig, get_config  # noqa: F401


def test_rpc_reports_version():
    code = (
        "import hush_engine.rpc_server as r, sys\n"
        "s = r.RPCServer.__new__(r.RPCServer); s.rate_limiter = r.RateLimiter()\n"
        "out = s.handle_request({'id': 1, 'method': 'getVersion'})\n"
        "r._rpc_stdout.write(out['result']); r._rpc_stdout.flush()\n"
    )
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, cwd=ROOT, check=True)
    assert out.stdout.strip() == VERSION
    assert re.fullmatch(r"\d+\.\d+\.\d+", VERSION)


def test_wheel_contains_models(tmp_path):
    """Everything the engine loads at runtime has to ship in the wheel."""
    pytest.importorskip("build")
    import shutil
    source = tmp_path / "src"
    shutil.copytree(ROOT / "hush_engine", source / "hush_engine", ignore=shutil.ignore_patterns("__pycache__"))
    for name in ("pyproject.toml", "README.md", "LICENSE"):
        shutil.copy(ROOT / name, source / name)
    subprocess.run([sys.executable, "-m", "build", "--wheel", "--no-isolation", "--skip-dependency-check", "-o", str(tmp_path), str(source)],
                   check=True, capture_output=True)
    wheel = next(tmp_path.glob("*.whl"))
    names = set(zipfile.ZipFile(wheel).namelist())
    models = {f"hush_engine/models/lgbm/{p.name}" for p in (ROOT / "hush_engine/models/lgbm").glob("*.txt")}
    assert models and models <= names
    assert wheel.name.startswith(f"hush_engine-{VERSION}-")


def test_engine_is_loaded_once():
    """Bare imports used to load a second engine, so an RPC locale change was ignored."""
    code = (
        "import sys, hush_engine.ui.file_router as f\n"
        "from hush_engine.locale_manager import get_locale_manager\n"
        "f._get_pii_detector_class()\n"
        "assert not {'detectors', 'locale_manager'} & set(sys.modules)\n"
        "assert f.get_locale_manager() is get_locale_manager()\n"
    )
    subprocess.run([sys.executable, "-c", code], check=True, cwd=ROOT)
