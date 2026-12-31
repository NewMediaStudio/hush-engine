"""macOS sometimes refuses to read a picture. One refusal is tried again, two stop the scan."""

import subprocess
import sys

import pytest
from PIL import Image, ImageDraw

pytestmark = pytest.mark.skipif(sys.platform != "darwin", reason="Apple Vision")


class Refuses:
    """Stands in for Vision's handler: refuses the first calls, then passes them on."""

    def __init__(self, vision, times):
        self.real, self.left, self.calls = vision.VNImageRequestHandler, times, 0

    def alloc(self):
        return self

    def initWithCIImage_options_(self, image, options):
        self.handler = self.real.alloc().initWithCIImage_options_(image, options)
        return self

    def performRequests_error_(self, requests, error):
        self.calls += 1
        if self.left:
            self.left -= 1
            return False, None
        return self.handler.performRequests_error_(requests, error)


@pytest.fixture
def refuse(monkeypatch):
    import Vision

    from hush_engine import vision_request
    monkeypatch.setattr(vision_request, "WAIT", 0)

    def start(times):
        handler = Refuses(Vision, times)
        monkeypatch.setattr(Vision, "VNImageRequestHandler", handler)
        return handler
    return start


def page():
    image = Image.new("RGB", (900, 200), "white")
    ImageDraw.Draw(image).text((40, 70), "Meeting notes for Monday", fill="black", font_size=48)
    return image


def read(tmp_path):
    from hush_engine.ocr import VisionOCR
    path = tmp_path / "page.png"
    page().save(path)
    return " ".join(d.text for d in VisionOCR().extract_text(str(path)))


def checks():
    from hush_engine.detectors.barcode_detector import BarcodeDetector
    from hush_engine.detectors.face_detector import FaceDetector
    from hush_engine.detectors.qr_detector import QRDetector
    return FaceDetector().detect_faces, QRDetector().detect_qr_codes, BarcodeDetector().detect_barcodes


def test_text_is_read_after_one_refusal(tmp_path, refuse, capfd):
    handler = refuse(1)
    assert "Monday" in read(tmp_path)
    assert handler.calls > 1
    assert "try 1 of 2" in capfd.readouterr().err


def test_two_refusals_stop_the_scan(tmp_path, refuse):
    handler = refuse(99)
    with pytest.raises(RuntimeError, match="Text recognition failed"):
        read(tmp_path)
    assert handler.calls == 2


@pytest.mark.parametrize("which", [0, 1, 2], ids=["faces", "qr", "barcodes"])
def test_other_checks_do_the_same(refuse, which):
    check = checks()[which]
    refuse(1)
    assert check(page()) == []
    refuse(99)
    with pytest.raises(RuntimeError, match="could not be checked"):
        check(page())


def test_a_python_takes_its_own_name_before_vision():
    """Pythons that share a name spoil each other's copy of Apple's text model."""
    code = ("from PIL import Image; from hush_engine.detectors.face_detector import FaceDetector as F; "
            "F().detect_faces(Image.new('RGB', (50, 50))); "
            "from Foundation import NSBundle as B, NSProcessInfo as N; "
            "print(B.mainBundle().bundleIdentifier() or N.processInfo().processName())")
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=300)
    name = done.stdout.strip().splitlines()[-1]
    assert name.startswith("hush-engine-") or "python" not in name.lower(), done.stderr[-500:]
