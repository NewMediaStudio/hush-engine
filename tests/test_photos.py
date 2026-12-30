"""Photos from a phone: .heic files, and pictures taken with the phone turned."""

import platform

import pytest
from PIL import Image, ImageDraw, ImageFont, ImageOps

pytestmark = pytest.mark.skipif(platform.system() != "Darwin", reason="needs macOS")
SECRET = "sarah.mitchell@example.com"
# How the camera stores an upright picture under each orientation tag
STORED = {1: None, 3: Image.Transpose.ROTATE_180, 6: Image.Transpose.ROTATE_90, 8: Image.Transpose.ROTATE_270}


@pytest.fixture(scope="module")
def router():
    from hush_engine.ui.file_router import FileRouter
    return FileRouter()


def draw():
    font = ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", 36)
    page, private = Image.new("RGB", (900, 300), "white"), Image.new("L", (900, 300), 255)
    ImageDraw.Draw(page).text((40, 100), "Email: " + SECRET, fill="black", font=font)
    ImageDraw.Draw(private).text((40 + font.getlength("Email: "), 100), SECRET, fill=0, font=font)
    return page, private


def hide(router, source, target):
    found = router.detect_pii_image(str(source), detect_faces=False)["detections"]
    assert any(d["text"] == SECRET for d in found)
    router.save_scrubbed_image(str(source), str(target), found, list(range(len(found))), redaction_color="#FFFFFF")
    return Image.open(target)


def assert_hidden_and_upright(result, private, label_shows=True):
    assert result.size == private.size
    dark = result.convert("L").point(lambda v: 255 if v < 128 else 0)
    assert dark.getbbox() is not None or not label_shows
    assert Image.composite(dark, Image.new("L", dark.size, 0), private.point(lambda v: 255 if v < 128 else 0)).getbbox() is None


@pytest.mark.parametrize("orientation", STORED)
def test_turned_photo(tmp_path, router, orientation):
    page, private = draw()
    exif = Image.Exif()
    exif[0x0112] = orientation
    stored = page if STORED[orientation] is None else page.transpose(STORED[orientation])
    stored.save(tmp_path / "in.jpg", exif=exif, quality=95)
    assert ImageOps.exif_transpose(Image.open(tmp_path / "in.jpg")).size == page.size
    result = hide(router, tmp_path / "in.jpg", tmp_path / "out.jpg")
    # In a sideways line Vision gives no letter positions, so the box takes the whole line
    assert_hidden_and_upright(result, private, label_shows=orientation in (1, 3))
    assert not dict(result.getexif())


def test_heic(tmp_path, router):
    page, private = draw()
    page.save(tmp_path / "in.heic")
    assert (tmp_path / "in.heic").read_bytes()[4:8] == b"ftyp"
    assert_hidden_and_upright(hide(router, tmp_path / "in.heic", tmp_path / "out.heic"), private)
    assert router.detect_file_type("photo.HEIC") == "image"


def test_a_broken_heic_is_refused(tmp_path, router):
    (tmp_path / "in.heic").write_bytes(b"\0\0\0\x18ftypheic" + b"\0" * 40)
    with pytest.raises(OSError):
        router.detect_pii_image(str(tmp_path / "in.heic"), detect_faces=False)
