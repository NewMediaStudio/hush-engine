"""Pictures are opened by a short list of types, and nothing stays readable under see-through parts."""

import platform

import pytest
from PIL import Image, ImageDraw, ImageFont

from hush_engine.pictures import checked_file, open_picture

NUMBER = "536-22-8145"      # invented


def erased(mode="RGBA"):
    """A page where the number was "erased" by making that part transparent."""
    page = Image.new("RGBA", (900, 300), (255, 255, 255, 255))
    try:
        font = ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", 40)
    except OSError:
        font = ImageFont.load_default(40)
    ImageDraw.Draw(page).text((40, 40), "Write to anna.ross@example.com", fill="black", font=font)
    ImageDraw.Draw(page).text((40, 180), "SSN " + NUMBER, fill="black", font=font)
    alpha = Image.new("L", page.size, 255)
    alpha.paste(0, (0, 150, 900, 300))
    page.putalpha(alpha)
    return page.convert(mode)


def dark_below(image):
    return image.convert("RGB").convert("L").crop((0, 150, 900, 300)).getextrema()[0] < 128


@pytest.mark.parametrize("mode", ["RGBA", "LA"])
def test_hidden_pixels_are_gone(tmp_path, mode):
    source = tmp_path / "erased.png"
    erased(mode).save(source)
    with Image.open(source) as before:
        assert dark_below(before)
    after = open_picture(source)
    assert after.mode == "RGB" and not dark_below(after)
    with checked_file(str(source)) as copy, Image.open(copy) as read:
        assert read.mode == "RGB" and not dark_below(read)


def test_one_transparent_color(tmp_path):
    """A palette or gray picture can name one color as transparent, and text can have that color."""
    for mode, ink in (("P", 1), ("L", 0), ("I;16", 7)):
        page = Image.new(mode, (200, 100), {"P": 0, "L": 255, "I;16": 65535}[mode])
        if mode == "P":
            page.putpalette([255, 255, 255, 0, 0, 0])
        page.paste(ink, (20, 20, 60, 60))
        source = tmp_path / f"{mode.replace(';', '')}.png"
        page.save(source, transparency=ink)
        after = open_picture(source)
        assert "transparency" not in after.info
        with checked_file(str(source)) as copy:
            assert copy != str(source)
            with Image.open(copy) as read:          # the search sees what will be saved
                assert "transparency" not in read.info and read.size == page.size


def test_solid_pictures_are_left_as_they_are(tmp_path):
    source = tmp_path / "solid.png"
    Image.new("RGB", (50, 50), "red").save(source)
    with checked_file(str(source)) as same:
        assert same == str(source)


@pytest.mark.parametrize("kind", ["TIFF", "BMP", "GIF", "PCX", "TGA", "WEBP", "PPM", "ICNS", "JPEG2000"])
def test_other_types_under_a_false_name_are_refused(tmp_path, kind):
    source = tmp_path / "invoice.png"
    try:
        Image.new("RGB", (64, 64), "white").save(source, kind)
    except (KeyError, OSError):
        pytest.skip("Pillow cannot write this type here")
    with pytest.raises(OSError):
        open_picture(source)


def test_a_photo_with_two_pictures_opens(tmp_path):
    source = tmp_path / "photo.jpg"
    first, second = Image.new("RGB", (64, 64), "white"), Image.new("RGB", (64, 64), "black")
    first.save(source, "MPO", save_all=True, append_images=[second])
    assert open_picture(source).getpixel((5, 5))[0] > 200


@pytest.mark.skipif(platform.system() != "Darwin", reason="needs macOS")
def test_the_saved_copy_keeps_nothing(tmp_path):
    from hush_engine.ui.file_router import FileRouter
    source, target = tmp_path / "erased.png", tmp_path / "out.png"
    erased().save(source)
    router = FileRouter()
    found = router.detect_pii_image(str(source), detect_faces=False)["detections"]
    assert any("anna.ross" in d["text"] for d in found)
    router.save_scrubbed_image(str(source), str(target), found, list(range(len(found))))
    with Image.open(target) as saved:
        assert saved.mode == "RGB" and not dark_below(saved)
