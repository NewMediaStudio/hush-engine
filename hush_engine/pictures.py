"""Opens the pictures people hand in: only the types Hush reads, and with nothing left under see-through parts."""

import os
from contextlib import contextmanager

from PIL import Image

from .heic import register

register()

# Pillow picks a decoder by what is in the file, not by its name. Without a list it would try all of its forty or so.
_TYPES = ("PNG", "JPEG", "HEIC", "HEIF")


def _see_through(image) -> bool:
    return "A" in image.getbands() or "a" in image.getbands() or "transparency" in image.info


def open_picture(path):
    """The picture in `path`, without transparency.

    Transparent pixels keep their colors, so text somebody "erased" that way is still in the file. It is
    replaced by white here, for the search and for the saved copy.
    """
    Image.init()
    image = Image.open(path, formats=[t for t in _TYPES if t in Image.OPEN])
    if not _see_through(image):
        return image
    image.load()
    exif, profile = image.getexif(), image.info.get("icc_profile")
    if image.mode.startswith(("I", "F")):       # 16 bits: one gray value stands for "transparent"
        flat = image.copy()
    else:
        layer = image.convert("RGBA")
        flat = Image.new("RGB", image.size, "white")
        flat.paste(layer, mask=layer.getchannel("A"))
    flat.info = {"icc_profile": profile} if profile else {}
    flat._exif = exif                           # says how the camera was held
    return flat


@contextmanager
def checked_file(path):
    """A file that Apple's text recognition can read: `path` itself, or a copy without transparency."""
    image = open_picture(path)
    if getattr(image, "filename", None):        # opened as it is
        image.close()
        yield path
        return
    from .ui.file_router import create_secure_temp_file
    copy = create_secure_temp_file(".png")
    try:
        image.info.pop("icc_profile", None)
        image.save(copy, "PNG", compress_level=1)
        yield copy
    finally:
        os.unlink(copy)
