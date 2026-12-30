"""Lets Pillow open and save iPhone photos (.heic) with Apple's own decoder.

Nothing to install on a Mac. Elsewhere, or if this fails, `pillow-heif` is used
when present (`pip install hush-engine[heic]`), and otherwise a .heic file
raises Pillow's usual error, so it is never passed off as checked.
"""

from io import BytesIO

from PIL import Image, ImageFile

_ORIENTATION = 0x0112


def _is_heic(start: bytes) -> bool:
    return start[4:8] == b"ftyp" and start[8:12] in (b"heic", b"heix", b"hevc", b"hevx", b"heim", b"heis", b"mif1", b"msf1")


def _convert(data: bytes, to: str):
    """The first picture in `data`, as bytes of another type, and its orientation."""
    import Quartz
    from Foundation import NSData, NSMutableData
    source = Quartz.CGImageSourceCreateWithData(NSData.dataWithBytes_length_(data, len(data)), None)
    picture = source and Quartz.CGImageSourceCreateImageAtIndex(source, 0, None)
    if picture is None:
        raise OSError("this image could not be decoded")
    properties = Quartz.CGImageSourceCopyPropertiesAtIndex(source, 0, None) or {}
    out = NSMutableData.data()
    target = Quartz.CGImageDestinationCreateWithData(out, to, 1, None)
    if target is None:
        raise OSError(f"this Mac cannot write {to}")
    # Only the pixels are passed on: no location, date or device
    Quartz.CGImageDestinationAddImage(target, picture, None)
    if not Quartz.CGImageDestinationFinalize(target):
        raise OSError(f"could not write {to}")
    return bytes(out), int(properties.get(Quartz.kCGImagePropertyOrientation, 1))


class HeicImageFile(ImageFile.ImageFile):
    format = "HEIC"
    format_description = "iPhone photo"

    def _open(self):
        if not _is_heic(self.fp.read(12)):
            raise SyntaxError("not a HEIC file")
        self.fp.seek(0)
        png, orientation = _convert(self.fp.read(), "public.png")
        picture = Image.open(BytesIO(png))
        picture.load()
        self._mode, self._size = picture.mode, picture.size
        self.im = picture.im
        self.tile = []
        self.getexif()[_ORIENTATION] = orientation


def _save(image, fp, filename):
    png = BytesIO()
    plain = image.convert("RGB")
    plain.info = {}
    plain.save(png, "PNG")
    fp.write(_convert(png.getvalue(), "public.heic")[0])


def register() -> None:
    try:
        import Quartz  # noqa: F401
    except ImportError:
        try:
            from pillow_heif import register_heif_opener
            register_heif_opener()
        except ImportError:
            pass
        return
    Image.register_open(HeicImageFile.format, HeicImageFile, _is_heic)
    Image.register_save(HeicImageFile.format, _save)
    Image.register_extensions(HeicImageFile.format, [".heic", ".heif"])
