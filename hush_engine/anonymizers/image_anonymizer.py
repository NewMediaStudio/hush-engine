"""
Image anonymization - Redact or blur sensitive regions
"""

from typing import List, Optional, Tuple

from PIL import Image, ImageColor, ImageDraw, ImageFilter, ImageFont


class ImageAnonymizer:
    """
    Anonymizes images by redacting or blurring detected text regions
    """

    def __init__(self, method: str = "black_bar"):
        """
        Initialize anonymizer

        Args:
            method: "black_bar" or "blur"
        """
        self.method = method

    def redact_regions(
        self,
        image: Image.Image,
        bboxes: List[Tuple[float, float, float, float]],
        color: Optional[str] = None,
        labels: Optional[List[Optional[str]]] = None
    ) -> Image.Image:
        """
        Redact specified regions in an image

        Args:
            image: PIL Image object
            bboxes: List of bounding boxes (x1, y1, x2, y2)
            color: Bar color such as "#1A2B3C" (default black). Any alpha is
                ignored: a translucent bar would leave the text readable.
            labels: Text to write on each bar, such as the last four digits

        Returns:
            Anonymized image
        """
        img_copy = image.copy()

        if self.method == "black_bar":
            return self._write_labels(self._black_bar_redaction(img_copy, bboxes, color), bboxes, labels, color)
        elif self.method == "blur":
            return self._blur_redaction(img_copy, bboxes)
        else:
            raise ValueError(f"Unknown method: {self.method}")

    def _black_bar_redaction(
        self,
        image: Image.Image,
        bboxes: List[Tuple[float, float, float, float]],
        color: Optional[str] = None
    ) -> Image.Image:
        """Draw opaque rectangles over regions"""
        fill = ImageColor.getrgb(color)[:3] if color else (0, 0, 0)
        if image.mode not in ("RGB", "RGBA"):
            # Palette and grayscale images cannot hold an arbitrary color
            image = image.convert("RGBA" if "transparency" in image.info else "RGB")
        draw = ImageDraw.Draw(image)

        for bbox in bboxes:
            draw.rectangle(bbox, fill=fill)

        return image

    @staticmethod
    def _write_labels(image, bboxes, labels, color):
        if not labels or not any(labels):
            return image
        r, g, b = ImageColor.getrgb(color)[:3] if color else (0, 0, 0)
        ink = "black" if 0.299 * r + 0.587 * g + 0.114 * b > 140 else "white"
        draw = ImageDraw.Draw(image)

        def overlap(p, q):
            w, h = min(p[2], q[2]) - max(p[0], q[0]), min(p[3], q[3]) - max(p[1], q[1])
            smaller = min((x[2] - x[0]) * (x[3] - x[1]) for x in (p, q))
            return w > 0 and h > 0 and w * h > 0.3 * smaller

        for i, (box, label) in enumerate(zip(bboxes, labels)):
            # Where another bar hides the same place completely, nothing is written
            if not label or any(overlap(box, other) and labels[j] != label for j, other in enumerate(bboxes) if j != i):
                continue
            width, height = box[2] - box[0], box[3] - box[1]
            size = max(6, height * 0.7)
            size = max(6, min(size, size * width * 0.94 / max(1, draw.textlength(label, font=ImageFont.load_default(size)))))
            draw.text(((box[0] + box[2]) / 2, (box[1] + box[3]) / 2), label, fill=ink,
                      font=ImageFont.load_default(size), anchor="mm")
        return image

    def _blur_redaction(
        self,
        image: Image.Image,
        bboxes: List[Tuple[float, float, float, float]]
    ) -> Image.Image:
        """Apply Gaussian blur to regions"""
        # Create a mask for the regions to blur
        mask = Image.new("L", image.size, 0)
        mask_draw = ImageDraw.Draw(mask)

        for bbox in bboxes:
            mask_draw.rectangle(bbox, fill=255)

        # Blur the entire image
        blurred = image.filter(ImageFilter.GaussianBlur(radius=20))

        # Composite: use blurred version only where mask is white
        result = Image.composite(blurred, image, mask)

        return result
