"""
Image anonymization - Redact or blur sensitive regions
"""

from typing import List, Optional, Tuple

from PIL import Image, ImageColor, ImageDraw, ImageFilter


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
        color: Optional[str] = None
    ) -> Image.Image:
        """
        Redact specified regions in an image

        Args:
            image: PIL Image object
            bboxes: List of bounding boxes (x1, y1, x2, y2)
            color: Bar color such as "#1A2B3C" (default black). Any alpha is
                ignored: a translucent bar would leave the text readable.

        Returns:
            Anonymized image
        """
        img_copy = image.copy()

        if self.method == "black_bar":
            return self._black_bar_redaction(img_copy, bboxes, color)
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
