"""
Apple Vision Framework wrapper for OCR
Uses hardware-accelerated text recognition on Apple Silicon
"""

import os
import re
from dataclasses import dataclass
from typing import List, Optional, Tuple

from PIL import Image

try:
    import Vision
    from Cocoa import NSURL
    from Quartz import CGAffineTransformMakeScale, CGRectMake, CIContext, CIImage  # noqa: F401
    VISION_AVAILABLE = True
except ImportError:
    VISION_AVAILABLE = False
    print("Warning: PyObjC Vision framework not available. OCR will not work.")

# Import preprocessing module (optional)
try:
    from hush_engine.preprocessing import preprocess_for_ocr
    PREPROCESSING_AVAILABLE = True
except ImportError:
    PREPROCESSING_AVAILABLE = False


@dataclass
class TextDetection:
    """Represents detected text with its bounding box"""
    text: str
    confidence: float
    bbox: Tuple[float, float, float, float]  # (x1, y1, x2, y2) in PIL coordinates
    char_boxes: Optional[List[Tuple[float, float, float, float]]] = None  # Per-character bounding boxes (optional)


# Longest side, in pixels, of a picture that is also read at twice its size
SMALL_PICTURE = 2500


def _covered(inner, outer) -> bool:
    """True if at least half of one box lies inside another."""
    w = min(inner[2], outer[2]) - max(inner[0], outer[0])
    h = min(inner[3], outer[3]) - max(inner[1], outer[1])
    area = (inner[2] - inner[0]) * (inner[3] - inner[1])
    return w > 0 and h > 0 and w * h >= 0.5 * area


# Text recognition likes to add a space after a full stop: "sarah. mitchell@example. com"
_EMAIL_GAP = re.compile(r"(?<=[\w])\. (?=[a-z0-9][\w.+\-]*@)|(?<=[\w])(?: @ ?|@ )(?=\w)|(?<=@)[\w\-]+(?:\.[\w\-]+)*\. (?=[a-z]{2,}\b)")


# In a run of digit groups, "411l 111l" is a misread "4111 1111"
_DIGIT_RUN = re.compile(r"(?<![A-Za-z0-9])[\dlI|O]{2,}(?:[ \-][\dlI|O]{2,})*(?![A-Za-z0-9])")
_LOOKALIKES = str.maketrans("lI|O", "1110")


# A word, or a single Chinese, Japanese or Korean character: those lines have few spaces or none
_CJK = "\u3005-\u3007\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uac00-\ud7af\uf900-\ufaff"
_WORD = re.compile(f"[{_CJK}]|[^\\s{_CJK}]+")


# Vision sometimes writes "(347)" with the wide brackets of Chinese and Japanese
_WIDE = {c: c - 0xFEE0 for c in range(0xFF01, 0xFF5F)}


def _fix_digits(text):
    """Letters misread for digits, corrected without changing the length."""
    def fix(m):
        run = m.group()
        groups = re.split(r"[ \-]", run)
        # "Il 2024" is a word and a year: a group without any digit must be long
        ok = sum(c.isdigit() for c in run) >= 3 and all(len(g) >= 3 or any(c.isdigit() for c in g) for g in groups)
        return run.translate(_LOOKALIKES) if ok else run
    return _DIGIT_RUN.sub(fix, text)


def _close_gaps(text, boxes):
    """Take out spaces that recognition added inside an email address."""
    while True:
        m = _EMAIL_GAP.search(text)
        if not m:
            return text, boxes
        i = text.index(" ", m.start())
        text, boxes = text[:i] + text[i + 1:], boxes[:i] + boxes[i + 1:]


class VisionOCR:
    """
    Wrapper around Apple's Vision Framework for OCR

    Uses VNRecognizeTextRequest for hardware-accelerated text recognition.
    Handles coordinate transformation from Vision (normalized, bottom-left origin)
    to PIL (pixel-based, top-left origin).
    """

    def __init__(
        self,
        recognition_level: str = "accurate",
        bbox_padding: float = 0.02,
        preprocess: bool = False
    ):
        """
        Initialize the OCR engine

        Args:
            recognition_level: "fast" or "accurate" (default: accurate)
            bbox_padding: Fractional padding to add to bounding boxes (default: 2%)
                         Helps capture full text when boxes are slightly too small
            preprocess: If True, apply OpenCV preprocessing (adaptive thresholding,
                       noise removal) to improve OCR accuracy on scanned documents
        """
        if not VISION_AVAILABLE:
            raise RuntimeError("Vision framework not available. Install pyobjc-framework-Vision.")

        self.recognition_level = recognition_level
        self.bbox_padding = bbox_padding
        self.preprocess = preprocess and PREPROCESSING_AVAILABLE

        # Map recognition level to Vision constants
        if recognition_level == "fast":
            self.vision_level = Vision.VNRequestTextRecognitionLevelFast
        else:  # "accurate"
            self.vision_level = Vision.VNRequestTextRecognitionLevelAccurate

    def extract_text(self, image_path: str) -> List[TextDetection]:
        """
        Extract text from an image

        Args:
            image_path: Path to the image file

        Returns:
            List of TextDetection objects with text and coordinates
        """
        if not os.path.exists(image_path):
            raise FileNotFoundError(f"Image not found: {image_path}")

        # Apply preprocessing if enabled (improves OCR on scanned/noisy documents)
        processed_path = image_path
        temp_file = None
        if self.preprocess:
            try:
                processed_path = preprocess_for_ocr(image_path)
                if processed_path != image_path:
                    temp_file = processed_path  # Track for cleanup
            except Exception as e:
                import sys
                sys.stderr.write(f"[VisionOCR] Preprocessing failed, using original: {e}\n")
                processed_path = image_path

        try:
            # Get image dimensions using PIL for coordinate transformation
            pil_image = Image.open(processed_path)
            image_width, image_height = pil_image.size

            # Load image with Vision framework
            image_url = NSURL.fileURLWithPath_(processed_path)

            # Create a CIImage from the file
            ci_image = CIImage.imageWithContentsOfURL_(image_url)
            if ci_image is None:
                raise ValueError(f"Failed to load image: {image_path}")

            # Check CIImage extent to see if Vision is using a different resolution
            ci_extent = ci_image.extent()
            ci_width = ci_extent.size.width
            ci_height = ci_extent.size.height

            # If they don't match, Vision is using different dimensions - update our transform
            if abs(ci_width - image_width) > 1 or abs(ci_height - image_height) > 1:
                image_width = int(ci_width)
                image_height = int(ci_height)

            return self._recognize(ci_image, image_width, image_height)

        finally:
            # Clean up temporary preprocessed file
            if temp_file and os.path.exists(temp_file):
                try:
                    os.remove(temp_file)
                except Exception:
                    pass  # Ignore cleanup errors

    def extract_text_from_image(self, image: Image.Image) -> List[TextDetection]:
        """
        Extract text from a PIL Image without saving to disk.

        This is an optimized version that avoids disk I/O by converting the
        PIL Image directly to a CIImage in memory.

        Args:
            image: PIL Image to process

        Returns:
            List of TextDetection objects with text and coordinates
        """
        import io

        from Cocoa import NSData

        # Get image dimensions for coordinate transformation
        image_width, image_height = image.size

        # Convert PIL Image to PNG bytes in memory
        buffer = io.BytesIO()
        image.save(buffer, format='PNG')
        png_bytes = buffer.getvalue()

        # Create CIImage from NSData (in-memory)
        ns_data = NSData.dataWithBytes_length_(png_bytes, len(png_bytes))
        ci_image = CIImage.imageWithData_(ns_data)

        if ci_image is None:
            raise ValueError("Failed to create CIImage from PIL Image")

        # Check CIImage extent to see if Vision is using a different resolution
        ci_extent = ci_image.extent()
        ci_width = ci_extent.size.width
        ci_height = ci_extent.size.height

        # If they don't match, Vision is using different dimensions - update our transform
        if abs(ci_width - image_width) > 1 or abs(ci_height - image_height) > 1:
            image_width = int(ci_width)
            image_height = int(ci_height)

        return self._recognize(ci_image, image_width, image_height)

    def _recognize(self, ci_image, width: int, height: int) -> List[TextDetection]:
        """Read all text, and make sure no line was skipped.

        Apple's accurate mode can silently drop whole lines, for example most of
        a page in Courier. Its fast mode sees them. So a line that only the fast
        pass sees is read again by itself.
        """
        detections = self._read(ci_image, width, height, self.vision_level)
        # Small, faint text in a screenshot is often read only when it is larger. Places are
        # fractions of the picture, so they stay the same. Scans and PDF pages are large already.
        if self.vision_level != Vision.VNRequestTextRecognitionLevelFast and max(width, height) <= SMALL_PICTURE:
            larger = ci_image.imageByApplyingTransform_(CGAffineTransformMakeScale(2, 2))
            detections += [line for line in self._read(larger, width, height, self.vision_level)
                           if line.confidence >= 0.3 and not any(_covered(line.bbox, d.bbox) for d in detections)]
        fast = Vision.VNRequestTextRecognitionLevelFast
        if self.vision_level == fast:
            return detections
        for line in self._read(ci_image, width, height, fast):
            if line.confidence < 0.3 or any(_covered(line.bbox, d.bbox) for d in detections):
                continue
            again = self._read_again(ci_image, line.bbox, width, height)
            # Text read poorly still beats text not read at all
            detections.extend(again or [line])
        return detections

    def _read_again(self, ci_image, bbox, width, height) -> List[TextDetection]:
        x1, y1, x2, y2 = bbox
        margin = y2 - y1
        left, top = max(0, int(x1 - margin)), max(0, int(y1 - margin / 2))
        right, bottom = min(width, int(x2 + margin) + 1), min(height, int(y2 + margin / 2) + 1)
        origin = ci_image.extent().origin
        area = CGRectMake(origin.x + left, origin.y + height - bottom, right - left, bottom - top)
        found = []
        for d in self._read(ci_image.imageByCroppingToRect_(area), right - left, bottom - top, self.vision_level):
            def move(box):
                return (box[0] + left, box[1] + top, box[2] + left, box[3] + top)
            moved = TextDetection(d.text, d.confidence, move(d.bbox), [move(c) for c in d.char_boxes])
            if _covered(bbox, moved.bbox) or _covered(moved.bbox, bbox):    # not a sliver of a neighbour
                found.append(moved)
        return found

    def _read(self, ci_image, width: int, height: int, level) -> List[TextDetection]:
        """One pass of Apple's text recognition."""
        request = Vision.VNRecognizeTextRequest.alloc().init()
        request.setRecognitionLevel_(level)
        request.setUsesLanguageCorrection_(True)
        # Without this, Vision reads Latin and Cyrillic letters only and turns other writing into noise.
        # The fast mode knows only Latin letters.
        request.setAutomaticallyDetectsLanguage_(level == Vision.VNRequestTextRecognitionLevelAccurate)
        handler = Vision.VNImageRequestHandler.alloc().initWithCIImage_options_(ci_image, None)
        success, _ = handler.performRequests_error_([request], None)
        if not success:
            raise RuntimeError("Text recognition failed on this image")

        detections = []
        for observation in request.results() or []:
            candidates = observation.topCandidates_(1)
            if not candidates:
                continue
            text = _fix_digits(str(candidates[0].string()).translate(_WIDE))
            box = observation.boundingBox()
            line = self.vision_to_pil_coords(
                (box.origin.x, box.origin.y, box.size.width, box.size.height), height, width, padding=self.bbox_padding)
            text, boxes = _close_gaps(text, self._character_boxes(candidates[0], text, line, width, height))
            detections.append(TextDetection(
                text=text, confidence=float(candidates[0].confidence()), bbox=line, char_boxes=boxes))
        return detections

    def _character_boxes(self, candidate, text, line, width, height):
        """One box per character: that of the word it belongs to.

        In Chinese, Japanese and Korean, which Vision places one by one, its own.
        In other writing Vision knows where words are, not letters. Guessing letters from the
        line's width leaves parts of a match showing, because letters differ in
        width. A word without a position gets the whole line.
        """
        boxes: List[Tuple[float, float, float, float]] = [line] * len(text)
        margin = (line[3] - line[1]) * 0.08 + 1
        for word in _WORD.finditer(text):
            # Vision counts UTF-16 units, Python counts characters
            start = len(text[:word.start()].encode("utf-16-le")) // 2
            length = len(word.group().encode("utf-16-le")) // 2
            found, _ = candidate.boundingBoxForRange_error_((start, length), None)
            box = found.boundingBox() if found else None
            if not box or box.size.width <= 0 or box.size.height <= 0:
                continue
            x1, y1, x2, y2 = self.vision_to_pil_coords(
                (box.origin.x, box.origin.y, box.size.width, box.size.height), height, width)
            here = (max(0, x1 - margin), max(0, min(y1, line[1]) - 1),
                    min(width, x2 + margin), min(height, max(y2, line[3]) + 1))
            boxes[word.start():word.end()] = [here] * len(word.group())
        for i, c in enumerate(text):        # a space takes the box of the word before it
            if c.isspace() and i:
                boxes[i] = boxes[i - 1]
        return boxes

    @staticmethod
    def vision_to_pil_coords(
        vision_box: Tuple[float, float, float, float],
        image_height: int,
        image_width: int,
        padding: float = 0.0
    ) -> Tuple[float, float, float, float]:
        """
        Transform Vision coordinates to PIL coordinates

        Vision uses normalized coords (0-1) with origin at bottom-left.
        PIL uses pixel coords with origin at top-left.

        Args:
            vision_box: (x, y, width, height) in Vision format
            image_height: Height of image in pixels
            image_width: Width of image in pixels
            padding: Fractional padding to add (0.02 = 2% of box dimensions)

        Returns:
            (x1, y1, x2, y2) in PIL format
        """
        x, y, width, height = vision_box

        # Add padding to normalized coordinates (expand box slightly)
        if padding > 0:
            pad_w = width * padding
            pad_h = height * padding
            x = max(0, x - pad_w)
            y = max(0, y - pad_h)
            width = min(1 - x, width + 2 * pad_w)
            height = min(1 - y, height + 2 * pad_h)

        # Denormalize to pixels
        x_pixel = x * image_width
        width_pixel = width * image_width
        height_pixel = height * image_height

        # Flip Y-axis (account for bbox height!)
        y_pixel = (1 - y - height) * image_height

        return (
            x_pixel,
            y_pixel,
            x_pixel + width_pixel,
            y_pixel + height_pixel
        )

    @staticmethod
    def calculate_substring_bbox(
        text: str,
        char_boxes: Optional[List[Optional[Tuple[float, float, float, float]]]],
        start: int,
        end: int,
        fallback_bbox: Tuple[float, float, float, float]
    ) -> Tuple[float, float, float, float]:
        """
        Calculate precise bounding box for a substring based on character positions.

        Args:
            text: The full text string
            char_boxes: List of character-level bounding boxes (x1, y1, x2, y2)
            start: Start index of substring in text
            end: End index of substring in text
            fallback_bbox: Full text bounding box to use as fallback

        Returns:
            (x1, y1, x2, y2) bounding box for the substring
        """
        # Validate indices
        if start < 0 or end > len(text) or start >= end:
            return fallback_bbox

        # If no character boxes available, estimate proportionally
        if not char_boxes or len(char_boxes) != len(text):
            return VisionOCR._estimate_substring_bbox(
                text, start, end, fallback_bbox
            )

        # Collect valid character boxes for the substring
        substring_boxes = []
        for i in range(start, end):
            if i < len(char_boxes) and char_boxes[i] is not None:
                substring_boxes.append(char_boxes[i])

        # If we have valid character boxes, compute their union
        if substring_boxes:
            x1 = min(box[0] for box in substring_boxes)
            y1 = min(box[1] for box in substring_boxes)
            x2 = max(box[2] for box in substring_boxes)
            y2 = max(box[3] for box in substring_boxes)
            return (x1, y1, x2, y2)

        # Fallback to estimation if character boxes are incomplete
        return VisionOCR._estimate_substring_bbox(
            text, start, end, fallback_bbox
        )

    @staticmethod
    def _estimate_substring_bbox(
        text: str,
        start: int,
        end: int,
        full_bbox: Tuple[float, float, float, float]
    ) -> Tuple[float, float, float, float]:
        """
        Estimate substring bounding box using proportional division.

        Assumes uniform character spacing (less accurate but works as fallback).

        Args:
            text: The full text string
            start: Start index of substring
            end: End index of substring
            full_bbox: Bounding box for the full text (x1, y1, x2, y2)

        Returns:
            Estimated (x1, y1, x2, y2) for the substring
        """
        if not text or start >= end:
            return full_bbox

        x1, y1, x2, y2 = full_bbox
        text_width = x2 - x1
        text_len = len(text)

        # Calculate proportional positions (simple linear interpolation)
        char_width = text_width / text_len if text_len > 0 else 0

        # Estimate x coordinates based on character positions
        sub_x1 = x1 + (start * char_width)
        sub_x2 = x1 + (end * char_width)

        # Y coordinates stay the same (same line)
        return (sub_x1, y1, sub_x2, y2)
