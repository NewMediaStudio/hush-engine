"""
PDF Processor - Convert PDFs to images and back for secure redaction
"""

import re
import sys
from itertools import groupby
from typing import Generator, List, Tuple

from PIL import Image

try:
    from pdf2image import convert_from_path, pdfinfo_from_path
except ImportError:
    print("Error: pdf2image not installed. Run: pip install pdf2image", file=sys.stderr)
    print("Note: pdf2image requires Poppler. On macOS: brew install poppler", file=sys.stderr)
    raise

try:
    import img2pdf
except ImportError:
    print("Error: img2pdf not installed. Run: pip install img2pdf", file=sys.stderr)
    raise

# A1 at 400 dots per inch has 124 million. Pillow refuses pictures over 179 million
MOST_PIXELS = 150_000_000


class PDFProcessor:
    """
    Handles PDF to image conversion and back.
    Uses rasterization approach for secure redaction - destroys text layer.
    """

    def __init__(self, dpi: int = 400):
        """
        Initialize PDF processor

        Args:
            dpi: Resolution for rasterization (400 for OCR accuracy)
                 Higher = better quality but larger files
        """
        self.dpi = dpi

    def _render(self, pdf_path: str, first: int = None, last: int = None) -> List[Image.Image]:
        """The pages as pictures. A page that would be too large to handle, such as A0, gets a lower
        resolution. That depends on its size only, so finding and redacting see the same picture."""
        first = first or 1
        info = pdfinfo_from_path(pdf_path)
        last = min(last or info["Pages"], info["Pages"])
        sizes = pdfinfo_from_path(pdf_path, first_page=first, last_page=last)
        images = []
        for page in range(first, last + 1):
            size = next((v for k, v in sizes.items() if re.fullmatch(rf"Page\s+{page} size", k)), "")
            points = [float(x) for x in re.findall(r"[\d.]+", str(size))[:2]]
            square_inches = points[0] * points[1] / 72 ** 2 if len(points) == 2 else 0
            dpi = self.dpi
            if square_inches * dpi ** 2 > MOST_PIXELS:
                dpi = max(1, int((MOST_PIXELS / square_inches) ** 0.5))
            images.append((page, dpi))
        pages = []
        for dpi, run in groupby(images, key=lambda x: x[1]):
            run = [page for page, _ in run]
            for image in convert_from_path(pdf_path, dpi=dpi, fmt="png", thread_count=2, first_page=run[0], last_page=run[-1]):
                image.info["dpi"] = (dpi, dpi)
                pages.append(image)
        return pages

    def pdf_to_images(self, pdf_path: str, first_page: int = None, last_page: int = None) -> List[Image.Image]:
        """
        Convert PDF pages to PIL Images using pdf2image

        Args:
            pdf_path: Path to PDF file
            first_page: First page to convert (1-indexed, optional)
            last_page: Last page to convert (1-indexed, optional)

        Returns:
            List of PIL Images, one per page

        Raises:
            Exception: If PDF cannot be converted (corrupted, encrypted, etc.)
        """
        try:
            # Convert PDF to images at specified DPI
            # pdf2image returns RGB images by default
            images = self._render(pdf_path, first_page, last_page)

            print(f"Converted PDF to {len(images)} page(s) at {self.dpi} DPI", file=sys.stderr)
            return images

        except Exception as e:
            print(f"Error converting PDF to images: {e}", file=sys.stderr)
            raise

    def pdf_to_images_batch(
        self,
        pdf_path: str,
        batch_size: int = 4
    ) -> Generator[List[Tuple[int, Image.Image]], None, None]:
        """
        Convert PDF pages to images in batches for memory-efficient processing.

        This generator yields batches of pages, allowing large PDFs to be processed
        without loading all pages into memory at once.

        Args:
            pdf_path: Path to PDF file
            batch_size: Number of pages per batch (default: 4)

        Yields:
            List of (page_number, PIL Image) tuples for each batch
        """
        try:
            info = pdfinfo_from_path(pdf_path)
            total_pages = info.get('Pages', 0)
        except Exception:
            # Fallback: convert first page to check if PDF is valid
            test_images = convert_from_path(pdf_path, dpi=72, first_page=1, last_page=1)
            if not test_images:
                return
            # Estimate by trying to get count another way
            total_pages = 1  # Will convert one at a time

        print(f"Processing {total_pages} page(s) in batches of {batch_size}", file=sys.stderr)

        for batch_start in range(1, total_pages + 1, batch_size):
            batch_end = min(batch_start + batch_size - 1, total_pages)

            try:
                images = self._render(pdf_path, batch_start, batch_end)

                # Pair each image with its page number
                batch = [
                    (batch_start + i, img)
                    for i, img in enumerate(images)
                ]
                yield batch

            except Exception as e:
                print(f"Error converting pages {batch_start}-{batch_end}: {e}", file=sys.stderr)
                raise

    def images_to_pdf(self, images: List[Image.Image], output_path: str) -> None:
        """
        Convert PIL Images to single PDF using img2pdf

        Args:
            images: List of PIL Images (one per page)
            output_path: Path where PDF should be saved

        Raises:
            Exception: If images cannot be converted to PDF
        """
        try:
            # img2pdf requires image bytes, so we need to save images temporarily
            # or convert them to bytes
            import io

            image_bytes_list = []

            for i, img in enumerate(images):
                # Convert to RGB if necessary (PDF doesn't support RGBA)
                if img.mode == 'RGBA':
                    # Create white background
                    background = Image.new('RGB', img.size, (255, 255, 255))
                    background.paste(img, mask=img.split()[3])  # Use alpha channel as mask
                    img = background
                elif img.mode != 'RGB':
                    img = img.convert('RGB')

                # Convert to bytes
                img_bytes = io.BytesIO()
                img.save(img_bytes, format='PNG')
                image_bytes_list.append(img_bytes.getvalue())

            # Create PDF from image bytes
            # The images do not say their resolution, and img2pdf would assume 96 DPI
            dpis = iter([img.info.get("dpi", (self.dpi, self.dpi)) for img in images])

            def layout(width, height, _):
                return img2pdf.get_fixed_dpi_layout_fun(next(dpis))(width, height, None)
            pdf_bytes = img2pdf.convert(image_bytes_list, layout_fun=layout)

            # Write to file
            with open(output_path, 'wb') as f:
                f.write(pdf_bytes)

            print(f"Created PDF with {len(images)} page(s): {output_path}", file=sys.stderr)

        except Exception as e:
            print(f"Error converting images to PDF: {e}", file=sys.stderr)
            raise

    def get_page_count(self, pdf_path: str) -> int:
        """
        Get the number of pages in a PDF without fully converting it

        Args:
            pdf_path: Path to PDF file

        Returns:
            Number of pages in the PDF
        """
        try:
            # Use pdf2image's built-in page count
            from pdf2image import pdfinfo_from_path
            info = pdfinfo_from_path(pdf_path)
            return info.get('Pages', 0)
        except Exception as e:
            print(f"Error getting PDF page count: {e}", file=sys.stderr)
            # Fallback: convert and count (less efficient)
            try:
                images = self.pdf_to_images(pdf_path)
                return len(images)
            except:
                return 0
