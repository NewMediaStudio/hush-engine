"""What Vision says around one line of the A0 page, in every pass."""
import sys
sys.path.insert(0, "tests")
from PIL import Image, ImageDraw, ImageFont
from test_large_pictures import WORDS
from hush_engine.ocr import vision_ocr as v
size = (10298, 14557)
image, font = Image.new("RGB", size, "white"), ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", 44)
places = [(400 + i % 3 * (size[0] - 2000) // 2, 150 + i * (size[1] - 400) // 7) for i in range(7)] + [(3300, 4980)]
for i, (word, place) in enumerate(zip(WORDS, places)):
    ImageDraw.Draw(image).text(place, f"{word} station {1200 + i}, a line of ordinary length on a large plan", fill="black", font=font)
read = v.VisionOCR._read_area
def spy(self, ci, area, height, level=None):
    lines = read(self, ci, area, height, level)
    for d in lines:
        if d.bbox[0] < 1600 and d.bbox[1] < 6400 and d.bbox[3] > 6100:
            print("NEAR", area, level, d.text[:30], round(d.confidence, 2), [round(x) for x in d.bbox], flush=True)
    if not lines and area[0] == 0 and area[1] < 6217 < area[3]:
        print("NEAR", area, level, "nothing", flush=True)
    return lines
v.VisionOCR._read_area = spy
for d in v.VisionOCR().extract_text_from_image(image):
    print("NEAR final", d.text[:30], round(d.confidence, 2), [round(x) for x in d.bbox])
