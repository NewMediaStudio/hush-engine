"""Which way of reading finds every line of a very large page on this macOS."""
import platform
import sys
import time

sys.path.insert(0, "tests")
import Vision
from PIL import Image, ImageDraw, ImageFont
from test_large_pictures import WORDS

from hush_engine.ocr import vision_ocr as v

print("macOS", platform.mac_ver()[0])
size = (10298, 14557)
image, font = Image.new("RGB", size, "white"), ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", 44)
places = [(400 + i % 3 * (size[0] - 2000) // 2, 150 + i * (size[1] - 400) // 7) for i in range(7)] + [(3300, 4980)]
for i, (word, place) in enumerate(zip(WORDS, places)):
    ImageDraw.Draw(image).text(place, f"{word} station {1200 + i}, a line of ordinary length on a large plan", fill="black", font=font)
ocr = v.VisionOCR()
held = {}
ocr._recognize = lambda ci, w, h: held.update(ci=ci) or []
ocr.extract_text_from_image(image)
ci = held["ci"]
fast = Vision.VNRequestTextRecognitionLevelFast


def show(name, lines, began):
    print(f"{name}: {time.time() - began:.1f}s", sorted({d.text[:12] for d in lines}), flush=True)


for level, name in ((ocr.vision_level, "whole, accurate"), (fast, "whole, fast")):
    t = time.time()
    show(name, ocr._read(ci, *size, level), t)
for part in (2000, 3000, 4000, 4400, 5000, 6000):
    shared, t, lines = 1000, time.time(), []
    for top in range(0, size[1] - shared, part - shared):
        for left in range(0, size[0] - shared, part - shared):
            lines += ocr._read_area(ci, (left, top, min(size[0], left + part), min(size[1], top + part)), size[1])
    show(f"parts of {part}", [d for d in lines if "station" in d.text], t)
for word, (x, y) in (("Hotel", places[3]), ("Lima", places[4]), ("Echo", places[2])):
    for margin in (10, 30, 60, 120, 240, 500):
        t = time.time()
        lines = ocr._read_area(ci, (max(0, x - margin), y - margin, x + 1180 + margin, y + 60 + margin), size[1])
        print(word, "margin", margin, [(d.text[:22], [round(b) for b in d.bbox]) for d in lines], flush=True)


def variants():
    def ask(detect, correct):
        def make():
            r = Vision.VNRecognizeTextRequest.alloc().init()
            r.setRecognitionLevel_(ocr.vision_level)
            r.setUsesLanguageCorrection_(correct)
            r.setAutomaticallyDetectsLanguage_(detect)
            return r
        return make
    from Quartz import CGRectMake
    for detect in (True, False):
        for correct in (True, False):
            for x, y, w, h in ((0, 3500, 5000, 5000), (340, 6187, 1300, 120), (400, 6217, 1200, 60)):
                o = ci.extent().origin
                crop = ci.imageByCroppingToRect_(CGRectMake(o.x + x, o.y + size[1] - y - h, w, h))
                r = v.perform(ask(detect, correct), crop, "probe")
                print("detect", detect, "correct", correct, (x, y, w, h), [str(a.topCandidates_(1)[0].string())[:16] for a in r.results() or []], flush=True)


variants()
