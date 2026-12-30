"""The engine must not contact anything while it works.

An audit hook sees every connection and name lookup Python makes, and every
program it starts. On macOS the run also happens with the network blocked, so
native libraries that skip Python's sockets cannot reach out either.
"""

import json
import os
import platform
import shutil
import subprocess
import sys

import pytest

SCRIPT = r'''
import json, sys, socket
calls = []
def watch(event, args):
    if event == "socket.connect" and args[0].family != socket.AF_UNIX:
        calls.append([event, str(args[1])])
    elif event in ("socket.getaddrinfo", "socket.gethostbyname", "socket.sendto"):
        calls.append([event, str(args[0])])
    elif event == "subprocess.Popen":
        calls.append([event, " ".join(map(str, args[1]))])
sys.addaudithook(watch)
if "--no-nltagger" in sys.argv:
    sys.modules["NaturalLanguage"] = None

from pathlib import Path
import openpyxl
from PIL import Image, ImageDraw, ImageFont
from hush_engine.ui.file_router import FileRouter

work = Path(sys.argv[1])
image = Image.new("RGB", (1400, 500), "white")
font = ImageFont.load_default(size=40)
for i, line in enumerate(["Patient: Maria Lopez", "Email: maria.lopez@example.com", "Phone: 416-555-0142"]):
    ImageDraw.Draw(image).text((60, 60 + 90 * i), line, fill="black", font=font)
image.save(work / "page.png")
image.save(work / "page.pdf")
book = openpyxl.Workbook()
book.active.append(["Name", "Email"])
book.active.append(["Maria Lopez", "maria.lopez@example.com"])
book.save(work / "sheet.xlsx")

router = FileRouter()
found = {
    "image": router.detect_pii_image(str(work / "page.png")),
    "pdf": router.detect_pii_pdf(str(work / "page.pdf")),
    "spreadsheet": router.detect_pii_spreadsheet(str(work / "sheet.xlsx")),
}
print("RESULT" + json.dumps({"calls": calls, "found": {k: "maria.lopez@example.com" in str(v) or "email" in str(v).lower() for k, v in found.items()}}))
'''


@pytest.mark.skipif(platform.system() != "Darwin", reason="text recognition needs macOS")
@pytest.mark.parametrize("extra", [[], ["--no-nltagger"]], ids=["mac", "without-nltagger"])
def test_image_pdf_and_spreadsheet_contact_nothing(tmp_path, extra):
    command = [sys.executable, "-c", SCRIPT, str(tmp_path), *extra]
    if shutil.which("sandbox-exec"):
        command = ["sandbox-exec", "-p", "(version 1)(allow default)(deny network-outbound (remote ip))", *command]
    # Take away the offline switches the test suite sets: the engine has to manage without them
    env = {k: v for k, v in os.environ.items() if k not in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE")}
    done = subprocess.run(command, capture_output=True, text=True, timeout=120, env=env)
    lines = [x for x in done.stdout.splitlines() if x.startswith("RESULT")]
    assert lines, done.stderr[-2000:]
    result = json.loads(lines[0][6:])
    network = [c for c in result["calls"] if c[0] != "subprocess.Popen"]
    programs = [c[1] for c in result["calls"] if c[0] == "subprocess.Popen"]
    assert network == []
    # Only the local PDF renderer may be started
    assert [p for p in programs if not os.path.basename(p.split()[0]).startswith("pdf")] == []
    assert all(result["found"].values()), result["found"]
