"""The MCP server must redact files without telling the assistant what was private."""

import json
import os
import platform
import subprocess
import sys

import openpyxl
import pytest
from PIL import Image, ImageDraw, ImageFont

from hush_engine import redacted_copy
from hush_engine.redacted_copy import CannotRedact, find_private, merge_spans, redact_file, replace_spans

PRIVATE = ["Maria Lopez", "maria.lopez@example.com", "416-555-0142"]
TEXT = f"Patient: {PRIVATE[0]}\nEmail: {PRIVATE[1]}\nPhone: {PRIVATE[2]}\nKeep this sentence.\n"
mac = pytest.mark.skipif(platform.system() != "Darwin", reason="needs macOS")


def assert_nothing_private(answer):
    shown = json.dumps(answer) if not isinstance(answer, str) else answer
    assert not [p for p in PRIVATE if p in shown], shown


def make(folder, kind):
    path = folder / f"file.{kind}"
    if kind == "txt":
        path.write_text(TEXT)
    elif kind == "xlsx":
        book = openpyxl.Workbook()
        book.active.title = PRIVATE[0]
        book.active.append(["Name", "Email", "Phone"])
        book.active.append(PRIVATE)
        book.save(path)
    elif kind == "csv":
        path.write_text("Name,Email,Phone\n" + ",".join(PRIVATE) + "\n")
    else:
        image = Image.new("RGB", (1400, 500), "white")
        for i, line in enumerate(TEXT.splitlines()[:3]):
            ImageDraw.Draw(image).text((60, 60 + 90 * i), line, fill="black", font=ImageFont.load_default(size=40))
        image.save(path)
    return path


def test_overlapping_spans_are_replaced_once():
    text = "go to https://x.com/?p=212-555-0147&user=mariagarcia ok"
    spans = merge_spans([(23, 35, "PHONE_NUMBER"), (6, 52, "URL")])
    assert replace_spans(text, spans) == "go to [URL] ok"
    assert merge_spans([(0, 5, "A"), (3, 12, "B"), (12, 14, "C")]) == [(0, 12, "B"), (12, 14, "C")]
    assert merge_spans([(0, 9, "A")] * 3) == [(0, 9, "A")]


@pytest.mark.parametrize("line", [
    "go to https://x.com/?p=212-555-0147&user=mariagarcia ok",
    "Header Sm9obiBTbWl0aCBqb2huLnNtaXRoQGV4YW1wbGUuY29tIDIxMi01NTUtMDE0Nw== end of line. Keep this sentence.",
])
def test_real_overlaps_leave_nothing_behind(tmp_path, line):
    path = tmp_path / "a.txt"
    path.write_text(line)
    copy = open(redact_file(str(path))["redacted_copy"]).read()
    assert "garcia" not in copy and "Sm9ob" not in copy and "ia ok" not in copy
    assert copy.endswith(line[-3:])


@mac
@pytest.mark.parametrize("kind", ["txt", "csv", "xlsx", "png", "pdf"])
def test_copy_is_redacted_and_answer_has_no_values(tmp_path, kind):
    path = make(tmp_path, kind)
    before = path.read_bytes()
    found, done = find_private(str(path)), redact_file(str(path))
    assert_nothing_private(found)
    assert_nothing_private(done)
    assert {"PERSON", "EMAIL_ADDRESS", "PHONE_NUMBER"} <= {f["category"] for f in found["found"]}
    assert path.read_bytes() == before
    copy = done["redacted_copy"]
    assert copy == str(tmp_path / f"file (redacted).{kind}")
    if kind in ("txt", "csv"):
        assert_nothing_private(open(copy).read())
    elif kind == "xlsx":
        assert_nothing_private(str([(s.title, list(s.values)) for s in openpyxl.load_workbook(copy)]))
    else:   # read the picture again: nothing may be left to find
        assert not {"PERSON", "EMAIL_ADDRESS", "PHONE_NUMBER"} & {f["category"] for f in find_private(copy)["found"]}


def test_never_overwrites(tmp_path):
    path = make(tmp_path, "txt")
    first, second = redact_file(str(path)), redact_file(str(path))
    assert first["redacted_copy"] != second["redacted_copy"]


def test_switches_saved_in_hushbee_are_ignored(tmp_path):
    home = tmp_path / "home"
    (home / ".hush").mkdir(parents=True)
    saved = home / ".hush" / "detection_config.json"
    saved.write_text(json.dumps({"enabled_entities": {"PERSON": False, "EMAIL_ADDRESS": False}}))
    before, path = saved.read_text(), make(tmp_path, "txt")
    code = "import sys; from hush_engine.redacted_copy import redact_file as r; print(open(r(sys.argv[1])['redacted_copy']).read())"
    done = subprocess.run([sys.executable, "-c", code, str(path)], capture_output=True, text=True, timeout=120,
                          env={**os.environ, "HOME": str(home)})
    assert done.returncode == 0, done.stderr[-1000:]
    assert_nothing_private(done.stdout)
    assert saved.read_text() == before


def test_problems_never_quote_the_file(tmp_path, monkeypatch):
    path = make(tmp_path, "csv")
    monkeypatch.setattr(redacted_copy, "_detect", lambda source: int(PRIVATE[0]))
    with pytest.raises(CannotRedact) as error:
        redact_file(str(path))
    assert_nothing_private(str(error.value))
    assert error.value.__context__ is None and error.value.__cause__ is None
    assert list(tmp_path.iterdir()) == [path]


def test_failed_save_leaves_no_file(tmp_path, monkeypatch):
    path = make(tmp_path, "csv")
    monkeypatch.setattr(redacted_copy._get_router(), "save_scrubbed_spreadsheet", lambda *a: 1 / 0)
    with pytest.raises(CannotRedact):
        redact_file(str(path))
    assert list(tmp_path.iterdir()) == [path]


@mac
@pytest.mark.parametrize("problem", [RuntimeError, ImportError])
@pytest.mark.parametrize("check", ["face_detector", "qr_detector", "barcode_detector"])
@pytest.mark.parametrize("kind", ["png", "pdf"])
def test_a_failed_picture_check_is_an_error_not_an_incomplete_copy(tmp_path, monkeypatch, kind, check, problem):
    path = make(tmp_path, kind)

    def fail(*args):
        raise problem(PRIVATE[0])

    if problem is ImportError:      # the Apple library is missing
        monkeypatch.setattr(type(redacted_copy._get_router()), check, property(fail))
    else:                           # it is there, and fails on this picture
        broken = type("Broken", (), {"detect_faces": fail, "detect_qr_codes": fail, "detect_barcodes": fail})()
        monkeypatch.setattr(redacted_copy._get_router(), f"_{check}", broken)
    for work in (find_private, redact_file):
        with pytest.raises(CannotRedact) as error:
            work(str(path))
        assert_nothing_private(str(error.value))
    assert list(tmp_path.iterdir()) == [path]


@pytest.mark.parametrize("path", ["notes.txt", "/no/such/file.txt", __file__])
def test_refuses_what_it_cannot_do(path):
    with pytest.raises(CannotRedact):
        redact_file(path)


@mac
def test_network_is_blocked():
    from hush_engine.mcp_server import OFFLINE_PROFILE
    code = "import socket; s = socket.socket(); s.settimeout(3); print(s.connect_ex(('1.1.1.1', 443)))"
    done = subprocess.run(["sandbox-exec", "-p", OFFLINE_PROFILE, sys.executable, "-c", code],
                          capture_output=True, text=True, timeout=30)
    assert done.stdout.strip() == "1", done     # EPERM: macOS refused it


@mac
def test_a_real_assistant_connection(tmp_path):
    """Starts hush-mcp as an assistant would, and speaks the protocol to it."""
    pytest.importorskip("mcp")
    path = make(tmp_path, "txt")
    server = subprocess.Popen([sys.executable, "-m", "hush_engine.mcp_server"], stdin=subprocess.PIPE,
                              stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True)

    def send(method, params, number=None):
        message = {"jsonrpc": "2.0", "method": method, "params": params, **({"id": number} if number else {})}
        server.stdin.write(json.dumps(message) + "\n")
        server.stdin.flush()
        while number:
            answer = json.loads(server.stdout.readline())   # anything else on stdout breaks the protocol
            if answer.get("id") == number:
                return answer["result"]

    try:
        send("initialize", {"protocolVersion": "2025-06-18", "capabilities": {},
                            "clientInfo": {"name": "test", "version": "1"}}, 1)
        send("notifications/initialized", {})
        assert {t["name"] for t in send("tools/list", {}, 2)["tools"]} == {"redact_file", "detect_pii"}
        done = send("tools/call", {"name": "redact_file", "arguments": {"path": str(path)}}, 3)
        assert not done.get("isError"), done
        assert_nothing_private(done)
        assert_nothing_private((tmp_path / "file (redacted).txt").read_text())
        wrong = send("tools/call", {"name": "detect_pii", "arguments": {"path": "/no/such/file.txt"}}, 4)
        assert wrong["isError"] and "no file" in str(wrong)
    finally:
        server.kill()
        server.wait()
