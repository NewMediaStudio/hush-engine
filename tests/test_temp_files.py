"""Page images left by a crash go at the next start; files of a running copy stay."""

import json
import os
import shutil
import signal
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

from hush_engine.ui import file_router
from hush_engine.ui.file_router import create_secure_temp_file, get_secure_temp_dir, sweep_orphan_temp_files

OTHER_COPY = "from hush_engine.ui.file_router import create_secure_temp_file as c; print(c(), flush=True); input()"


def test_another_running_copy_keeps_its_files_until_it_is_killed():
    other = subprocess.Popen([sys.executable, "-c", OTHER_COPY], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
    try:
        theirs, mine = Path(other.stdout.readline().strip()), Path(create_secure_temp_file())
        assert theirs.exists() and theirs.parent != mine.parent
        sweep_orphan_temp_files()
        assert theirs.exists() and mine.exists()
    finally:
        other.kill()        # no chance to clean up, as in a crash
        other.wait()
    sweep_orphan_temp_files()
    assert not theirs.parent.exists() and mine.exists()


def test_loose_files_from_older_versions_are_deleted():
    loose = get_secure_temp_dir().parent / "tmpold.jpg"
    loose.write_text("x")
    sweep_orphan_temp_files()
    assert not loose.exists()


def test_folder_comes_back_after_clear_cache():
    shutil.rmtree(get_secure_temp_dir())
    assert Path(create_secure_temp_file()).exists()


def test_parallel_pages_share_one_folder(monkeypatch):
    monkeypatch.setattr(file_router, "_temp_folder", None)
    with ThreadPoolExecutor(16) as pool:
        assert len(set(pool.map(lambda _: get_secure_temp_dir(), range(64)))) == 1


def test_previews_stay_until_they_can_be_read(monkeypatch):
    router, sample = file_router.FileRouter(), str(Path(__file__).parent / "data/samples/exports/email-hr.pdf")
    other = Path(create_secure_temp_file(suffix=".jpg"))
    first = Path(router.get_pdf_page_image(sample, 1)["image_path"])
    second = Path(router.get_pdf_page_image(sample, 2)["image_path"])
    assert first.exists() and second.exists()
    monkeypatch.setattr(file_router, "PREVIEW_SECONDS", 0)
    third = Path(router.get_pdf_page_image(sample, 1)["image_path"])
    assert not first.exists() and not second.exists()
    assert third.exists() and other.exists()


@pytest.mark.parametrize("how", ["quit", "terminate"])
def test_page_preview_is_deleted_when_the_engine_stops(tmp_path, how):
    sample = Path(__file__).parent / "data/samples/exports/dl.pdf"
    pdf = Path(shutil.copy(sample, tmp_path / "dl.pdf"))
    engine = subprocess.Popen([sys.executable, "-m", "hush_engine.rpc_server"], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                              stderr=subprocess.DEVNULL, text=True, env={**os.environ, "HOME": str(tmp_path)})
    try:
        engine.stdin.write(json.dumps({"id": 1, "method": "getPDFPage", "params": {"filePath": str(pdf), "pageNumber": 1}}) + "\n")
        engine.stdin.flush()
        assert "error" not in json.loads(engine.stdout.readline())
        assert len(list((tmp_path / ".hush/tmp").rglob("*.jpg"))) == 1
        if how == "quit":
            engine.stdin.close()
        else:
            engine.terminate()
        assert engine.wait(20) == (0 if how == "quit" else -signal.SIGTERM)
    finally:
        engine.kill()
    assert list((tmp_path / ".hush/tmp").iterdir()) == []


@pytest.mark.skipif(sys.platform != "darwin", reason="text recognition needs macOS")
@pytest.mark.parametrize("step, call", [("face_detector", "detect_faces"), ("qr_detector", "detect_qr_codes"), ("barcode_detector", "detect_barcodes")])
def test_a_failed_check_is_an_error(monkeypatch, step, call):
    def fail(*args, **kwargs):
        raise RuntimeError("could not be checked")
    router, samples = file_router.FileRouter(), Path(__file__).parent / "data/samples/exports"
    monkeypatch.setattr(getattr(router, step), call, fail)
    with pytest.raises(RuntimeError, match="could not be checked"):
        router.detect_pii_image(str(samples / "dl.png"))
    with pytest.raises(file_router.PDFPageError):
        router.detect_pii_pdf(str(samples / "dl.pdf"))
