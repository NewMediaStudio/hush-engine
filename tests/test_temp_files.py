"""Page images left by a crash go at the next start; files of a running copy stay."""

import shutil
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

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
