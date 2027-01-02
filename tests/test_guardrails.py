"""Limits that hold for every change. See "Guardrails" in CONTRIBUTING.md before you raise one."""
import re
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).parents[1]
MODELS_MB = 40          # 20 when 1.16 is released
FILE_MB = 15


def tracked():
    try:
        out = subprocess.run(["git", "ls-files", "-z"], cwd=ROOT, capture_output=True, check=True).stdout.decode()
    except (OSError, subprocess.CalledProcessError):
        pytest.skip("not a git checkout")
    return [ROOT / name for name in out.split("\0") if name and (ROOT / name).is_file()]


def test_the_models_stay_small():
    size = sum(f.stat().st_size for f in (ROOT / "hush_engine/models").rglob("*") if f.is_file()) / 1e6
    assert size <= MODELS_MB, f"the model files take {size:.1f} MB"


def test_no_large_files():
    large = [f"{f.relative_to(ROOT)}: {f.stat().st_size / 1e6:.0f} MB" for f in tracked() if f.stat().st_size > FILE_MB * 1e6]
    assert not large, large


def test_nothing_from_somebodys_computer():
    """Paths of a home or temporary folder tell who wrote something, and work nowhere else."""
    path = re.compile(r"/private/tmp/|/Users/(?!(?:\w*(?:user|name|example|john|jane|runner|shared)\w*|\.\.\.|\*|<))[a-z][\w.\-]*/", re.IGNORECASE)
    found = []
    for f in tracked():
        if f.parent == ROOT / "tests":          # invented paths are test material there
            continue
        if f.suffix in {".py", ".md", ".sh", ".toml", ".yml", ".txt", ".json"} and f.stat().st_size < 1e6:
            for n, line in enumerate(f.read_text(encoding="utf-8", errors="replace").splitlines(), 1):
                if path.search(line):
                    found.append(f"{f.relative_to(ROOT)}:{n}: {line.strip()[:90]}")
    assert not found, "\n".join(found)
