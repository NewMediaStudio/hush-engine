"""The engine and torch have to work in one process, for the Privacy Filter."""

import subprocess
import sys

import pytest

TEXT = """Dear Maria Gonzalez, your order 4452-88 ships to 14 Harbour Road, Galway on 3 March 2026.
Questions? Call (416) 555-0137 or write to siobhan.keane@example.com. Regards, Northwind Traders Ltd."""


SCAN = f"""
import sys
from hush_engine.detectors.pii_detector import PIIDetector
found = {{e.text for e in PIIDetector().analyze_text({TEXT!r})}}
assert "Maria Gonzalez" in found, found
"""


def run(code):
    return subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=120)


def test_a_scan_finds_the_name():
    out = run(SCAN)
    assert out.returncode == 0, out.stderr[-2000:]


def test_torch_answers_after_a_scan():
    """This hung in the Privacy Filter's first layer while another library was loaded (#16). `run` has a time limit."""
    pytest.importorskip("torch")
    out = run(SCAN + """
import torch
with torch.inference_mode():
    for kind in (torch.bfloat16, torch.float32):
        assert torch.nn.Linear(640, 640, dtype=kind)(torch.ones(1, 512, 640, dtype=kind)).shape == (1, 512, 640)
print("torch answered")
""")
    assert out.returncode == 0 and "torch answered" in out.stdout, out.stderr[-2000:]
