"""docs/PII_REFERENCE.md promises an example of each type. The engine must find each one."""
import re
from pathlib import Path

import pytest

from hush_engine import PIIDetector

PAGE = (Path(__file__).parent.parent / "docs" / "PII_REFERENCE.md").read_text(encoding="utf-8")
EXAMPLES = re.findall(r"^\| `([A-Z_]+)` \| `([^`]+)` \|", PAGE, re.M)


@pytest.fixture(scope="module")
def detector():
    return PIIDetector()


def test_the_page_has_examples():
    assert len(EXAMPLES) > 25


@pytest.mark.parametrize("kind, example", EXAMPLES)
def test_example_is_found(detector, kind, example):
    assert kind in {found.entity_type for found in detector.analyze_text(example)}
