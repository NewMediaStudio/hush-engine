"""Shared test setup.

Tests must not depend on, or change, the developer's own Hush settings. The
engine reads ~/.hush, so point HOME at a throwaway directory before any engine
module is imported.
"""

import os
import tempfile

_home = tempfile.TemporaryDirectory(prefix="hush-test-home-")
os.environ["HOME"] = _home.name
os.environ.setdefault("HF_HUB_OFFLINE", "1")
