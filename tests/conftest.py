"""Shared pytest configuration.

Two environment switches keep the suite offline and isolated:

* ``STOCK_ASSISTANT_NO_PRELOAD=1`` — the app preloads the all-market stock-name
  list at startup (v2.4); the app tests use ``AppTest`` against the real
  ``app.py``, so the preload must not run there. It is covered directly by
  ``test_data_source.py`` with a fake AkShare module.
* ``STOCK_ASSISTANT_CACHE_FILE`` — points the on-disk catalog cache (v2.5) at a
  temp file so tests never write into the project's ``.cache/`` directory.
"""

from __future__ import annotations

import os
import tempfile
from pathlib import Path

# Some sandboxes (Windows) deny chmod on freshly created temp directories.
# Python 3.13's tempfile and pytest's tmp_path call chmod when creating or
# cleaning their directories, which would fail the whole suite for an
# environment reason unrelated to the code under test. Ignore only that
# PermissionError; everything else stays as-is.
_real_chmod = os.chmod


def _tolerant_chmod(path, mode, *args, **kwargs):
    try:
        return _real_chmod(path, mode, *args, **kwargs)
    except PermissionError:
        return None


os.chmod = _tolerant_chmod

os.environ.setdefault("STOCK_ASSISTANT_NO_PRELOAD", "1")

_TEMP_CACHE = Path(tempfile.gettempdir()) / "stock_assistant_test_catalog.json"
os.environ.setdefault("STOCK_ASSISTANT_CACHE_FILE", str(_TEMP_CACHE))