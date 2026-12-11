"""Pytest bootstrap for the src-layout project.

The documented test commands export ``PYTHONPATH=src`` (see RUNNING.md); this shim also makes
a bare ``pytest`` invocation from the repository root resolve the ``gondola_pad_rec`` package.
It is intentionally import-only and performs no test-side configuration.
"""

import sys
from pathlib import Path

_SRC = Path(__file__).resolve().parent / "src"
if _SRC.is_dir() and str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))
