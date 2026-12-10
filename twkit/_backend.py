"""Internal: loads the workspace's tools/ modules. Not part of the public API."""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TOOLS = ROOT / "tools"
if str(TOOLS) not in sys.path:
    sys.path.insert(0, str(TOOLS))

import tw_clean  # noqa: E402,F401
import twctl  # noqa: E402,F401
