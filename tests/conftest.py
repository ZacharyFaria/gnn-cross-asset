"""Pytest configuration ensuring the local App 08 `nexusalpha` package takes precedence in sys.path."""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

for mod_name in list(sys.modules.keys()):
    if mod_name == "nexusalpha" or mod_name.startswith("nexusalpha."):
        del sys.modules[mod_name]
