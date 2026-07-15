#!/usr/bin/env python3
"""Repository-level entry point for the BMS SOC EKF demonstration."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from bms_soc.demo import main  # noqa: E402


if __name__ == "__main__":
    raise SystemExit(main())
