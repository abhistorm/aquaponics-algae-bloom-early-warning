#!/usr/bin/env python3
"""Run the full experiment (same as `python -m aquaponics_bloom`)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from aquaponics_bloom.cli import main

if __name__ == "__main__":
    raise SystemExit(main())
