#!/usr/bin/env python
"""Entry point for the single-process closed loop.

    python run.py --system n2 --sampling-iterations 5 --report runs/n2.json

Everything of substance lives in ``src/qcsc_closed_loop``; this wrapper only
puts that directory on ``sys.path`` so the tutorial runs from a fresh checkout
without an install step.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from qcsc_closed_loop.cli import main  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(main())
