"""Make the legacy import available before Forge loads any extension scripts."""

import sys
from pathlib import Path


def preload(parser):
    # Forge Neo's modules is a namespace package. Native modules take priority.
    compat = str(Path(__file__).parent / "compat")
    if compat not in sys.path:
        sys.path.append(compat)
