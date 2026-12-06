"""Bassforge dataset tooling: licence-safe sourcing, cleaning, slicing and captioning.

Audio never lives in git. Everything heavy sits in BASSFORGE_DATA (default ~/bassforge-data).
"""
import os
from pathlib import Path

DATA = Path(os.environ.get("BASSFORGE_DATA", Path.home() / "bassforge-data"))
