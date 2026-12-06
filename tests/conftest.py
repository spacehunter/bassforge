import json
from pathlib import Path

import pytest

from bassforge.tones import generate_all


@pytest.fixture(scope="session")
def tones_dir(tmp_path_factory) -> Path:
    out = tmp_path_factory.mktemp("tones")
    generate_all(out)
    return out


@pytest.fixture(scope="session")
def index(tones_dir) -> list[dict]:
    return json.loads((tones_dir / "index.json").read_text())["files"]
