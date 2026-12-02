"""Project-level filesystem paths shared across domain packages."""

import os
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]

TERRAIN_ROOT = Path(os.environ.get('LAKES_TERRAIN_DIR') or PROJECT_ROOT / 'data' / 'terrain')
