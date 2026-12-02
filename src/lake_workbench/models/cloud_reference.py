"""Cached SegEarth-OV RGB cloud labels for one source raster."""

import hashlib
import os
from pathlib import Path
import shutil
import tempfile

from lake_workbench.paths import PROJECT_ROOT

CLOUD_REFERENCE = "segearth_cloud_090"


def cloud_reference_path(image: Path) -> Path:
    image = image.resolve()
    info = image.stat()
    key = hashlib.sha256(
        f"{image}:{info.st_size}:{info.st_mtime_ns}".encode()
    ).hexdigest()
    return PROJECT_ROOT / "data/model_comparison_references" / CLOUD_REFERENCE / f"{key}.tif"


def publish_cloud_reference(image: Path, mask: Path) -> None:
    target = cloud_reference_path(image)
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=target.parent, delete=False) as stream:
        temp = Path(stream.name)
        try:
            with mask.open("rb") as source:
                shutil.copyfileobj(source, stream)
            stream.flush()
            os.replace(temp, target)
        finally:
            temp.unlink(missing_ok=True)
