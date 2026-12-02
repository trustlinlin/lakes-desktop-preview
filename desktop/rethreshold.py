import argparse
import json
from pathlib import Path
import numpy as np
import rasterio
import warnings

parser = argparse.ArgumentParser()
parser.add_argument("--folder", type=Path, required=True)
parser.add_argument("--threshold", type=float, required=True)
parser.add_argument("--probability", type=Path)
args = parser.parse_args()
if not 0 < args.threshold < 1:
    raise ValueError("阈值必须在 0 和 1 之间")
probability = np.load(args.probability or args.folder / "probability.npy", mmap_mode="r", allow_pickle=False)
target = args.folder / "mask.tif"
temp = target.with_suffix(".partial.tif")
with rasterio.open(target) as source:
    profile = source.profile.copy()
    profile.update(dtype="uint8", nodata=255)
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="Setting the shape on a NumPy array has been deprecated", category=DeprecationWarning)
        valid = source.read(1) != 255
    result = np.where(valid, probability >= args.threshold, 255).astype("uint8")
    with rasterio.open(temp, "w", **profile) as output:
        output.write(result, 1)
        tags = source.tags()
        output.update_tags(**{**tags, "threshold": str(args.threshold)})
temp.replace(target)
water_pixels = int(np.count_nonzero(result == 1))
area = water_pixels * abs(profile["transform"].determinant)
print(json.dumps({"stage":"done","water_pixels":water_pixels,"area_m2":area}))

