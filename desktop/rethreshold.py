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
water_pixels = 0
try:
    with rasterio.open(target) as source:
        if probability.shape != source.shape:
            raise ValueError("概率与掩膜的尺寸不一致")
        profile = source.profile.copy()
        profile.update(dtype="uint8", nodata=255)
        with rasterio.open(temp, "w", **profile) as output, warnings.catch_warnings():
            warnings.filterwarnings("ignore", message="Setting the shape on a NumPy array has been deprecated", category=DeprecationWarning)
            for _, window in source.block_windows(1):
                rows, cols = window.toslices()
                valid = source.read(1, window=window) != 255
                result = (probability[rows, cols] >= args.threshold).astype("uint8")
                result[~valid] = 255
                output.write(result, 1, window=window)
                water_pixels += int(np.count_nonzero(result == 1))
            tags = source.tags()
            output.update_tags(**{**tags, "threshold": str(args.threshold)})
    temp.replace(target)
finally:
    temp.unlink(missing_ok=True)
area = water_pixels * abs(profile["transform"].determinant)
print(json.dumps({"stage":"done","water_pixels":water_pixels,"area_m2":area}))
