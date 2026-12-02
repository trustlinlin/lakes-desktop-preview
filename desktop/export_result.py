"""Render a bounded PNG preview and export native-grid water polygons."""
import argparse
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile


def preview(image, mask_path, output, limit=2048):
    import numpy as np
    import rasterio
    from PIL import Image
    from rasterio.enums import Resampling
    import warnings

    with rasterio.open(mask_path) as mask, rasterio.open(image) as source:
        scale = min(1, limit / max(mask.shape))
        size = tuple(max(1, round(n * scale)) for n in mask.shape)
        if source.shape != mask.shape or source.count != 5:
            raise ValueError("预览影像必须与预测掩膜网格一致，且包含五个波段")
        # Rasterio 1.5 with NumPy 2.5 emits a deprecation warning while
        # configuring preallocated output arrays. The resampling is correct.
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message="Setting the shape on a NumPy array has been deprecated", category=DeprecationWarning)
            labels = mask.read(1, out_shape=size, resampling=Resampling.nearest)
            optical = source.read(out_shape=(5, int(size[0]), int(size[1])), resampling=Resampling.nearest)
    valid = labels != 255
    channels = []
    for band in (2, 1, 0):
        values = optical[band, valid]
        low, high = np.percentile(values, [2, 98]) if values.size else (0, 1)
        stretched = np.clip((optical[band].astype(np.float32) - low) / max(float(high - low), 1), 0, 1)
        channels.append((stretched * 255).astype(np.uint8))
    rgb = np.stack(channels, axis=-1)
    rgb[~valid] = (24, 30, 38)
    base = Image.fromarray(rgb, mode="RGB")
    if base.size != (int(size[1]), int(size[0])):
        raise ValueError("RGB 底图与预测掩膜缩放后的尺寸不一致")
    base.save(output / "base.png")
    overlay = np.zeros((int(size[0]), int(size[1]), 4), dtype=np.uint8)
    overlay[labels == 1] = (25, 200, 255, 150)
    overlay_image = Image.fromarray(overlay, mode="RGBA")
    if base.size != overlay_image.size:
        raise ValueError("底图与水体覆盖图尺寸不一致")
    prediction = Image.alpha_composite(base.convert("RGBA"), overlay_image)
    prediction.save(output / "preview.png")
    for name, picture in (("base", base), ("prediction", prediction)):
        picture.thumbnail((480, 480), Image.Resampling.LANCZOS)
        picture.save(output / f"thumbnail-{name}.png")


def shapefile(mask_path, output):
    import geopandas as gpd
    import numpy as np
    import pyogrio
    import rasterio
    from rasterio.features import shapes
    from shapely.geometry import shape

    with TemporaryDirectory(dir=output) as folder, rasterio.open(mask_path) as mask:
        folder = Path(folder)
        binary = folder / "water.tif"
        profile = dict(mask.profile, nodata=None, tiled=True, blockxsize=256, blockysize=256)
        with rasterio.open(binary, "w", **profile) as scratch:
            for _, window in scratch.block_windows(1):
                scratch.write((mask.read(1, window=window) == 1).astype("uint8"), 1, window=window)

        with rasterio.open(binary) as scratch:
            band = rasterio.band(scratch, 1)
            geometry = [shape(item) for item, _ in shapes(band, mask=band, transform=mask.transform, connectivity=4)]
        data = {
            "lake_id": np.arange(1, len(geometry) + 1, dtype="int64"),
            "area": np.asarray([item.area for item in geometry], dtype="float64"),
        }
        frame = gpd.GeoDataFrame(data, geometry=geometry, crs=mask.crs)
        target = folder / "Swater.shp"
        pyogrio.write_dataframe(frame, target, driver="ESRI Shapefile", encoding="UTF-8", geometry_type="Polygon")
        archive = folder / "water.zip"
        with ZipFile(archive, "w", ZIP_DEFLATED) as result:
            for suffix in (".shp", ".shx", ".dbf", ".prj", ".cpg"):
                path = target.with_suffix(suffix)
                result.write(path, path.name)
        archive.replace(output / "water.zip")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("kind", choices=("preview", "shapefile"))
    parser.add_argument("output", type=Path)
    parser.add_argument("--image", type=Path)
    parser.add_argument("--limit", type=int, default=2048)
    args = parser.parse_args()
    mask_path = args.output / "mask.tif"
    if args.kind == "preview":
        if args.image is None:
            parser.error("preview requires --image")
        preview(args.image, mask_path, args.output, limit=args.limit)
    else:
        shapefile(mask_path, args.output)
