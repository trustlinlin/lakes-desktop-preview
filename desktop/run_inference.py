"""Single-scene desktop worker using supported Lakes water models."""
import argparse
from contextlib import ExitStack
from functools import lru_cache
import hashlib
import json
import os
from pathlib import Path
import sys
from time import perf_counter


FEATURES = ["red", "green", "blue", "nir", "slope_degrees"]


def validate_model(model):
    from lake_workbench.models.features import feature_names

    if model.model_type not in {"unet", "unet_aspp"}:
        raise ValueError(f"桌面端暂不支持模型结构 {model.model_type}，请选择 U-Net 或 U-Net＋ASPP")
    names = feature_names(model.config, model.in_channels)
    if names != FEATURES:
        raise ValueError(f"模型输入通道顺序应为 {', '.join(FEATURES)}，实际为 {', '.join(names)}")
    return names


def emit(**event):
    print(json.dumps(event, ensure_ascii=True), flush=True)


def resolve_terrain_directory(selected: Path) -> Path:
    """Find the DEM directory and keep slope caches alongside it."""
    tile_folder = "copernicus_glo30"
    if selected.name.casefold() == tile_folder:
        return selected.parent
    if any((selected / name).is_dir() for name in (tile_folder, "aligned_slope", "copernicus_clips")):
        return selected
    project_terrain = selected / "data" / "terrain"
    if (project_terrain / tile_folder).is_dir():
        return project_terrain

    # Look for a nearby terrain root without scanning an entire filesystem.
    candidates = []
    for directory, children, _ in os.walk(selected):
        current = Path(directory)
        depth = len(current.relative_to(selected).parts)
        children[:] = sorted(name for name in children if not name.startswith("."))
        if (current / tile_folder).is_dir():
            candidates.append(current)
            children.clear()
        elif depth >= 3:
            children.clear()

    if len(candidates) > 1:
        choices = "、".join(str(folder.relative_to(selected)) for folder in candidates)
        raise ValueError(f"找到多个 DEM 目录，请选择要使用的地形目录：{choices}")
    return candidates[0] if candidates else selected


def run(args):
    os.environ["LAKES_DEM_OFFLINE"] = "1"
    if selected := os.environ.get("LAKES_TERRAIN_DIR"):
        os.environ["LAKES_TERRAIN_DIR"] = str(resolve_terrain_directory(Path(selected)))
    import numpy as np
    import rasterio
    from affine import Affine
    from rasterio.windows import Window
    import torch

    from lake_workbench.imagery.validity import valid_pixel_mask
    from lake_workbench.models.comparison import predict_tiled_strips
    from lake_workbench.models.features import prepare_slope_cache, assemble_features
    from lake_workbench.models.preparation_progress import reporting
    from lake_workbench.models.runtime import load_model_checkpoint
    from lake_workbench.devices import device_name, resolve_device

    started = perf_counter()
    previous = started
    device = resolve_device(args.device)

    def measure(phase):
        nonlocal previous
        current = perf_counter()
        metrics = dict(phase=phase, seconds=round(current - previous, 3),
                       elapsed_seconds=round(current - started, 3))
        previous = current
        if sys.platform == "darwin" or sys.platform.startswith("linux"):
            from resource import RUSAGE_SELF, getrusage
            peak = getrusage(RUSAGE_SELF).ru_maxrss
            metrics["peak_rss_bytes"] = peak if sys.platform == "darwin" else peak * 1024
        if device.type == "cuda":
            metrics["peak_cuda_allocated_bytes"] = torch.cuda.max_memory_allocated(device)
        emit(metrics=metrics)

    def batch_reduced(failed_size, next_size):
        emit(stage="inference_batch", message=f"设备内存不足，推理批大小从 {failed_size} 降至 {next_size}")
    emit(stage="device", device=str(device), device_name=device_name(device),
         message=f"推理设备：{device_name(device)}")
    emit(stage="model", message="正在核对并加载交付模型")
    with args.weights.open("rb") as stream:
        model_sha256 = hashlib.file_digest(stream, "sha256").hexdigest()
    model = load_model_checkpoint(args.weights, device=str(device))
    names = validate_model(model)
    measure("model")

    emit(stage="input", message="正在检查影像网格和有效像元")
    args.output.mkdir(parents=True, exist_ok=True)
    target = args.output / "mask.tif"
    if target.exists():
        raise FileExistsError(f"输出已存在：{target}")
    temp = target.with_suffix(".partial.tif")
    probability_temp = args.output / "probability.partial.npy"
    pixels = valid_pixels = diff = valid_diff = 0
    try:
        with ExitStack() as stack:
            stack.enter_context(rasterio.Env(GDAL_CACHEMAX=64 * 1024 * 1024))
            source = stack.enter_context(rasterio.open(args.image))
            if (
                source.count != 5
                or not source.crs
                or not source.crs.is_projected
                or source.crs.linear_units != "metre"
                or source.transform == Affine.identity()
                or not source.transform.determinant
            ):
                raise ValueError("需要具有有效米制投影的五波段影像，波段顺序为蓝、绿、红、NIR、SWIR1")
            profile = dict(
                driver="GTiff", width=source.width, height=source.height, count=1,
                dtype="uint8", nodata=255, crs=source.crs, transform=source.transform,
                compress="deflate",
            )

            @lru_cache(maxsize=4)
            def optical_rows(row):
                count = min(128, source.height - row)
                window = Window(0, row, source.width, count)
                raw = source.read(window=window)
                valid = valid_pixel_mask(raw, source.nodatavals, source.read_masks(window=window))
                np.nan_to_num(raw, copy=False, nan=0., posinf=0., neginf=0.)
                return raw, valid

            def source_strips():
                return range(0, source.height, 128)

            if not any(optical_rows(row)[1].any() for row in source_strips()):
                raise ValueError("影像没有有效像元")
            measure("input")

            def validate_new_slope(slope):
                for row in source_strips():
                    valid = optical_rows(row)[1]
                    if not np.isfinite(slope[row:row + len(valid)][valid]).all():
                        raise ValueError("坡度未覆盖全部有效影像像元")

            with reporting(emit):
                slope_path = prepare_slope_cache(source, args.image, validate_new_slope)
            slope = np.load(slope_path, mmap_mode="r", allow_pickle=False)
            stack.callback(slope._mmap.close)
            if slope.shape != source.shape:
                raise ValueError("坡度缓存与影像尺寸不一致")
            measure("slope")

            # Cache source strips so adjacent windows reuse the same raster reads.
            def read_optical(y, x, h, w):
                parts = []
                for row in range(y // 128 * 128, y + h, 128):
                    raw, valid = optical_rows(row)
                    rows = slice(max(0, y - row), y + h - row)
                    parts.append((raw[:, rows, x:x+w], valid[rows, x:x+w]))
                if len(parts) == 1:
                    return parts[0]
                return (np.concatenate([raw for raw, _ in parts], axis=1),
                        np.concatenate([valid for _, valid in parts], axis=0))

            def read_window(y, x, h, w):
                raw, valid = read_optical(y, x, h, w)
                if not valid.any():
                    return None, valid
                terrain = np.array(slope[y:y+h, x:x+w])
                if not np.isfinite(terrain[valid]).all():
                    raise ValueError("坡度未覆盖全部有效影像像元")
                np.nan_to_num(terrain, copy=False)
                return assemble_features(raw, names, terrain), valid

            reference = stack.enter_context(rasterio.open(args.reference)) if args.reference else None
            if reference is not None and (
                reference.count != 1 or reference.shape != source.shape
                or reference.crs != profile["crs"] or reference.transform != profile["transform"]
                or reference.nodata != 255
                or reference.tags().get("model_sha256") != model_sha256
                or float(reference.tags()["threshold"]) != args.threshold
            ):
                raise ValueError("参考掩膜的网格、模型或阈值与本次推理不一致")
            raster = stack.enter_context(rasterio.open(temp, "w", **profile))
            output = stack.enter_context(probability_temp.open("wb"))
            np.lib.format.write_array_header_2_0(output, {
                "descr": np.lib.format.dtype_to_descr(np.dtype("float32")),
                "fortran_order": False, "shape": source.shape,
            })

            def write_rows(row, scores, covered):
                nonlocal pixels, valid_pixels, diff, valid_diff
                count = scores.shape[0]
                first = row // 128 * 128
                validity = [optical_rows(start)[1][max(0, row - start):row + count - start]
                            for start in range(first, row + count, 128)]
                window_valid = validity[0] if len(validity) == 1 else np.concatenate(validity)
                if np.any(window_valid & ~covered):
                    raise ValueError("推理拼接遗漏有效像元")
                if not np.isfinite(scores[window_valid]).all():
                    raise ValueError("推理产生无效概率")
                water = scores >= args.threshold
                mask = water.astype("uint8")
                mask[~window_valid] = 255
                window = Window(0, row, mask.shape[1], mask.shape[0])
                raster.write(mask, 1, window=window)
                pixels += int(np.count_nonzero(mask == 1))
                valid_pixels += int(np.count_nonzero(window_valid))
                if reference is not None:
                    expected = reference.read(1, window=window)
                    diff += int(np.count_nonzero(mask != expected))
                    valid_diff += int(np.count_nonzero(window_valid != (expected != 255)))
                scores.tofile(output)

            emit(stage="inference", message="正在按窗口推理并写入结果")
            predict_tiled_strips(model, source.shape, read_window, write_rows, 8, batch_reduced)
            if not valid_pixels:
                raise ValueError("影像没有有效像元")
            measure("inference_and_output")
            raster.update_tags(threshold=str(args.threshold), model_sha256=model_sha256,
                               source_image=str(args.image.resolve()))
        probability_temp.replace(args.output / "probability.npy")
        temp.replace(target)
    finally:
        temp.unlink(missing_ok=True)
        probability_temp.unlink(missing_ok=True)
    if args.reference is not None:
        emit(stage="reference", pixel_differences=diff, valid_pixel_differences=valid_diff)
    measure("output")
    emit(stage="done", path=str(target), water_pixels=pixels,
         valid_pixels=valid_pixels, image_pixels=profile["width"] * profile["height"],
         area_m2=pixels * abs(profile["transform"].determinant))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--threshold", type=float, default=0.80)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda", "mps"), default="auto")
    parser.add_argument("--reference", type=Path)
    args = parser.parse_args(argv)
    if not 0 < args.threshold < 1:
        parser.error("阈值必须在 0 和 1 之间")
    try:
        run(args)
    except (Exception, SystemExit) as error:
        emit(stage="error", message=str(error))
        return 1
    return 0


def serve():
    # The terrain root is read at module import time. Each process serves one
    # configured directory and device, and exits after a failed request.
    for request in sys.stdin:
        ok = main(json.loads(request)) == 0
        emit(worker_complete=True, ok=ok)
        if not ok:
            return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(serve() if sys.argv[1:] == ["--serve"] else main())
