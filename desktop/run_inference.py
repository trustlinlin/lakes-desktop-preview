"""Single-scene desktop worker using supported Lakes water models."""
import argparse
import hashlib
import json
from pathlib import Path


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


def run(args):
    import numpy as np
    import rasterio
    from affine import Affine

    from lake_workbench.imagery.validity import valid_pixel_mask
    from lake_workbench.models.comparison import predict_tiled
    from lake_workbench.models.features import aligned_slope, assemble_features
    from lake_workbench.models.preparation_progress import reporting
    from lake_workbench.models.runtime import load_model_checkpoint
    from lake_workbench.devices import device_name, resolve_device

    device = resolve_device(args.device)
    emit(stage="device", device=str(device), device_name=device_name(device),
         message=f"推理设备：{device_name(device)}")
    emit(stage="model", message="正在核对并加载交付模型")
    with args.weights.open("rb") as stream:
        model_sha256 = hashlib.file_digest(stream, "sha256").hexdigest()
    model = load_model_checkpoint(args.weights, device=str(device))
    names = validate_model(model)

    emit(stage="input", message="正在检查影像网格和有效像元")
    with rasterio.open(args.image) as source:
        if (
            source.count != 5
            or not source.crs
            or not source.crs.is_projected
            or source.crs.linear_units != "metre"
            or source.transform == Affine.identity()
            or not source.transform.determinant
        ):
            raise ValueError("需要具有有效米制投影的五波段影像，波段顺序为蓝、绿、红、NIR、SWIR1")
        raw = source.read()
        valid = valid_pixel_mask(raw, source.nodatavals, source.read_masks())
        if not valid.any():
            raise ValueError("影像没有有效像元")
        # Keep these pixels invalid in the output, but give the model finite
        # optical input (zero DN, as used for padding outside the image).
        np.nan_to_num(raw, copy=False, nan=0.0, posinf=0.0, neginf=0.0)
        profile = dict(
            driver="GTiff", width=source.width, height=source.height, count=1,
            dtype="uint8", nodata=255, crs=source.crs, transform=source.transform,
            compress="deflate",
        )

    with reporting(emit):
        slope, _ = aligned_slope(args.image, valid, full_dem_tiles=True)
    features = assemble_features(raw, names, slope)
    del slope, raw
    emit(stage="inference", message="正在执行滑窗推理")
    probability = predict_tiled(model, features, valid, batch_size=8)
    if not np.isfinite(probability[valid]).all():
        raise ValueError("推理产生无效概率")
    np.save(args.output / "probability.npy", probability, allow_pickle=False)
    mask = np.where(valid, probability >= args.threshold, 255).astype(np.uint8)
    del features, probability

    if args.reference is not None:
        with rasterio.open(args.reference) as reference:
            if (
                reference.count != 1 or reference.shape != mask.shape
                or reference.crs != profile["crs"] or reference.transform != profile["transform"]
                or reference.nodata != 255
            or reference.tags().get("model_sha256") != model_sha256
                or float(reference.tags()["threshold"]) != args.threshold
            ):
                raise ValueError("参考掩膜的网格、模型或阈值与本次推理不一致")
            expected = reference.read(1)
        diff = int(np.count_nonzero(mask != expected))
        emit(stage="reference", pixel_differences=diff,
             valid_pixel_differences=int(np.count_nonzero(valid != (expected != 255))))

    args.output.mkdir(parents=True, exist_ok=True)
    target = args.output / "mask.tif"
    if target.exists():
        raise FileExistsError(f"输出已存在：{target}")
    temp = target.with_suffix(".partial.tif")
    try:
        with rasterio.open(temp, "w", **profile) as raster:
            raster.write(mask, 1)
            raster.update_tags(threshold=str(args.threshold), model_sha256=model_sha256,
                               source_image=str(args.image.resolve()))
        temp.replace(target)
    finally:
        temp.unlink(missing_ok=True)
    pixels = int(np.count_nonzero(mask == 1))
    emit(stage="done", path=str(target), water_pixels=pixels,
         valid_pixels=int(valid.sum()), area_m2=pixels * abs(profile["transform"].determinant))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--threshold", type=float, default=0.80)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda", "mps"), default="auto")
    parser.add_argument("--reference", type=Path)
    args = parser.parse_args()
    if not 0 < args.threshold < 1:
        parser.error("阈值必须在 0 和 1 之间")
    try:
        run(args)
    except (Exception, SystemExit) as error:
        emit(stage="error", message=str(error))
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
