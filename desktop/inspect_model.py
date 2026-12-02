import hashlib
import sys
from pathlib import Path
import torch

path = Path(sys.argv[1]).resolve()
checkpoint = torch.load(path, map_location="cpu", weights_only=True)
if not isinstance(checkpoint, dict) or not isinstance(checkpoint.get("model_state"), dict):
    raise ValueError("不是受支持的 Lakes PyTorch checkpoint")
config = checkpoint.get("config") or {}
normalization = checkpoint.get("normalization") or config.get("normalization") or {}
channels = config.get("input_bands") or config.get("input_features")
if not channels:
    channels = ["blue", "green", "red", "nir", "slope_degrees"] if config.get("in_channels") == 5 else None
if not channels or len(channels) != config.get("in_channels", len(channels)):
    raise ValueError("模型缺少明确的输入通道配置")
if not normalization.get("mean") or not normalization.get("std"):
    raise ValueError("模型缺少通道标准化参数")
print(__import__("json").dumps({
    "name": config.get("display_name") or config.get("run_name") or f"{path.parent.name} / {path.name}",
    "model_type": config.get("model_type", "unet"),
    "input_bands": channels,
    "sha256": hashlib.file_digest(path.open("rb"), "sha256").hexdigest()
}))
