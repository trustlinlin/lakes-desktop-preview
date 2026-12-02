"""Torch device selection shared by training and model inference."""

from __future__ import annotations


SUPPORTED_DEVICE_CHOICES = ("auto", "cpu", "cuda", "mps")


def device_name(device, torch_module=None) -> str:
    if torch_module is None:
        import torch as torch_module
    kind = str(device).split(":")[0]
    if kind == "cuda":
        return f"NVIDIA GPU · {torch_module.cuda.get_device_name(device)}"
    return {"cpu": "CPU", "mps": "Apple GPU（MPS）"}.get(kind, str(device))


def inspect_devices(torch_module=None) -> dict:
    """Report availability without moving a model or silently changing a preference."""
    if torch_module is None:
        import torch as torch_module
    cuda = bool(torch_module.cuda.is_available())
    mps = mps_is_available(torch_module)
    cuda_reason = ""
    if not cuda:
        cuda_reason = ("未检测到可用的 NVIDIA GPU；请检查显卡和驱动。"
                       if torch_module.version.cuda else "当前 PyTorch 未包含 CUDA 支持。")
    devices = [
        {"id": "cuda", "name": device_name("cuda", torch_module) if cuda else "NVIDIA GPU（CUDA）",
         "available": cuda, "reason": cuda_reason},
        {"id": "mps", "name": "Apple GPU（MPS）", "available": mps,
         "reason": "" if mps else "当前系统或 PyTorch 不支持 Apple MPS。"},
        {"id": "cpu", "name": "CPU", "available": True, "reason": ""},
    ]
    return {"devices": devices, "automatic": next(item["id"] for item in devices if item["available"])}


def mps_is_available(torch_module) -> bool:
    """Return whether this PyTorch build can use Apple's Metal backend."""
    backends = getattr(torch_module, "backends", None)
    mps = getattr(backends, "mps", None)
    return bool(mps is not None and mps.is_available())


def resolve_device(value: str, torch_module=None):
    """Resolve an explicit device or select CUDA, MPS, then CPU for ``auto``."""
    if torch_module is None:
        import torch as torch_module

    requested = str(value or "auto").strip().lower()
    if requested not in SUPPORTED_DEVICE_CHOICES:
        raise SystemExit(f"unsupported device: {requested}; choose one of {', '.join(SUPPORTED_DEVICE_CHOICES)}")
    if requested == "cuda":
        if not torch_module.cuda.is_available():
            raise SystemExit("CUDA requested but not available")
        return torch_module.device("cuda")
    if requested == "mps":
        if not mps_is_available(torch_module):
            raise SystemExit("MPS requested but not available")
        return torch_module.device("mps")
    if requested == "cpu":
        return torch_module.device("cpu")
    if torch_module.cuda.is_available():
        return torch_module.device("cuda")
    if mps_is_available(torch_module):
        return torch_module.device("mps")
    return torch_module.device("cpu")
