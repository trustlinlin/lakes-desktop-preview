"""Collect the Windows installer and local payload into a complete offline ZIP."""
import hashlib
import json
from pathlib import Path
import zipfile

ROOT = Path(__file__).resolve().parents[2]


def main():
    version = json.loads((ROOT / "desktop/package.json").read_text())["version"]
    dist = ROOT / "desktop/dist"
    installer = dist / "nsis-web" / f"Lakes-{version}-Windows-x64-Setup.exe"
    payload = installer.parent / f"lakes-desktop-{version}-x64.nsis.7z"
    for source in (installer, payload):
        if not source.is_file():
            raise FileNotFoundError(f"Build the Windows installer first: {source}")
    checksum = dist / "SHA256SUMS.txt"
    lines = []
    for source in (installer, payload):
        with source.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        lines.append(f"{digest}  {source.name}\n")
    checksum.write_text("".join(lines), encoding="utf-8")
    guide = dist / "安装说明.txt"
    guide.write_text(
        "Lakes Windows x64 离线试用版\n\n"
        "1. 将整个 ZIP 解压到本地文件夹；不要直接在压缩包内运行。\n"
        f"2. 保持 {installer.name} 与 {payload.name} 位于同一目录。\n"
        "3. 双击 Setup.exe，选择安装位置，完成后启动 Lakes。\n\n"
        "包含 Python、PyTorch CUDA 运行库、GC_98.62、GE_97.81 两份权重和贵州 22588 样例及配套 DEM。\n"
        "无需另装 Python、Node.js、uv 或 CUDA Toolkit，无需手动配置试用目录。\n"
        "无 NVIDIA GPU 时使用 CPU；GPU 加速需要兼容 CUDA 12.9 的 NVIDIA 驱动。\n"
        "首次运行自动准备可写 DEM 目录；设置 → 推理设备可选择自动或 CPU/CUDA。\n"
        "请预留至少 25 GB 空闲磁盘空间用于解压、安装和临时文件。\n"
        "安装器未做代码签名；请核对来源和 SHA256SUMS.txt。\n"
        "安装器可能将数据归档移动到本地缓存，请保留原始 ZIP 以便重新安装。\n"
        "发布前请在 Windows x64 实机验证安装和推理。\n",
        encoding="utf-8-sig",
    )
    output = dist / f"Lakes-{version}-Windows-x64-Offline.zip"
    temporary = output.with_suffix(".zip.tmp")
    with zipfile.ZipFile(temporary, "w", compression=zipfile.ZIP_STORED, allowZip64=True) as archive:
        for source in (installer, payload, guide, checksum):
            archive.write(source, source.name)
    with zipfile.ZipFile(temporary) as archive:
        if archive.testzip() is not None:
            raise RuntimeError("Offline ZIP integrity check failed")
    temporary.replace(output)
    print(output)


if __name__ == "__main__":
    main()
