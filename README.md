# Lakes 桌面端试用版

Lakes 对本地五波段遥感影像进行水体分割。可导入文件或文件夹，浏览单图或批量相册，调整单图阈值，并导出 PNG 或 Shapefile ZIP。支持选择 CPU、NVIDIA CUDA 和 Apple MPS 推理设备。依赖配置覆盖 Apple Silicon Mac、Linux x86_64 和 Windows x64；Windows 实机与 CUDA 推理仍需在对应硬件上验收。

## Windows 安装包使用

完整离线分发包为 `Lakes-0.1.0-Windows-x64-Offline.zip`。将整个 ZIP 解压后，保持 Setup EXE 和 `.nsis.7z` 数据归档在同一目录，双击 Setup 安装，然后启动 Lakes。请预留至少 25 GB 空闲磁盘空间用于解压、安装和临时文件。

安装包包含完整 Python、PyTorch/CUDA 依赖、Visual C++ 运行库，以及 `trial-data` 中的两份权重（GC_98.62 和 GE_97.81）、贵州 22588 影像和配套 DEM。用户无需安装 Python、Node.js、uv 或 CUDA Toolkit，也无需手动配置试用目录。首次启动将 DEM 复制到用户配置目录，以便写入坡度缓存；模型和影像默认使用随应用安装的资料。

支持 Windows x64；没有可用 NVIDIA GPU 时默认使用 CPU。GPU 加速仍需系统中已有兼容 CUDA 12.9 的 NVIDIA 驱动，可在「设置 → 推理设备」检查可用性。安装器未做代码签名。此包可在 macOS 交叉构建，但 Windows 实机安装及 GPU 推理需在对应机器上验收。源码启动方式见下文。

## 源码运行前准备

- Node.js 22.12 或更高版本、npm 和 uv。Python 版本为 3.12，由 uv 管理。
- 贵州 E 全量 EfficientNet-B0＋ASPP＋U-Net Decoder、四光谱＋坡度权重。SHA-256 为 `89b3530be71ae4678de9230dba0e2c5e72e28c2a8a44e6954e14ec7d02907ee6`。
- 测试影像为本地贵州按站点编号排序的前五个可用五波段样本，每站一期。ENVI 的 IMG 与同名 HDR 放在一起。波段顺序为蓝、绿、红、NIR、SWIR1，影像为米制投影。
- 将试用资料内的 `terrain/` 作为 DEM 根目录。它包含以下两张瓦片，程序会在可写根目录下保存坡度缓存。

| 站点 | 影像 | DEM 坐标 |
|---|---|---|
| guizhou_22566 | S2A_MSIL1C_20250613.img | N26 E105 |
| guizhou_22582 | S2A_MSIL1C_20250112.img | N26 E105 |
| guizhou_22588 | S2A_MSIL1C_20250112.img | N26 E105 |
| guizhou_22592 | S2C_MSIL1C_20250512.img | N25 E105 |
| guizhou_22598 | S2C_MSIL1C_20250512.img | N25 E105 |

试用权重、影像和 DEM 由项目组单独提供。资料包包含两份贵州 E 权重。默认模型是贵州 D ASPP 教师固定 0.985 的模型（验证 IoU 97.81%）。另一份是贵州 C 教师固定 0.975 的模型（验证 IoU 95.85%）。

在「设置」中选择模型根目录，应用会扫描目录及其子目录中的 `.pt` 和 `.pth` 文件，在「当前模型」下拉框中显示。也可直接从文件选择权重。若根目录包含 `guizhou_E_teacher0985_IoU97.81/best.pt`，启动时会优先选中它。显式设置 `LAKES_WEIGHTS` 时使用该环境变量指定的权重。

## 安装依赖和启动

克隆仓库并在仓库根目录运行：

```bash
uv sync --locked --no-dev --no-install-project --python 3.12
npm --prefix desktop ci
(cd desktop && ./node_modules/.bin/install-electron)
```

将试用资料 ZIP 解压到仓库根目录的 `trial-data/`，使其包含 `best.pt`、`models/`、`imagery/` 和 `terrain/`，然后启动：

```bash
npm --prefix desktop start -- --user-data-dir="$PWD/.trial-profile"
```

试用版会自动使用资料包的模型目录、影像目录和 DEM 根目录。输出默认从系统「下载」目录开始选择。用户可在「设置」中修改，已保存的目录优先。资料包放在其他位置时，可用 `LAKES_WEIGHTS` 和 `LAKES_TERRAIN_DIR` 指定启动权重和 DEM 根目录。

首次验证可先选一张影像，使用全局默认阈值 0.80。文件夹导入会先扫描，点击「开始推理」后进入队列。预测完成后，可查看原图与掩膜叠加，通过「仅更新这张」修改单图阈值，再保存 PNG 或 Shapefile ZIP。

应用默认使用仓库根目录的 `.venv/bin/python`。可以通过 `LAKES_PYTHON` 指定其它含项目依赖的 Python。设置中的模型目录、影像目录和默认保存目录用于文件选择器。自定义 DEM 根目录会在后续运行时继续使用。

## 推理设备

「设置 → 推理设备」默认选用「自动」，按 CUDA → MPS → CPU 的顺序选择可用设备。不可用的设备禁用并显示原因；CUDA 可用时显示显卡名称。界面顶部显示后续任务将使用的设备，每张结果显示实际运行设备。

偏好保存在用户配置目录的 `inference-settings.json`。更改只影响之后加入队列的任务；已排队和正在运行的任务保留原设备，文件夹中待开始的任务在点击「开始推理」时读取新设置。普通重试保留任务设备；失败任务的「使用 CPU 重试」仅改变这一张任务，不修改全局偏好。显式保存的 GPU 不可用时会提示错误，不会静默回退。自动模式只负责开始推理前的设备选择，不会在显存不足或算子错误后自动重跑。

命令行 worker 也接受 `--device auto|cuda|mps|cpu`。图像读取、DEM/坡度处理和导出仍在 CPU 上执行。不同设备的浮点结果可能略有差异，文档中的像元验收基准使用 CPU。

## Windows x64 启动

准备 Node.js 22.12+（含 npm）、Git 和支持 `uv.lock` / `pylock.toml` 的新版 uv，并将试用 ZIP 放在仓库根目录。使用 PowerShell：

```powershell
./desktop/scripts/setup-windows.ps1
```

脚本会在 `trial-data/` 尚不存在时解压 ZIP，安装锁定依赖及 Electron，再启动应用。传入 `-NoStart` 可只安装。若系统策略不允许运行脚本，可直接执行以下命令，不必修改系统策略：

```powershell
# 尚未解压资料时执行；已存在 trial-data 时跳过
Expand-Archive -LiteralPath ./lakes_desktop_guizhou_five_trial_data.zip -DestinationPath ./trial-data
uv sync --locked --no-dev --no-install-project --python 3.12
npm --prefix desktop ci
node desktop/node_modules/electron/install.js
npm --prefix desktop start -- "--user-data-dir=$PWD/.trial-profile"
```

Windows 源码模式使用 `.venv/Scripts/python.exe`。锁文件包含 PyTorch 2.8.0+cu129 和 torchvision 0.23.0+cu129 的 Windows x64 wheel；无可用 CUDA 设备时自动使用 CPU。使用 NVIDIA GPU 需安装与 CUDA 12.9 运行时兼容的 NVIDIA 驱动；显卡或驱动不可用时可在设置中查看原因。若导入原生库提示缺少 VC++ DLL，请安装 Microsoft Visual C++ 2015–2022 Redistributable x64。依赖安装需要联网和足够磁盘空间，CUDA 运行库体积较大。

可在 PowerShell 检查环境：

```powershell
$env:PYTHONPATH = "$PWD/src"
./.venv/Scripts/python.exe desktop/inspect_devices.py
./.venv/Scripts/python.exe -m unittest discover -s tests -v
npm --prefix desktop test
```

## 安装包资料与 macOS 分发

将下面的文件放入构建目录的 `trial-data/`，Mac 和 Windows 安装包共用这组资料。默认模型为 `GE_97.81`，可从顶部模型菜单切换到 `GC_98.62`。

- `models/GC_98.62.pt` 为贵州全季 C 的 U-Net 权重，验证 IoU 98.62%。
- `models/GE_97.81.pt` 为贵州 E 的 U-Net＋ASPP 权重，验证 IoU 97.81%。
- `imagery/guizhou_22588/S2A_MSIL1C_20250112.img` 及同名 `.hdr`。
- `terrain/copernicus_glo30/Copernicus_DSM_COG_10_N26_00_E105_00_DEM.tif`。

坡度默认目录支持选择 `terrain`、`copernicus_glo30` 或包含地形数据的上级目录。桌面端使用本地坡度缓存和 DEM，缺少瓦片时会提示文件名。

在 Apple Silicon Mac 上执行：

```bash
npm --prefix desktop ci
npm --prefix desktop run prepare:mac
npm --prefix desktop run dist:mac
```

对外分发时使用 Developer ID 签名并完成 Apple 公证。

## Windows 分发包

在 Windows x64 上准备同一组安装包资料，再用 PowerShell 执行：

```powershell
powershell -NoProfile -File ./desktop/scripts/build-windows.ps1
```

准备脚本将 uv 管理的完整 Python 3.12 复制到 `desktop/runtime/`，再通过含 wheel 地址和哈希的锁文件安装依赖，并从 Microsoft 官方安装器提取应用本地 Visual C++ DLL。若 `desktop/runtime/` 已存在，需先移到其他位置再重新准备。Windows 包使用 `runtime/python.exe`；完整试用资料和 worker 随应用分发，Electron 由 electron-builder 按平台获取。

最终产物在 `desktop/dist/`，离线 ZIP 包含 Setup EXE、外置 `.nsis.7z` 归档、中文安装说明和 SHA-256 校验文件。CUDA 依赖超过单文件安装器容量，因此使用 NSIS 外置归档模式；安装器启动时检查本地归档和 SHA-512，缺失或损坏即停止，不依赖在线下载。分发时必须提供整个离线 ZIP。安装器可能把归档移到本地缓存，应保留原始 ZIP 以便重新安装。生成的运行时、试用资料和分发包不提交到 Git；仓库的 Windows CI 检查依赖安装、设备设置、任务队列和原生库导入。

## 验收

1. 导入贵州试用样本，确认能读取本地 DEM、计算坡度和生成预览。
2. 单图阈值从 0.80 改到 0.85，核对结果阈值和水体面积。
3. 导出 PNG 和 Shapefile ZIP，解压 ZIP 后在 QGIS 中将 .shp 与原影像叠加。
