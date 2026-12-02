# Lakes 桌面端试用版

Lakes 对本地五波段遥感影像进行水体分割。可导入文件或文件夹，浏览单图或批量相册，调整单图阈值，并导出 PNG 或 Shapefile ZIP。首轮试用面向 Apple Silicon Mac，使用 CPU 推理。

## 运行前准备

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

## 验收

1. 导入贵州试用样本，确认能读取本地 DEM、计算坡度和生成预览。
2. 单图阈值从 0.80 改到 0.85，核对结果阈值和水体面积。
3. 导出 PNG 和 Shapefile ZIP，解压 ZIP 后在 QGIS 中将 .shp 与原影像叠加。
