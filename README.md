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

试用权重、影像和 DEM 由项目组单独提供。

## 安装依赖和启动

克隆仓库并在仓库根目录运行：

```bash
uv sync --locked --no-dev --python 3.12
npm --prefix desktop ci
```

将下列两个路径替换为实际的权重文件和 DEM 根目录：

```bash
LAKES_WEIGHTS="/absolute/path/to/best.pt" \
LAKES_TERRAIN_DIR="/absolute/path/to/terrain" \
npm --prefix desktop start
```

首次验证可先选一张影像，使用全局默认阈值 0.80。文件夹导入会先扫描，点击「开始推理」后进入队列。预测完成后，可查看原图与掩膜叠加，通过「仅更新这张」修改单图阈值，再保存 PNG 或 Shapefile ZIP。

应用默认使用仓库根目录的 `.venv/bin/python`。可以通过 `LAKES_PYTHON` 指定其它含项目依赖的 Python。设置中的模型目录、影像目录和默认保存目录用于文件选择器。自定义 DEM 根目录会在后续运行时继续使用。

## 验收

1. 导入贵州试用样本，确认能读取本地 DEM、计算坡度和生成预览。
2. 单图阈值从 0.80 改到 0.85，核对结果阈值和水体面积。
3. 导出 PNG 和 Shapefile ZIP，解压 ZIP 后在 QGIS 中将 .shp 与原影像叠加。
