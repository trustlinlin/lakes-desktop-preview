# Lakes 桌面端试用版

Lakes 对本地五波段遥感影像进行水体分割。可导入文件或文件夹，浏览单图或批量相册，调整单图阈值，并导出 PNG 或 Shapefile ZIP。首轮试用面向 Apple Silicon Mac，使用 CPU 推理。

## 运行前准备

- Node.js 22.12 或更高版本、npm 和 uv。Python 版本为 3.12，由 uv 管理。
- 贵州 E 全量 EfficientNet-B0＋ASPP＋U-Net Decoder、四光谱＋坡度权重。SHA-256 为 `89b3530be71ae4678de9230dba0e2c5e72e28c2a8a44e6954e14ec7d02907ee6`。
- 一张地理参考为米制投影的五波段 GeoTIFF，或配有同名 HDR 的 ENVI IMG。波段顺序为蓝、绿、红、NIR、SWIR1。试用样本可使用湖南 `hunan_29310` 的 `S2C_MSIL2A_20250804.tif`。
- 建议使用实验室离线 DEM 库。指定包含 `copernicus_glo30/` 的可写父目录，程序会在其下写入坡度缓存。湖南样本需要 `Copernicus_DSM_COG_10_N28_00_E112_00_DEM.tif`。完整库可向项目组获取。缺瓦片时应用尝试自动下载，耗时取决于网络。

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

1. 导入湖南试用样本，确认能读取本地 DEM、计算坡度和生成预览。
2. 单图阈值从 0.80 改到 0.85，核对结果阈值和水体面积。
3. 导出 PNG 和 Shapefile ZIP，解压 ZIP 后在 QGIS 中将 .shp 与原影像叠加。
