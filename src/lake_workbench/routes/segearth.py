"""Connect Lakes' local image catalog to the loopback SegEarth-OV worker."""

from lake_workbench.models.cloud_reference import publish_cloud_reference

import json
import os
from http import HTTPStatus
from pathlib import Path
import re
from urllib.error import HTTPError, URLError
from urllib.request import ProxyHandler, Request, build_opener


DATA = Path(__file__).resolve().parents[3] / "data"
WORKER = "http://127.0.0.1:18770"
OPENER = build_opener(ProxyHandler({}))
RESULT = re.compile(r"/api/segearth-ov/results/([0-9a-f]{32})\.(tif|png)")
PREDICT = re.compile(r"/api/sites/([^/]+)/segearth-ov")


def imagery_roots():
    local = (DATA / "regions").resolve()
    shared = os.environ.get("LAKES_SEGEARTH_OV_SHARED_REGIONS")
    return (local, Path(shared).resolve()) if shared else (local,)


def enabled(handler):
    return (
        os.environ.get("LAKES_SEGEARTH_OV") == "1"
        and handler.server.server_address[0] == "127.0.0.1"
    )


def handle_segearth_get(handler, path):
    match = RESULT.fullmatch(path)
    if not match or not enabled(handler):
        return False
    token, extension = match.groups()
    filename = f"{token}.{extension}"
    result = DATA / "model_predictions/segearth_ov_service" / filename
    if not result.is_file():
        handler._error(HTTPStatus.NOT_FOUND, "预测结果不存在。")
        return True
    headers = (
        {"Content-Disposition": f'attachment; filename="water-{filename}"'}
        if extension == "tif"
        else None
    )
    handler._send_bytes(
        result.read_bytes(),
        "image/tiff" if extension == "tif" else "image/png",
        headers=headers,
    )
    return True


def handle_segearth_post(handler, path):
    match = PREDICT.fullmatch(path)
    if not match or not enabled(handler):
        return False
    site = handler.catalog.get_site(match[1])
    if site is None:
        handler._error(HTTPStatus.NOT_FOUND, "观测站点不存在。")
        return True
    try:
        length = int(handler.headers.get("Content-Length") or 0)
        if (
            handler.headers.get_content_type() != "application/json"
            or not 0 < length <= 16_384
        ):
            raise ValueError
        payload = handler._read_json()
        asset = payload.get("asset_id") if isinstance(payload, dict) else None
        if not isinstance(asset, str) or not asset:
            raise ValueError
    except ValueError:
        handler._error(HTTPStatus.BAD_REQUEST, "请选择要预测的本地影像。")
        return True

    row = next(
        (
            row
            for row in handler.catalog._local_imagery_rows_for_site(site)
            if (row.get("product_id") or row.get("product")) == asset
        ),
        None,
    )
    if row is None or not row.get("tci_path"):
        handler._error(HTTPStatus.NOT_FOUND, "没有找到此站点的指定影像。")
        return True
    source = Path(row["tci_path"]).resolve()
    image = next(
        (source.relative_to(root) for root in imagery_roots() if source.is_relative_to(root)),
        None,
    )
    if image is None:
        handler._error(HTTPStatus.BAD_REQUEST, "该影像不在本地 Lakes 数据目录中。")
        return True
    cloud_reference = payload.get("cloud_reference") is True
    request = Request(
        f"{WORKER}/api/segearth-ov/predict",
        data=json.dumps(
            {
                "image": image.as_posix(),
                "threshold": 0.90 if cloud_reference else payload.get("threshold", 0.6),
                "classes": ["cloud"] if cloud_reference else payload.get("classes", ["water"]),
                "input_style": "rgb" if cloud_reference else payload.get("input_style", "rgb"),
            }
        ).encode(),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with OPENER.open(request, timeout=180) as response:
            result = json.load(response)
    except HTTPError as exc:
        with exc:
            status = HTTPStatus(exc.code)
            message = json.load(exc).get("error", "预测失败。")
        handler._error(status, message)
        return True
    except (URLError, TimeoutError):
        handler._error(
            HTTPStatus.SERVICE_UNAVAILABLE, "本地 SegEarth-OV 推理服务当前不可用。"
        )
        return True

    if cloud_reference:
        publish_cloud_reference(source, DATA / "model_predictions/segearth_ov_service" / Path(result["mask"]).name)
    handler._json(
        {
            **result,
            "asset_id": asset,
            "mask": f"/api/segearth-ov{result['mask']}",
            "preview": f"/api/segearth-ov{result['preview']}",
            "rgb": f"/api/segearth-ov{result['rgb']}",
            "labels": f"/api/segearth-ov{result['labels']}",
        }
    )
    return True
