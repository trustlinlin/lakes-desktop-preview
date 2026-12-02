"""Background job managers for downloads, patch export, and model training."""

from __future__ import annotations

import gc
import shutil
import threading
import time
import uuid
from datetime import datetime
from collections.abc import Callable
from pathlib import Path
from typing import Any

from lake_workbench.sentinel.download import download_copernicus_product
from lake_workbench.models.runtime import normalize_model_type
from lake_workbench.utils import clean_optional, safe_filename
from lake_workbench.workspaces import WorkspacePatchConflict


class TrainingRunActiveError(RuntimeError):
    """Raised when a caller tries to remove a job that is still running."""


TRAINING_SLOT = threading.BoundedSemaphore(1)


def _timestamp() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%S%z")


def _release_cuda_memory() -> None:
    """Release CUDA or MPS caches after a background training run."""
    gc.collect()
    try:
        import torch

        if torch.cuda.is_initialized():
            torch.cuda.empty_cache()
        mps = getattr(torch, "mps", None)
        if mps is not None and hasattr(mps, "empty_cache"):
            mps.empty_cache()
    except Exception:
        # Cleanup is best-effort and must not mask the training result.
        pass


class DownloadManager:
    def __init__(self, catalog: Any) -> None:
        self.catalog = catalog
        self._lock = threading.Lock()
        self.jobs: dict[str, dict] = {}

    def create(self, product: dict) -> dict:
        job_id = uuid.uuid4().hex[:12]
        job = {
            "job_id": job_id,
            "status": "queued",
            "message": "排队中",
            "progress": 0,
            "downloaded_bytes": 0,
            "total_bytes": int(product.get("content_length") or 0),
            "product": product,
            "created_at": _timestamp(),
            "updated_at": _timestamp(),
        }
        with self._lock:
            self.jobs[job_id] = job
        threading.Thread(target=self._run, args=(job_id,), daemon=True).start()
        return dict(job)

    def get(self, job_id: str) -> dict | None:
        with self._lock:
            job = self.jobs.get(job_id)
            return dict(job) if job else None

    def _update(self, job_id: str, **updates) -> None:
        with self._lock:
            job = self.jobs[job_id]
            job.update(updates)
            job["updated_at"] = _timestamp()

    def _run(self, job_id: str) -> None:
        job = self.get(job_id)
        if job is None:
            return
        product = job["product"]
        try:
            self._update(job_id, status="authenticating", message="连接 Copernicus")

            def progress(done: int, total: int) -> None:
                pct = int(done * 100 / total) if total else 0
                self._update(
                    job_id,
                    status="downloading",
                    message=f"下载中 {pct}%",
                    progress=pct,
                    downloaded_bytes=done,
                    total_bytes=total,
                )

            safe_dir, tci_path = download_copernicus_product(
                product,
                self.catalog.region.sentinel_download_dir,
                progress=progress,
            )
            self._update(job_id, status="indexing", message="登记本地影像", progress=100)
            row = self.catalog.register_downloaded_product(product, safe_dir, tci_path)
            self._update(job_id, status="completed", message="下载完成", progress=100, result=row)
        except Exception as exc:  # noqa: BLE001 - surfaced to the local UI.
            self._update(job_id, status="failed", message=f"{type(exc).__name__}: {exc}")


class PatchExportManager:
    def __init__(
        self,
        catalog: Any | None = None,
        catalogs: dict[str, Any] | None = None,
        *,
        exporter: Callable[[str, dict], dict],
    ) -> None:
        self.catalog = catalog
        self.catalogs = catalogs or {}
        self.exporter = exporter
        self._lock = threading.Lock()
        self.jobs: dict[str, dict] = {}

    def create(self, options: dict) -> dict:
        job_id = uuid.uuid4().hex[:12]
        job = {
            "job_id": job_id,
            "status": "queued",
            "message": "排队中",
            "progress": 0,
            "created_at": _timestamp(),
            "updated_at": _timestamp(),
            "options": options,
        }
        with self._lock:
            self.jobs[job_id] = job
        threading.Thread(target=self._run, args=(job_id,), daemon=True).start()
        return dict(job)

    def get(self, job_id: str) -> dict | None:
        with self._lock:
            job = self.jobs.get(job_id)
            return dict(job) if job else None

    def _update(self, job_id: str, **updates) -> None:
        with self._lock:
            job = self.jobs[job_id]
            job.update(updates)
            job["updated_at"] = _timestamp()

    def _run(self, job_id: str) -> None:
        job = self.get(job_id)
        if job is None:
            return
        options = job["options"]
        try:
            self._update(job_id, status="running", message="生成 patch 中", progress=10)
            if self.catalogs:
                results = []
                total = max(1, len(self.catalogs))
                for index, region_key in enumerate(self.catalogs, start=1):
                    self._update(job_id, message=f"生成 {region_key} patch 中", progress=max(10, int(index * 80 / total)))
                    results.append(self.exporter(region_key, options))
                result = {
                    "region": "all",
                    "regions": results,
                    "samples": sum(item.get("samples", 0) for item in results),
                    "patches": sum(item.get("patches", 0) for item in results),
                }
            else:
                assert self.catalog is not None
                result = self.exporter(self.catalog.region.key, options)
            self._update(
                job_id,
                status="completed",
                message=f"生成完成：{result.get('patches', 0)} 个 patch",
                progress=100,
                result=result,
            )
        except WorkspacePatchConflict as exc:
            self._update(
                job_id,
                status="failed",
                message="当前 Patch 与 Workspace 中已有 Patch 重复或空间重叠",
                error_code="workspace_patch_conflict",
                conflicts=exc.conflicts,
                pending_patch_ids=exc.patch_ids,
            )
        except Exception as exc:  # noqa: BLE001 - surfaced to the local UI.
            self._update(job_id, status="failed", message=f"{type(exc).__name__}: {exc}")


class TrainingManager:
    def __init__(
        self,
        scope: str,
        *,
        model_root: Path,
        dataset_summary: Callable[..., dict],
        runner: Callable[..., dict],
        persisted_job_loader: Callable[[str, Path], dict | None],
        parse_epochs: Callable[[Any, int], int],
        workspace_id: str = "",
    ) -> None:
        self.scope = scope
        self.workspace_id = workspace_id
        self.model_root = model_root
        self.dataset_summary = dataset_summary
        self.runner = runner
        self.persisted_job_loader = persisted_job_loader
        self.parse_epochs = parse_epochs
        self._lock = threading.Lock()
        self.jobs: dict[str, dict] = {}
        self.cancel_events: dict[str, threading.Event] = {}
        self._load_persisted_jobs()

    @property
    def model_dir(self) -> Path:
        return self.model_root / self.scope

    def create(self, options: dict) -> dict:
        options = {**options, "workspace_id": self.workspace_id} if self.workspace_id else dict(options)
        job_id = uuid.uuid4().hex[:12]
        run_name = safe_filename(
            clean_optional(options.get("run_name"))
            or f"{normalize_model_type(options.get('model_type') or 'unet')}_{datetime.now().strftime('%Y%m%d_%H%M%S_%f')}"
        )
        options["run_name"] = run_name
        cancel_event = threading.Event()
        job = {
            "job_id": job_id,
            "scope": self.scope,
            "workspace_id": self.workspace_id,
            "run_name": run_name,
            "status": "queued",
            "message": "排队中",
            "progress": 0,
            "epoch": 0,
            "epochs": self.parse_epochs(options.get("epochs"), 30),
            "history": [],
            "options": options,
            "dataset": self.dataset_summary(
                self.scope,
                str(options.get("dataset_config_id") or "resize256_v1"),
                str(options.get("dataset_source") or "workspace"),
                str(options.get("label_source") or "all"),
            ),
            "created_at": _timestamp(),
            "updated_at": _timestamp(),
        }
        with self._lock:
            self.jobs[job_id] = job
            self.cancel_events[job_id] = cancel_event
        threading.Thread(target=self._run, args=(job_id,), daemon=True).start()
        return dict(job)

    def get(self, job_id: str) -> dict | None:
        with self._lock:
            job = self.jobs.get(job_id)
            return dict(job) if job else None

    def list(
        self,
        dataset_config_id: str = "resize256_v1",
        dataset_source: str = "workspace",
        label_source: str = "all",
    ) -> dict:
        with self._lock:
            jobs = [dict(job) for job in self.jobs.values()]
        jobs.sort(key=lambda item: item.get("created_at", ""), reverse=True)
        return {
            "workspace_id": self.workspace_id,
            "scope": self.scope,
            "dataset": self.dataset_summary(
                self.scope, dataset_config_id, dataset_source, label_source
            ),
            "items": jobs,
        }

    def cancel(self, job_id: str) -> dict | None:
        with self._lock:
            event = self.cancel_events.get(job_id)
            job = self.jobs.get(job_id)
            if job is None:
                return None
            if event is not None:
                event.set()
            if job.get("status") in {"queued", "running", "configured"}:
                job.update(status="cancel_requested", message="正在取消", updated_at=_timestamp())
            return dict(job)

    def delete(self, job_id: str) -> dict | None:
        """Delete one persisted experiment and forget its in-memory record.

        The manager is scoped to one workspace and one training scope, so the
        run directory is always resolved below ``self.model_dir``.  Training
        artifacts are independent of the workspace's patch data and dataset
        caches, which must remain intact.
        """
        with self._lock:
            job = self.jobs.get(job_id)
            if job is None:
                return None
            if job.get("status") in {"queued", "configured", "running", "cancel_requested"}:
                raise TrainingRunActiveError("训练进行中，不能删除")

            run_name = clean_optional(job.get("run_name")) or clean_optional(job_id)
            run_path = Path(run_name) if run_name else Path()
            if (
                not run_name
                or run_path.name != run_name
                or any(part in {"", ".", ".."} for part in run_path.parts)
            ):
                raise ValueError("invalid training run name")

            model_dir = self.model_dir.resolve()
            run_dir = (self.model_dir / run_name).resolve()
            if run_dir.parent != model_dir:
                raise ValueError("invalid training run path")
            if run_dir.exists():
                if not run_dir.is_dir():
                    raise ValueError("training run path is not a directory")
                shutil.rmtree(run_dir)

            self.jobs.pop(job_id, None)
            self.cancel_events.pop(job_id, None)
            return {"job_id": job_id, "run_name": run_name, "deleted": True}

    def _update(self, job_id: str, **updates) -> None:
        with self._lock:
            job = self.jobs[job_id]
            job.update(updates)
            job["updated_at"] = _timestamp()

    def _progress(self, job_id: str, payload: dict) -> None:
        updates = {
            "status": payload.get("status", "running"),
            "message": payload.get("message", ""),
            "progress": payload.get("progress", 0),
        }
        for key in ("epoch", "epochs", "record", "best_iou", "output_dir", "config", "result"):
            if key in payload:
                updates[key] = payload[key]
        if "record" in payload:
            current = self.get(job_id) or {}
            history = list(current.get("history") or [])
            history.append(payload["record"])
            updates["history"] = history
        self._update(job_id, **updates)

    def _run(self, job_id: str) -> None:
        job = self.get(job_id)
        if job is None:
            return
        options = job["options"]
        cancel_event = self.cancel_events[job_id]
        acquired = False
        try:
            self._update(job_id, status="queued", message="等待训练资源", progress=0)
            while not acquired:
                if cancel_event.is_set():
                    self._update(job_id, status="cancelled", message="训练已取消", progress=100)
                    return
                acquired = TRAINING_SLOT.acquire(timeout=0.25)
            self._update(job_id, status="running", message="准备训练数据", progress=2)
            result = self.runner(
                self.scope,
                options,
                progress_callback=lambda payload: self._progress(job_id, payload),
                cancel_event=cancel_event,
            )
            if result.get("status") == "cancelled":
                self._update(job_id, status="cancelled", message="训练已取消", progress=100, result=result)
            else:
                self._update(job_id, status="completed", message="训练完成", progress=100, result=result)
        except Exception as exc:  # noqa: BLE001 - surfaced to the local UI.
            self._update(job_id, status="failed", message=f"{type(exc).__name__}: {exc}")
        except SystemExit as exc:
            message = str(exc) or "训练在开始前退出"
            self._update(job_id, status="failed", message=message, progress=100)
        finally:
            if acquired:
                TRAINING_SLOT.release()
            _release_cuda_memory()
            with self._lock:
                self.cancel_events.pop(job_id, None)

    def _load_persisted_jobs(self) -> None:
        paths = list(self.model_dir.glob("*/config.json")) if self.model_dir.exists() else []
        paths = sorted(set(paths), key=lambda path: path.stat().st_mtime, reverse=True)
        for config_path in paths:
            job = self.persisted_job_loader(self.scope, config_path.parent)
            if job:
                job["workspace_id"] = self.workspace_id
                self.jobs[job["job_id"]] = job
