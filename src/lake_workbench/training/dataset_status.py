"""Dataset configuration and Workspace Dataset freshness checks."""

from __future__ import annotations

import hashlib
import json
import tomllib
from pathlib import Path
from typing import TYPE_CHECKING

from lake_workbench.paths import PROJECT_ROOT
from lake_workbench.regions.config import RegionConfig
from lake_workbench.utils import display_path, read_csv_records, safe_filename


ALL_LABEL_SOURCES = "all"
UNSPECIFIED_LABEL_SOURCE = "unspecified"


def normalize_label_source(value: str | None) -> str:
    source = str(value or ALL_LABEL_SOURCES).strip().lower()
    if not source:
        return ALL_LABEL_SOURCES
    return safe_filename(source)


def split_label_sources(value: str | None) -> list[str]:
    """Split a recorded ``label_sources`` field into normalized source keys."""
    text = str(value or "").strip()
    if not text:
        return []
    separator = ";" if ";" in text else ","
    return [
        normalize_label_source(part)
        for part in (item.strip() for item in text.split(separator))
        if part
    ]


def patch_label_sources(row: dict) -> list[str]:
    """Return the annotation sources that produced one logical patch.

    ``label_sources`` records the label layers actually rendered into the
    captured view (for example ``spectral_water`` or ``local``). The coarser
    ``label_source`` column is only used as a fallback because interaction
    captures store it as ``current_view``.
    """
    sources = split_label_sources(row.get("label_sources"))
    if sources:
        return sources
    fallback = normalize_label_source(row.get("label_source"))
    return [fallback] if fallback else [UNSPECIFIED_LABEL_SOURCE]

if TYPE_CHECKING:
    from lake_workbench.workspaces import WorkspaceStore


DATASET_CONFIG_PATH = PROJECT_ROOT / "config" / "training_datasets.toml"


def dataset_configs(path: Path = DATASET_CONFIG_PATH) -> dict[str, dict]:
    payload = tomllib.loads(path.read_text(encoding="utf-8"))
    return {
        key: {"id": key, **value} for key, value in payload.get("datasets", {}).items()
    }


def workspace_dataset_signature(
    region: RegionConfig,
    config: dict,
    workspace_store: "WorkspaceStore",
    workspace_id: str,
    label_source: str = ALL_LABEL_SOURCES,
) -> str:
    selected = {
        patch_id
        for _region, patch_id in workspace_store.members(workspace_id, region.key)
    }
    manifest_path = workspace_store.ensure_workspace_logical_patch_manifest(
        workspace_id, region.key
    )
    logical_rows = [
        row
        for row in read_csv_records(manifest_path)
        if row.get("logical_patch_id") in selected
        and (
            label_source == ALL_LABEL_SOURCES
            or label_source in patch_label_sources(row)
        )
    ]
    payload = {"config": config, "logical_rows": logical_rows}
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()


def available_label_sources(
    region: RegionConfig,
    workspace_store: "WorkspaceStore",
    workspace_id: str,
) -> list[dict]:
    """List label sources present in the Workspace's included logical patches."""
    selected = {
        patch_id
        for _region, patch_id in workspace_store.members(workspace_id, region.key)
    }
    if not selected:
        return []
    manifest_path = workspace_store.ensure_workspace_logical_patch_manifest(
        workspace_id, region.key
    )
    counts: dict[str, int] = {}
    for row in read_csv_records(manifest_path):
        if row.get("logical_patch_id") not in selected:
            continue
        for source in patch_label_sources(row):
            counts[source] = counts.get(source, 0) + 1
    items = [
        {"label_source": source, "patches": counts[source]}
        for source in sorted(counts)
    ]
    total = sum(
        1
        for row in read_csv_records(manifest_path)
        if row.get("logical_patch_id") in selected
    )
    return [{"label_source": ALL_LABEL_SOURCES, "patches": total}, *items]


def available_my_selection_label_sources(
    workspace_store: "WorkspaceStore",
    workspace_id: str,
    region: str = "",
) -> list[dict]:
    """List label sources represented by arbitrary manually selected patches.

    Unlike ``available_label_sources``, this intentionally does not inspect a
    Patch's Workspace inclusion state: My Selection can contain excluded hard
    negatives.
    """
    selected = workspace_store.my_selection_members(workspace_id, region)
    if not selected:
        return []
    selected_by_region: dict[str, set[str]] = {}
    for selected_region, patch_id in selected:
        selected_by_region.setdefault(selected_region, set()).add(patch_id)
    counts: dict[str, int] = {}
    found = 0
    for selected_region, patch_ids in selected_by_region.items():
        manifest_path = workspace_store.ensure_workspace_logical_patch_manifest(
            workspace_id, selected_region
        )
        for row in read_csv_records(manifest_path):
            if row.get("logical_patch_id") not in patch_ids:
                continue
            found += 1
            for source in patch_label_sources(row):
                counts[source] = counts.get(source, 0) + 1
    items = [
        {"label_source": source, "patches": counts[source]}
        for source in sorted(counts)
    ]
    return [{"label_source": ALL_LABEL_SOURCES, "patches": found}, *items]


def workspace_training_dataset_status(
    region: RegionConfig,
    config_id: str,
    workspace_store: "WorkspaceStore",
    workspace_id: str,
    label_source: str = ALL_LABEL_SOURCES,
) -> dict:
    config = dataset_configs()[config_id]
    label_source = normalize_label_source(label_source)
    output_dir = workspace_store.workspace_dataset_dir(
        workspace_id, region.key, config_id, label_source
    )
    metadata_path = output_dir / "build.json"
    manifest_path = output_dir / "manifest.csv"
    members = workspace_store.members(workspace_id, region.key)
    if not members:
        status, metadata = "missing_selection", {}
    elif not metadata_path.exists() or not manifest_path.exists():
        status, metadata = "missing", {}
    else:
        try:
            metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
            status = (
                "ready"
                if metadata.get("signature")
                == workspace_dataset_signature(
                    region, config, workspace_store, workspace_id, label_source
                )
                else "stale"
            )
        except (OSError, json.JSONDecodeError):
            status, metadata = "stale", {}
    return {
        "workspace_id": workspace_id,
        "config": config,
        "config_id": config_id,
        "region": region.key,
        "status": status,
        "ready": status == "ready",
        "patches": int(metadata.get("patches") or 0),
        "manifest": display_path(manifest_path),
    }
