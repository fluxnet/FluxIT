from __future__ import annotations

import json
import logging
from typing import Dict, Optional, List, Any

import pandas as pd

from fluxit.config import flag_on, resolve_cfg_path

from fluxit.units import convert_for_output_copy

logger = logging.getLogger("fluxit")


def _tap_enabled(step: str, cfg: Dict[str, Any]) -> bool:
    taps_raw = str(cfg.get("output.taps", "")).lower().strip()
    if not taps_raw or taps_raw == "none":
        return False
    taps = {s.strip() for s in taps_raw.split(",") if s.strip()}
    if step.lower() not in taps:
        return False
    rate = int(cfg.get("output.tap_sample_rate", cfg.get("output.tap.sample_rate", 1)) or 1)
    if rate <= 1:
        return True
    slot_seconds = int(cfg.get("_slot_seconds", 1800))
    slot_ts = int(cfg.get("_slot_timestamp", 0))
    slot_num = slot_ts // slot_seconds
    return (slot_num % rate) == 0


def _feather_compression(cfg: Dict[str, Any]) -> Optional[str]:
    comp = str(cfg.get("output.intermediate.compression", "zstd")).lower()
    if comp in {"zstd", "lz4", "uncompressed"}:
        return comp
    return None


def dump_intermediate(step: str,
                      cfg: Dict[str, Any],
                      md: Dict[str, Any],
                      d: pd.DataFrame) -> None:
    """Write a full-table Feather dump for the given step if enabled.

    Reads slot timestamp and original columns from ``d.attrs``,
    slot duration from ``cfg["_slot_seconds"]``.
    """
    if not _tap_enabled(step, cfg):
        return

    slot_seconds = int(cfg.get("_slot_seconds", 1800))
    ts_label = md.get("_slot_label_local", "unknown")
    original_columns = d.attrs.get("_orig_cols")

    project_id = str(cfg.get("project.id", "PROJECT"))
    version = str(cfg.get("project.version", "0"))
    out_dir = resolve_cfg_path(cfg, "output.intermediate.dir", "./out/intermediate")
    step_dir = out_dir / project_id / step / ts_label[:4] / ts_label[4:6] / ts_label[6:8]
    step_dir.mkdir(parents=True, exist_ok=True)
    base = f"{project_id}__{step}__{ts_label}__slot={slot_seconds//60}m__v{version}"
    feather_path = step_dir / f"{base}.feather"
    sidecar = step_dir / f"{base}.json"

    keep_orig = flag_on(cfg.get("output.intermediate.keep_only_original_columns", "false"))
    to_write0 = d[original_columns] if keep_orig and original_columns else d

    to_write = convert_for_output_copy(cfg, to_write0, ini_path=cfg.get("__ini_path__", ""))

    comp = _feather_compression(cfg)
    to_write.to_feather(feather_path, compression=comp)

    if flag_on(cfg.get("output.intermediate.sidecar_json", "true")):
        meta = {
            "project_id": project_id,
            "project_version": version,
            "step": step,
            "slot_label_local": ts_label,
            "slot_epoch_utc": md.get("_slot_epoch_utc"),
            "slot_minutes": slot_seconds // 60,
            "source_file": md.get("source_file"),
            "file_sha1": md.get("source_sha1"),
            "columns": list(to_write.columns),
        }
        sidecar.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
