from __future__ import annotations

import json
import logging
import pathlib
import subprocess

import pandas as pd

from fluxit.config import flag_on, resolve_cfg_path

logger = logging.getLogger("fluxit")


def _run_single_r_step(step_name: str,
                       cfg: dict,
                       md: dict,
                       in_feather: pathlib.Path,
                       out_feather: pathlib.Path,
                       stderr_txt: pathlib.Path,
                       timeout: int):
    script = resolve_cfg_path(cfg, f"plugins.r.step.{step_name}.script")
    if script is None:
        raise RuntimeError(f"No script configured for R step '{step_name}'")
    md_path = in_feather.with_suffix(".json")
    # default=str: the slot's metadata carries objects JSON has no form for
    # (the slot context), and without it every R step failed before running.
    md_path.write_text(json.dumps(md, ensure_ascii=False, default=str), encoding="utf-8")
    cmd = ["Rscript", str(script), "--in", str(in_feather), "--md", str(md_path), "--out", str(out_feather)]
    try:
        subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, check=True)
    except subprocess.CalledProcessError as e:
        stderr_txt.write_text(e.stderr or "", encoding="utf-8")
        raise
    except subprocess.TimeoutExpired as e:
        stderr_txt.write_text((e.stderr or "") + "\n<timeout>", encoding="utf-8")
        raise


def run_r_plugins(group_key: str, cfg: dict, md: dict, d: pd.DataFrame, res: dict | None = None) -> tuple:
    """
    group_key examples: 'after_despike_raw_data', 'after_run_qc_tests_post_timelag', ...
    Executes comma-separated steps in cfg[f"plugins.r.{group_key}"] sequentially.
    Returns the final DataFrame produced by the last R step (or original d if none).
    """
    steps_raw = str(cfg.get(f"plugins.r.{group_key}", "")).strip()
    if not steps_raw:
        return cfg, md, d, res
    steps = [s.strip() for s in steps_raw.split(",") if s.strip()]
    if not steps:
        return cfg, md, d, res

    tmp_root = resolve_cfg_path(cfg, "plugins.r.tmp.dir", "./out/tmp")
    project_id = str(cfg.get("project.id", "PROJECT"))
    slot_label = md.get("_slot_label_local", "NA")
    slot_minutes = md.get("_slot_minutes", 30)
    base_dir = tmp_root / project_id / group_key / slot_label[:4] / slot_label[4:6] / slot_label[6:8]
    base_dir.mkdir(parents=True, exist_ok=True)

    base = f"{project_id}__{group_key}__{slot_label}__slot={slot_minutes}m"
    cur_in = base_dir / f"{base}__0_in.feather"
    d.to_feather(cur_in)

    policy = str(cfg.get("plugins.r.failure_policy", "fail")).lower()
    keep_inter = flag_on(cfg.get("plugins.r.keep_intermediates", "true"))

    for i, step in enumerate(steps, start=1):
        enabled = flag_on(cfg.get(f"plugins.r.step.{step}.enabled", "true"))
        if not enabled:
            continue
        cur_out = base_dir / f"{base}__{i}_out__{step}.feather"
        stderr_txt = base_dir / f"{base}__{i}_{step}.stderr.txt"
        timeout = int(cfg.get(f"plugins.r.step.{step}.timeout_sec", 120))
        try:
            _run_single_r_step(step, cfg, md, cur_in, cur_out, stderr_txt, timeout)
        except Exception as e:
            # 'skip' and 'warn' both continue with the last good frame; they
            # differ only in log level, matching plugin_runner.py and the raw
            # step drivers. 'warn' was documented but previously unimplemented,
            # so it fell through to the raise and behaved as 'fail'.
            if policy == "skip":
                logger.error("R step '%s' failed (skip). %s", step, e)
                continue
            if policy == "warn":
                logger.warning("R step '%s' failed (warn). %s", step, e)
                continue
            raise RuntimeError(f"R step '{step}' failed") from e
        if not cur_out.exists():
            if policy == "skip":
                logger.error("R step '%s' produced no output (skip).", step)
                continue
            if policy == "warn":
                logger.warning("R step '%s' produced no output (warn).", step)
                continue
            raise RuntimeError(f"R step '{step}' did not produce: {cur_out}")
        cur_in = cur_out

    d_final = pd.read_feather(cur_in)

    if not keep_inter:
        for p in base_dir.glob(f"{base}__*_out__*.feather"):
            try:
                p.unlink()
            except Exception:
                pass
        for p in base_dir.glob(f"{base}__*.stderr.txt"):
            try:
                p.unlink()
            except Exception:
                pass

    return cfg, md, d_final, res
