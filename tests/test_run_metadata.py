import configparser
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import pytest

from fluxit.run import (
    build_md_index,
    build_syscfg_from_cfg,
    dataclasses_replace,
    load_metadata_base_ini,
    load_metadata_changes,
)
from fluxit.metadata import md_effective_at


def test_load_metadata_base_ini_and_effective_changes(tmp_path):
    meta_path = tmp_path / "meta.ini"
    meta_path.write_text(
        "[instrument.A]\nmodel=csat3\ntypes=sonic\n\n"
        "[vid.U@A]\nsource_units=m/s\n\n"
        "[profile.p1]\nseparator=comma\ncolumns=U@A\nexpected_cols=1\n\n"
        "[metadata.defaults]\nprofile_id=p1\n"
        "[project]\nfile_name_template=yyyymmdd_HHMM_site.csv\n",
        encoding="utf-8",
    )

    base = load_metadata_base_ini(str(meta_path))
    assert "instrument.A.model" in base["flat"]
    assert base["instruments"]["instrument.A"]["model"] == "csat3"
    assert base["vids"]["vid.U@A"]["source_units"] == "m/s"
    assert base["profiles"]["profile.p1"]["separator"] == "comma"

    changes_csv = tmp_path / "changes.csv"
    changes_csv.write_text(
        "timestamp_utc,key,value\n"
        "2025-01-01T00:00:00Z,vid.U@A.source_units,cm/s\n",
        encoding="utf-8",
    )

    changes = load_metadata_changes(str(changes_csv), meta_path.parent, fmt="long")
    md_idx = build_md_index(base, changes)
    effective = md_effective_at(md_idx, int(datetime(2025, 1, 1, tzinfo=timezone.utc).timestamp()))
    assert effective["vid.U@A.source_units"] == "cm/s"


def test_build_syscfg_from_cfg_expands_output_and_glob(tmp_path, monkeypatch):
    raw_dir = tmp_path / "raw"
    out_dir = tmp_path / "out"
    raw_dir.mkdir()
    out_dir.mkdir()

    ini_path = tmp_path / "project.ini"
    ini_path.write_text("", encoding="utf-8")

    cfg = {
        "project.id": "X",
        "io.raw_data_dir": str(raw_dir),
        "io.output_dir": str(out_dir),
        "project.file_name_template": "yyyymmdd_HHMM_site.csv",
        "output.dynamic_filename_pattern": "fluxit__${id}__${now:%Y%m%dT%H%M%SZ}__output.parquet",
        "time.slot_minutes": "15",
        "runtime.num_workers": "2",
        "runtime.retries": "1",
    }

    syscfg = build_syscfg_from_cfg(cfg, str(ini_path))
    assert syscfg.output_path.suffix == ".parquet"
    assert syscfg.output_format == "parquet"
    assert syscfg.glob_pattern.endswith(".csv")
    assert syscfg.slot_seconds == 900
    assert syscfg.num_workers == 2
    assert syscfg.max_retries == 1

    # Ensure dataclasses_replace keeps config when switching formats
    replaced = dataclasses_replace(syscfg, output_format="csv")
    assert replaced.cfg["project.id"] == "X"


def test_build_syscfg_from_cfg_caps_workers_to_machine_limit(tmp_path, monkeypatch):
    raw_dir = tmp_path / "raw"
    out_dir = tmp_path / "out"
    raw_dir.mkdir()
    out_dir.mkdir()

    ini_path = tmp_path / "project.ini"
    ini_path.write_text("", encoding="utf-8")

    cfg = {
        "project.id": "X",
        "io.raw_data_dir": str(raw_dir),
        "io.output_dir": str(out_dir),
        "project.file_name_template": "yyyymmdd_HHMM_site.csv",
        "output.dynamic_filename_pattern": "fluxit__${id}__output.csv",
        "runtime.num_workers": "23",
    }

    monkeypatch.setattr("fluxit.config.os.cpu_count", lambda: 4)
    monkeypatch.setattr("fluxit.config.sys.platform", "linux", raising=False)

    syscfg = build_syscfg_from_cfg(cfg, str(ini_path))
    assert syscfg.num_workers == 4
