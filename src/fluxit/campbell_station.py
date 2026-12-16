"""Campbell's station-configuration table, read as station metadata.

A Campbell logger running EasyFlux-style programs keeps the station's
description -- position, heights, the sonic's azimuth, the analysers'
separations, the fetch of interest -- in a table of its own: the
``stn_confg_array`` table of a GRANITE OPEC program (a loose TOA5 file), the
``MetaData`` table of an EasyFlux DL bundle (TOA5), the ``Metadata`` table of
Campbell's TAR (TOB3). Its name varies with the program; its columns do not.

**Recognition** (DECISIONS 11761). A Campbell table (TOA5, TOB1 or TOB3) is
the station configuration when its columns include every one of
:data:`RECOGNITION_COLUMNS` and it holds at least one and at most
:data:`MAX_RECORDS` records, whatever its table is named; a table named
``MetaData`` (any case) inside a bundle stays the metadata table by its name
as before. The hemisphere codes are part of the rule because EasyFlux DL's
flux table (``Flux_CSFormat``) echoes latitude, longitude, the measurement
height and the sonic azimuth among its fluxes, and is not a description of
the station; only the configuration codes the hemispheres. The record bound
keeps any long table that happens to carry such columns out.

**Meanings** (DECISIONS 11762). The table names its columns and, in a TOA5,
their units; it does not say what a hemisphere code, a surface-type code, a
zero displacement or the sonic's azimuth mean. :data:`COLUMNS` is the one
place each column's meaning is written, *documented* (its name and the
TOA5's units say it) or *assumed* (an informed guess, accepted by Grey on
2026-11-22 until Campbell confirms it); a correction is one line there. A
table declaring no units (the TAR's TOB3) is read in the TOA5's units, and
every value from it is then assumed.

**Mapping** (:func:`map_record`). The record becomes fluxit metadata keys,
each with the columns it came from and whether it rests on an assumption;
instrument keys name the instrument by its role (``instrument.<sonic>.``,
``<co2_h2o_analyser>``, ``<ch4_analyser>``), which the reader of the mapping
replaces by the handles it describes the station with
(:meth:`StationConfiguration.ini_keys`). A value the meanings do not cover
(a hemisphere code that is not +1 or -1, a surface type outside its list, a
zero displacement) leaves its key undeclared, with the reason.

- position: ``latitude = |latitude| x hemisphere_NS``, ``longitude =
  |longitude| x hemisphere_EW``;
- ``sonic_azimuth`` A is the compass bearing the sonic's head (its negative x
  axis) points to, against **true north** (EasyFlux DL open-path manual,
  Table 4-1, "Sonic Azmth": "Compass direction in which the sonic head (or
  sonic negative x-axis) points"; CSI to Grey, 2026-11-23: "Azimuth is
  pointing off of true north"). Its +x axis points to A + 180. fluxit turns
  a sonic-frame direction to magnetic north by adding ``north_offset +
  north_offset_adj`` (``adjust_anemometer_coordinates``), which must be the
  bearing of +x against magnetic north, so with D the site's declination in
  force (``Site.magnetic_offset``, east positive) ``north_offset = A - D +
  180 - north_offset_adj``. The table is read when the station is imported
  and D may be declared later, or change, so the mapping keeps the true
  bearing ``north_offset = A + 180 - north_offset_adj``, wrapped to 0..360
  (A itself for the CSAT3 family, ``north_offset_adj = -180``), with the
  block's ``angle_frame = geographic``; each slot subtracts the D in force
  (``metadata.resolve_angle_frames``, DECISIONS 12541);
- ``separatn_x`` / ``separatn_y`` (``separation_x`` / ``_y`` in the TAR) are
  the analyser's position relative to the sonic in the sonic's frame (x
  along its +x axis, y to its left, metres); with B = A + 180 the true
  bearing of +x, ``offset_north = x cos B + y sin B`` and ``offset_east = x
  sin B - y cos B``, in centimetres, against true north, also under
  ``angle_frame = geographic``: each slot turns them by -D, which is turning
  them by the magnetic bearing B - D. CSI states the frame (Ben Conrad, CSI,
  24 Nov 2026): the sonic's own right-handed frame, x positive behind the
  array toward the block, y positive to the left when facing the block --
  fluxit's reading above. A table that names an IRGASON, an EC150 with a
  CSAT3A, or an EC155 with a CSAT3A (a CPEC) and gives neither
  ``separation_x_IRGA`` nor ``separation_y_IRGA`` takes CSI's defaults
  (:data:`DEFAULT_IRGA_SEPARATIONS`: 0 and 0 m; 0.04066 and 0.02905 m, the
  manual's Table 4-1, both confirmed by Ben; the CPEC intake's 0.15020 and
  -0.03218 m, Ben's), listed among the assumptions; a table that gives them
  keeps its own;
- ``displacement_user`` / ``roughness_user``: 0 is "not given", which CSI's
  programs work out from the canopy height (Ben, 2026-11-24), and so does
  fluxit for the displacement (0.67 x canopy height); it has no such rule
  for the roughness length, which is then missing in the output. A value
  is taken only where the table's own heights allow it (fluxit-250,
  DECISIONS 14982): a displacement in ``0 <= d < height_canopy`` and below
  ``height_measurement``, a roughness length up to
  :data:`ROUGHNESS_MAX_OF_CANOPY` of a canopy above 0 m and below the
  measurement height. Past a bound the key is left undeclared, as for a 0,
  with a warning that names the bound;
- ``fetch_*``, ``height_GPS_antenna``, ``surface_type`` and the instrument
  names are read and reported, and map to nothing.

**The sidecar** (:func:`with_sidecar`, DESIGN.md D43). What the table has no
column for -- a closed-path analyser's tube, say -- is written beside it in
``<the configuration's stem>.fluxit.ini``, in FluxIT's INI syntax, under
``[Site]`` and ``[instrument.<role>]`` (``sonic``, ``co2_h2o_analyser``,
``ch4_analyser``). Its keys are added to the mapping; a key the table gives
keeps the table's value, and the conflict is noted. The sidecar is never base
metadata (identify tells it by its name), and the configuration stays the
station's description.
"""
from __future__ import annotations

import csv
import fnmatch
import io
import logging
import math
import pathlib
import tarfile
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field

from fluxit.refusal import Refusal

#: The columns that make a Campbell table the station configuration: the
#: four the configuration is known by, and the two hemisphere codes only the
#: configuration carries (DECISIONS 11761).
RECOGNITION_COLUMNS: tuple[str, ...] = (
    "latitude", "longitude", "height_measurement", "sonic_azimuth",
    "hemisphere_NS", "hemisphere_EW")

#: A station configuration holds one record, or a few when the program wrote
#: it again after a change; a table holding more is a time series of its own.
MAX_RECORDS = 10

KIND = "campbell-station-config"

#: The largest roughness length taken from the table, as a fraction of its
#: canopy height (fluxit-250, D14982): a canopy's is about a tenth of its
#: height; half leaves room for sparse canopies and catches a value that is
#: no roughness length at all (bench-066's 1.04 m over 0.3 m).
ROUGHNESS_MAX_OF_CANOPY = 0.5

logger = logging.getLogger("fluxit")


def has_configuration_columns(columns: Iterable[str]) -> bool:
    """True when ``columns`` include every :data:`RECOGNITION_COLUMNS` (names
    compared without regard to case)."""
    names = {str(c).strip().lower() for c in columns}
    return all(c.lower() in names for c in RECOGNITION_COLUMNS)


def is_station_configuration(columns: Iterable[str],
                             n_records: int | None = None) -> bool:
    """The recognition rule: the configuration's columns and, when the count
    is known, one to :data:`MAX_RECORDS` records."""
    if not has_configuration_columns(columns):
        return False
    return n_records is None or 1 <= n_records <= MAX_RECORDS


# ── the meanings: one place, one line each ────────────────────────────

DOCUMENTED = "documented"
ASSUMED = "assumed"

#: The instrument roles an instrument key is addressed by, before the reader
#: of the mapping gives them handles.
SONIC = "<sonic>"
CO2_H2O_ANALYSER = "<co2_h2o_analyser>"
CH4_ANALYSER = "<ch4_analyser>"


@dataclass(frozen=True)
class Column:
    """One column of the configuration: the names it goes by (shell
    patterns, case ignored; the first is the name), what it means, whether
    that is documented or assumed, the unit it is read in (the TOA5's) and
    the fluxit keys it gives (none: read and reported only)."""
    names: tuple[str, ...]
    meaning: str
    status: str
    unit: str = ""
    maps_to: tuple[str, ...] = ()


COLUMNS: tuple[Column, ...] = (
    Column(("latitude",), "the site's latitude, decimal degrees; its sign is "
           "hemisphere_NS's", DOCUMENTED, "deg", ("Site.latitude",)),
    Column(("hemisphere_NS",), "+1 north, -1 south: latitude = |latitude| x "
           "hemisphere_NS", ASSUMED, "", ("Site.latitude",)),
    Column(("longitude",), "the site's longitude, decimal degrees; its sign is "
           "hemisphere_EW's", DOCUMENTED, "deg", ("Site.longitude",)),
    Column(("hemisphere_EW",), "+1 east, -1 west: longitude = |longitude| x "
           "hemisphere_EW", ASSUMED, "", ("Site.longitude",)),
    Column(("elevation",), "the site's elevation above sea level", DOCUMENTED,
           "m", ("Site.elevation",)),
    Column(("height_measurement",), "the measurement height above ground, the "
           "sonic's", DOCUMENTED, "m", (f"instrument.{SONIC}.height",)),
    Column(("height_canopy",), "the canopy height", DOCUMENTED, "m",
           ("Site.canopy_height",)),
    Column(("displacement_user",), "the displacement height the user entered; "
           "0 is not given (fluxit derives it from the canopy height), never a "
           "real 0; taken only below the canopy and the measurement heights",
           ASSUMED, "m", ("Site.displacement_height",)),
    Column(("roughness_user",), "the roughness length the user entered; 0 is "
           "not given, never a real 0; taken only up to half the canopy height "
           "and below the measurement height", ASSUMED, "m", ("Site.roughness_length",)),
    Column(("sonic_azimuth",), "the compass bearing the sonic's head (its "
           "negative x axis) points to, against true north (EasyFlux DL "
           "manual, Table 4-1)", DOCUMENTED, "deg",
           (f"instrument.{SONIC}.north_offset", f"instrument.{SONIC}.angle_frame")),
    Column(("separatn_x_irga", "separation_x_irga"), "the open-path CO2/H2O "
           "analyser's position relative to the sonic along the sonic's x axis",
           ASSUMED, "m", (f"instrument.{CO2_H2O_ANALYSER}.offset_north",
                          f"instrument.{CO2_H2O_ANALYSER}.offset_east",
                          f"instrument.{CO2_H2O_ANALYSER}.angle_frame")),
    Column(("separatn_y_irga", "separation_y_irga"), "the open-path CO2/H2O "
           "analyser's position relative to the sonic along the sonic's y axis "
           "(to its left)", ASSUMED, "m",
           (f"instrument.{CO2_H2O_ANALYSER}.offset_north",
            f"instrument.{CO2_H2O_ANALYSER}.offset_east",
            f"instrument.{CO2_H2O_ANALYSER}.angle_frame")),
    Column(("separatn_x_tga", "separation_x_tga"), "the CH4 analyser's position "
           "relative to the sonic along the sonic's x axis", ASSUMED, "m",
           (f"instrument.{CH4_ANALYSER}.offset_north",
            f"instrument.{CH4_ANALYSER}.offset_east",
            f"instrument.{CH4_ANALYSER}.angle_frame")),
    Column(("separatn_y_tga", "separation_y_tga"), "the CH4 analyser's position "
           "relative to the sonic along the sonic's y axis (to its left)",
           ASSUMED, "m", (f"instrument.{CH4_ANALYSER}.offset_north",
                          f"instrument.{CH4_ANALYSER}.offset_east",
                          f"instrument.{CH4_ANALYSER}.angle_frame")),
    Column(("surface_type",), "the surface type, a code: 1 crop, 2 grass, "
           "3 forest, 4 shrubland, 5 bare land, 6 water (EasyFlux DL's list)",
           ASSUMED),
    Column(("fetch_intrst_*",), "the fetch of interest in the wind sector "
           "its name gives (degrees)", ASSUMED, "m"),
    Column(("fetch_wd_thrshold_*",), "the wind-direction bounds of the fetch "
           "of interest", ASSUMED, "deg"),
    Column(("height_GPS_antenna",), "the GPS antenna's height above ground",
           DOCUMENTED, "m"),
    Column(("instr_*_manufacturer",), "an instrument's manufacturer",
           DOCUMENTED),
    Column(("instr_*_model",), "an instrument's model; the first the "
           "instrument registry knows as a sonic gives north_offset_adj",
           DOCUMENTED),
)

#: surface_type's codes (EasyFlux DL's list, an assumed meaning).
SURFACE_TYPES: dict[int, str] = {1: "crop", 2: "grass", 3: "forest",
                                 4: "shrubland", 5: "bare land", 6: "water"}

#: The sonic taken when the table names none the registry knows: the CSAT3
#: family, whose north_offset_adj is -180 (an assumption).
DEFAULT_SONIC_MODEL = "csat3"

#: The unit words a TOA5 writes for each unit a column is read in.
_UNIT_WORDS: dict[str, frozenset[str]] = {
    "deg": frozenset({"decimal degrees", "degrees", "degree", "deg"}),
    "m": frozenset({"m", "meters", "metres", "meter", "metre"}),
    "": frozenset({"adimensional", "", "-", "unitless", "dimensionless"}),
}

_TIME_COLUMNS = frozenset({"TIMESTAMP", "RECORD", "SECONDS", "NANOSECONDS"})


def column_for(name: str) -> Column | None:
    """The :data:`COLUMNS` entry a column of the table is, or None."""
    low = name.strip().lower()
    for col in COLUMNS:
        if any(fnmatch.fnmatchcase(low, pat.lower()) for pat in col.names):
            return col
    return None


def meanings_table() -> list[dict]:
    """:data:`COLUMNS` as rows: column, meaning, status, unit, maps_to."""
    return [{"column": " / ".join(c.names), "meaning": c.meaning,
             "status": c.status, "unit": c.unit, "maps_to": list(c.maps_to)}
            for c in COLUMNS]


# ── reading ────────────────────────────────────────────────────────────

class StationConfigError(Refusal, ValueError):
    """A file that is not a station configuration FluxIT reads, with the reason."""


@dataclass
class StationRecord:
    """The configuration's last record as written, and where it came from."""
    source: str
    table: str
    format: str
    values: dict[str, object]
    units: dict[str, str]
    n_records: int
    record_time: str | None = None


def read(path: str | pathlib.Path) -> StationRecord:
    """The station configuration of a loose TOA5, TOB1 or TOB3 file, or of a
    bundle (``.tar``) whose metadata table is one: its last record, its units
    as declared. Raises :class:`StationConfigError` when the file holds no
    table the recognition rule takes."""
    p = pathlib.Path(path)
    if p.suffix.lower() == ".tar":
        rec = _read_bundle(p)
    else:
        with open(p, "rb") as fh:
            head = fh.read(8)
        if head.startswith(b'"TOA5"'):
            rec = _from_toa5(p.read_bytes(), str(p))
        elif head.startswith((b'"TOB1"', b'"TOB3"')):
            from fluxit import tob1, tob3
            fmt = head[1:5].decode()
            reader = tob1.read_tob1 if fmt == "TOB1" else tob3.read_tob3
            try:
                df, hdr = reader(p)
            except (tob3.Tob3Error, ValueError) as e:
                raise StationConfigError(f"{p.name}: {e}") from e
            rec = _from_frame(df, hdr, fmt, str(p))
        else:
            raise StationConfigError(f"{p.name} is not a Campbell TOA5, TOB1 or "
                                     "TOB3 table")
    if not is_station_configuration(rec.values, rec.n_records):
        raise StationConfigError(
            f"{p.name}: table '{rec.table}' ({rec.n_records} record(s)) is not a "
            "station configuration: it needs the columns "
            f"{', '.join(RECOGNITION_COLUMNS)} and 1 to {MAX_RECORDS} records")
    return rec


def _read_bundle(p: pathlib.Path) -> StationRecord:
    from fluxit import dl_bundle
    found = dl_bundle.tables(p).get(dl_bundle.METADATA, [])
    if len(found) != 1:
        raise StationConfigError(f"{p.name} holds {len(found) or 'no'} metadata "
                                 "table(s); a station configuration is one")
    source = f"{p}!{found[0]}"
    if dl_bundle.member_format(p, dl_bundle.METADATA) == dl_bundle.TOA5:
        with tarfile.open(p) as tf:
            return _from_toa5(tf.extractfile(found[0]).read(), source)
    df, hdr = dl_bundle.read_table(p, dl_bundle.METADATA)
    return _from_frame(df, hdr, dl_bundle.member_format(p, dl_bundle.METADATA), source)


def _number(text: str) -> object:
    try:
        return float(text)
    except ValueError:
        return text.strip()


def _from_toa5(data: bytes, source: str) -> StationRecord:
    rows = [r for r in csv.reader(io.StringIO(data.decode("latin-1"))) if r]
    if len(rows) < 5:
        raise StationConfigError(f"{source}: a TOA5 table without a record")
    env, names, units, records = rows[0], rows[1], rows[2], rows[4:]
    last = records[-1]
    return StationRecord(
        source=source, table=env[7] if len(env) > 7 else "", format="TOA5",
        values={c: _number(v) for c, v in zip(names, last) if c not in _TIME_COLUMNS},
        units={c: u for c, u in zip(names, units) if c not in _TIME_COLUMNS},
        n_records=len(records),
        record_time=last[0] if names[:1] == ["TIMESTAMP"] else None)


def _from_frame(df, hdr, fmt: str, source: str) -> StationRecord:
    import numpy as np

    from fluxit import tob1
    if df.empty:
        raise StationConfigError(f"{source}: table '{hdr.table_name}' holds no record")
    last = df.iloc[-1]
    values: dict[str, object] = {}
    for c in df.columns:
        if c in _TIME_COLUMNS:
            continue
        v = last[c]
        values[c] = (v.decode("ascii", "replace").strip("\x00 ") if isinstance(v, bytes)
                     else float(v) if np.issubdtype(type(v), np.number) else v)
    t = tob1.naive_datetimes(df).iloc[-1]
    return StationRecord(
        source=source, table=hdr.table_name, format=fmt, values=values,
        units={c: u for c, u in zip(hdr.column_names, hdr.units)
               if c not in _TIME_COLUMNS},
        n_records=len(df), record_time=str(t))


# ── the mapping ────────────────────────────────────────────────────────

#: The frame of an angle the configuration gives: true north
#: (``[instrument.*] angle_frame = geographic``, ``metadata.ANGLE_FRAMES``).
GEOGRAPHIC = "geographic"


@dataclass
class Value:
    """One fluxit metadata key the configuration declares. ``frame`` is
    :data:`GEOGRAPHIC` for an angle against true north (the sonic's
    ``north_offset``, an analyser's ``offset_north`` / ``offset_east``): its
    instrument block takes ``angle_frame = geographic``, and each slot turns
    it to magnetic north by the site's declination in force."""
    key: str
    value: float
    unit: str
    columns: tuple[str, ...]
    assumed: bool
    how: str
    frame: str = ""

    def to_dict(self) -> dict:
        return {"key": self.key, "value": self.value, "unit": self.unit,
                "columns": list(self.columns), "assumed": self.assumed,
                "how": self.how, "frame": self.frame}


@dataclass
class Undeclared:
    """A key the configuration would give and does not, with the reason
    (``key`` None for a column that maps to no key)."""
    key: str | None
    columns: tuple[str, ...]
    reason: str

    def to_dict(self) -> dict:
        return {"key": self.key, "columns": list(self.columns), "reason": self.reason}


@dataclass
class Reported:
    """A column read and reported that maps to no key."""
    column: str
    value: object
    unit: str
    meaning: str
    assumed: bool

    def to_dict(self) -> dict:
        return {"column": self.column, "value": self.value, "unit": self.unit,
                "meaning": self.meaning, "assumed": self.assumed}


@dataclass
class StationConfiguration:
    """What a configuration record gives fluxit's metadata."""
    source: str = ""
    table: str = ""
    format: str = ""
    record_time: str | None = None
    n_records: int = 1
    units_declared: bool = True
    sonic_model: str = ""
    values: list[Value] = field(default_factory=list)
    undeclared: list[Undeclared] = field(default_factory=list)
    reported: list[Reported] = field(default_factory=list)
    assumptions: list[dict] = field(default_factory=list)
    #: What the sidecar beside the configuration gave (:func:`with_sidecar`):
    #: its ``path``, the ``keys`` it added, the ``conflicts`` with the
    #: configuration and the keys it ``refused``; None without a sidecar.
    sidecar: dict | None = None

    def value(self, key: str) -> float | None:
        return next((v.value for v in self.values if v.key == key), None)

    def ini_keys(self, handles: Mapping[str, str]) -> dict[str, float | str]:
        """The values as ``section.key`` of the metadata INI, each instrument
        role (``<sonic>``, ``<co2_h2o_analyser>``, ``<ch4_analyser>``, or the
        same without the brackets) replaced by its handle in ``handles``; a
        role without a handle is left out. An instrument given an angle
        against true north gets ``angle_frame = geographic`` beside it."""
        named = {(r if r.startswith("<") else f"<{r}>"): h for r, h in handles.items()}
        out: dict[str, float | str] = {}
        for v in self.values:
            role = next((r for r in (SONIC, CO2_H2O_ANALYSER, CH4_ANALYSER)
                         if r in v.key), None)
            if role is None:
                out[v.key] = v.value
            elif role in named:
                out[v.key.replace(role, named[role])] = v.value
                if v.frame:
                    out[f"instrument.{named[role]}.angle_frame"] = v.frame
        return out

    def to_dict(self) -> dict:
        out = {"source": self.source, "table": self.table, "format": self.format,
               "record_time": self.record_time, "records": self.n_records,
               "units_declared": self.units_declared,
               "sonic_model": self.sonic_model,
               "values": [v.to_dict() for v in self.values],
               "undeclared": [u.to_dict() for u in self.undeclared],
               "reported": [r.to_dict() for r in self.reported],
               "assumptions": list(self.assumptions)}
        if self.sidecar is not None:
            out["sidecar"] = dict(self.sidecar)
        return out


def map_file(path: str | pathlib.Path) -> StationConfiguration:
    """:func:`read`, :func:`map_record` and :func:`with_sidecar` in one."""
    rec = read(path)
    return with_sidecar(map_record(rec.values, rec.units, source=rec.source,
                                   table=rec.table, fmt=rec.format,
                                   record_time=rec.record_time,
                                   n_records=rec.n_records), path)


# ── the sidecar: FluxIT's own keys for what the table lacks ────────────

#: The sidecar's suffix (DESIGN.md D43): the configuration
#: ``stn_confg_array_TOA5.dat`` takes ``stn_confg_array_TOA5.fluxit.ini``
#: beside it, a bundle ``X.tar`` ``X.fluxit.ini``.
SIDECAR_SUFFIX = ".fluxit.ini"

#: A sidecar names an instrument by the role the configuration gives it,
#: ``[instrument.ch4_analyser]`` (or ``[instrument.<ch4_analyser>]``), never
#: by a handle: the handles are chosen when the station is described.
SIDECAR_ROLES: dict[str, str] = {r.strip("<>"): r for r in
                                 (SONIC, CO2_H2O_ANALYSER, CH4_ANALYSER)}

#: The angles an instrument block turns by its ``angle_frame``; a sidecar
#: does not give them, since the configuration sets the frame of its own.
SIDECAR_ANGLES = frozenset({"north_offset", "offset_north", "offset_east"})


def sidecar_path(path: str | pathlib.Path) -> pathlib.Path:
    """The sidecar a configuration at ``path`` (a file, a bundle, or a
    bundle member ``X.tar!member``) takes: its name's stem +
    :data:`SIDECAR_SUFFIX`, in its folder."""
    p = pathlib.Path(str(path).split("!", 1)[0])
    return p.with_name(p.stem + SIDECAR_SUFFIX)


def is_sidecar(path: str | pathlib.Path) -> bool:
    """True for a file named ``<stem>.fluxit.ini`` beside another file of
    that stem (the configuration it goes with), names compared without
    regard to case."""
    p = pathlib.Path(path)
    name = p.name.lower()
    if not name.endswith(SIDECAR_SUFFIX) or len(name) == len(SIDECAR_SUFFIX):
        return False
    stem = name[:-len(SIDECAR_SUFFIX)]
    try:
        return any(q.stem.lower() == stem and q.name.lower() != name and q.is_file()
                   for q in p.parent.iterdir())
    except OSError:
        return False


def _sidecar_prefix(section: str) -> str | None:
    if section == "Site":
        return "Site"
    head, _, role = section.partition(".")
    if head == "instrument" and role.strip("<>") in SIDECAR_ROLES:
        return f"instrument.{SIDECAR_ROLES[role.strip('<>')]}"
    return None


def with_sidecar(conf: StationConfiguration,
                 path: str | pathlib.Path) -> StationConfiguration:
    """``conf`` with the keys of the sidecar beside the configuration at
    ``path`` (:func:`sidecar_path`) added, in place; unchanged without one.

    The sidecar is a FluxIT metadata INI in part (``;`` and ``#`` comments,
    inline too): ``[Site]`` and ``[instrument.<role>]`` sections, the role
    ``sonic``, ``co2_h2o_analyser`` or ``ch4_analyser``, holding numbers in
    the units FluxIT's metadata reads them in (``metadata_keys.toml``). A key
    the configuration gives keeps the configuration's value, and the conflict
    is noted (a warning, and ``sidecar["conflicts"]``); a key the
    configuration leaves undeclared is filled, its undeclared entry dropped.
    Refused, with the reason, in ``sidecar["refused"]``: a key FluxIT's
    metadata does not read, one that is not a number, an angle
    (:data:`SIDECAR_ANGLES`), a section of another kind."""
    import configparser

    from fluxit import metadata_keys

    side = sidecar_path(path)
    if not side.is_file():
        return conf
    record: dict = {"path": str(side), "keys": [], "conflicts": [], "refused": []}
    conf.sidecar = record

    def refuse(key: str | None, reason: str) -> None:
        logger.warning("The station configuration's sidecar %s: %s", side.name, reason)
        record["refused"].append({"key": key, "reason": reason})

    parser = configparser.ConfigParser(interpolation=None,
                                       inline_comment_prefixes=(";", "#"))
    parser.optionxform = str
    try:
        parser.read(side, encoding="utf-8")
    except (configparser.Error, UnicodeDecodeError) as e:
        refuse(None, f"not read as a FluxIT INI, nothing taken from it: {e}")
        return conf
    given = {v.key: v for v in conf.values}
    for section in parser.sections():
        prefix = _sidecar_prefix(section)
        for name, text in parser.items(section):
            key = f"{prefix or section}.{name}"
            if prefix is None:
                refuse(key, f"[{section}] is neither [Site] nor [instrument.<role>] "
                       f"with a role of {', '.join(SIDECAR_ROLES)}")
                continue
            entry = metadata_keys.lookup(key.replace("<", "").replace(">", ""))
            if entry is None:
                refuse(key, f"{name} is not a key FluxIT's metadata reads in [{section}]")
                continue
            if entry["kind"] == "instrument" and name in SIDECAR_ANGLES:
                refuse(key, f"{name} is an angle, whose north is the block's "
                       "angle_frame: the configuration gives it, or the station's "
                       "description does")
                continue
            if entry["type"] not in ("number", "integer"):
                refuse(key, f"{name} is {entry['type']}: a sidecar gives numbers only")
                continue
            try:
                x = float(text)
            except ValueError:
                x = math.nan
            if not math.isfinite(x):
                refuse(key, f"{name} = {text!r} is not a number")
                continue
            unit = entry.get("unit") or ""
            if key in given:
                kept = given[key]
                logger.warning(
                    "The station configuration gives %s = %.10g %s; its sidecar %s's "
                    "%.10g is not taken (the configuration wins)",
                    key, kept.value, kept.unit, side.name, x)
                record["conflicts"].append({"key": key, "configuration": kept.value,
                                            "sidecar": x, "unit": unit})
                continue
            how = f"{x:.10g} {unit}".rstrip() + f" from {side.name}"
            was = [u for u in conf.undeclared if u.key == key]
            if was:
                how += f" (the configuration: {was[0].reason})"
                conf.undeclared = [u for u in conf.undeclared if u.key != key]
            value = Value(key, x, unit, (), False, how)
            conf.values.append(value)
            given[key] = value
            record["keys"].append(key)
    return conf


def _wrap360(deg: float) -> float:
    out = float(deg) % 360.0
    return 0.0 if out >= 360.0 else out


def _clean(x: float, ndigits: int = 6) -> float:
    """``x`` rounded to ``ndigits`` decimals, -0 made 0: trigonometry's last
    bits (sin 180 deg is 1.2e-16) are not a separation."""
    return round(x, ndigits) + 0.0


def _sonic_north_offset_adj(models: list[str]) -> tuple[str, float, bool]:
    """``(model, north_offset_adj, assumed)``: the first of ``models`` the
    registry knows as a sonic (or an integrated sonic-analyser), else the
    CSAT3 family (assumed)."""
    from fluxit.instruments import lookup_instrument
    for model in models:
        for kind in ("anemometer", "integrated"):
            entry = lookup_instrument(model, kind)
            if entry:
                return model, float(entry.get("north_offset_adj", 0.0)), False
    entry = lookup_instrument(DEFAULT_SONIC_MODEL, "anemometer")
    return DEFAULT_SONIC_MODEL, float(entry.get("north_offset_adj", 0.0)), True


#: Where the open-path :data:`DEFAULT_IRGA_SEPARATIONS` come from.
DEFAULT_SEPARATION_SOURCE = ("EasyFlux DL open-path manual, Table 4-1, Station "
                             "variables: IRGA Coord x and y")

#: Ben Conrad's figures (CSI, email to G. Fratini, 24 Nov 2026), which
#: confirm the manual's open-path ones and give the CPEC's.
BEN_CONRAD_SOURCE = "Ben Conrad, CSI, 24 Nov 2026"

#: CSI's defaults for ``separation_x_IRGA`` / ``separation_y_IRGA`` (x, y in
#: metres, the sonic's frame: x along +x, behind the array toward the block;
#: y to the left when facing the block), by the instruments a table names
#: (registry spellings), taken when the table gives neither: an IRGASON's
#: analyser shares the sonic's measurement volume; an EC150 at the mounting
#: position closest to the CSAT3A's measurement volume; a CPEC's EC155 intake.
#: The first entry whose every model the table names is taken. Each entry:
#: ``(models, (x, y), words, source)``.
DEFAULT_IRGA_SEPARATIONS: tuple[
        tuple[tuple[str, ...], tuple[float, float], str, str], ...] = (
    (("irgason",), (0.0, 0.0), "an IRGASON",
     f"{DEFAULT_SEPARATION_SOURCE}; {BEN_CONRAD_SOURCE}"),
    (("ec150", "csat3a"), (0.04066, 0.02905), "an EC150 with a CSAT3A",
     f"{DEFAULT_SEPARATION_SOURCE}; {BEN_CONRAD_SOURCE}"),
    (("ec155", "csat3a"), (0.15020, -0.03218), "a CPEC (an EC155's intake by a CSAT3A)",
     BEN_CONRAD_SOURCE),
)


def _default_irga_separation(
        record: Mapping[str, object],
) -> tuple[tuple[str, ...], tuple[float, float], str, str] | None:
    """``(model columns, (x, y), words, source)``: CSI's default IRGA
    separation for the instruments the record's ``instr_*_model`` columns
    name, or None."""
    from fluxit.instruments import _normalize_model
    named = {_normalize_model(str(v)): str(k) for k, v in record.items()
             if fnmatch.fnmatchcase(str(k).lower(), "instr_*_model") and str(v).strip()}
    for models, xy, words, source in DEFAULT_IRGA_SEPARATIONS:
        if all(m in named for m in models):
            return tuple(named[m] for m in models), xy, words, source
    return None


def _implausible_displacement(d: float, canopy: float | None, z: float | None) -> str | None:
    """Why a displacement height ``d`` cannot be the station's, or None: it
    lies within the canopy (0 <= d < canopy height) and below the
    measurement height, else ``z - d`` is no height above the zero plane."""
    if d < 0:
        return "negative"
    if canopy is not None and d >= canopy:
        return f"not below the canopy height {canopy:.10g} m"
    if z is not None and d >= z:
        return f"not below the measurement height {z:.10g} m"
    return None


def _implausible_roughness(z0: float, canopy: float | None, z: float | None) -> str | None:
    """Why a roughness length ``z0`` cannot be the station's, or None: a
    canopy's is a fraction of its height, about a tenth, and above
    :data:`ROUGHNESS_MAX_OF_CANOPY` of it it is not taken; over a canopy of
    0 m (bare land) only the measurement height bounds it."""
    if z0 < 0:
        return "negative"
    if canopy is not None and canopy > 0 and z0 > ROUGHNESS_MAX_OF_CANOPY * canopy:
        return (f"more than {ROUGHNESS_MAX_OF_CANOPY:g} of the canopy height "
                f"{canopy:.10g} m")
    if z is not None and z0 >= z:
        return f"not below the measurement height {z:.10g} m"
    return None


def map_record(record: Mapping[str, object],
               units: Mapping[str, str] | None = None, *, source: str = "",
               table: str = "", fmt: str = "", record_time: str | None = None,
               n_records: int = 1) -> StationConfiguration:
    """The configuration record as fluxit metadata keys, by :data:`COLUMNS`'
    meanings (see the module docstring for the arithmetic). ``units`` are the
    table's declared units by column; a table declaring none (the TAR's) is
    read in the TOA5's, and every value is then assumed."""
    units = {k.lower(): (u or "").strip() for k, u in (units or {}).items()}
    out = StationConfiguration(source=source, table=table, format=fmt,
                               record_time=record_time, n_records=n_records,
                               units_declared=any(units.values()))
    by_low = {str(k).strip().lower(): (str(k), v) for k, v in record.items()}
    assumed_columns: set[str] = set()

    def find(name: str) -> tuple[str, object] | None:
        return by_low.get(name.lower())

    def first(col: Column) -> tuple[str, object] | None:
        return next((by_low[n.lower()] for n in col.names if n.lower() in by_low), None)

    def note(name: str, col: Column) -> bool:
        """Whether the column's value rests on an assumption (its meaning or
        its unit); listed once among the assumptions."""
        declared = units.get(name.lower(), "")
        unit_assumed = not declared and col.unit != ""
        if col.status == ASSUMED and name not in assumed_columns:
            assumed_columns.add(name)
            out.assumptions.append({"column": name, "meaning": col.meaning})
        return col.status == ASSUMED or unit_assumed

    def unit_problem(name: str, col: Column) -> str | None:
        declared = units.get(name.lower(), "")
        if declared and declared.lower() not in _UNIT_WORDS[col.unit]:
            return (f"{name} is declared in '{declared}', not in "
                    f"{col.unit or 'a plain number'} as it is read")
        return None

    def number(name: str, v: object) -> float | None:
        try:
            x = float(v)  # type: ignore[arg-type]
        except (TypeError, ValueError):
            return None
        return x if math.isfinite(x) else None

    def column(name: str) -> Column:
        col = column_for(name)
        if col is None:
            raise KeyError(name)
        return col

    # position: |value| x hemisphere code
    for coord, hemi, limit, key, words in (
            ("latitude", "hemisphere_NS", 90.0, "Site.latitude", ("north", "south")),
            ("longitude", "hemisphere_EW", 180.0, "Site.longitude", ("east", "west"))):
        got, code = find(coord), find(hemi)
        if got is None or code is None:
            continue
        cols = (got[0], code[0])
        x, c = number(*got), number(*code)
        problem = unit_problem(got[0], column(coord))
        assumed = note(got[0], column(coord)) | note(code[0], column(hemi))
        if problem:
            out.undeclared.append(Undeclared(key, cols, problem))
        elif x is None:
            out.undeclared.append(Undeclared(key, cols, f"{got[0]} is not a number "
                                             f"({got[1]!r})"))
        elif c not in (1.0, -1.0):
            out.undeclared.append(Undeclared(
                key, cols, f"{code[0]} is {code[1]!r}, not 1 ({words[0]}) or -1 "
                f"({words[1]}): the sign of the {coord} is unknown"))
        elif abs(x) > limit:
            out.undeclared.append(Undeclared(key, cols, f"{got[0]} {x:.10g} is "
                                             f"outside -{limit:.10g}..{limit:.10g}"))
        else:
            val = _clean(abs(x) * c, 9)
            how = f"|{x:.10g}| x {c:+g} = {val:.10g}"
            if x != 0 and math.copysign(1.0, x) != c:
                how += (f" (the column's own sign disagrees with {code[0]}; "
                        "the code is taken)")
            out.values.append(Value(key, val, "deg", cols, assumed, how))

    # plain lengths
    for name, key, positive in (("elevation", "Site.elevation", None),
                                ("height_measurement", f"instrument.{SONIC}.height", True),
                                ("height_canopy", "Site.canopy_height", False)):
        got = find(name)
        if got is None:
            continue
        col = column(name)
        x = number(*got)
        assumed = note(got[0], col)
        problem = unit_problem(got[0], col)
        if problem:
            out.undeclared.append(Undeclared(key, (got[0],), problem))
        elif x is None:
            out.undeclared.append(Undeclared(key, (got[0],),
                                             f"{got[0]} is not a number ({got[1]!r})"))
        elif positive is True and x <= 0:
            out.undeclared.append(Undeclared(key, (got[0],), f"{got[0]} {x:.10g} m is "
                                             "not a height above ground"))
        elif positive is False and x < 0:
            out.undeclared.append(Undeclared(key, (got[0],), f"{got[0]} {x:.10g} m is "
                                             "negative"))
        else:
            out.values.append(Value(key, x, "m", (got[0],), assumed, f"{x:.10g} m as written"))

    # the user's displacement and roughness: 0 is not given, and a value the
    # canopy and the measurement height make implausible is not taken
    # (fluxit-250, D14982): the key stays undeclared, as for a 0
    canopy = out.value("Site.canopy_height")
    z = out.value(f"instrument.{SONIC}.height")
    for name, key, absent, implausible in (
            ("displacement_user", "Site.displacement_height",
             "fluxit derives the displacement from the canopy height",
             lambda x: _implausible_displacement(x, canopy, z)),
            ("roughness_user", "Site.roughness_length",
             "ROUGHNESS_LENGTH stays missing in the output",
             lambda x: _implausible_roughness(x, canopy, z))):
        got = find(name)
        if got is None:
            continue
        col = column(name)
        x = number(*got)
        assumed = note(got[0], col)
        problem = unit_problem(got[0], col)
        if problem:
            out.undeclared.append(Undeclared(key, (got[0],), problem))
        elif x is None:
            out.undeclared.append(Undeclared(key, (got[0],),
                                             f"{got[0]} is not a number ({got[1]!r})"))
        elif x == 0:
            out.undeclared.append(Undeclared(key, (got[0],), f"{got[0]} is 0, which "
                                             f"means not given: {absent}"))
        elif (why := implausible(x)) is not None:
            reason = f"{got[0]} {x:.10g} m is {why}: not taken, {absent}"
            logger.warning("The station configuration's %s", reason)
            out.undeclared.append(Undeclared(key, (got[0],), reason))
        else:
            out.values.append(Value(key, x, "m", (got[0],), assumed, f"{x:.10g} m as written"))

    # the sonic's azimuth: its north offset, and the analysers' separations
    models = [str(v) for k, v in record.items()
              if fnmatch.fnmatchcase(str(k).lower(), "instr_*_model") and str(v).strip()]
    model, adj, model_assumed = _sonic_north_offset_adj(models)
    out.sonic_model = model
    az = find("sonic_azimuth")
    bearing = None
    if az is not None:
        col = column("sonic_azimuth")
        a = number(*az)
        az_assumed = note(az[0], col) or model_assumed
        problem = unit_problem(az[0], col)
        key = f"instrument.{SONIC}.north_offset"
        if problem or a is None:
            out.undeclared.append(Undeclared(key, (az[0],), problem or
                                             f"{az[0]} is not a number ({az[1]!r})"))
        else:
            if model_assumed:
                out.assumptions.append({
                    "column": "(sonic model)",
                    "meaning": f"the table names no sonic the registry knows: the "
                               f"CSAT3 family's convention is taken "
                               f"(north_offset_adj {adj:.10g})"})
            raw = a + 180.0 - adj
            north_offset = _clean(_wrap360(raw), 9)
            bearing = _wrap360(a + 180.0)
            out.values.append(Value(
                key, north_offset, "deg", (az[0],), az_assumed,
                f"sonic_azimuth {a:.10g} + 180 - north_offset_adj ({adj:.10g}, {model}) "
                f"= {raw:.10g}, wrapped to 0..360: {north_offset:.10g} against true "
                "north (angle_frame = geographic: each half-hour subtracts the "
                "site's magnetic_offset in force)", GEOGRAPHIC))
    for suffix, role in (("irga", CO2_H2O_ANALYSER), ("tga", CH4_ANALYSER)):
        xs = first(column(f"separatn_x_{suffix}"))
        ys = first(column(f"separatn_y_{suffix}"))
        default = None
        if xs is None and ys is None:
            default = _default_irga_separation(record) if suffix == "irga" else None
            if default is None:
                continue
        keys = (f"instrument.{role}.offset_north", f"instrument.{role}.offset_east")
        if default is not None:
            cols, (x, y), who, source = default
            problem = None
            out.assumptions.append({
                "column": "separation_x_IRGA, separation_y_IRGA",
                "meaning": f"the table gives no IRGA separation for {who}: CSI's "
                           f"default is taken, x {x:.10g} m and y {y:.10g} m "
                           f"({source})"})
        else:
            cols = tuple(c[0] for c in (xs, ys) if c is not None)
            for c in (xs, ys):
                if c is not None:
                    note(c[0], column(c[0]))
            problem = next((p for c in (xs, ys) if c is not None
                            for p in [unit_problem(c[0], column(c[0]))] if p), None)
            x = number(*xs) if xs is not None else None
            y = number(*ys) if ys is not None else None
        if problem is None and (x is None or y is None):
            problem = ("the separation needs both its x and its y as numbers "
                       f"({', '.join(f'{c[0]} = {c[1]!r}' for c in (xs, ys) if c)})")
        if problem is None and bearing is None:
            problem = ("the separation is turned to north and east by "
                       "sonic_azimuth, which is not usable")
        if problem:
            out.undeclared.extend(Undeclared(k, cols, problem) for k in keys)
            continue
        b = math.radians(bearing)
        north = _clean((x * math.cos(b) + y * math.sin(b)) * 100.0)
        east = _clean((x * math.sin(b) - y * math.cos(b)) * 100.0)
        frame = (f"x {x:.10g} m, y {y:.10g} m in the sonic's frame, its +x axis to "
                 f"{bearing:.10g} deg true (sonic_azimuth + 180)")
        if default is not None:
            frame = (f"the table gives no separation_x_IRGA / separation_y_IRGA: "
                     f"CSI's default for {default[2]} ({default[3]}), {frame}")
        true_north = ("against true north (angle_frame = geographic: each half-hour "
                      "turns it by the site's magnetic_offset in force)")
        out.values.append(Value(keys[0], north, "cm", cols, True,
                                f"{frame}: x cos B + y sin B = {north:.10g} cm "
                                f"{true_north}", GEOGRAPHIC))
        out.values.append(Value(keys[1], east, "cm", cols, True,
                                f"{frame}: x sin B - y cos B = {east:.10g} cm "
                                f"{true_north}", GEOGRAPHIC))

    # the surface type: a code, mapped to no key
    st = find("surface_type")
    if st is not None:
        col = column("surface_type")
        note(st[0], col)
        code = number(*st)
        if code is not None and code.is_integer() and int(code) in SURFACE_TYPES:
            out.reported.append(Reported(st[0], st[1], "", f"{SURFACE_TYPES[int(code)]} "
                                         f"(code {int(code)})", True))
        else:
            known = ", ".join(f"{k} {v}" for k, v in SURFACE_TYPES.items())
            out.undeclared.append(Undeclared(None, (st[0],), f"{st[0]} is {st[1]!r}, "
                                             f"not one of the codes ({known})"))

    # read and reported only
    for name, v in record.items():
        col = column_for(str(name))
        if col is None or col.maps_to or str(name).lower() == "surface_type":
            continue
        out.reported.append(Reported(str(name), v, units.get(str(name).lower()) or col.unit,
                                     col.meaning, note(str(name), col)))
    for name, v in record.items():
        if column_for(str(name)) is None:
            out.reported.append(Reported(str(name), v, units.get(str(name).lower(), ""),
                                         "not a column of the configuration FluxIT "
                                         "knows", False))
    if not out.units_declared:
        out.assumptions.insert(0, {
            "column": "(units)",
            "meaning": "the table declares no units: each column is read in the "
                       "unit the TOA5 configuration declares for it"})
    return out


def main(argv: list[str] | None = None) -> int:
    """``python -m fluxit.campbell_station <file|bundle> [...]``: each file's
    configuration, mapped, as JSON (one object per file, a list for several).
    Exit 2 when a file is not a station configuration."""
    import argparse
    import json
    import sys
    ap = argparse.ArgumentParser(prog="python -m fluxit.campbell_station",
                                 description=main.__doc__)
    ap.add_argument("paths", nargs="+")
    args = ap.parse_args(argv)
    out = []
    for p in args.paths:
        try:
            out.append(map_file(p).to_dict())
        except StationConfigError as e:
            print(f"Refused: {e}", file=sys.stderr)
            return 2
    print(json.dumps(out[0] if len(out) == 1 else out, indent=1, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
