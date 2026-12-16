# Campbell binaries: TOB1, TOB3, EasyFlux DL bundles

> **Status: implemented** (TOB1 2026-09; TOB3 and DL bundles 2026-11-04,
> task fluxit-032). Evidence:
> `evidence/2026-11-04-tob3-against-the-converter.md`,
> `evidence/2026-11-04-dl-bundle-against-tar-extract.md`.

A Campbell logger writes its high-frequency table as one file covering hours
to days, or, under EasyFlux DL, one archive per retrieval. FluxIT reads three
such formats:

| Format | Module | What it is |
|---|---|---|
| TOB1 `.dat` | `fluxit.tob1` | Five ASCII header lines, then fixed-size records, each starting with `SECONDS`, `NANOSECONDS`, `RECORD` |
| TOB3 `.dat` | `fluxit.tob3` | The card's ring memory: six ASCII header lines, then frames of a fixed size, each a time-stamped header, records and a footer carrying a validation stamp |
| EasyFlux DL `.tar` | `fluxit.dl_bundle` | One retrieval: a Time_Series table (TOB1, the raw data), a Biomet table (TOB1) and a MetaData table (TOA5) |
| Campbell TAR `.tar` | `fluxit.dl_bundle` | One half hour: Time_Series, Biomet and Metadata tables, all TOB3 (D10) |

The `.dat` reader sniffs the first line (`"TOB1"`, `"TOB3"`, otherwise
delimited text); `.tar` has a reader of its own.
`fluxit.campbell.placed_by_payload` answers "is this file placed by its own
time stamps?" once, for onboarding, the name-collision check and preflight.

## How a file becomes store entries

All three are **placed by their payload**, never by their name: onboarding
takes the time of the earliest and the latest sample (`tob1.time_range`, a
two-record peek; `tob3.time_range`, a scan of the frame headers and footers,
the records not decoded; `dl_bundle.time_range`, the Time_Series member's
first and last record, read in the archive) and expands the file into one
worklist entry per
30-minute piece (`TOB1_PIECE_SECONDS`) it covers. Samples are stamped at the
end of their scan interval, so a sample on a piece boundary belongs to the
piece before it. Each piece is the samples stamped in `(start, start + 1800]`,
cut into the store's chunks by their own stamps (`store-chunks.md` D5). The
logger clock is read through the metadata's `input_timestamp` and
`Site.utc_offset`, like a file name. The decoded file is cached per worker,
so the pieces of one file decode it once.

## D1. A TOB3 decodes to the frame of its TOB1 conversion

`tob3.read_tob3` returns exactly what `tob1.read_tob1` returns for the TOB1
that Campbell's converter writes from the same file: `SECONDS`,
`NANOSECONDS`, `RECORD` (unsigned 32-bit, seconds since 1990), then the
table's columns in file order, each in its own type (IEEE4 stays float32).
So one profile serves both — `columns = IGNORE, IGNORE, IGNORE, U@A, …` —
and a station that switches from converted TOB1 to raw TOB3 keeps its
metadata. On the bench the two frames are bit-identical. *Rejected:* running
the converter (a closed Windows binary, which is what a UI did);
a frame indexed by time without the three columns (a second profile shape
for the same table).

## D2. Every rule is the converter's, established against it

The byte order of each type, FP2, the frame-time resolutions, the footer's
flags, minor frames and the ring's reading order were found by running the
converter on synthetic files, not taken from documentation, and
the test data's `fixtures/tob3/` (`tests/testdata.py`) keeps those files beside its output; the rules are in
the evidence and in `tob3.py`'s docstring. Two of them surprise:
`SecUsec` is ten microseconds, and a wrapped ring's start is found by
bisection. *Rejected:* a reader from the format description alone (it would
differ from the files the converter has been producing).

## D3. Reading stops where the converter stops

In ring order, reading stops at the first frame without a valid stamp, as
the converter's does; FluxIT warns when valid frames lie beyond it. A
wrapped ring whose bisection meets such a frame is refused as damaged (the
converter returns no record). *Rejected:* skipping bad frames and reading
on (more data, but not the data the converter returns, and a stamp that is wrong is
not a frame known to be right).

## D4. What is not a time series is refused, with the reason

`tob3.Tob3Error` names it: an event-driven table (interval 0) or an
interval unit the converter does not know; `BOOL*`, `NSEC` and `SecNano`
columns; a type, resolution or minor-frame size the converter refuses
too. Onboarding logs the reason and skips the file; `fluxit.identify` says
it before. *Rejected:* decoding them as the converter does (every record
of an event table at its frame's time is no time base).

## D5. FP2 in a TOB3 is the converter's FP2

Big-endian, `0x1FFF` +INF, `0x9FFF` -INF, `0x9FFE` NaN, the value the
mantissa divided by its power of ten (`tob3.fp2_values`, equal to the
converter on all 65536 codes). The TOB1 reader's FP2 differs (little-endian,
other markers, a multiplication); that is recorded in the evidence and left
as it is, because changing it changes numbers.

## D6. TOB3 pieces come from a scan of the frames

The earliest and latest record are found by reading every frame's header
and footer (a memory map; 0.14 s for the bench's 167 MB day), so a clock
step, a wrapped ring or a bad frame cannot put a piece where no sample is.
Onboarding reads every file in full for its hash anyway. *Rejected:* the
bisection `fluxit.identify` uses for its sniff (cheaper, wrong on a damaged
or stepped file).

## D7. A bundle's table is read as the same TOB1 on disk is read

A member is known by the table name in its first header line, as a UI's
`tar_extract.py` knew it: a TOB1 whose name holds `time_series` or
`timeseries` is the time series, one holding `biomet` is biomet, a TOA5
named `MetaData` the metadata (or, since fluxit-230, a table with the station
configuration's columns, D11). `dl_bundle.read_table` copies the member to a
temporary file and reads it with `tob1.read_tob1`, so a bundle's Time_Series
is exactly the TOB1 extracted from it, and onboards under a TOB1 profile.
*Rejected:* the member's file name (it varies by station and program; it is
what `fluxit.identify` matched first); a second, in-memory TOB1 decoder (two
decoders of one format drift).

## D8. One Time_Series table a bundle

A `.tar` with none is not a bundle (`placed_by_payload` says so and it is
not read); one with two is refused, naming both members. *Rejected:* the last
one, as a UI's extraction did by accident.

## D9. The Biomet table is the biomet stream's; MetaData is not onboarded

`dl_bundle.read_table(path, "biomet")` reads the Biomet table, and
`onboard_biomet` reads it under `[biomet] format = campbell` (since
fluxit-034; [biomet-tables.md](biomet-tables.md) D8). The EC stream reads
only the Time_Series table.
The MetaData table (position, heights, instrument models) is not onboarded:
it is a description, and what describes a station is the metadata timeline.
`dl_bundle.read_metadata` reads its last record as written, and identify
shows it (`details["metadata_table"]`) for whoever builds the metadata, and
since fluxit-230 maps it to metadata keys (D12).

## D10. Campbell's TAR: the same bundle, three TOB3 tables (fluxit-223)

Campbell's TAR (`<serial>.EasyFlux_Pro_<YYYY_MM_DD_HHMM>.tar`, one per half
hour) holds `Time_Series`, `Biomet` and `Metadata`, all TOB3, the last two of
one record stamped at the half hour's end. It is read as a bundle: a TOB3
member is known by the table its *second* header line names (its first is
the environment), and `read_table` decodes it with `tob3.read_tob3`, whose
frame is the TOB1 frame, so one profile reads both layouts. A TOB3 table's
header declares its record interval, so the biomet reader places a table
of one record (`[start, end] = [stamp - interval, stamp]`), which a TOB1 or
TOA5 table, declaring none, cannot be; a standalone TOB3 summary table is
read as biomet the same way.

The Metadata table holds `sonic_azimuth, latitude, hemisphere_NS, longitude,
hemisphere_EW, elevation, height_measurement, surface_type, height_canopy,
displacement_user, roughness_user, separation_x_irga, separation_y_irga`,
the fetch of interest by sector and the fetch thresholds. Until fluxit-230
FluxIT took nothing from it, because the table declares no units and codes
the hemispheres and the surface type by numbers whose meaning the file does
not carry. Since fluxit-230 it maps them under named, assumed meanings
(D12): Grey's word on 2026-11-22, the meanings to be verified with Campbell.

A swap or a power failure leaves partial archives (records from 0 after a
restart; a table pre-sized larger with most frames unwritten): each is read
to its last record and onboarded as the partial piece it is. Two files for
one piece (a half hour retrieved twice under two names) keep one, and
`Store.merge_day` says which replaced which; two files of one name in two
folders are refused before anything is read (`io.check_name_collisions`).

## D11. The station configuration is known by its columns (fluxit-230)

The table that describes the station is named by the program, not by
Campbell: `MetaData` (EasyFlux DL), `Metadata` (the TAR), `stn_confg_array`
(a GRANITE OPEC program, a loose TOA5). A Campbell table (TOA5, TOB1 or
TOB3), loose or in a bundle, is the station configuration when its columns
include `latitude`, `longitude`, `height_measurement`, `sonic_azimuth`,
`hemisphere_NS` and `hemisphere_EW` and it holds one to ten records
(`campbell_station.RECOGNITION_COLUMNS`, `MAX_RECORDS`; DECISIONS 11761);
in a bundle a table named `MetaData` stays the metadata by its name.
`fluxit.identify` calls a loose one `campbell-station-config` ("Campbell
station configuration (TOA5), table 'stn_confg_array', 1 record"); it feeds
no group of the onboarding INI. *Rejected:* the four columns alone
(EasyFlux DL's `Flux_CSFormat` table echoes them among its fluxes; only the
configuration codes the hemispheres); the table's name (it varies with the
program); no record bound (a long table carrying such columns is a time
series of its own).

## D12. The configuration maps to metadata keys under named meanings (fluxit-230)

`fluxit.campbell_station.COLUMNS` is the one place each column's meaning is
written, *documented* (its name and the TOA5's units say it) or *assumed*
(the dispatcher's informed guess, accepted by Grey on 2026-11-22 until
Campbell confirms it); a correction is one line there (DECISIONS 11762).
`map_record` turns the last record into fluxit keys, each with its columns,
its arithmetic (`how`) and an `assumed` mark; instrument keys name the
instrument by role (`instrument.<sonic>.north_offset`,
`<co2_h2o_analyser>`, `<ch4_analyser>`), which
`StationConfiguration.ini_keys(handles)` replaces by the station's handles.

| Column | Meaning | | fluxit key |
|---|---|---|---|
| `latitude` × `hemisphere_NS` | \|latitude\| × code, +1 north, −1 south | documented × assumed | `Site.latitude` |
| `longitude` × `hemisphere_EW` | \|longitude\| × code, +1 east, −1 west | documented × assumed | `Site.longitude` |
| `elevation` | m above sea level | documented | `Site.elevation` |
| `height_measurement` | m above ground, the sonic's | documented | `instrument.<sonic>.height` |
| `height_canopy` | m | documented | `Site.canopy_height` |
| `displacement_user`, `roughness_user` | m; 0 is *not given* (worked out from the canopy height), never a real 0; taken only when plausible: d in 0 ≤ d < `height_canopy` and below `height_measurement`, z0 ≤ 0.5 × a canopy above 0 m and below `height_measurement` (fluxit-250) | assumed | `Site.displacement_height`, `Site.roughness_length`; past a bound undeclared with a warning (d then 0.67 × canopy height, z0 missing) |
| `sonic_azimuth` A | bearing of the sonic's head (−x), against magnetic north | assumed | `instrument.<sonic>.north_offset` = wrap(A + 180 − `north_offset_adj`) |
| `separatn_x/_y_irga` (`separation_` in the TAR) | the open-path CO2/H2O analyser's position in the sonic's frame (x along +x, y to its left), m | assumed | `offset_north` = x cos B + y sin B, `offset_east` = x sin B − y cos B, B = A + 180, in cm |
| `separatn_x/_y_tga` | the same, the CH4 analyser | assumed | the same, `<ch4_analyser>` |
| `surface_type` | 1 crop, 2 grass, 3 forest, 4 shrubland, 5 bare land, 6 water | assumed | none (reported) |
| `fetch_*`, `height_GPS_antenna`, `instr_*` | read and reported | | none |

The sonic's `north_offset_adj` is the registry's for the first `instr_*_model`
it knows as a sonic, else the CSAT3 family's (−180), an assumption listed as
`(sonic model)`. A table declaring no units (the TAR's TOB3) is read in the
TOA5's units and every value from it is assumed; a unit other than the
TOA5's leaves the key undeclared (DECISIONS 11765). A code outside its list
(a hemisphere code that is not ±1, a surface type of 9), a zero displacement
or roughness, a non-positive height, leave the key undeclared with the
reason. `fluxit.identify` maps every configuration it finds, loose or in a
bundle, and lists each distinct one once in its report
(`station_configuration`, with the files carrying it); the command
`python -m fluxit.campbell_station <file|bundle>` prints one mapping as JSON.
*Rejected:* a `build_metadata_timeline` mode writing a base INI (the table
names no instrument, so the INI would not stand alone; a UI builds the
instruments and takes the keys); `Site.measurement_height` for
`height_measurement` (read only when the sonic declares no height, so a
station whose sonic has one would silently ignore it; DECISIONS 11764).

What the table has no column for (a closed-path analyser's tube) is written
beside it in `<stem>.fluxit.ini`, the configuration's sidecar, whose keys
the mapping adds (`campbell_station.with_sidecar`; [DESIGN.md](../DESIGN.md)
D43).
