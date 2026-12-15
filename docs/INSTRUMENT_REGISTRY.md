# The instrument registry

CANON. What `src/fluxit/instruments.ini` is, the contract that makes a named
model usable, and what is still unknown. Supersedes
`INSTRUMENT_SPECS_UNVERIFIED.md` (2026-09-12), whose findings are kept in
`evidence/2026-09-16-instrument-registry.md`.

## The rule

**A named model is usable only when it is described.** A registry entry
either carries every specification the engine reads for its role, each taken
from a vendor document, or it is `incomplete`: the resolver hands over what
the entry has, and the metadata gate refuses the run with
`instrument-specs-missing` until the site's `[instrument.*]` section declares
the rest. Decided 2026-09-16, after the audit found that placeholders — zeros
and round numbers copied from a neighbour — reached the spectral corrections
looking computed.

Three consequences:

- **There are no placeholder values in the file.** An unknown figure is an
  empty key. A zero is never a value, because every consumer reads zero as
  "no term"; a round number is never a value, because it looks like one.
- **Completeness is derived, not declared.** `instruments.spec_gaps` applies
  the contract to the keys present; the `status` each entry declares
  (`described` | `incomplete` | `generic`) is checked against the derived
  state by `tests/test_instrument_registry.py`, so the file cannot claim
  more than it holds.
- **The registry is a convenience, not a requirement.** A site may name an
  instrument the registry does not know as `generic_sonic`,
  `generic_open_path` or `generic_closed_path` (entries that carry nothing but
  a path type) or as `model = custom`, and declare everything. The contract
  applies to all of them alike, as EddyPro's validator applies it to its
  generic models.

## What the engine reads

| key | unit | read by |
|---|---|---|
| `path_length` (sonic) | mm | line averaging, sonic (`tf_path_averaging_sonic`); `VPATH_SA` in the BADM output |
| `hpath_length` (sonic) | mm | Massman00's horizontal sonic term; `HPATH_SA` |
| `response_time` (sonic) | ms | first-order response; `RESPONSE_TIME_SA` |
| `north_offset_adj`, `negate_u`, `uv_rotation`, `uv_rotation_always`, `negate_v` | | `adjust_anemometer_coordinates`, on top of the site's `north_offset`, in that order: u inverted, u and v turned (only when `wref = axis` unless `uv_rotation_always`), v inverted. The Gill R2 is left-handed and carries `negate_u` and the Gills' 30° turn for every `wref` |
| `path_type` (gas) | | the tube-attenuation term, the flux-grade forms of an open path (`instruments.flux_form_order`), the time-lag search window, the closed-path preference for the primary H2O analyser, the BADM tube columns |
| `path_length` (gas) | mm | line and volume averaging (`transfer_functions`), along the cell for a flow-driven cell; the cell's transit time in the nominal-lag fallback (`compensate_timelag._tube_transit_time`); `VPATH_GA_*` |
| `path_width` (gas) | mm | volume averaging; for a flow-driven cell the bore that gives the gas speed in it; the cell bore in the same transit-time estimate; `HPATH_GA_*` |
| `response_time` (gas) | ms | first-order response; `RESPONSE_TIME_GA_*` |
| `cell_pressure` (gas, optional) | kPa | makes a closed path a cell the flow drives (below): the gas speed in it, `spectral_corrections._analyser_averaging` |
| `bandwidth` (gas, optional) | s | Massman (2000) term 7, the analyser's electronic bandwidth |
| `diag_rule` (optional) | | diagnostic screening and the `SA_DIAG` error count; per-VID `diag_rule` overrides it |

A sonic role requires the first three; a gas role requires `path_type`,
`path_length`, `path_width` and `response_time`. The deployment keys —
`height`, `north_offset`, `wformat`, `wref`, `offset_*`, `tube_length`,
`tube_inner_diam`, `flow_rate`, `electronic_delay`, `physical_delay` — are the
site's and are never in the registry.

**Integrated systems** carry both roles under `sa_` / `ga_` prefixes, with
`path_type` and the coordinate keys unprefixed. `resolve_sa_specs` and
`resolve_ga_specs` project the prefix for the role asked, so every reader sees
plain names; a site overrides with the same prefixes (`ga_path_width = 10`).
The sonic and gas diagnostic words of an EC100 have different layouts, so an
integrated entry carries `sa_diag_rule` and `ga_diag_rule`, and a column's
role (`SA_*` or not) picks one. Until 2026-09-16 the prefixed keys were read
by nothing: an IRGASON site got zero geometry throughout.

## Status today

The per-model tables in [`CONFIG.md`](CONFIG.md) ("Supported instrument
models") are rendered from the file by `python -m fluxit.instruments --write
docs/CONFIG.md` and name, for every incomplete entry, what a site must
declare. On 2026-09-16: 22 entries described, 29 incomplete, 3 generic.

What the described entries stand on:

- **LI-COR analysers (9).** EddyPro's table, line for line: path lengths and
  widths, and `response_time = 100` for all nine — EddyPro's `tau = 1d-1`,
  a convention rather than a measurement, kept deliberately. Diagnostic bit
  masks mirror EddyPro's `filter_dataset_for_diagnostics.f90`. The LI-7500
  series carries EddyPro's 0.016 s bandwidth; EddyPro applies it to no other
  analyser, and neither does FluxIT.
- **Campbell CSAT3, CSAT3A, CSAT3B.** Campbell's CSAT3A page (10.0 cm
  vertical, 5.8 cm horizontal, 60° from horizontal, 1–60 Hz) and EddyPro's
  table agree; the slant path is 115 mm. The CSAT3A entry carries the EC100
  sonic diagnostic word (bits 0–5, any set is an error) from the IRGASON,
  EC150 and EC155 manuals.
- **Gill (8) and METEK uSonic-3 MP / Class A.** EddyPro's table. No Gill or
  METEK sheet could be read on 2026-09-16 (the vendor pages serve images), so
  these are parity figures. The uSonic-3 coordinate frame is METEK's own
  manual.

Why the incomplete ones are incomplete, in one line each; the entry comments
carry the sources and the figures that were found:

- **LGR, Picarro, Aerodyne, Miro (9 closed-path).** Cell geometry is
  documented for most and withheld until each cell's pressure is known (the
  closed cells, below); the response times the file carried were unsourced.

The TGAs (TGA100, TGA100A, TGA200, TGA200A, TGA300) are described since
fluxit-263, every figure to be validated (Grey, 26-27 Nov 2026): Ben Conrad's
cell lengths and inner diameters (CSI, 24 Nov 2026; the TGA200's 146.4 cm
over the manual's 146.6), his response time with the EC filter (35, 35, 42,
55, 43 ms), and two placeholders: the TGA300's 20 mm bore (Ben's ".035 cm"
looks like the beam) and a 2 kPa cell pressure for every model but the
TGA200A, which Ben was asked for and has not given. The TGA200A's cell is
Campbell's published one since fluxit-269: 12.7 mm inner diameter (in place
of Ben's 13.2 mm) and 3.1 kPa (31 mb at 3.7 standard L/min), from Campbell's
note on its low-power TGA200A system (low-power-eddy-covariance.pdf).

Campbell's EC150, IRGASON (gas head) and EC155 are described since
fluxit-251, from Ben Conrad's figures (CSI, email to G. Fratini, 24 Nov 2026):
path widths the manuals do not publish, the IRGASON's 14.4 cm path in place of
the EC150's 15.37 cm, and a response time per EC100 bandwidth. The registry
holds one response time per model, so it holds the 20 Hz bandwidth's (8 ms,
8 ms, 37 ms), the EC100's factory default as the manuals give it; a station on
the 5 or 10 Hz bandwidth declares that figure (EC150 and IRGASON 32 / 16 ms,
EC155 47 / 39 ms).
- **Healthy Photon (4).** Physical path known for two, path width for none,
  a time constant only for the HT8700 and as a best case.
- **METEK USA-1 (2).** EddyPro's path lengths are marked "to be verified" in
  its own source. **uSonic-3 neo (2).** Nothing sourced, and the +90°
  convention they carried was suspect.
- **RM Young 81000 (4).** No horizontal path, in EddyPro either.
- **LI-720.** Nothing geometric published where it could be read.

## A closed cell's geometry

**Decided (Grey, 26 Nov 2026; DECISIONS 16941-16942): a cell term driven by
the flow, the time lag unchanged.** A closed path that carries
`cell_pressure` is a cell the sample flow drives. The spectral corrections
average it along the cell, `L = path_length`, at the gas speed in it,

    U_cell = Q (p_ambient / p_cell) / (π d² / 4)

with `Q` the tube's `flow_rate` at ambient pressure, `d = path_width` and
`p_ambient` the slot's pressure: `x = π f L / U_cell` in place of the wind
speed in the line-averaging term (Moncrieff 1997) and `τ = L / (4 U_cell)`
in Massman (2000)'s, with no path-width term. Where `Q`, `p_cell`, the
ambient pressure or `d` is missing, the run says so once per analyser and
the cell contributes no averaging term, never the wind-driven one. The TGAs
carry a cell pressure. A closed path without one, which today means the
LI-COR cells and the EC155, keeps the terms of a sensor in the wind, as
below; the time lag reads the two keys as it did.

What follows is the account that led there. `path_length` and `path_width`
of a closed-path analyser are read twice, and the two readers disagree about
what they mean.

The spectral corrections feed them to the line- and volume-averaging transfer
functions, which model a sensor immersed in the wind: `x = π f L / U`, with
Massman's `τ_line = L / 4U` and `τ_volume = (0.2 + 0.4 w/L) L / U`. A cell is
not immersed in the wind; its gas moves at the flow speed. For a 1.5 m TGA
cell at `U = 2 m/s` that gives `τ_line = 183 ms` with a spurious `1/U`
dependence, where the cell's real attenuation is its residence time, 83 ms and
independent of `U`. The LI-COR closed cells (127–152 mm) land near their
residence time by coincidence; the long cells would not.

The time-lag nominal-lag fallback reads the same two keys as the cell's length
and bore, forms a volume, and adds the cell's transit time to the tube's —
which is right for a cell.

So a zero under-corrects the spectra and drops the cell from the nominal lag;
the true length over-corrects the spectra and gets the lag right. The
flow-driven cell term above is the answer for a cell that declares its
pressure; the cavity analysers still carry their geometry in comments.

## Still genuinely unknown

The lookups still to be made — path widths, cell bores, the LI-720's geometry,
the uSonic-3 neo frame, vendor confirmation of the parity figures, the
registry `diag_rule`s for the sonics outside the EC100 family — are one list in
`NEXT.md`, "Instrument registry" → "Open lookups", and are not
repeated here.

## How an entry gets filled

Replace the empty key with the vendor figure, in the registry's units, and
say where it came from in the comment beside it, as the Campbell entries do.
If the entry now meets the contract, flip its `status`; run
`python -m fluxit.instruments --write docs/CONFIG.md` and the test suite, which
checks both. A site with a measured value declares it in its own metadata and
does not have to wait for the registry.

Two traps, named because both are the obvious wrong thing to grab: a folded
optical path (46 m for the HT8700, kilometres for a cavity) is never a
`path_length` — an open path's length is the physical path the wind crosses —
and a sampling-inlet diameter is never a cell bore.
