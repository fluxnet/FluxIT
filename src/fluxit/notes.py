"""Notes: what reading a station's files could not say plainly, coded.

The GHG scrape (:mod:`fluxit.build_metadata_timeline`), the EddyPro
converter (:mod:`fluxit.ep2fluxit`) and the placing of files in time
(:class:`fluxit.timeline.FileClock`, for the pre-flight and onboarding) say
things no check says: what was assumed, what was not read, what was
skipped. A :class:`Note` carries what a
check's :class:`~fluxit.metadata_validation.Finding` carries -- a stable
code, a level and its subject, the metadata entity it is about -- so that a
reader (a UI) groups and words notes by their code, never by
parsing FluxIT's sentence. A note never gates anything: its level is
``warning`` or ``info``.

:data:`NOTE_CODES` is the catalogue: every code a note can carry, where it
comes from and what it means. ``tests/test_notes_coded.py`` holds it equal
to the codes the sources use.

A code a check also carries (``diag-rule-missing``,
``instrument-model-unknown``) names the same condition as that check, with
a subject of the same form. The scrape drops such a note when its check
fires on the same subject (:func:`drop_repeats`): a note that repeats a
check is not emitted.

JSON shape (:meth:`Note.to_dict`)::

    {"level": "warning" | "info", "code": "<slug>", "subject": "<entity>",
     "message": "<FluxIT's sentence>",
     "columns": [{"index": 24, "name": "vin_sf"}, ...],
     "source": "scrape" | "converter" | "timeline" | "onboard" | "reduce",
     "values": {"<name>": <number, text, null or a list of text>, ...}}

``columns`` lists the raw-file columns the note is about, each by its
1-based position in the EddyPro ``.metadata`` (``col_<N>_*``) and the name
that file gives it (``col_<N>_variable``); it is empty for a note about no
column.

``values`` holds what the sentence says as data, by name, for a reader that
acts on it rather than showing it; the code says which names it carries
(:data:`NOTE_VALUES`). It is empty for most notes.
"""
from __future__ import annotations

import dataclasses
from collections.abc import Iterable, Mapping

#: Note levels, in the checks' vocabulary. A note is never an error.
LEVELS = ("warning", "info")

#: The converter's three severities, as note levels. ``manual`` (the EP
#: setting was not honoured) and ``warn`` (translated approximately) are
#: both something to look at; ``info`` is information.
_SEVERITY_LEVEL = {"manual": "warning", "warn": "warning", "info": "info"}


@dataclasses.dataclass(frozen=True)
class NoteCode:
    """One entry of the catalogue.

    ``origin`` is the source that emits it: ``scrape`` (the GHG scrape
    itself), ``metadata`` (the ``.metadata`` converter, which the scrape
    runs on every state), ``eddypro`` (the ``.eddypro`` project converter),
    ``dynamic`` (the dynamic-metadata converter), ``biomet`` (the biomet
    converters), ``timeline`` (placing files in time,
    :meth:`fluxit.timeline.FileClock.assumption_notes`: the pre-flight
    report and the store manifest's ``onboard_notes``), ``onboard``
    (onboarding itself, :func:`fluxit.onboard.outside_period_note` and
    :func:`fluxit.onboard.skip_note`, one note per kind of file it left
    out: the store manifest's ``onboard_notes``), ``reduce`` (the
    reduction's plausibility checks, :mod:`fluxit.plausibility`: the store
    manifest's ``reduce_notes``). Only ``scrape`` and
    ``metadata`` codes reach a scrape's notes (:data:`SCRAPE_NOTE_CODES`).
    """
    origin: str
    meaning: str


NOTE_CODES: dict[str, NoteCode] = {
    # ── The GHG scrape ───────────────────────────────────────────────
    "time-zone-assumed-utc": NoteCode(
        "scrape", "no archive declares a time zone and none was given: the "
                  "archive names are read as UTC until a payload declares one"),
    "time-zone-from-archives": NoteCode(
        "scrape", "the archive names are dated in the time zone each archive's "
                  "payload declares"),
    "time-zone-given": NoteCode(
        "scrape", "the time zone given to the scrape dates every archive name"),
    "archive-not-zip": NoteCode(
        "scrape", "an archive is not a valid zip file; it was skipped"),
    "archive-no-metadata": NoteCode(
        "scrape", "an archive (or one file period inside it) has no .metadata "
                  "member; it was skipped"),
    "archive-undated": NoteCode(
        "scrape", "an archive's (or a period's) name carries no time stamp the "
                  "scrape can read in its time zone; it was skipped"),
    "biomet-metadata-unparseable": NoteCode(
        "scrape", "an embedded -biomet.metadata does not parse; its unit "
                  "declarations are left out"),
    "calibration-unparseable": NoteCode(
        "scrape", "an analyser's co2app.conf does not parse; its calibration is "
                  "left out"),
    "calibration-scrape-failed": NoteCode(
        "scrape", "reading the calibrations from co2app.conf failed; the "
                  "timeline is unaffected"),
    "calibration-serials": NoteCode(
        "scrape", "the archives carry more than one analyser serial number; "
                  "each state carries its own archives' curves"),
    "calibration-events": NoteCode(
        "scrape", "calibrations were performed during the period; a draft "
                  "anchor file lists them"),
    "calibration-none": NoteCode(
        "scrape", "the analyser's co2app.conf records no calibration during the "
                  "period"),
    "key-removal-unexpressed": NoteCode(
        "scrape", "a later state lacks keys an earlier one has; the change log "
                  "cannot remove a key, so the earlier value persists"),
    "archive-clock": NoteCode(
        "scrape", "a GHG period's Seconds field (the logger's UTC epoch) "
                  "disagrees with its Date and Time, read in the zone the "
                  "archive declares (the scrape) or through the metadata "
                  "(onboarding); one note per difference a time zone can make "
                  "(whole quarter hours), with how many periods and archives "
                  "show it, and one per archive for any other. Nothing is "
                  "placed differently"),
    # ── Placing files in time (pre-flight, onboarding) ──────────────
    "utc-offset-inferred": NoteCode(
        "timeline", "Site.utc_offset is not declared: FluxIT inferred the "
                    "standard-time offset of the time zone at Site.latitude and "
                    "Site.longitude and placed the files with it"),
    "time-key-assumed": NoteCode(
        "timeline", "a time key a placement reads (Site.input_timestamp, "
                    "Site.input_timestamp_reference, Site.file_duration) is not "
                    "declared: FluxIT assumed its default and placed the files "
                    "with it"),
    # ── Onboarding ───────────────────────────────────────────────────
    "files-outside-period": NoteCode(
        "onboard", "raw files fall outside the onboarding period "
                   "([onboarding] start_date .. end_date, [project]'s as the "
                   "fallback) and were not onboarded; one note with how many "
                   "and the first and last of them"),
    "pieces-outside-period": NoteCode(
        "onboard", "raw files placed by their own stamps lie partly inside "
                   "the onboarding period: their pieces outside it were not "
                   "onboarded; one note with how many files and pieces"),
    "files-outside-pattern": NoteCode(
        "onboard", "files under the raw sources do not match "
                   "[io] glob_pattern and were not read"),
    "files-not-raw": NoteCode(
        "onboard", "files under the raw sources are not raw data of the "
                   "kind the metadata declares (an INI, a biomet table, an "
                   "EddyPro .metadata) and were left out"),
    "files-no-template": NoteCode(
        "onboard", "raw file names match no file_name_template of the "
                   "metadata, so the files could not be placed in time and "
                   "were not onboarded"),
    "files-multiday-undeclared": NoteCode(
        "onboard", "text files hold several days but no acquisition "
                   "profile declares the stamp column they are read by, so "
                   "they were not onboarded"),
    "files-slots-unreadable": NoteCode(
        "onboard", "raw files placed by their own stamps (TOB1, TOB3, "
                   "bundle, multi-period GHG, multi-day text) whose slots "
                   "could not be read, so they were not onboarded"),
    "files-read-failed": NoteCode(
        "onboard", "raw files placed in a slot whose reading failed, so "
                   "the slot was not stored"),
    "file-nul-padded": NoteCode(
        "onboard", "a text raw file cut short by its writer and padded with "
                   "NUL bytes: the complete rows before the padding were "
                   "onboarded, the incomplete last line dropped; one note per "
                   "file, kept while the file is in the store"),
    "biomet-outside-period": NoteCode(
        "onboard", "biomet sources lie wholly outside the onboarding "
                   "period and were not onboarded"),
    "biomet-no-records": NoteCode(
        "onboard", "biomet sources yielded no records (no biomet member, "
                   "no measurement columns) and add nothing to the store"),
    # ── The reduction's plausibility checks ──────────────────────────
    "air-temperature-implausible": NoteCode(
        "reduce", "the EC system's air temperature, or the biomet TA "
                  "thermodynamics takes, differs from the "
                  "humidity-corrected sonic temperature by more than "
                  "onboarding.air_temperature_tolerance (median over the "
                  "store's reduced slots); thermodynamics takes the "
                  "corrected sonic in each slot beyond the tolerance unless "
                  "flux_computation.air_temperature_sonic_fallback is off"),
    "site-elevation-doubtful": NoteCode(
        "reduce", "a barometer is further than flux_computation."
                  "pressure_tolerance from the pressure at the declared site "
                  "elevation in nearly every half hour of the store's reduced "
                  "slots, by a steady offset and at a plausible pressure: the "
                  "elevation is questioned and processing keeps the "
                  "barometer"),
    "biomet-rh-implausible": NoteCode(
        "reduce", "the biomet RH thermodynamics takes fails its local day "
                  "against the analyser's humidity -- flat while the "
                  "analyser's RH moves, or a vapour pressure far from the "
                  "analyser's (biomet.rh_day_*); on those days thermodynamics "
                  "and the classing RH take the humidity a missing biomet RH "
                  "takes, and the biomet columns keep the measured values"),
    # ── The .metadata converter (run by the scrape) ──────────────────
    "instrument-model-unknown": NoteCode(
        "metadata", "EddyPro declares no model for an instrument (written as "
                    "model = none); the check of the same code refuses it"),
    "instrument-model-custom": NoteCode(
        "metadata", "EddyPro's model is not in FluxIT's registry: written as "
                    "model = custom with EddyPro's path lengths and response time"),
    "instrument-model-generic": NoteCode(
        "metadata", "EddyPro's model is a generic one: written with EddyPro's "
                    "path lengths and response time"),
    "instrument-fields-ignored": NoteCode(
        "metadata", "EddyPro fields of an instrument FluxIT does not read; the "
                    "registry gives the remaining specs"),
    "instruments-dropped": NoteCode(
        "metadata", "more instruments than FluxIT has handles for; the extra "
                    "ones were dropped"),
    "raw-sample-no-header": NoteCode(
        "metadata", "a raw sample was given but the metadata declares no header "
                    "row; no column was resolved from it"),
    "raw-sample-unreadable": NoteCode(
        "metadata", "the raw sample could not be read; no column was resolved "
                    "from it"),
    "speed-of-sound": NoteCode(
        "metadata", "the sonic logs the speed of sound; FluxIT derives the sonic "
                    "temperature from it"),
    "column-from-header": NoteCode(
        "metadata", "a column EddyPro calls not_numeric was named from the raw "
                    "sample's header"),
    "signal-strength-not-declared": NoteCode(
        "metadata", "a second signal strength of one analyser; FluxIT keeps one "
                    "per instrument, so this column is not read"),
    "columns-not-read": NoteCode(
        "metadata", "columns with no FluxIT equivalent; not read (the note lists "
                    "them)"),
    "columns-not-numeric": NoteCode(
        "metadata", "columns EddyPro marks not_numeric; dropped (the note lists "
                    "them). ICOS files often carry the sonic diagnostic there"),
    "column-duplicate": NoteCode(
        "metadata", "a second column with the same variable on the same "
                    "instrument; only the first is read"),
    "column-scaling": NoteCode(
        "metadata", "EddyPro applies a linear conversion to a column "
                    "(gain_offset or zero_fullscale); FluxIT does not, so apply "
                    "it before ingest"),
    "diag-rule-declared": NoteCode(
        "metadata", "a header-named SA_DIAG was declared with the ICOS rule, "
                    "diag_rule = zero"),
    "diag-rule-missing": NoteCode(
        "metadata", "a diagnostic column whose model declares no rule; the "
                    "check of the same code asks for one"),
    "site-elevation-missing": NoteCode(
        "metadata", "EddyPro's altitude is its missing sentinel; elevation was "
                    "left out (sea-level pressure is assumed)"),
    "displacement-estimated": NoteCode(
        "metadata", "EddyPro's displacement height 0 means 'estimate it'; left "
                    "out, so FluxIT uses 0.67 x canopy height"),
    "data-row-label": NoteCode(
        "metadata", "every data row starts with a label EddyPro does not count "
                    "as a column; a leading IGNORE column was added"),
    # ── The .eddypro project converter ───────────────────────────────
    "biomet-file-is-output": NoteCode(
        "eddypro", "biom_file looks like an EddyPro output, not a biomet input"),
    "spectral-estimation-fixed": NoteCode(
        "eddypro", "EddyPro's spectral estimation is not carried; FluxIT's "
                   "spectra are Welch, Hann and 100 bins for every project"),
    "diagnostic-flag-untranslated": NoteCode(
        "eddypro", "an EddyPro flag column and threshold; declare it as a "
                   "diag_rule on the column"),
    "lf-method-unsupported": NoteCode(
        "eddypro", "EddyPro's low-frequency correction has no equivalent; none "
                   "is applied"),
    "hf-method-custom": NoteCode(
        "eddypro", "EddyPro's custom high-frequency method; Moncrieff et al. 1997 is "
                   "used instead"),
    "hf-method-horst": NoteCode(
        "eddypro", "EddyPro's Horst 1997 high-frequency method; Moncrieff et al. 1997 "
                   "is used instead"),
    "hf-method-ibrom": NoteCode(
        "eddypro", "EddyPro's Ibrom et al. 2007 high-frequency method; Fratini et al. 2012 is "
                   "used instead"),
    "hf-noise-above-nyquist": NoteCode(
        "eddypro", "an HF-noise floor at or above the Nyquist frequency"),
    "hf-noise-per-gas": NoteCode(
        "eddypro", "EddyPro's per-gas HF-noise floor; FluxIT uses one"),
    "sonic-tf-flags": NoteCode(
        "eddypro", "EddyPro's block-average / zero-order-hold flags"),
    "h2o-fc-rh-eddypro-fit": NoteCode(
        "eddypro", "the H2O fc(RH) fit is EddyPro's linear-residual one"),
    "spectral-month-groups": NoteCode(
        "eddypro", "a gas's spectral month groups differ from CO2's; FluxIT "
                   "uses one map for all"),
    "planar-fit-sector-exclusions": NoteCode(
        "eddypro", "EddyPro's planar-fit sector exclusions are not a "
                   "wind-direction filter"),
    "planar-fit-refit": NoteCode(
        "eddypro", "planar fit translated; FluxIT fits its own planes"),
    "planar-fit-sectors-unequal": NoteCode(
        "eddypro", "EddyPro's unequal planar-fit sectors; FluxIT's are equal"),
    "dynamic-metadata-referenced": NoteCode(
        "eddypro", "a dynamic metadata file is referenced; convert it "
                   "separately"),
    "biomet-embedded": NoteCode(
        "eddypro", "EddyPro reads the biomet embedded in the GHG files; FluxIT "
                   "needs it named"),
    "thermodynamic-sources": NoteCode(
        "eddypro", "where each thermodynamic variable comes from"),
    "magnetic-declination": NoteCode(
        "eddypro", "EddyPro's magnetic declination; copy it to "
                   "Site.magnetic_offset"),
    "angle-filter-inert": NoteCode(
        "eddypro", "EddyPro's angle-of-attack filter needs two settings; only "
                   "one was set, so it did nothing"),
    "spectra-detrend": NoteCode(
        "eddypro", "EddyPro detrends the spectra differently"),
    "qc-battery": NoteCode(
        "eddypro", "EddyPro's QC tests; FluxIT uses the Vitale et al. 2020 battery"),
    "angle-of-attack-unsupported": NoteCode(
        "eddypro", "EddyPro's angle-of-attack test is not implemented"),
    "timelag-optimization-file-not-read": NoteCode(
        "eddypro", "EddyPro's time-lag optimisation file is not read; FluxIT "
                   "optimises from the store"),
    "timelag-optimization-rh-classes": NoteCode(
        "eddypro", "EddyPro's number of RH classes does not divide 100; FluxIT "
                   "keeps 10 % classes"),
    "timelag-optimization-plausibility-range": NoteCode(
        "eddypro", "EddyPro's time-lag plausibility range; FluxIT's window is "
                   "percentiles"),
    "timelag-optimization-min-flux": NoteCode(
        "eddypro", "EddyPro's minimum fluxes for the time-lag optimisation are "
                   "not applied"),
    "timelag-optimization-search-window": NoteCode(
        "eddypro", "EddyPro's own time-lag optimisation search windows are not "
                   "applied"),
    "rotation-unknown-as-none": NoteCode(
        "eddypro", "an unrecognised EddyPro rotation method; no rotation, as in "
                   "EddyPro"),
    "planar-fit-period-timezone": NoteCode(
        "eddypro", "EddyPro's planar-fit period is in the raw files' clock; "
                   "FluxIT reads it as UTC"),
    "timelag-optimization-period-timezone": NoteCode(
        "eddypro", "EddyPro's time-lag optimisation subperiod is in the raw "
                   "files' clock; FluxIT reads it as UTC"),
    "timelag-covmax-falls-back": NoteCode(
        "eddypro", "EddyPro's covariance maximisation without a default; "
                   "FluxIT's covmax takes the default lag at the window edge"),
    "rotation-triple-as-double": NoteCode(
        "eddypro", "EddyPro's triple rotation; FluxIT does double rotation"),
    "detrend-exponential-as-median": NoteCode(
        "eddypro", "EddyPro's exponentially weighted detrending; FluxIT uses a "
                   "running median"),
    "burba-unsupported": NoteCode(
        "eddypro", "the Burba surface-heating correction is not implemented"),
    "drift-correction-unsupported": NoteCode(
        "eddypro", "EddyPro's drift-correction settings are not read"),
    "filter-unsupported": NoteCode(
        "eddypro", "an EddyPro filter FluxIT does not have"),
    "setting-translated": NoteCode(
        "eddypro", "an EddyPro setting translated as it is, for information"),
    # ── The dynamic-metadata converter ───────────────────────────────
    "dynamic-timezone-fallback": NoteCode(
        "dynamic", "the dynamic metadata's time stamps could not be put in the "
                   "zone given; read as UTC"),
    "dynamic-column-unrecognised": NoteCode(
        "dynamic", "a dynamic metadata column FluxIT does not recognise; "
                   "dropped"),
    "dynamic-column-dropped": NoteCode(
        "dynamic", "an EddyPro dynamic metadata column with no FluxIT "
                   "equivalent; dropped"),
    "dynamic-timestamps-utc": NoteCode(
        "dynamic", "the dynamic metadata's time stamps are read as UTC"),
    # ── The biomet converters ────────────────────────────────────────
    "biomet-scaling": NoteCode(
        "biomet", "a biomet variable with a gain or an offset; apply it before "
                  "ingest"),
    "biomet-data-converted": NoteCode(
        "biomet", "the biomet data file was converted to an ICOS L2 file"),
    "biomet-data-columns-dropped": NoteCode(
        "biomet", "biomet data columns not recognised; dropped"),
    "biomet-data-units-converted": NoteCode(
        "biomet", "biomet data columns converted to the ICOS L2 units"),
    "biomet-data-unit-kept": NoteCode(
        "biomet", "a biomet data column copied as the file carried it"),
}

#: The codes a scrape's notes can carry.
SCRAPE_NOTE_CODES = frozenset(c for c, e in NOTE_CODES.items()
                              if e.origin in {"scrape", "metadata"})

#: The ``values`` a code's note carries, by name; a code not listed carries
#: none. ``archive-clock`` (``fluxit.ghg_archive.clock_notes``): the first
#: period that shows the difference -- its ``archive`` and EC ``member``, the
#: ``seconds`` of its first data row (UTC epoch), its ``date_time`` as written
#: and that read as ``date_time_utc`` (UTC epoch) at ``utc_offset``
#: (``±HH:MM``) -- then the ``difference`` (``seconds`` less
#: ``date_time_utc``, s), the ``suggested_utc_offset`` under which the two
#: would agree (``±HH:MM``; null unless the difference is a whole number of
#: hours and the offset within ±14 h), how many ``periods`` and ``archives``
#: the note gathers, and by how many distinct amounts they disagree
#: (``differences``: 1 for a time zone's difference; more where an archive's
#: two clocks part by another amount in every period).
#: ``utc-offset-inferred`` (``fluxit.timeline.FileClock.assumption_notes``):
#: the ``utc_offset`` used (``±HH:MM``), the ``latitude`` and ``longitude``
#: it was inferred from (decimal degrees) and the IANA ``time_zone`` found
#: there. ``time-key-assumed``: the ``value`` used, as the subject key would
#: be declared (``local_standard``, ``start``, ``30`` minutes).
#: ``files-outside-period`` (``fluxit.onboard.outside_period_note``): the
#: ``count`` of raw files left out, the period's ``start`` and ``end``
#: (local standard time, ISO ``YYYY-MM-DDTHH:MM:SS``; null for an open
#: end), and the ``first_file`` and ``last_file`` left out by time, with
#: their starts ``first_time`` and ``last_time`` (local standard time, ISO).
#: The other onboarding skips (``fluxit.onboard.skip_note``) carry the
#: ``count`` of files and ``files``, a list of the first
#: :data:`SKIP_NOTE_FILES` names in name order -- the one value that is a
#: list. ``files-outside-pattern`` adds the ``pattern``;
#: ``pieces-outside-period`` adds how many ``pieces`` (the half-hour pieces
#: a file placed by its own stamps is read in) were left out, and the
#: period's ``start`` and ``end``. ``file-nul-padded``
#: (``fluxit.onboard.nul_padded_note``, one per file): the ``file`` name, the
#: ``rows`` onboarded from it, the ``padding_byte`` (0-based offset of the
#: first NUL) and the file's ``size`` in bytes. Biomet onboarding's (subject ``biomet``):
#: ``biomet-outside-period`` adds the period's ``start`` and ``end``.
#: ``air-temperature-implausible`` (``fluxit.plausibility``, subject the air
#: temperature's ``vid.<column>``, or ``biomet.vid.<variable>`` for a biomet
#: TA): the signed ``median_difference`` (air
#: temperature minus the humidity-corrected sonic temperature, K, over the
#: slots compared), how many ``slots`` differ by more than the
#: ``tolerance`` (K) of the ``slots_compared``, and the starts of the first
#: and last such slot, ``first_slot_utc`` and ``last_slot_utc`` (UTC, ISO
#: ``YYYY-MM-DDTHH:MM:SS``).
#: ``site-elevation-doubtful`` (``fluxit.plausibility.site_elevation_notes``,
#: subject ``Site``): the ``barometer`` kept (``biomet:<variable>`` or
#: ``ec:<column>``), the declared ``elevation`` and the ``implied_elevation``
#: (m), the barometer's ``median_pressure`` and the declared elevation's
#: ``elevation_pressure`` (Pa), how many ``slots`` lie beyond the
#: ``tolerance`` (a fraction) of the ``slots_compared``, and the ``spread`` of
#: ``PA / p_elevation - 1`` (a fraction).
#: ``biomet-rh-implausible`` (``fluxit.plausibility.biomet_rh_notes``, one
#: per biomet RH and reason, subject ``biomet.vid.<variable>``): the
#: ``reason`` (``flat`` or ``far``), the local ``days`` (``YYYY-MM-DD``) and
#: the ``evidence`` of each: ``day``, ``compared`` slots, ``range_b`` and
#: ``range_a`` (the biomet and the analyser's RH range, points),
#: ``median_a`` (the analyser's median RH, %) and ``ratio`` (the median
#: ``e_biomet / e_analyser``).
NOTE_VALUES: dict[str, tuple[str, ...]] = {
    "archive-clock": ("archive", "member", "seconds", "date_time",
                      "date_time_utc", "utc_offset", "difference",
                      "suggested_utc_offset", "periods", "archives",
                      "differences"),
    "utc-offset-inferred": ("utc_offset", "latitude", "longitude",
                            "time_zone"),
    "time-key-assumed": ("value",),
    "files-outside-period": ("count", "start", "end", "first_file",
                             "first_time", "last_file", "last_time"),
    "pieces-outside-period": ("count", "files", "pieces", "start", "end"),
    "files-outside-pattern": ("count", "files", "pattern"),
    "files-not-raw": ("count", "files"),
    "files-no-template": ("count", "files"),
    "files-multiday-undeclared": ("count", "files"),
    "files-slots-unreadable": ("count", "files"),
    "files-read-failed": ("count", "files"),
    "file-nul-padded": ("file", "rows", "padding_byte", "size"),
    "biomet-outside-period": ("count", "files", "start", "end"),
    "biomet-no-records": ("count", "files"),
    "air-temperature-implausible": ("median_difference", "slots",
                                    "slots_compared", "tolerance",
                                    "first_slot_utc", "last_slot_utc"),
    "site-elevation-doubtful": ("barometer", "elevation", "implied_elevation",
                                "median_pressure", "elevation_pressure", "slots",
                                "slots_compared", "tolerance", "spread"),
    "biomet-rh-implausible": ("reason", "days", "evidence"),
}

#: How many file names a skip note lists in its ``files`` value.
SKIP_NOTE_FILES = 5

#: The ``onboard_notes`` codes biomet onboarding owns; EC onboarding owns
#: the rest. Each stream replaces only its own, so neither drops the other's.
BIOMET_ONBOARD_CODES = frozenset({"biomet-outside-period", "biomet-no-records"})


@dataclasses.dataclass(frozen=True)
class Note:
    """One note: a check's fields, the raw-file columns it is about, and
    what its sentence says as data (``values``, :data:`NOTE_VALUES`)."""
    level: str      # "warning" | "info"
    code: str       # a key of NOTE_CODES
    subject: str    # the metadata entity: "Site.utc_offset", "instrument.B",
    #                 "vid.SA_DIAG@A", "profile.<id>", an archive's name
    message: str    # FluxIT's sentence
    columns: tuple[tuple[int, str], ...] = ()
    source: str = "scrape"      # "scrape" | "converter" | "timeline" | "onboard" | "reduce"
    values: Mapping = dataclasses.field(default_factory=dict, compare=False)

    def to_dict(self) -> dict:
        return {"level": self.level, "code": self.code,
                "subject": self.subject, "message": self.message,
                "columns": [{"index": i, "name": n} for i, n in self.columns],
                "source": self.source, "values": dict(self.values)}


def note_from_caveat(caveat) -> Note:
    """A converter caveat (:class:`fluxit.ep2fluxit._caveats.Caveat`) as a
    note: its code, subject and columns, its severity as a level, its
    summary as the message."""
    return Note(level=_SEVERITY_LEVEL.get(caveat.severity, "warning"),
                code=caveat.code, subject=caveat.subject,
                message=caveat.summary, columns=tuple(caveat.columns),
                source="converter")


def drop_repeats(notes: Iterable[Note], findings: Iterable) -> list[Note]:
    """``notes`` without those a check already makes: same code, same
    subject as one of ``findings``."""
    said = {(f.code, f.subject) for f in findings}
    return [n for n in notes if (n.code, n.subject) not in said]
