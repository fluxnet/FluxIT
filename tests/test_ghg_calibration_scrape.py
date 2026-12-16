"""Harvesting the analyser calibration out of .ghg archives.

The coefficients of the calibration polynomial are per production unit, so
EddyPro asks the operator to type them into a dynamic-metadata file. They do
not need typing: every .ghg carries ``system_config/co2app.conf``, which holds
them, the band-broadening coefficient, the serial number and a dated record of
every zero and span the instrument has been given.
"""

from __future__ import annotations

from fluxit.build_metadata_timeline import (_render_calibration_sections,
                                            _scrape_calibration,
                                            _species_handles)
from fluxit.calibration import curves_from_metadata
from fluxit.metadata import build_md_struct, load_metadata_base_ini

CURVES = ("(Coef(Current(SerialNo 72H-0638)(Band (A 1.15))"
          "(CO2 (A 9.96994e+01)(B 2.29587e+04)(C 4.13223e+06)(D 8.35128e+07)"
          "(E -1.82959e+10)(XS 0.00055))"
          "(H2O (A 5.71765e+03)(B 4.58704e+06)(C -1.09117e+08))))")


def _conf(co2_zero_date, co2_zero_val=1.1062, span_date="Dec 6 2023 at 17:17:59"):
    return (f"(Calibrate (ZeroCO2 (Val {co2_zero_val})(Date {co2_zero_date}))"
            f"(SpanCO2 (Val 0.9950)(Target 746.7)(Date {span_date}))"
            f"(Span2CO2 (Val 0.0)(Target 200)(Date 4Cal)))" + CURVES)


HANDLES = {"CO2": "B", "H2O": "B"}


def test_curves_are_taken_from_the_first_archive_that_has_them():
    texts = {"h1": _conf("Dec 6 2023 at 17:16:17")}
    seq = [(1000, "a.ghg", "h1")]
    curves, events, notes = _scrape_calibration(seq, texts, None, HANDLES)
    assert set(curves) == {"B"}
    assert curves["B"]["serial_number"] == "72H-0638"
    assert curves["B"]["band_broadening"] == 1.15
    assert curves["B"]["CO2"][0] == 9.96994e+01
    assert len(curves["B"]["H2O"]) == 3
    assert events == []


def test_a_changed_calibration_date_is_an_event():
    texts = {"h1": _conf("Dec 6 2023 at 17:16:17"),
             "h2": _conf("Mar 4 2024 at 09:02:11", co2_zero_val=1.1310)}
    seq = [(1000, "a.ghg", "h1"), (2000, "b.ghg", "h1"),
           (3000, "c.ghg", "h2"), (4000, "d.ghg", "h2")]
    curves, events, notes = _scrape_calibration(seq, texts, None, HANDLES)
    # the state in force at the first archive is not an event -- nothing
    # happened during the record, it was already like that
    assert len(events) == 1
    ev = events[0]
    assert ev["gas"] == "CO2" and ev["kind"] == "ZeroCO2"
    assert ev["instrument_date"] == "Mar 4 2024 at 09:02:11"
    assert ev["first_seen_in"] == "c.ghg"
    assert ev["value"] == 1.1310
    assert "1.131" in ev["note"]


def test_the_factory_four_point_record_is_not_a_calibration_event():
    """``(Date 4Cal)`` is the factory 4-point record, not a field event."""
    texts = {"h1": _conf("Dec 6 2023 at 17:16:17"),
             "h2": _conf("Dec 6 2023 at 17:16:17", span_date="Jan 9 2024 at 08:00:00")}
    _c, events, _n = _scrape_calibration(
        [(1000, "a.ghg", "h1"), (2000, "b.ghg", "h2")], texts, None, HANDLES)
    assert [e["kind"] for e in events] == ["SpanCO2"]


def test_more_than_one_serial_number_is_reported():
    texts = {"h1": _conf("Dec 6 2023 at 17:16:17"),
             "h2": _conf("Dec 6 2023 at 17:16:17").replace("72H-0638", "72H-9999")}
    _c, _e, notes = _scrape_calibration(
        [(1000, "a.ghg", "h1"), (2000, "b.ghg", "h2")], texts, None, HANDLES)
    # The notes are coded since fluxit-039: the text is the note's message.
    assert any("more than one analyser serial number" in n.message
               and n.code == "calibration-serials" for n in notes)


def test_a_config_without_a_coef_block_yields_no_curves():
    _c, events, _n = _scrape_calibration(
        [(1000, "a.ghg", "h1")], {"h1": "(Outputs (BW 5))"}, None, HANDLES)
    assert events == []


def test_species_handles_are_upper_cased():
    """EddyPro names species in lower case; every [calibration.*] key and the
    species registry are upper case."""
    converted = {"h": ("", {}, None, {"co2": "B", "h2o": "B"})}
    assert _species_handles(converted, "h") == {"CO2": "B", "H2O": "B"}
    assert _species_handles({"h": ("", {}, None)}, "h") == {}


def test_rendered_section_parses_back_into_working_curves(tmp_path):
    """The round trip that matters: what the scrape writes is what the drift
    correction reads, through the real metadata loader."""
    curves, _e, _n = _scrape_calibration(
        [(1000, "a.ghg", "h1")], {"h1": _conf("Dec 6 2023 at 17:16:17")},
        None, HANDLES)
    text = _render_calibration_sections(curves)
    assert "[calibration.B]" in text
    assert "serial_number = 72H-0638" in text

    ini = tmp_path / "metadata.ini"
    ini.write_text(text, encoding="utf-8")
    md = build_md_struct(load_metadata_base_ini(str(ini))["flat"])
    built = curves_from_metadata(md, "B")
    assert set(built) == {"CO2", "H2O"}
    assert built["CO2"].coefficients[0] == 9.96994e+01
    assert built["CO2"].band_broadening == 1.15
    assert built["CO2"].serial_number == "72H-0638"
    assert built["H2O"].broadened is False
