"""The output's wind and sonic temperature are the first anemometer's
(fluxit-118).

LI-COR's ``.metadata`` declares an LI-7200's Aux 1-4 inputs as u, v, w, ts,
so the slot holds ``U@B`` ... ``T_SONIC@B`` beside the sonic's ``@A``. The
output strips a sonic variable's handle, and the last key read used to win:
at bench ghg-week 41 output columns (U, V, W, T_SONIC, their statistics and
spike counts, the ``*_NR`` counts, TKE) were the analyser's flat inputs.
"""
from fluxit.aggregates import Aggregates, SonicResults
from fluxit.run import (
    _build_output_rename_map,
    _flatten_aggregates,
    _keep_first_anemometer_sonic,
    _map_output_labels,
    _rename_metric_keys,
)

MD = {"instrument.A": {"type": "anemometer", "id": "sonic"},
      "instrument.B": {"type": "gas_analyzer", "id": "li7200"},
      "profile.p": {"columns": "U@A, V@A, W@A, T_SONIC@A, CO2_MIXING_RATIO@B, "
                               "U@B, V@B, W@B, T_SONIC@B",
                    "expected_cols": "9"}}


def _slot() -> Aggregates:
    """One anemometer A; the analyser B declares the same four bases."""
    sa = SonicResults(anemometer_id="A")
    sa.st = {}
    for base, (a, b) in {"U": (2.5, 0.002), "V": (0.1, 0.04),
                         "W": (0.0, -0.005), "T_SONIC": (14.1, 15.0)}.items():
        sa.st[f"{base}@A"] = a
        sa.st[f"{base}@A_STD"] = a + 0.5
        sa.st[f"{base}@A_COUNT"] = 17998
        sa.st[f"{base}@B"] = b
        sa.st[f"{base}@B_STD"] = 0.001
        sa.st[f"{base}@B_COUNT"] = 18000
    sa.st["CO2_MIXING_RATIO@B"] = 420.0
    sa.raw = {"qc.flag.hf5.W@A": 0, "qc.flag.hf5.W@B": 1}
    agg = Aggregates()
    agg.sa["A"] = sa
    return agg


def _output(agg: Aggregates, first: str | None) -> dict:
    out = _flatten_aggregates(agg, {})
    out = _keep_first_anemometer_sonic(out, first)
    out = _rename_metric_keys(out, _build_output_rename_map(out, MD))
    return _map_output_labels(out)


def test_wind_and_sonic_temperature_are_the_anemometers():
    out = _output(_slot(), "A")
    assert out["U"] == 2.5 and out["V"] == 0.1
    assert out["W"] == 0.0 and out["T_SONIC"] == 14.1
    assert out["T_SONIC_SIGMA"] == 14.6 and out["W_SIGMA"] == 0.5
    assert out["U_COUNT"] == 17998
    assert out["W_HF5_FLAG"] == 0
    assert out["CO2_MIXING_RATIO"] == 420.0


def test_the_analysers_columns_are_not_in_the_row():
    out = _flatten_aggregates(_slot(), {})
    kept = _keep_first_anemometer_sonic(out, "A")
    assert not [k for k in kept if "@B" in k and not k.startswith("CO2")]
    assert "CO2_MIXING_RATIO@B" in kept


def test_the_last_key_used_to_win():
    """Without the filter the analyser's flat inputs take the names."""
    out = _output(_slot(), None)
    assert out["U"] == 0.002 and out["T_SONIC"] == 15.0


def test_a_second_anemometer_does_not_take_the_first_ones_columns():
    agg = Aggregates()
    for handle, u in (("A", 2.5), ("C", 9.9)):
        sa = SonicResults(anemometer_id=handle)
        sa.st = {f"U@{handle}": u, "U@A" if handle == "C" else "U@C": -1.0}
        sa.tu = {"raw": {"ustar": 0.3 if handle == "A" else 0.5}}
        agg.sa[handle] = sa
    out = _flatten_aggregates(agg, {})
    out = _keep_first_anemometer_sonic(out, "A")
    assert out["U@A"] == 2.5
    assert not [k for k in out if "@C" in k]
    assert out["USTAR"] == 0.3
