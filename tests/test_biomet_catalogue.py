from fluxit.biomet_catalogue import biomet_variables
from fluxit.units import _build_unit_registry
from fluxit.units_profiles import get_profile_units
from fluxit.variables_taxonomy import get_biomet_var_type


def test_catalogue_has_canonical_units_and_supports_icos_positions():
    registry = _build_unit_registry({}, "")
    units = get_profile_units("SI")
    definitions = biomet_variables()
    assert len(definitions) == 46
    for item in definitions:
        for code in (item.code, item.code + "_1_2_1"):
            assert get_biomet_var_type(code) == item.kind
        assert item.label
        registry.Quantity(1., item.source_unit).to(units[item.kind])
