from errorprofiler.profiling import FieldSpec, compare_field_values


SPEC = FieldSpec.address(
    "address",
    ["reported_line_1", "reported_line_2"],
    ["pds_line_1", "pds_line_2"],
    ["line_1", "line_2"],
)


def test_address_formatting_only_is_not_a_mismatch() -> None:
    comparison = compare_field_values(
        ["12, High Street", "London"],
        ["12 HIGH STREET", "LONDON"],
        SPEC,
    )
    assert comparison["category"] == "formatting_only"
    assert not comparison["mismatch"]


def test_address_reordering_and_house_number_are_classified() -> None:
    reordered = compare_field_values(
        ["12 High Street", "London"],
        ["London", "12 High Street"],
        SPEC,
    )
    house_number = compare_field_values(
        ["12 High Street", "London"],
        ["14 High Street", "London"],
        SPEC,
    )
    assert reordered["category"] == "component_reordering"
    assert house_number["category"] == "house_number_change"
    assert "line_1:house_number_change" in house_number["patterns"]
