import pandas as pd

from errorprofiler.profiling import FieldSpec, IdentifierProfiler, compare_field_values


def test_postcode_comparison_categories() -> None:
    spec = FieldSpec.postcode("postcode", "reported", "reference")
    exact = compare_field_values(["SW1A 2AA"], ["SW1A 2AA"], spec)
    formatting = compare_field_values(["sw1a2aa"], ["SW1A 2AA"], spec)
    inward = compare_field_values(["SW1A 2AB"], ["SW1A 2AA"], spec)
    missing = compare_field_values([None], ["SW1A 2AA"], spec)

    assert exact["category"] == "exact_match"
    assert formatting["category"] == "formatting_only"
    assert not formatting["mismatch"]
    assert inward["category"] == "inward_mismatch"
    assert inward["mismatch"]
    assert missing["category"] == "reported_missing"
    assert not missing["eligible"]


def test_address_comparison_identifies_component_missingness() -> None:
    spec = FieldSpec.address(
        "address",
        ["r_line_1", "r_town"],
        ["p_line_1", "p_town"],
        ["line_1", "town"],
    )
    comparison = compare_field_values(
        ["12 High Street", None],
        ["12 High Street", "London"],
        spec,
    )
    assert comparison["category"] == "component_missing"
    assert "town:reported_missing" in comparison["patterns"]


def test_identifier_profile_has_explicit_denominators_and_no_values() -> None:
    frame = pd.DataFrame(
        {
            "group": ["A", "A", "A", "B"],
            "reported_postcode": ["SW1A2AA", "SW1A 2AB", None, None],
            "pds_postcode": ["SW1A 2AA", "SW1A 2AA", "SW1A 2AA", None],
        }
    )
    profiler = IdentifierProfiler(
        frame,
        [FieldSpec.postcode("postcode", "reported_postcode", "pds_postcode")],
        group_cols=["group"],
    )
    row_level = profiler.compute_comparisons()
    profile = profiler.generate_profile()

    assert "postcode__reported_normalised" not in row_level.columns
    assert "postcode__reference_normalised" not in row_level.columns
    group_a = next(group for group in profile["groups"] if group["group"] == "A")
    postcode = group_a["identifiers"]["postcode"]
    assert postcode["n_records"] == 3
    assert postcode["n_eligible"] == 2
    assert postcode["n_mismatch"] == 1
    assert postcode["mismatch_rate"] == 0.5
    assert profile["meta"]["privacy"].startswith("No raw")
