import pandas as pd

from errorprofiler.normalisation import (
    compose_address,
    is_missing,
    normalise_postcode,
    normalise_text,
    parse_postcode,
)


def test_missing_values_are_not_stringified() -> None:
    assert is_missing(None)
    assert is_missing(pd.NA)
    assert is_missing(float("nan"))
    assert normalise_text(None) is None
    assert normalise_text(float("nan")) is None


def test_postcode_normalisation_is_conservative() -> None:
    assert normalise_postcode(" sw1a-2aa ") == "SW1A 2AA"
    parsed = parse_postcode("sw1a2aa")
    assert parsed.valid_format
    assert parsed.outward == "SW1A"
    assert parsed.inward == "2AA"
    assert parsed.sector == "SW1A 2"
    assert normalise_postcode("O01 1OO") == "O01 1OO"


def test_address_composition_preserves_boundaries_and_partial_missingness() -> None:
    composed = compose_address(
        ["12 High Street", None, "London"],
        ["line_1", "line_2", "town"],
    )
    assert composed == "[line_1] 12 HIGH STREET | [line_2] <MISSING> | [town] LONDON"
    assert compose_address([None, "  "], ["line_1", "line_2"]) is None
