def test_core_public_api_imports_without_synthetic_dependencies() -> None:
    from errorprofiler import (
        FieldSpec,
        IdentifierProfiler,
        estimate_horizon_mismatch,
        normalise_postcode,
    )

    assert FieldSpec is not None
    assert IdentifierProfiler is not None
    assert estimate_horizon_mismatch is not None
    assert normalise_postcode("SW1A2AA") == "SW1A 2AA"
