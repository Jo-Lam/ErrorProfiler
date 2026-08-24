def test_legacy_public_classes_remain_available() -> None:
    from errorprofiler import ErrorProfiler, SyntheticGenerator

    assert ErrorProfiler.__name__ == "ErrorProfiler"
    assert SyntheticGenerator.__name__ == "SyntheticGenerator"
