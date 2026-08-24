"""Public package interface.

Legacy and synthetic components are loaded lazily so core profiling does not
require their additional dependencies merely to import the package.
"""

from .longitudinal import LongitudinalResult, estimate_horizon_mismatch, wilson_interval
from .normalisation import (
    PostcodeParts,
    compose_address,
    normalise_address_component,
    normalise_exact,
    normalise_postcode,
    normalise_text,
    parse_postcode,
)
from .profiling import FieldSpec, IdentifierProfiler, compare_field_values
from .syntheticprofile import make_synthetic_error_profile

__all__ = [
    "ErrorProfiler",
    "FieldSpec",
    "IdentifierProfiler",
    "LongitudinalResult",
    "PostcodeParts",
    "SyntheticGenerator",
    "compare_field_values",
    "compose_address",
    "estimate_horizon_mismatch",
    "make_synthetic_error_profile",
    "normalise_address_component",
    "normalise_exact",
    "normalise_postcode",
    "normalise_text",
    "parse_postcode",
    "wilson_interval",
]


def __getattr__(name):
    if name == "ErrorProfiler":
        from .errorprofiler import ErrorProfiler

        return ErrorProfiler
    if name == "SyntheticGenerator":
        from .syntheticgenerator import SyntheticGenerator

        return SyntheticGenerator
    raise AttributeError("module 'errorprofiler' has no attribute {0!r}".format(name))
