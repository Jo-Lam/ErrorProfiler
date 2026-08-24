"""Identifier normalisation helpers.

The functions in this module deliberately preserve missingness.  They do not
convert missing values to strings such as ``"nan"`` and they do not attempt
speculative corrections (for example, changing ``O`` to ``0`` in postcodes).
"""

from dataclasses import dataclass
import re
import unicodedata
from typing import Any, Iterable, List, Optional, Sequence, Tuple

import pandas as pd


_NON_WORD_RE = re.compile(r"[\W_]+", flags=re.UNICODE)
_WHITESPACE_RE = re.compile(r"\s+")
_POSTCODE_COMPACT_RE = re.compile(
    r"^(?:GIR0AA|"
    r"(?:[A-Z][0-9]{1,2}|"
    r"[A-Z][A-HJ-Y][0-9]{1,2}|"
    r"[A-Z][0-9][A-Z]|"
    r"[A-Z][A-HJ-Y][0-9][A-Z])"
    r"[0-9][A-Z]{2})$"
)


def is_missing(value: Any) -> bool:
    """Return ``True`` for null-like or empty scalar values."""

    if value is None:
        return True
    if isinstance(value, str):
        return not value.strip()
    try:
        missing = pd.isna(value)
    except (TypeError, ValueError):
        return False
    return bool(missing) if isinstance(missing, (bool, type(pd.NA))) else False


def raw_string(value: Any) -> Optional[str]:
    """Convert an observed scalar to text while retaining nulls as ``None``."""

    if is_missing(value):
        return None
    return str(value).strip()


def normalise_text(value: Any) -> Optional[str]:
    """Canonicalise general identifiers for punctuation-insensitive matching."""

    text = raw_string(value)
    if text is None:
        return None
    text = unicodedata.normalize("NFKC", text).casefold().upper()
    text = _NON_WORD_RE.sub(" ", text)
    text = _WHITESPACE_RE.sub(" ", text).strip()
    return text or None


def normalise_exact(value: Any) -> Optional[str]:
    """Normalise only Unicode representation and surrounding whitespace."""

    text = raw_string(value)
    if text is None:
        return None
    text = unicodedata.normalize("NFKC", text).strip()
    return text or None


def normalise_address_component(value: Any) -> Optional[str]:
    """Canonicalise one address component without inferring its meaning."""

    return normalise_text(value)


def compose_address(
    values: Sequence[Any],
    labels: Optional[Sequence[str]] = None,
    missing_marker: str = "<MISSING>",
) -> Optional[str]:
    """Compose components while preserving their boundaries and missingness.

    A normal concatenation can make a token crossing a field boundary appear to
    be an ordinary character edit.  Labels and a missing marker keep those
    structural differences observable.
    """

    if labels is None:
        labels = tuple("component_{0}".format(i + 1) for i in range(len(values)))
    if len(values) != len(labels):
        raise ValueError("Address values and labels must have the same length")

    observed = False
    parts: List[str] = []
    for label, value in zip(labels, values):
        component = normalise_address_component(value)
        if component is not None:
            observed = True
        parts.append("[{0}] {1}".format(label, component or missing_marker))
    return " | ".join(parts) if observed else None


def normalise_postcode(value: Any) -> Optional[str]:
    """Return a consistently spaced uppercase postcode-like value."""

    text = raw_string(value)
    if text is None:
        return None
    compact = re.sub(r"[^A-Za-z0-9]", "", unicodedata.normalize("NFKC", text)).upper()
    if not compact:
        return None
    if len(compact) > 3:
        return "{0} {1}".format(compact[:-3], compact[-3:])
    return compact


@dataclass(frozen=True)
class PostcodeParts:
    """Parsed, non-geographical components of a postcode-like value."""

    normalised: Optional[str]
    outward: Optional[str]
    inward: Optional[str]
    sector: Optional[str]
    valid_format: bool


def parse_postcode(value: Any) -> PostcodeParts:
    """Parse a UK postcode conservatively without consulting an external list."""

    normalised = normalise_postcode(value)
    if normalised is None:
        return PostcodeParts(None, None, None, None, False)
    compact = normalised.replace(" ", "")
    valid = bool(_POSTCODE_COMPACT_RE.fullmatch(compact))
    if len(compact) <= 3:
        return PostcodeParts(normalised, None, None, None, valid)
    outward, inward = compact[:-3], compact[-3:]
    return PostcodeParts(
        normalised=normalised,
        outward=outward,
        inward=inward,
        sector="{0} {1}".format(outward, inward[0]),
        valid_format=valid,
    )


def address_component_patterns(
    reported_values: Sequence[Any],
    reference_values: Sequence[Any],
    labels: Sequence[str],
) -> List[str]:
    """Describe address-component changes without returning address values."""

    if not (len(reported_values) == len(reference_values) == len(labels)):
        raise ValueError("Address component sequences and labels must align")

    reported = [normalise_address_component(value) for value in reported_values]
    reference = [normalise_address_component(value) for value in reference_values]
    patterns: List[str] = []

    for label, left, right in zip(labels, reported, reference):
        if left is None and right is None:
            state = "both_missing"
        elif left is None:
            state = "reported_missing"
        elif right is None:
            state = "reference_missing"
        elif left == right:
            state = "match"
        else:
            state = "mismatch"
        patterns.append("{0}:{1}".format(label, state))

        if left and right and left != right:
            left_number = re.match(r"^([0-9]+[A-Z]?)\b", left)
            right_number = re.match(r"^([0-9]+[A-Z]?)\b", right)
            if (
                left_number
                and right_number
                and left_number.group(1) != right_number.group(1)
                and left[left_number.end():].strip() == right[right_number.end():].strip()
            ):
                patterns.append("{0}:house_number_change".format(label))

    reported_present = [value for value in reported if value is not None]
    reference_present = [value for value in reference if value is not None]
    if (
        reported_present != reference_present
        and sorted(reported_present) == sorted(reference_present)
    ):
        patterns.append("component_reordering")
    return patterns


def tokens(value: Optional[str]) -> Tuple[str, ...]:
    """Split a canonical value into non-empty tokens."""

    if value is None:
        return ()
    return tuple(part for part in value.split() if part)
