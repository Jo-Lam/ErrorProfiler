"""Generic, privacy-conscious profiling of paired identifiers."""

from collections import Counter
from dataclasses import dataclass
from datetime import datetime, timezone
import json
import re
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import pandas as pd

from .normalisation import (
    address_component_patterns,
    compose_address,
    is_missing,
    normalise_exact,
    normalise_postcode,
    normalise_text,
    parse_postcode,
    raw_string,
    tokens,
)


Normaliser = Callable[[Any], Optional[str]]
_VALID_FIELD_NAME = re.compile(r"^[A-Za-z][A-Za-z0-9_]*$")
_SUPPORTED_KINDS = {"text", "exact", "address", "postcode"}


@dataclass
class FieldSpec:
    """Describe one reported-to-reference identifier comparison.

    Multiple columns are supported primarily for addresses.  Boundaries are
    retained using ``component_labels``; they are never silently flattened.
    """

    name: str
    reported_columns: Sequence[str]
    reference_columns: Sequence[str]
    kind: str = "text"
    component_labels: Optional[Sequence[str]] = None
    normaliser: Optional[Normaliser] = None

    def __post_init__(self) -> None:
        self.reported_columns = tuple(self.reported_columns)
        self.reference_columns = tuple(self.reference_columns)
        if not _VALID_FIELD_NAME.fullmatch(self.name):
            raise ValueError(
                "Field names must begin with a letter and contain only letters, numbers and underscores"
            )
        if not self.reported_columns or not self.reference_columns:
            raise ValueError("Each field requires reported and reference columns")
        if len(self.reported_columns) != len(self.reference_columns):
            raise ValueError("Reported and reference column counts must match")
        if self.kind not in _SUPPORTED_KINDS:
            raise ValueError("Unsupported field kind: {0}".format(self.kind))
        if self.kind != "address" and len(self.reported_columns) != 1:
            raise ValueError("Only address fields may contain multiple component columns")

        if self.component_labels is None:
            self.component_labels = tuple(self.reported_columns)
        else:
            self.component_labels = tuple(self.component_labels)
        if len(self.component_labels) != len(self.reported_columns):
            raise ValueError("component_labels must align with field columns")

    @classmethod
    def text(cls, name: str, reported_column: str, reference_column: str) -> "FieldSpec":
        return cls(name, (reported_column,), (reference_column,), kind="text")

    @classmethod
    def postcode(cls, name: str, reported_column: str, reference_column: str) -> "FieldSpec":
        return cls(name, (reported_column,), (reference_column,), kind="postcode")

    @classmethod
    def address(
        cls,
        name: str,
        reported_columns: Sequence[str],
        reference_columns: Sequence[str],
        component_labels: Optional[Sequence[str]] = None,
    ) -> "FieldSpec":
        return cls(
            name,
            reported_columns,
            reference_columns,
            kind="address",
            component_labels=component_labels,
        )

    def metadata(self) -> Dict[str, Any]:
        normaliser_name = None
        if self.normaliser is not None:
            normaliser_name = getattr(self.normaliser, "__name__", self.normaliser.__class__.__name__)
        return {
            "name": self.name,
            "kind": self.kind,
            "reported_columns": list(self.reported_columns),
            "reference_columns": list(self.reference_columns),
            "component_labels": list(self.component_labels),
            "normaliser": normaliser_name or self.kind,
        }


def _normalise(values: Sequence[Any], spec: FieldSpec) -> Optional[str]:
    if spec.kind == "address":
        return compose_address(values, spec.component_labels)
    value = values[0]
    if spec.normaliser is not None:
        return spec.normaliser(value)
    if spec.kind == "postcode":
        return normalise_postcode(value)
    if spec.kind == "exact":
        return normalise_exact(value)
    return normalise_text(value)


def _raw_tuple(values: Sequence[Any]) -> Tuple[Optional[str], ...]:
    return tuple(raw_string(value) for value in values)


def _levenshtein_distance(left: Optional[str], right: Optional[str]) -> Optional[int]:
    if left is None or right is None:
        return None
    if len(left) < len(right):
        left, right = right, left
    previous = list(range(len(right) + 1))
    for i, left_char in enumerate(left, start=1):
        current = [i]
        for j, right_char in enumerate(right, start=1):
            current.append(
                min(
                    current[-1] + 1,
                    previous[j] + 1,
                    previous[j - 1] + (left_char != right_char),
                )
            )
        previous = current
    return previous[-1]


def _token_edit_counts(left: Optional[str], right: Optional[str]) -> Mapping[str, int]:
    """Return token edit counts without retaining the token values."""

    left_tokens, right_tokens = tokens(left), tokens(right)
    rows, cols = len(left_tokens), len(right_tokens)
    distance = [[0] * (cols + 1) for _ in range(rows + 1)]
    for i in range(rows + 1):
        distance[i][0] = i
    for j in range(cols + 1):
        distance[0][j] = j
    for i in range(1, rows + 1):
        for j in range(1, cols + 1):
            distance[i][j] = min(
                distance[i - 1][j] + 1,
                distance[i][j - 1] + 1,
                distance[i - 1][j - 1] + (left_tokens[i - 1] != right_tokens[j - 1]),
            )

    counts = Counter()
    i, j = rows, cols
    while i > 0 or j > 0:
        if i > 0 and j > 0 and left_tokens[i - 1] == right_tokens[j - 1]:
            i -= 1
            j -= 1
        elif i > 0 and distance[i][j] == distance[i - 1][j] + 1:
            counts["token_deletion"] += 1
            i -= 1
        elif j > 0 and distance[i][j] == distance[i][j - 1] + 1:
            counts["token_insertion"] += 1
            j -= 1
        else:
            counts["token_replacement"] += 1
            i -= 1
            j -= 1
    return dict(counts)


def compare_field_values(
    reported_values: Sequence[Any],
    reference_values: Sequence[Any],
    spec: FieldSpec,
) -> Dict[str, Any]:
    """Compare one identifier without returning raw or canonical identifier values."""

    if len(reported_values) != len(spec.reported_columns):
        raise ValueError("Reported values do not align with the field specification")
    if len(reference_values) != len(spec.reference_columns):
        raise ValueError("Reference values do not align with the field specification")

    reported_missing = all(is_missing(value) for value in reported_values)
    reference_missing = all(is_missing(value) for value in reference_values)
    raw_match = False
    normalised_match = False
    reported_normalised: Optional[str] = None
    reference_normalised: Optional[str] = None
    patterns: List[str] = []

    if reported_missing and reference_missing:
        category = "both_missing"
    elif reported_missing:
        category = "reported_missing"
    elif reference_missing:
        category = "reference_missing"
    else:
        reported_normalised = _normalise(reported_values, spec)
        reference_normalised = _normalise(reference_values, spec)
        raw_match = _raw_tuple(reported_values) == _raw_tuple(reference_values)
        normalised_match = reported_normalised == reference_normalised

        if raw_match:
            category = "exact_match"
        elif normalised_match:
            category = "formatting_only"
        elif spec.kind == "postcode":
            reported_postcode = parse_postcode(reported_values[0])
            reference_postcode = parse_postcode(reference_values[0])
            if not reported_postcode.valid_format and not reference_postcode.valid_format:
                category = "invalid_both"
            elif not reported_postcode.valid_format:
                category = "invalid_reported"
            elif not reference_postcode.valid_format:
                category = "invalid_reference"
            elif reported_postcode.outward == reference_postcode.outward:
                category = "inward_mismatch"
            else:
                category = "outward_mismatch"
        elif spec.kind == "address":
            patterns = address_component_patterns(
                reported_values, reference_values, spec.component_labels
            )
            if "component_reordering" in patterns:
                category = "component_reordering"
            elif any(pattern.endswith(":house_number_change") for pattern in patterns):
                category = "house_number_change"
            elif any(
                pattern.endswith(":reported_missing")
                or pattern.endswith(":reference_missing")
                for pattern in patterns
            ):
                category = "component_missing"
            else:
                category = "address_mismatch"
        else:
            category = "mismatch"

    eligible = not reported_missing and not reference_missing
    mismatch = bool(eligible and not normalised_match)
    if eligible and reported_normalised is None:
        reported_normalised = _normalise(reported_values, spec)
    if eligible and reference_normalised is None:
        reference_normalised = _normalise(reference_values, spec)

    token_counts = _token_edit_counts(reported_normalised, reference_normalised) if eligible else {}
    patterns.extend(
        "{0}:{1}".format(operation, count)
        for operation, count in sorted(token_counts.items())
        if count
    )
    return {
        "reported_missing": reported_missing,
        "reference_missing": reference_missing,
        "eligible": eligible,
        "raw_match": raw_match,
        "normalised_match": normalised_match,
        "mismatch": mismatch,
        "category": category,
        "edit_distance": _levenshtein_distance(reported_normalised, reference_normalised),
        "patterns": patterns,
        # These are intentionally private implementation values. Public profiler
        # outputs below never include them.
        "_reported_normalised": reported_normalised,
        "_reference_normalised": reference_normalised,
    }


def _distance_bin(value: Optional[int]) -> Optional[str]:
    if value is None:
        return None
    if value >= 5:
        return "5+"
    return str(value)


def _json_value(value: Any) -> Any:
    if is_missing(value):
        return "missing"
    if hasattr(value, "item"):
        try:
            return value.item()
        except (TypeError, ValueError):
            pass
    return value


class IdentifierProfiler:
    """Profile any configured reported/reference identifier pairs."""

    def __init__(
        self,
        df: pd.DataFrame,
        fields: Sequence[FieldSpec],
        group_cols: Optional[Sequence[str]] = None,
        rare_threshold: float = 0.005,
    ) -> None:
        self.df = df.copy()
        self.fields = tuple(fields)
        self.group_cols = tuple(group_cols or ())
        self.rare_threshold = rare_threshold
        if not self.fields:
            raise ValueError("At least one FieldSpec is required")
        required = set(self.group_cols)
        for field in self.fields:
            required.update(field.reported_columns)
            required.update(field.reference_columns)
        missing = sorted(required.difference(self.df.columns))
        if missing:
            raise KeyError("Missing required columns: {0}".format(", ".join(missing)))
        self.comparisons_: Optional[pd.DataFrame] = None

    def compute_comparisons(self) -> pd.DataFrame:
        """Return row-level classifications without raw/canonical identifiers."""

        result = self.df.loc[:, list(self.group_cols)].copy()
        for field in self.fields:
            comparisons = []
            for _, row in self.df.iterrows():
                comparison = compare_field_values(
                    [row[column] for column in field.reported_columns],
                    [row[column] for column in field.reference_columns],
                    field,
                )
                comparison.pop("_reported_normalised", None)
                comparison.pop("_reference_normalised", None)
                comparisons.append(comparison)
            comparison_df = pd.DataFrame(comparisons, index=self.df.index)
            comparison_df = comparison_df.add_prefix("{0}_".format(field.name))
            result = result.join(comparison_df)
        self.comparisons_ = result
        return result.copy()

    def generate_profile(self) -> Dict[str, Any]:
        comparisons = self.comparisons_ if self.comparisons_ is not None else self.compute_comparisons()
        if self.group_cols:
            grouper: Any = self.group_cols[0] if len(self.group_cols) == 1 else list(self.group_cols)
            grouped = comparisons.groupby(grouper, dropna=False, sort=True)
        else:
            grouped = [((), comparisons)]

        groups: List[Dict[str, Any]] = []
        for key, group_df in grouped:
            key_tuple = key if isinstance(key, tuple) else (key,)
            group_result: Dict[str, Any] = {
                column: _json_value(value)
                for column, value in zip(self.group_cols, key_tuple)
            }
            group_result["n_records"] = int(len(group_df))
            identifiers: Dict[str, Any] = {}
            for field in self.fields:
                prefix = "{0}_".format(field.name)
                eligible = group_df[prefix + "eligible"].astype(bool)
                mismatch = group_df[prefix + "mismatch"].astype(bool)
                categories = Counter(group_df[prefix + "category"])
                pattern_counts = Counter(
                    pattern
                    for patterns in group_df[prefix + "patterns"]
                    for pattern in patterns
                )
                distance_bins = Counter(
                    value
                    for value in group_df[prefix + "edit_distance"].map(_distance_bin)
                    if value is not None
                )
                n_eligible = int(eligible.sum())
                n_mismatch = int((eligible & mismatch).sum())
                identifiers[field.name] = {
                    "n_records": int(len(group_df)),
                    "n_eligible": n_eligible,
                    "coverage_rate": n_eligible / len(group_df) if len(group_df) else None,
                    "n_mismatch": n_mismatch,
                    "mismatch_rate": n_mismatch / n_eligible if n_eligible else None,
                    "category_counts": dict(sorted(categories.items())),
                    "category_distribution": {
                        name: count / len(group_df) for name, count in sorted(categories.items())
                    },
                    "edit_distance_counts": dict(sorted(distance_bins.items())),
                    "pattern_counts": dict(sorted(pattern_counts.items())),
                }
            group_result["identifiers"] = identifiers
            groups.append(group_result)

        return {
            "meta": {
                "n_total": int(len(self.df)),
                "group_columns": list(self.group_cols),
                "fields": [field.metadata() for field in self.fields],
                "rare_threshold": self.rare_threshold,
                "profiler_version": "0.2-generic-identifiers",
                "generated": datetime.now(timezone.utc).isoformat(),
                "privacy": "No raw or canonical identifier values are included.",
            },
            "groups": groups,
        }

    def to_json(self, filepath: Optional[str] = None, **kwargs: Any) -> str:
        output = json.dumps(self.generate_profile(), indent=2, **kwargs)
        if filepath:
            with open(filepath, "w", encoding="utf-8") as handle:
                handle.write(output)
        return output
