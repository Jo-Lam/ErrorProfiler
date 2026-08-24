"""Public longitudinal API with resolution-safe PDS as-of indexing."""

from datetime import datetime, timezone
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple
import warnings

import numpy as np
import pandas as pd

from . import _longitudinal_impl as _impl
from .normalisation import is_missing
from .profiling import FieldSpec, compare_field_values


def _history_index_resolution_safe(
    history: pd.DataFrame, person_id_col: str
) -> Mapping[Any, Tuple[pd.DataFrame, np.ndarray]]:
    """Build indexes in Timestamp.value units to prevent future-row leakage."""

    output: Dict[Any, Tuple[pd.DataFrame, np.ndarray]] = {}
    for person_id, person_history in history.groupby(person_id_col, sort=False, dropna=False):
        ordered = person_history.sort_values("_effective_from").reset_index(drop=True)
        starts = ordered["_effective_from"].map(lambda value: value.value).to_numpy(dtype=np.int64)
        output[person_id] = (ordered, starts)
    return output


LongitudinalResult = _impl.LongitudinalResult
wilson_interval = _impl.wilson_interval


def estimate_horizon_mismatch(
    reports: pd.DataFrame,
    pds_history: pd.DataFrame,
    fields: Sequence[FieldSpec],
    person_id_col: str,
    report_timestamp_col: str,
    pds_effective_from_col: str,
    pds_effective_to_col: Optional[str] = None,
    horizons_months: Sequence[int] = (0, 6, 12, 60),
    group_cols: Optional[Sequence[str]] = None,
    max_carry_forward_days: Optional[int] = None,
    duplicate_policy: str = "raise",
    bootstrap_replicates: int = 1000,
    random_seed: int = 2025,
    include_record_level: bool = False,
) -> LongitudinalResult:
    """Estimate reported-to-PDS mismatch at calendar-month horizons.

    PDS rows are selected by effective interval. When no effective-to column is
    supplied, the latest prior row is used subject to the optional carry-forward
    limit. Missing or unavailable PDS states are excluded from both mismatch and
    PDS-change denominators.
    """

    fields = tuple(fields)
    group_cols = tuple(group_cols or ())
    if not fields:
        raise ValueError("At least one FieldSpec is required")
    horizons = tuple(sorted(set(int(value) for value in horizons_months)))
    if any(value < 0 for value in horizons):
        raise ValueError("Horizons must be non-negative calendar months")
    if 0 not in horizons:
        horizons = (0,) + horizons
    if max_carry_forward_days is not None and max_carry_forward_days < 0:
        raise ValueError("max_carry_forward_days must be non-negative")
    if duplicate_policy not in {"raise", "first", "last"}:
        raise ValueError("duplicate_policy must be 'raise', 'first' or 'last'")

    report_columns = [person_id_col, report_timestamp_col] + list(group_cols)
    pds_columns = [person_id_col, pds_effective_from_col]
    if pds_effective_to_col:
        pds_columns.append(pds_effective_to_col)
    for field in fields:
        report_columns.extend(field.reported_columns)
        pds_columns.extend(field.reference_columns)
    _impl._validate_columns(reports, report_columns, "reports")
    _impl._validate_columns(pds_history, pds_columns, "pds_history")

    report_data = reports.copy()
    if report_data[person_id_col].map(is_missing).any():
        raise ValueError("Reports contain missing person identifiers")
    report_data["_report_timestamp"] = pd.to_datetime(
        report_data[report_timestamp_col], errors="raise", utc=True
    )
    if report_data["_report_timestamp"].isna().any():
        raise ValueError("Reports contain missing report timestamps")
    report_data["_report_row_id"] = np.arange(len(report_data), dtype=int)

    history, n_duplicate_rows = _impl._prepare_history(
        pds_history,
        person_id_col,
        pds_effective_from_col,
        pds_effective_to_col,
        fields,
        duplicate_policy,
    )
    indexed_history = _history_index_resolution_safe(history, person_id_col)
    if pds_effective_to_col is None and max_carry_forward_days is None:
        warnings.warn(
            "PDS history has no effective-to column or carry-forward limit; "
            "the latest prior row may be carried forward indefinitely.",
            UserWarning,
        )

    records: List[Dict[str, Any]] = []
    for _, report in report_data.iterrows():
        person_id = report[person_id_col]
        group_values = {
            column: _impl._normalise_group_value(report[column]) for column in group_cols
        }
        for horizon in horizons:
            target = report["_report_timestamp"] + pd.DateOffset(months=horizon)
            pds_row = _impl._as_of_row(
                indexed_history, person_id, target, max_carry_forward_days
            )
            for field in fields:
                record: Dict[str, Any] = {
                    person_id_col: person_id,
                    "_report_row_id": int(report["_report_row_id"]),
                    "identifier": field.name,
                    "horizon_months": horizon,
                    "target_timestamp": target,
                    "pds_available": pds_row is not None,
                    **group_values,
                }
                reported_values = [report[column] for column in field.reported_columns]
                if pds_row is None:
                    record.update(
                        {
                            "reported_missing": all(is_missing(value) for value in reported_values),
                            "reference_missing": False,
                            "eligible": False,
                            "mismatch": False,
                            "category": "pds_unavailable",
                            "_reported_normalised": None,
                            "_reference_normalised": None,
                        }
                    )
                else:
                    comparison = compare_field_values(
                        reported_values,
                        [pds_row[column] for column in field.reference_columns],
                        field,
                    )
                    record.update(comparison)
                records.append(record)

    record_df = pd.DataFrame(records)
    baseline = record_df[record_df["horizon_months"] == 0].set_index(
        ["_report_row_id", "identifier"]
    )
    transitions: List[Optional[str]] = []
    pds_change_eligible: List[bool] = []
    pds_changed: List[bool] = []
    for _, record in record_df.iterrows():
        baseline_record = baseline.loc[(record["_report_row_id"], record["identifier"])]
        baseline_eligible = bool(baseline_record["eligible"])
        endpoint_eligible = bool(record["eligible"])
        if baseline_eligible and endpoint_eligible:
            transition = "{0}_to_{1}".format(
                "mismatch" if baseline_record["mismatch"] else "match",
                "mismatch" if record["mismatch"] else "match",
            )
        else:
            transition = None
        transitions.append(transition)

        baseline_reference = baseline_record["_reference_normalised"]
        endpoint_reference = record["_reference_normalised"]
        change_eligible = not is_missing(baseline_reference) and not is_missing(endpoint_reference)
        pds_change_eligible.append(change_eligible)
        pds_changed.append(bool(change_eligible and baseline_reference != endpoint_reference))

    record_df["transition"] = transitions
    record_df["pds_change_eligible"] = pds_change_eligible
    record_df["pds_changed"] = pds_changed

    estimates = _impl._aggregate(
        record_df,
        group_cols,
        person_id_col,
        bootstrap_replicates,
        random_seed,
    )
    audit = {
        "generated": datetime.now(timezone.utc).isoformat(),
        "estimand": "reported-to-PDS mismatch risk at calendar-month horizons",
        "person_id_column": person_id_col,
        "report_timestamp_column": report_timestamp_col,
        "pds_effective_from_column": pds_effective_from_col,
        "pds_effective_to_column": pds_effective_to_col,
        "horizons_months": list(horizons),
        "group_columns": list(group_cols),
        "field_specs": [field.metadata() for field in fields],
        "n_reports": int(len(report_data)),
        "n_people_in_reports": int(report_data[person_id_col].nunique()),
        "n_pds_rows_submitted": int(len(pds_history)),
        "n_pds_rows_used": int(len(history)),
        "n_duplicate_pds_rows": n_duplicate_rows,
        "duplicate_policy": duplicate_policy,
        "max_carry_forward_days": max_carry_forward_days,
        "bootstrap_replicates": bootstrap_replicates,
        "random_seed": random_seed,
        "interpretation": (
            "Mismatch is not necessarily error: it may include genuine change, "
            "PDS update lag, PDS error or reporting error."
        ),
        "privacy": "Aggregate estimates contain no raw or canonical identifier values.",
    }

    public_record_level = None
    if include_record_level:
        private_columns = [column for column in record_df.columns if column.startswith("_")]
        public_record_level = record_df.drop(columns=private_columns)
    return LongitudinalResult(estimates, audit, public_record_level)


__all__ = ["LongitudinalResult", "estimate_horizon_mismatch", "wilson_interval"]
