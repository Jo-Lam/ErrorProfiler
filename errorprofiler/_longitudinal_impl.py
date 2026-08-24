"""Longitudinal reported-to-PDS mismatch estimation.

The estimator treats PDS as a timestamped comparator, not unquestioned truth.
Its primary output is therefore named a mismatch risk.  Baseline discordance,
PDS change and endpoint discordance are retained separately.
"""

from dataclasses import dataclass
from datetime import datetime, timezone
import warnings
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from .normalisation import is_missing
from .profiling import FieldSpec, compare_field_values


@dataclass
class LongitudinalResult:
    """Aggregated estimates, audit metadata and optional non-value row detail."""

    estimates: pd.DataFrame
    audit: Dict[str, Any]
    record_level: Optional[pd.DataFrame] = None


def wilson_interval(successes: int, total: int, z: float = 1.959963984540054) -> Tuple[Optional[float], Optional[float]]:
    """Wilson score interval for a binomial proportion."""

    if total <= 0:
        return None, None
    proportion = successes / total
    denominator = 1 + z * z / total
    centre = (proportion + z * z / (2 * total)) / denominator
    half_width = (
        z
        * np.sqrt(proportion * (1 - proportion) / total + z * z / (4 * total * total))
        / denominator
    )
    return max(0.0, centre - half_width), min(1.0, centre + half_width)


def _cluster_bootstrap_interval(
    df: pd.DataFrame,
    person_col: str,
    replicates: int,
    rng: np.random.Generator,
) -> Tuple[Optional[float], Optional[float]]:
    eligible = df[df["eligible"]]
    if eligible.empty or replicates <= 0:
        return None, None
    person_counts = eligible.groupby(person_col, dropna=False)["mismatch"].agg(["sum", "count"])
    if len(person_counts) < 2:
        return None, None
    numerators = person_counts["sum"].to_numpy(dtype=float)
    denominators = person_counts["count"].to_numpy(dtype=float)
    estimates = np.empty(replicates, dtype=float)
    for replicate in range(replicates):
        sample = rng.integers(0, len(person_counts), size=len(person_counts))
        denominator = denominators[sample].sum()
        estimates[replicate] = numerators[sample].sum() / denominator if denominator else np.nan
    estimates = estimates[~np.isnan(estimates)]
    if not len(estimates):
        return None, None
    return float(np.quantile(estimates, 0.025)), float(np.quantile(estimates, 0.975))


def _validate_columns(frame: pd.DataFrame, columns: Sequence[str], label: str) -> None:
    missing = sorted(set(columns).difference(frame.columns))
    if missing:
        raise KeyError("{0} is missing required columns: {1}".format(label, ", ".join(missing)))


def _normalise_group_value(value: Any) -> Any:
    if is_missing(value):
        return "missing"
    if hasattr(value, "item"):
        try:
            return value.item()
        except (TypeError, ValueError):
            pass
    return value


def _prepare_history(
    pds_history: pd.DataFrame,
    person_id_col: str,
    effective_from_col: str,
    effective_to_col: Optional[str],
    fields: Sequence[FieldSpec],
    duplicate_policy: str,
) -> Tuple[pd.DataFrame, int]:
    history = pds_history.copy()
    if history[person_id_col].map(is_missing).any():
        raise ValueError("PDS history contains missing person identifiers")
    history["_effective_from"] = pd.to_datetime(history[effective_from_col], errors="raise", utc=True)
    if history["_effective_from"].isna().any():
        raise ValueError("PDS history contains missing effective-from timestamps")
    if effective_to_col:
        history["_effective_to"] = pd.to_datetime(history[effective_to_col], errors="coerce", utc=True)
        invalid_interval = history["_effective_to"].notna() & (
            history["_effective_to"] <= history["_effective_from"]
        )
        if invalid_interval.any():
            raise ValueError("PDS history contains non-positive effective intervals")
    else:
        history["_effective_to"] = pd.NaT

    reference_columns = sorted(
        {column for field in fields for column in field.reference_columns}
    )
    duplicate_key = [person_id_col, "_effective_from"]
    duplicate_mask = history.duplicated(duplicate_key, keep=False)
    n_duplicate_rows = int(duplicate_mask.sum())
    if n_duplicate_rows:
        conflict = False
        for _, duplicate_group in history.loc[duplicate_mask].groupby(duplicate_key, dropna=False):
            if len(duplicate_group[reference_columns].drop_duplicates()) > 1:
                conflict = True
                break
        if conflict and duplicate_policy == "raise":
            raise ValueError(
                "Conflicting PDS values share a person and effective-from timestamp; "
                "resolve them or select an explicit duplicate policy"
            )
        if duplicate_policy not in {"raise", "first", "last"}:
            raise ValueError("duplicate_policy must be 'raise', 'first' or 'last'")
        keep = "last" if duplicate_policy == "last" else "first"
        history = history.drop_duplicates(duplicate_key, keep=keep)

    history = history.sort_values([person_id_col, "_effective_from"]).reset_index(drop=True)
    return history, n_duplicate_rows


def _history_index(
    history: pd.DataFrame, person_id_col: str
) -> Mapping[Any, Tuple[pd.DataFrame, np.ndarray]]:
    output: Dict[Any, Tuple[pd.DataFrame, np.ndarray]] = {}
    for person_id, person_history in history.groupby(person_id_col, sort=False, dropna=False):
        ordered = person_history.sort_values("_effective_from").reset_index(drop=True)
        output[person_id] = (
            ordered,
            ordered["_effective_from"].astype("int64").to_numpy(),
        )
    return output


def _as_of_row(
    indexed_history: Mapping[Any, Tuple[pd.DataFrame, np.ndarray]],
    person_id: Any,
    target: pd.Timestamp,
    max_carry_forward_days: Optional[int],
) -> Optional[pd.Series]:
    person_history = indexed_history.get(person_id)
    if person_history is None:
        return None
    rows, starts = person_history
    position = int(np.searchsorted(starts, target.value, side="right") - 1)
    if position < 0:
        return None
    row = rows.iloc[position]
    effective_to = row["_effective_to"]
    if not pd.isna(effective_to) and target >= effective_to:
        return None
    if max_carry_forward_days is not None:
        elapsed = target - row["_effective_from"]
        if elapsed > pd.Timedelta(days=max_carry_forward_days):
            return None
    return row


def _aggregate(
    records: pd.DataFrame,
    group_cols: Sequence[str],
    person_id_col: str,
    bootstrap_replicates: int,
    random_seed: int,
) -> pd.DataFrame:
    grouping = list(group_cols) + ["identifier", "horizon_months"]
    grouped = records.groupby(grouping, dropna=False, sort=True)
    rng = np.random.default_rng(random_seed)
    rows: List[Dict[str, Any]] = []

    for key, group in grouped:
        key_tuple = key if isinstance(key, tuple) else (key,)
        output: Dict[str, Any] = {
            column: _normalise_group_value(value)
            for column, value in zip(grouping, key_tuple)
        }
        n_index = int(len(group))
        n_eligible = int(group["eligible"].sum())
        n_mismatch = int((group["eligible"] & group["mismatch"]).sum())
        n_people = int(group[person_id_col].nunique())
        repeated_people = n_people < int(group.loc[group["eligible"], person_id_col].count())

        ci_method = "wilson"
        lower, upper = wilson_interval(n_mismatch, n_eligible)
        if repeated_people and bootstrap_replicates > 0:
            bootstrap_lower, bootstrap_upper = _cluster_bootstrap_interval(
                group, person_id_col, bootstrap_replicates, rng
            )
            if bootstrap_lower is not None:
                lower, upper = bootstrap_lower, bootstrap_upper
                ci_method = "person_cluster_bootstrap"

        pds_change_eligible = group["pds_change_eligible"]
        n_pds_change_eligible = int(pds_change_eligible.sum())
        n_pds_changed = int((pds_change_eligible & group["pds_changed"]).sum())
        transitions = group["transition"].dropna().value_counts().to_dict()
        categories = group["category"].value_counts().to_dict()
        output.update(
            {
                "n_index": n_index,
                "n_people": n_people,
                "n_pds_observed": int(group["pds_available"].sum()),
                "n_pds_unavailable": int((~group["pds_available"]).sum()),
                "n_reported_missing": int(group["reported_missing"].sum()),
                "n_reference_missing": int(group["reference_missing"].sum()),
                "n_both_missing": int((group["category"] == "both_missing").sum()),
                "n_eligible": n_eligible,
                "n_mismatch": n_mismatch,
                "mismatch_risk": n_mismatch / n_eligible if n_eligible else None,
                "ci_lower": lower,
                "ci_upper": upper,
                "ci_method": ci_method if n_eligible else None,
                "n_pds_change_eligible": n_pds_change_eligible,
                "n_pds_changed": n_pds_changed,
                "pds_change_risk": (
                    n_pds_changed / n_pds_change_eligible if n_pds_change_eligible else None
                ),
                "match_to_match": int(transitions.get("match_to_match", 0)),
                "match_to_mismatch": int(transitions.get("match_to_mismatch", 0)),
                "mismatch_to_match": int(transitions.get("mismatch_to_match", 0)),
                "mismatch_to_mismatch": int(transitions.get("mismatch_to_mismatch", 0)),
                "category_counts": dict(sorted(categories.items())),
            }
        )
        rows.append(output)
    return pd.DataFrame(rows)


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

    PDS rows are selected by effective interval.  When ``pds_effective_to_col``
    is omitted, the latest prior value is carried forward; callers should then
    consider setting ``max_carry_forward_days`` and report that sensitivity.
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

    report_columns = [person_id_col, report_timestamp_col] + list(group_cols)
    pds_columns = [person_id_col, pds_effective_from_col]
    if pds_effective_to_col:
        pds_columns.append(pds_effective_to_col)
    for field in fields:
        report_columns.extend(field.reported_columns)
        pds_columns.extend(field.reference_columns)
    _validate_columns(reports, report_columns, "reports")
    _validate_columns(pds_history, pds_columns, "pds_history")

    report_data = reports.copy()
    if report_data[person_id_col].map(is_missing).any():
        raise ValueError("Reports contain missing person identifiers")
    report_data["_report_timestamp"] = pd.to_datetime(
        report_data[report_timestamp_col], errors="raise", utc=True
    )
    if report_data["_report_timestamp"].isna().any():
        raise ValueError("Reports contain missing report timestamps")
    report_data["_report_row_id"] = np.arange(len(report_data), dtype=int)

    history, n_duplicate_rows = _prepare_history(
        pds_history,
        person_id_col,
        pds_effective_from_col,
        pds_effective_to_col,
        fields,
        duplicate_policy,
    )
    indexed_history = _history_index(history, person_id_col)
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
            column: _normalise_group_value(report[column]) for column in group_cols
        }
        for horizon in horizons:
            target = report["_report_timestamp"] + pd.DateOffset(months=horizon)
            pds_row = _as_of_row(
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
        change_eligible = baseline_reference is not None and endpoint_reference is not None
        pds_change_eligible.append(change_eligible)
        pds_changed.append(bool(change_eligible and baseline_reference != endpoint_reference))

    record_df["transition"] = transitions
    record_df["pds_change_eligible"] = pds_change_eligible
    record_df["pds_changed"] = pds_changed

    estimates = _aggregate(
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
        private_columns = [
            column for column in record_df.columns if column.startswith("_")
        ]
        public_record_level = record_df.drop(columns=private_columns)
    return LongitudinalResult(estimates, audit, public_record_level)
