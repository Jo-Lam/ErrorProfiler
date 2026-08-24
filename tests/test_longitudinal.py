import pandas as pd
import pytest

from errorprofiler.longitudinal import estimate_horizon_mismatch
from errorprofiler.profiling import FieldSpec


def _example_data():
    reports = pd.DataFrame(
        {
            "person_id": [1, 2, 2],
            "report_date": ["2020-01-31", "2020-01-01", "2020-02-01"],
            "source": ["A", "A", "A"],
            "reported_postcode": ["AA1 1AA", "BB1 1BB", "BB1 1BB"],
        }
    )
    history = pd.DataFrame(
        {
            "person_id": [1, 1, 2, 2],
            "effective_from": ["2019-01-01", "2020-07-01", "2019-01-01", "2020-06-01"],
            "pds_postcode": ["AA1 1AA", "AA1 1AB", "BB1 1BC", "BB1 1BB"],
        }
    )
    return reports, history


def test_horizon_estimates_decompose_mismatch_and_pds_change() -> None:
    reports, history = _example_data()
    result = estimate_horizon_mismatch(
        reports,
        history,
        [FieldSpec.postcode("postcode", "reported_postcode", "pds_postcode")],
        person_id_col="person_id",
        report_timestamp_col="report_date",
        pds_effective_from_col="effective_from",
        horizons_months=[6, 12, 60],
        group_cols=["source"],
        max_carry_forward_days=400,
        bootstrap_replicates=100,
        random_seed=7,
    )

    estimates = result.estimates
    month_6 = estimates.loc[estimates["horizon_months"] == 6].iloc[0]
    month_60 = estimates.loc[estimates["horizon_months"] == 60].iloc[0]
    assert month_6["n_index"] == 3
    assert month_6["n_mismatch"] == 1
    assert month_6["mismatch_risk"] == pytest.approx(1 / 3)
    assert month_6["n_pds_changed"] == 3
    assert month_6["match_to_mismatch"] == 1
    assert month_6["mismatch_to_match"] == 2
    assert month_6["ci_method"] == "person_cluster_bootstrap"
    assert month_60["n_pds_unavailable"] == 3
    assert month_60["n_eligible"] == 0
    assert result.audit["horizons_months"] == [0, 6, 12, 60]


def test_conflicting_duplicate_pds_timestamps_are_rejected() -> None:
    reports, history = _example_data()
    conflicting = pd.concat(
        [
            history,
            pd.DataFrame(
                {
                    "person_id": [1],
                    "effective_from": ["2020-07-01"],
                    "pds_postcode": ["AA1 1AZ"],
                }
            ),
        ],
        ignore_index=True,
    )
    with pytest.raises(ValueError, match="Conflicting PDS values"):
        estimate_horizon_mismatch(
            reports,
            conflicting,
            [FieldSpec.postcode("postcode", "reported_postcode", "pds_postcode")],
            person_id_col="person_id",
            report_timestamp_col="report_date",
            pds_effective_from_col="effective_from",
            horizons_months=[6],
            max_carry_forward_days=400,
            bootstrap_replicates=0,
        )
