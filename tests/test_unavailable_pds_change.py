import pandas as pd

from errorprofiler import FieldSpec, estimate_horizon_mismatch


def test_unavailable_horizon_is_not_counted_as_pds_change() -> None:
    reports = pd.DataFrame(
        {
            "person_id": [1],
            "report_date": ["2020-01-01"],
            "reported_postcode": ["AA1 1AA"],
        }
    )
    history = pd.DataFrame(
        {
            "person_id": [1],
            "effective_from": ["2019-12-01"],
            "pds_postcode": ["AA1 1AA"],
        }
    )
    result = estimate_horizon_mismatch(
        reports,
        history,
        [FieldSpec.postcode("postcode", "reported_postcode", "pds_postcode")],
        person_id_col="person_id",
        report_timestamp_col="report_date",
        pds_effective_from_col="effective_from",
        horizons_months=[60],
        max_carry_forward_days=400,
        bootstrap_replicates=0,
    )

    month_60 = result.estimates.loc[result.estimates["horizon_months"] == 60].iloc[0]
    assert month_60["n_pds_unavailable"] == 1
    assert month_60["n_pds_change_eligible"] == 0
    assert month_60["n_pds_changed"] == 0
