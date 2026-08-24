"""Small, reproducible address/postcode mismatch example."""

import pandas as pd

from errorprofiler import FieldSpec, estimate_horizon_mismatch


reports = pd.DataFrame(
    {
        "person_id": [1, 2],
        "report_date": ["2020-01-31", "2020-01-01"],
        "source": ["example_source", "example_source"],
        "reported_address_1": ["12 High Street", "5 Low Road"],
        "reported_town": ["London", "Leeds"],
        "reported_postcode": ["AA1 1AA", "BB1 1BB"],
    }
)

pds_history = pd.DataFrame(
    {
        "person_id": [1, 1, 2, 2],
        "effective_from": [
            "2019-01-01",
            "2020-07-01",
            "2019-01-01",
            "2020-06-01",
        ],
        "pds_address_1": [
            "12 HIGH STREET",
            "14 HIGH STREET",
            "5 LOW ROAD",
            "5 LOW ROAD",
        ],
        "pds_town": ["LONDON", "LONDON", "LEEDS", "LEEDS"],
        "pds_postcode": ["AA1 1AA", "AA1 1AB", "BB1 1BC", "BB1 1BB"],
    }
)

fields = [
    FieldSpec.postcode(
        "postcode",
        reported_column="reported_postcode",
        reference_column="pds_postcode",
    ),
    FieldSpec.address(
        "address",
        reported_columns=["reported_address_1", "reported_town"],
        reference_columns=["pds_address_1", "pds_town"],
        component_labels=["line_1", "town"],
    ),
]

result = estimate_horizon_mismatch(
    reports=reports,
    pds_history=pds_history,
    fields=fields,
    person_id_col="person_id",
    report_timestamp_col="report_date",
    pds_effective_from_col="effective_from",
    horizons_months=[6, 12, 60],
    group_cols=["source"],
    max_carry_forward_days=400,
    bootstrap_replicates=0,
)

columns = [
    "identifier",
    "horizon_months",
    "n_eligible",
    "n_mismatch",
    "mismatch_risk",
    "n_pds_changed",
    "match_to_mismatch",
    "mismatch_to_match",
    "n_pds_unavailable",
]
print(result.estimates[columns].to_string(index=False))
print("\nAudit interpretation:")
print(result.audit["interpretation"])
