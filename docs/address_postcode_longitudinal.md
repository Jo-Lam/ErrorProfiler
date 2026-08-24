# Address, postcode and longitudinal PDS extension

## Scope and interpretation

This extension estimates **reported-to-PDS mismatch risk**, not an adjudicated
error rate. A mismatch may represent reporting error, PDS error, update lag,
formatting, or a genuine change such as a move. The implementation therefore
keeps three concepts separate:

1. baseline discordance between a reported value and PDS at the report date;
2. PDS change between baseline and a later horizon;
3. endpoint discordance between the reported value and PDS at that horizon.

For identifier `j`, report date `t` and horizon `h`, the endpoint estimand is:

```text
P(normalise(reported_j(t)) != normalise(PDS_j(t + h)) | both values observed)
```

The aggregate output always includes the numerator, denominator, coverage and
missingness counts needed to audit that conditional risk.

## Required data contract

The reports table requires:

- a stable person key;
- a reporting-event timestamp;
- one or more reported identifier columns;
- any requested grouping variables.

The PDS history requires:

- the same stable person key;
- an effective-from timestamp;
- preferably an effective-to timestamp;
- the corresponding PDS identifier columns.

When no effective-to timestamp is available, the estimator uses the latest
prior PDS row. Set `max_carry_forward_days` to prevent values being carried
forward indefinitely. Conflicting values with the same person and
effective-from timestamp are rejected by default.

## Paired identifier profiling

```python
import pandas as pd

from errorprofiler import FieldSpec, IdentifierProfiler

fields = [
    FieldSpec.text("forename", "reported_forename", "pds_forename"),
    FieldSpec.postcode("postcode", "reported_postcode", "pds_postcode"),
    FieldSpec.address(
        "address",
        reported_columns=[
            "reported_address_1",
            "reported_address_2",
            "reported_town",
        ],
        reference_columns=[
            "pds_address_1",
            "pds_address_2",
            "pds_town",
        ],
        component_labels=["line_1", "line_2", "town"],
    ),
]

profiler = IdentifierProfiler(paired_df, fields, group_cols=["data_source"])
profile = profiler.generate_profile()
```

Address components are composed with explicit labels and missing-component
markers. Pattern output describes component and token operations but contains
no raw or canonical address values.

Postcodes are uppercased, stripped of punctuation and consistently spaced.
The parser reports format validity and outward/inward/sector components. It
does not make speculative character corrections or use an external postcode
directory.

## Longitudinal estimation

```python
from errorprofiler import FieldSpec, estimate_horizon_mismatch

result = estimate_horizon_mismatch(
    reports=reports,
    pds_history=pds_history,
    fields=fields,
    person_id_col="person_id",
    report_timestamp_col="report_timestamp",
    pds_effective_from_col="pds_effective_from",
    pds_effective_to_col="pds_effective_to",
    horizons_months=[6, 12, 60],
    group_cols=["data_source", "ethnic_group"],
    bootstrap_replicates=1000,
    random_seed=2025,
)

estimates = result.estimates
audit = result.audit
```

Baseline month zero is added automatically because it is required to classify
match-to-mismatch and mismatch-to-match transitions. Horizons are calendar
months, rather than fixed day counts.

`result.estimates` contains:

- index-event and unique-person counts;
- observed and unavailable PDS counts;
- reported, reference and joint missingness counts;
- eligible comparison count, mismatches and mismatch risk;
- confidence limits and their method;
- PDS change count and risk;
- the four baseline-to-endpoint transition counts;
- comparison-category counts.

Wilson intervals are used for independent observations. If a stratum contains
multiple eligible reports for a person and bootstrap replicates are requested,
the estimator uses a person-cluster bootstrap instead.

## Governance and disclosure control

Aggregate profiles and estimates do not contain identifier values. Optional
record-level output contains the supplied person key and should remain inside
the secure environment. Apply the organisation's small-cell suppression rules
before releasing stratified estimates.

Recommended sensitivity analyses cover:

- alternative normalisation rules;
- effective versus load timestamp interpretation;
- the PDS carry-forward limit;
- incomplete follow-up, especially at 60 months;
- repeated reporting events;
- missingness and PDS availability by population group.
