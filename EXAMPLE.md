# Worked address, postcode and PDS example

The runnable example in
[`examples/address_postcode_pds_example.py`](examples/address_postcode_pds_example.py)
uses two synthetic people and timestamped PDS histories. It demonstrates:

- separate postcode and multi-component address specifications;
- PDS selection at the report date and at 6, 12 and 60 calendar months;
- reported-to-PDS mismatch risk;
- PDS change risk;
- match-to-mismatch and mismatch-to-match transitions;
- loss of comparison eligibility when the permitted carry-forward period is
  exceeded.

Run it after installing the project:

```bash
python -m pip install -e .
python examples/address_postcode_pds_example.py
```

The important part of the setup is:

```python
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
)
```

Month zero is included automatically. In the synthetic example, one person
moves from house number 12 to 14 and one postcode becomes aligned with the
reported value. The output therefore distinguishes a new mismatch from a
resolved mismatch instead of labelling both as generic errors.

The values are deliberately fictional. Aggregate outputs contain no address or
postcode values, although the optional record-level output still contains the
supplied person key and must remain in the secure environment.
