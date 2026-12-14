# Submission validation

Local checks for a Phare challenge submission. The code here mirror what the submission portal
does, so anything accepted here will be accepted in the portal. Use this to check your files 
before using up your submissions (cooldown period is 12 hours).

## Usage

From Python:

```python
from validation import validate_regression_submission, validate_classification_submission

is_valid, errors = validate_regression_submission(
    "outputs/my_regression_submission.csv",
    expected_ids=set(test_df["Molecule_Name"]),  # optional
)
```

From the command line:

```bash
python -m validation.cli --regression outputs/my_regression_submission.csv
python -m validation.cli --classification outputs/my_classification_submission.parquet

# Check the molecule IDs against the blind test set as well
python -m validation.cli \
    --regression outputs/my_regression_submission.csv \
    --test-set hf://datasets/openadmet/pharebio-challenge-train-test/pharebio-challenge-TEST-BLINDED.csv
```

`expected_ids` / `--test-set` is optional. Without it, only the row count is checked;
with it, missing and unexpected molecules are reported by name.

## What gets checked

Both tracks:

- The file is a `.csv` or `.parquet`, and readable.
- It has exactly **2,789 rows**, one per blind test compound.
- `SMILES` and `Molecule_Name` are present and non-null, with no duplicated
  `Molecule_Name`.
- Every endpoint column for the track is present. **Column names are case-sensitive**
  and must match the training data exactly.
- No missing values in any prediction column.

Regression (`HLM_CLint`, `MDCK-MDR1_Papp`, `PPB_fu`, `RPTEC_Cytotoxicity`):

- Every value is numeric and finite (no `NaN`, `inf` or `-inf`).
- Values for the three log₁₀-scored endpoints (`HLM_CLint`, `MDCK-MDR1_Papp`,
  `PPB_fu`) are **above 0** 
- No column is constant or near-constant: each must have a coefficient of variation
  (std / |mean|) of at least `0.02`. A flat column can be used to game a relative
  error metric, so the portal will reject it.

Classification (`hERG_Tier`):

- Every value is one of the integer tiers `0`, `1` or `2`. Checked against the raw
  values rather than a coerced integer column, so `0.37` is rejected.
- Not every compound is predicted as the same class, which can't be scored.

## Note on physically implausible values

The checks above are the portal's, and passing them is not the same as being
sensible. `PPB_fu` is a *fraction* unbound, so a prediction above 1 is meaningless
even though it doesn't get rejected.

## Files

| File | Contents |
| :--- | :--- |
| `config.py` | The submission rules as constants: endpoints, dataset size, class labels, log₁₀ endpoints, the CV threshold. |
| `utils.py` | Shared file reading and identifier checks. |
| `regression_validation.py` | `validate_regression_submission` |
| `classification_validation.py` | `validate_classification_submission`, plus `tier_distribution` for a quick sanity check on the predicted class balance. |
| `cli.py` | The command-line entry point. |
