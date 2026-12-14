"""Validate a classification-track submission for the Phare Bio ADMET challenge."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from .config import CLASSIFICATION_ENDPOINTS, CLASSIFICATION_LABELS
from .utils import check_identifiers, check_required_columns, read_submission


def validate_classification_submission(
    classification_predictions_file: Path | str,
    expected_ids: set[str] | None = None,
    required_value_columns: tuple[str, ...] = CLASSIFICATION_ENDPOINTS,
) -> tuple[bool, list[str]]:
    """Validate a classification submission file against the challenge's rules.

    Applies the same checks as the submission portal: the file must be a ``.csv``
    or ``.parquet`` with exactly one row per blind test compound, carry the
    identifier and endpoint columns under their exact names, and hold one of the
    integer hERG tiers (0, 1 or 2) for every compound. A column predicting a
    single class for every compound can't be scored, so it is rejected.

    Note that a tier is an integer class label, not a probability: ``0.37`` is not
    a valid value, even though it would round to a valid one.

    Args:
        classification_predictions_file (Path | str): Path to the submission file.
        expected_ids (set[str] | None): Expected ``Molecule_Name`` values, e.g.
            those of the blind test set. When given, the submission is checked for
            missing and unexpected molecules.
        required_value_columns (tuple[str, ...]): The endpoint columns that must be
            present. Defaults to ``("hERG_Tier",)``.

    Returns:
        tuple[bool, list[str]]: Whether the submission is valid, and the validation
            error messages (empty if valid).

    """
    predictions, errors = read_submission(classification_predictions_file)
    if predictions is None:
        return False, errors

    errors += check_required_columns(predictions, required_value_columns)
    if errors:
        return False, errors

    errors += check_identifiers(predictions, expected_ids=expected_ids)

    valid_labels = ", ".join(str(label) for label in CLASSIFICATION_LABELS)
    for col in required_value_columns:
        raw = predictions[col]

        n_missing = int(raw.isna().sum())
        if n_missing:
            errors.append(
                f"Column '{col}' contains {n_missing} missing value(s). "
                "Every compound needs a predicted tier."
            )
            continue

        # Checked against the raw values rather than a coerced integer column:
        # coercing first would silently turn 0.37 into 0, which the portal rejects.
        invalid = ~raw.isin(list(CLASSIFICATION_LABELS))
        n_invalid = int(invalid.sum())
        if n_invalid:
            examples = sorted(set(raw[invalid].astype(str)))[:5]
            errors.append(
                f"Column '{col}' contains {n_invalid} value(s) that are not one of "
                f"the class labels ({valid_labels}). Submit the integer tier, not a "
                f"probability or a class name. Examples: {examples}"
            )
            continue

        if raw.nunique(dropna=True) <= 1:
            only = raw.iloc[0]
            errors.append(
                f"Column '{col}' predicts a single class ({only}) for every "
                "compound, and a constant prediction can't be scored."
            )

    return len(errors) == 0, errors


def tier_distribution(
    predictions: pd.DataFrame, endpoint: str = CLASSIFICATION_ENDPOINTS[0]
) -> pd.DataFrame:
    """Summarise how many compounds fall in each predicted hERG tier.

    A quick sanity check before submitting: the training data is roughly 67% tier
    0, 17% tier 1 and 16% tier 2, so a wildly different split is worth a look.

    Args:
        predictions (pd.DataFrame): Predictions with the endpoint column.
        endpoint (str): The classification column to summarise.

    Returns:
        pd.DataFrame: One row per tier, with the count and percentage.

    """
    counts = predictions[endpoint].value_counts().sort_index()
    return pd.DataFrame(
        {
            "Tier": counts.index,
            "n_compounds": counts.to_numpy(),
            "pct": (100 * counts / counts.sum()).round(1).to_numpy(),
        }
    ).reset_index(drop=True)
