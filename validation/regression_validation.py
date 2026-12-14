"""Validate a regression-track submission for the Phare Bio ADMET challenge."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .config import (
    LOG10_ENDPOINTS,
    MIN_PREDICTION_CV,
    REGRESSION_ENDPOINTS,
)
from .utils import check_identifiers, check_required_columns, read_submission


def validate_regression_submission(
    regression_predictions_file: Path | str,
    expected_ids: set[str] | None = None,
    required_value_columns: tuple[str, ...] = REGRESSION_ENDPOINTS,
) -> tuple[bool, list[str]]:
    """Validate a regression submission file against the challenge's rules.

    Applies the same checks as the submission portal: the file must be a ``.csv``
    or ``.parquet`` with exactly one row per blind test compound, carry the
    identifier and endpoint columns under their exact names, and hold a finite
    prediction for every compound. Predictions for the log10-scored endpoints
    (``HLM_CLint``, ``MDCK-MDR1_Papp``, ``PPB_fu``) must be above 0, and no
    endpoint column may be constant or near-constant.

    Args:
        regression_predictions_file (Path | str): Path to the submission file.
        expected_ids (set[str] | None): Expected ``Molecule_Name`` values, e.g.
            those of the blind test set. When given, the submission is checked for
            missing and unexpected molecules.
        required_value_columns (tuple[str, ...]): The endpoint columns that must be
            present. Defaults to the four regression endpoints.

    Returns:
        tuple[bool, list[str]]: Whether the submission is valid, and the validation
            error messages (empty if valid).

    """
    predictions, errors = read_submission(regression_predictions_file)
    if predictions is None:
        return False, errors

    errors += check_required_columns(predictions, required_value_columns)
    if errors:
        return False, errors

    errors += check_identifiers(predictions, expected_ids=expected_ids)

    for col in required_value_columns:
        values = pd.to_numeric(predictions[col], errors="coerce")

        n_missing = int(values.isna().sum())
        if n_missing:
            errors.append(
                f"Column '{col}' contains {n_missing} non-numeric or missing "
                "value(s). Every compound needs a prediction."
            )
            continue

        numeric = values.to_numpy(dtype=float)
        n_non_finite = int((~np.isfinite(numeric)).sum())
        if n_non_finite:
            errors.append(
                f"Column '{col}' contains {n_non_finite} non-finite value(s) "
                "(inf or -inf)."
            )
            continue

        if col in LOG10_ENDPOINTS:
            n_non_positive = int((numeric <= 0).sum())
            if n_non_positive:
                errors.append(
                    f"Column '{col}' contains {n_non_positive} value(s) that are 0 "
                    "or negative. It is scored on a log10 scale, so submit linear "
                    "values above 0."
                )
                continue

        # A constant or near-constant column can game a relative error metric, so
        # the portal rejects one. |mean| of 0 gives an infinite CV, which passes:
        # only a linear endpoint can average 0, and the nunique check below already
        # catches a truly constant column.
        if len(np.unique(numeric)) <= 1 or numeric.std(ddof=1) < MIN_PREDICTION_CV * abs(
            numeric.mean()
        ):
            errors.append(
                f"Column '{col}' predictions are constant or near-constant "
                f"(coefficient of variation below {MIN_PREDICTION_CV}). "
                "Please submit real model outputs."
            )

    return len(errors) == 0, errors
