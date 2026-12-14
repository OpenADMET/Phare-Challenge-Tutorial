"""Shared helpers for validating a Phare challenge submission file."""

from __future__ import annotations

from pathlib import Path
from typing import Iterable

import pandas as pd

from .config import ACTIVITY_DATASET_SIZE, IDENTIFIER_COLUMNS, VALID_SUFFIXES


def as_str_set(values: Iterable) -> set[str]:
    """Return ``values`` as a set of strings.

    Args:
        values (Iterable): Values to normalise, e.g. a ``Molecule_Name`` column.

    Returns:
        set[str]: The values as strings.

    """
    return {str(v) for v in values}


def read_submission(
    submission_file: Path | str,
) -> tuple[pd.DataFrame | None, list[str]]:
    """Read a submission file, applying the portal's format and row-count checks.

    Accepts the same formats as the submission portal (``.csv`` or ``.parquet``)
    and checks the row count before any per-column check, so a file of the wrong
    shape fails with one clear message.

    Args:
        submission_file (Path | str): Path to the submission file.

    Returns:
        tuple[pd.DataFrame | None, list[str]]: The parsed predictions and an empty
            error list on success, or ``None`` and the errors found.

    """
    path = Path(submission_file)
    if not path.exists():
        return None, [f"File does not exist: {path}"]

    suffix = path.suffix.lower()
    if suffix not in VALID_SUFFIXES:
        return None, [
            f"Submissions must be a {' or '.join(VALID_SUFFIXES)} file, got '{suffix}'."
        ]

    try:
        predictions = (
            pd.read_parquet(path) if suffix == ".parquet" else pd.read_csv(path)
        )
    except Exception as exc:
        return None, [f"Error reading {suffix} file: {exc}"]

    if predictions.empty:
        return None, ["Submission is empty."]

    if len(predictions) != ACTIVITY_DATASET_SIZE:
        return None, [
            f"Submission contains {len(predictions):,} rows, "
            f"expected {ACTIVITY_DATASET_SIZE:,}."
        ]

    return predictions, []


def check_identifiers(
    predictions: pd.DataFrame,
    expected_ids: set[str] | None = None,
) -> list[str]:
    """Check a submission's identifier columns.

    Args:
        predictions (pd.DataFrame): The parsed submission.
        expected_ids (set[str] | None): Expected ``Molecule_Name`` values, e.g.
            those of the blind test set. When given, the submission is checked for
            missing and unexpected molecules.

    Returns:
        list[str]: Validation errors (empty if the identifiers are fine).

    """
    errors: list[str] = []

    missing_columns = [c for c in IDENTIFIER_COLUMNS if c not in predictions.columns]
    if missing_columns:
        return [f"Missing required identifier column(s): {missing_columns}"]

    null_id_rows = int(predictions[list(IDENTIFIER_COLUMNS)].isna().any(axis=1).sum())
    if null_id_rows:
        errors.append(f"Found {null_id_rows} row(s) with missing identifier values.")

    duplicate_ids = int(predictions["Molecule_Name"].duplicated().sum())
    if duplicate_ids:
        errors.append(f"Found {duplicate_ids} duplicated 'Molecule_Name' value(s).")

    if expected_ids is not None:
        submitted = as_str_set(predictions["Molecule_Name"])
        expected = as_str_set(expected_ids)
        missing = sorted(expected - submitted)
        extra = sorted(submitted - expected)
        if missing:
            errors.append(
                f"Missing {len(missing)} expected molecule(s): {missing[:20]}"
            )
        if extra:
            errors.append(f"Found {len(extra)} unexpected molecule(s): {extra[:20]}")

    return errors


def check_required_columns(
    predictions: pd.DataFrame, required_value_columns: Iterable[str]
) -> list[str]:
    """Check that every prediction column the track needs is present.

    Args:
        predictions (pd.DataFrame): The parsed submission.
        required_value_columns (Iterable[str]): The track's endpoint columns.

    Returns:
        list[str]: A single error if any column is missing, else empty.

    """
    missing = [c for c in required_value_columns if c not in predictions.columns]
    if missing:
        return [
            f"Missing required prediction column(s): {missing}. "
            "Column names are case-sensitive and must match the training data."
        ]
    return []
