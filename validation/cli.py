"""Command-line entry point for validating a Phare challenge submission.

Examples
--------
Validate a regression submission against the row count and column rules::

    python -m validation.cli --regression outputs/my_regression_submission.csv

Also check the molecule IDs against the blind test set::

    python -m validation.cli \\
        --classification outputs/my_classification_submission.csv \\
        --test-set hf://datasets/openadmet/pharebio-challenge-train-test/pharebio-challenge-TEST-BLINDED.csv

"""

from __future__ import annotations

import sys
from pathlib import Path

import click
import pandas as pd

from .classification_validation import validate_classification_submission
from .regression_validation import validate_regression_submission

TEST_SET_DEFAULT = (
    "hf://datasets/openadmet/pharebio-challenge-train-test/"
    "pharebio-challenge-TEST-BLINDED.csv"
)


def _load_expected_ids(test_set: str | None) -> set[str] | None:
    """Read the blind test set's ``Molecule_Name`` values, if a path was given."""
    if not test_set:
        return None
    test_df = pd.read_csv(test_set)
    return {str(name) for name in test_df["Molecule_Name"]}


def _report(track: str, is_valid: bool, errors: list[str]) -> None:
    """Print one track's validation result."""
    if is_valid:
        click.echo(f"✅ {track} submission file is valid.")
        return
    click.echo(f"❌ {track} submission file is invalid:")
    for message in errors:
        click.echo(f" - {message}")


@click.command()
@click.option(
    "--regression",
    "regression_file",
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    default=None,
    help="Path to a regression submission (.csv or .parquet).",
)
@click.option(
    "--classification",
    "classification_file",
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    default=None,
    help="Path to a classification submission (.csv or .parquet).",
)
@click.option(
    "--test-set",
    default=None,
    help=(
        "Optional path or URL to the blind test set, to check the molecule IDs as "
        f"well as the row count. Use '{TEST_SET_DEFAULT}' to read it from Hugging "
        "Face."
    ),
)
def validate_submission(
    regression_file: Path | None,
    classification_file: Path | None,
    test_set: str | None,
) -> None:
    """Validate Phare challenge submission files before uploading them.

    Checks whichever of --regression and --classification you pass, and exits
    non-zero if any file is invalid.
    """
    if regression_file is None and classification_file is None:
        raise click.UsageError(
            "Pass --regression and/or --classification with a submission file."
        )

    try:
        expected_ids = _load_expected_ids(test_set)
    except Exception as exc:
        raise click.ClickException(f"Could not read the test set: {exc}") from exc

    all_valid = True

    if regression_file is not None:
        is_valid, errors = validate_regression_submission(
            regression_file, expected_ids=expected_ids
        )
        _report("Regression", is_valid, errors)
        all_valid &= is_valid

    if classification_file is not None:
        is_valid, errors = validate_classification_submission(
            classification_file, expected_ids=expected_ids
        )
        _report("Classification", is_valid, errors)
        all_valid &= is_valid

    if not all_valid:
        sys.exit(1)


if __name__ == "__main__":
    validate_submission()
