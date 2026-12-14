"""Utility functions for scoring Phare challenge predictions locally."""

from functools import lru_cache

import numpy as np

from .config import BOOTSTRAP_SAMPLES

BOOTSTRAP_SEED = 0


def log10_transform(y: np.ndarray, name: str) -> np.ndarray:
    """Take log10 of values that must all be positive.

    For scoring an endpoint on a log scale. Non-positive values have no log, and
    clipping them would quietly score a prediction as something it isn't, so they
    raise instead: validation rejects them from submissions, and the ground truth
    must not contain them.

    Parameters
    ----------
    y : np.ndarray
        The values to transform.
    name : str
        What the values are (e.g. "PPB_fu predictions"), for the error message.

    Returns
    -------
    np.ndarray
        ``log10(y)``, as floats.

    Raises
    ------
    ValueError
        If any value is zero, negative or NaN.

    """
    y = np.asarray(y, dtype=float)
    bad = ~(y > 0)
    if bad.any():
        raise ValueError(
            f"{name}: {int(bad.sum())} value(s) are not > 0 and can't be log10-scored"
        )
    return np.log10(y)


@lru_cache(maxsize=8)
def bootstrap_sampling(
    original_dataset_size: int, n_bootstrap_repeats: int = BOOTSTRAP_SAMPLES
) -> np.ndarray:
    """Generate bootstrap sample indices for a dataset of a given size.

    The random seed is fixed so all submissions are evaluated on the same bootstrap
    samples. Best practices for bootstrap sampling involve sampling the same number
    of samples as the original dataset, with replacement, at least 1000 times.

    Because the result is cached on ``(original_dataset_size, n_bootstrap_repeats)``,
    every endpoint with the same number of scorable compounds reuses the same
    resamples — which is what makes it valid to macro-average those endpoints
    sample by sample.

    Parameters
    ----------
    original_dataset_size : int
        The size of the original dataset.
    n_bootstrap_repeats : int
        The number of bootstrap samples to generate. Defaults to
        ``config.BOOTSTRAP_SAMPLES``.

    Returns
    -------
    np.ndarray
        An array of bootstrap sample indices.

    """
    rng = np.random.default_rng(seed=BOOTSTRAP_SEED)
    return rng.choice(
        original_dataset_size,
        size=(n_bootstrap_repeats, original_dataset_size),
        replace=True,
    )
