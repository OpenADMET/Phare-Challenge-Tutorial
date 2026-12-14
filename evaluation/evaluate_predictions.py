"""Score Phare challenge predictions exactly as the backend.

Ported from the challenge backend's activity scoring path. The pipeline is:

1. ``score_activity_predictions`` — merge predictions onto ground truth, drop the
   compounds with no measurement for an endpoint, log10-transform the three
   endpoints scored that way, and compute every metric on each bootstrap resample.
2. ``add_macro_endpoint`` — macro-average across a track's endpoints within each
   bootstrap sample, giving the "MA" pseudo-endpoint the regression leaderboard
   ranks on. A single-endpoint track (classification) gets none.
3. ``average_bootstrap_results_by_endpoint`` — mean and standard deviation of each
   metric over the resamples, which is the "mean ± std" shown on the leaderboard.
4. ``pivot_endpoint_results_wide`` — flatten that into the one wide row the backend
   stores per submission.

``score_submission`` runs all four for one track.
"""

import inspect
from typing import Callable

import numpy as np
import pandas as pd

from .config import (
    BOOTSTRAP_SAMPLES,
    CLASSIFICATION_ENDPOINTS,
    CLASSIFICATION_METRICS,
    LOG10_ENDPOINTS,
    MACRO_ENDPOINT_LABEL,
    METRIC_NAN_FALLBACK,
    REGRESSION_CREDIBLE_INTERVALS_LOWER_SUFFIX,
    REGRESSION_CREDIBLE_INTERVALS_UPPER_SUFFIX,
    REGRESSION_ENDPOINTS,
    REGRESSION_METRICS,
)
from .utils import bootstrap_sampling, log10_transform

# What each track is: its endpoints and the metrics they're scored with.
TRACK_ENDPOINTS: dict[str, list[str]] = {
    "regression": REGRESSION_ENDPOINTS,
    "classification": CLASSIFICATION_ENDPOINTS,
}
TRACK_METRICS: dict[str, list[tuple[str, Callable]]] = {
    "regression": REGRESSION_METRICS,
    "classification": CLASSIFICATION_METRICS,
}


def _metrics_for_endpoint(endpoint: str) -> list[tuple[str, Callable]]:
    """Return the metric list to use for a given activity endpoint.

    Classification endpoints are scored with ``CLASSIFICATION_METRICS``
    (MCC/Accuracy/Precision/Recall/F1); every other endpoint (regression) is scored
    with ``REGRESSION_METRICS`` (RAE/MAE/R2/Spearman_R/Kendall_Tau).

    Parameters
    ----------
    endpoint : str
        The endpoint name.

    Returns
    -------
    list[tuple[str, Callable]]
        The ``(name, func)`` metric pairs for that endpoint.

    """
    return (
        CLASSIFICATION_METRICS
        if endpoint in CLASSIFICATION_ENDPOINTS
        else REGRESSION_METRICS
    )


def _metric_needs_credible_interval_bounds(metric_func: Callable) -> bool:
    """True if ``metric_func`` accepts ``y_true_upper``/``y_true_lower`` keywords.

    Lets ``bootstrap_metrics`` dispatch credible-interval bounds only to metrics
    that use them (e.g. ``rae_soft_threshold_absolute_error``), while other metrics
    in the same list (MAE, R2, ...) keep their plain two-argument call.

    Parameters
    ----------
    metric_func : Callable
        The metric function to inspect.

    Returns
    -------
    bool
        Whether the function takes credible-interval bounds.

    """
    params = inspect.signature(metric_func).parameters
    return "y_true_upper" in params and "y_true_lower" in params


def bootstrap_metrics(
    y_pred: np.ndarray,
    y_true: np.ndarray,
    endpoint: str,
    n_bootstrap_samples: int = BOOTSTRAP_SAMPLES,
    metrics: list[tuple[str, Callable]] | None = None,
    y_true_upper: np.ndarray | None = None,
    y_true_lower: np.ndarray | None = None,
) -> pd.DataFrame:
    """Calculate every metric on each bootstrap resample of the compounds.

    Parameters
    ----------
    y_pred : np.ndarray
        The predicted values.
    y_true : np.ndarray
        The true values.
    endpoint : str
        The endpoint being scored, recorded in the "Endpoint" column.
    n_bootstrap_samples : int
        The number of bootstrap samples to generate.
    metrics : list[tuple[str, Callable]] | None
        The ``(name, func)`` metric list to compute for every bootstrap sample.
        Defaults to the metrics for ``endpoint``.
    y_true_upper : np.ndarray | None
        Per-compound upper credible-interval bound for ``y_true``. Only consumed by
        metrics whose signature accepts bounds (e.g. ST-RAE), ignored by the rest.
    y_true_lower : np.ndarray | None
        Per-compound lower credible-interval bound, counterpart to ``y_true_upper``.

    Returns
    -------
    pd.DataFrame
        One row per bootstrap sample, with "Sample", "Endpoint" and one column per
        metric.

    Raises
    ------
    RuntimeError
        If a metric cannot be calculated, or returns a non-finite value with no
        entry in ``METRIC_NAN_FALLBACK``, for any bootstrap sample — rather than
        silently scoring that sample as 0, which would misrepresent a real failure
        as a perfect score for an error metric like MAE or RAE. Metrics listed in
        ``METRIC_NAN_FALLBACK`` (Spearman_R/Kendall_Tau, undefined for a
        zero-variance resample) use that fallback instead of raising.

    """
    if metrics is None:
        metrics = _metrics_for_endpoint(endpoint)

    metrics_with_bounds_flag = [
        (name, func, _metric_needs_credible_interval_bounds(func))
        for name, func in metrics
    ]

    bootstrap_metrics_list = []
    for bootstrap_iteration, idx in enumerate(
        bootstrap_sampling(y_true.shape[0], n_bootstrap_samples)
    ):
        metric_values: dict[str, float | int | str] = {
            "Sample": bootstrap_iteration,
            "Endpoint": endpoint,
        }
        for metric_name, metric_func, needs_bounds in metrics_with_bounds_flag:
            try:
                if needs_bounds:
                    if y_true_upper is None or y_true_lower is None:
                        raise ValueError(
                            f"Metric '{metric_name}' requires credible-interval "
                            "bounds (y_true_upper/y_true_lower), but none were "
                            "provided to bootstrap_metrics."
                        )
                    metric_value = metric_func(
                        y_true[idx],
                        y_pred[idx],
                        y_true_upper=y_true_upper[idx],
                        y_true_lower=y_true_lower[idx],
                    )
                else:
                    metric_value = metric_func(y_true[idx], y_pred[idx])
                # scipy's correlation functions return a result object, not a float.
                if not isinstance(metric_value, (int, float)):
                    metric_value = metric_value.statistic
            except Exception as e:
                raise RuntimeError(
                    f"Error calculating metric '{metric_name}' for endpoint "
                    f"'{endpoint}' (bootstrap sample {bootstrap_iteration}): {e}"
                ) from e
            if not np.isfinite(metric_value):
                if metric_name not in METRIC_NAN_FALLBACK:
                    raise RuntimeError(
                        f"Metric '{metric_name}' for endpoint '{endpoint}' "
                        f"(bootstrap sample {bootstrap_iteration}) returned a "
                        f"non-finite value: {metric_value}"
                    )
                metric_value = METRIC_NAN_FALLBACK[metric_name]
            metric_values[metric_name] = metric_value
        bootstrap_metrics_list.append(metric_values)

    return pd.DataFrame(bootstrap_metrics_list)


def score_activity_predictions(
    predictions: pd.DataFrame,
    ground_truth: pd.DataFrame,
    endpoints: list[str],
    n_bootstrap_samples: int = BOOTSTRAP_SAMPLES,
) -> pd.DataFrame:
    """Score predictions on bootstrap samples of the compounds, per endpoint.

    Each endpoint uses its own track's metrics and only the compounds with a
    ground-truth value for it — coverage differs by assay, so most test compounds
    are not measured on every endpoint. A missing *prediction* for a compound that
    does have ground truth is an error, not an exclusion.

    The three log10-scored endpoints are transformed here: predictions and ground
    truth are both held in linear units, so both must be above 0.

    The macro "MA" pseudo-endpoint is added separately, by ``add_macro_endpoint``.

    Parameters
    ----------
    predictions : pd.DataFrame
        The predicted values, with a "Molecule_Name" column and one column per
        endpoint.
    ground_truth : pd.DataFrame
        The true values, in the same shape. Only its compounds are scored.
    endpoints : list[str]
        The endpoints to score, e.g. ``REGRESSION_ENDPOINTS``. Regression and
        classification are independent tracks, so a call scores one track's
        endpoints.
    n_bootstrap_samples : int
        The number of bootstrap resamples.

    Returns
    -------
    pd.DataFrame
        One row per (endpoint, bootstrap sample), with no macro pseudo-endpoint.

    Raises
    ------
    ValueError
        If a compound with a ground-truth value for an endpoint has no prediction
        for that endpoint.

    """
    merged_df = predictions.merge(
        ground_truth, on="Molecule_Name", suffixes=("_pred", "_true"), how="right"
    ).sort_values("Molecule_Name")

    all_endpoint_bootstrap_results_list = []
    for endpoint in endpoints:
        y_pred = merged_df[f"{endpoint}_pred"].to_numpy()
        y_true = merged_df[f"{endpoint}_true"].to_numpy()

        # Credible-interval bound columns aren't merge-suffixed: they only ever come
        # from ground_truth (predictions never carry them), so they keep their plain
        # names. This challenge's ground truth has none, so these stay None.
        upper_col = f"{endpoint}{REGRESSION_CREDIBLE_INTERVALS_UPPER_SUFFIX}"
        lower_col = f"{endpoint}{REGRESSION_CREDIBLE_INTERVALS_LOWER_SUFFIX}"
        y_true_upper = (
            merged_df[upper_col].to_numpy() if upper_col in merged_df.columns else None
        )
        y_true_lower = (
            merged_df[lower_col].to_numpy() if lower_col in merged_df.columns else None
        )

        # pd.isna (not np.isnan) so this works for a classification endpoint too:
        # its ground-truth column can end up object or bool dtype after the merge.
        has_ground_truth = ~pd.isna(y_true)
        if not has_ground_truth.all():
            y_pred = y_pred[has_ground_truth]
            y_true = y_true[has_ground_truth]
            if y_true_upper is not None:
                y_true_upper = y_true_upper[has_ground_truth]
            if y_true_lower is not None:
                y_true_lower = y_true_lower[has_ground_truth]

        if pd.isna(y_pred).any():
            raise ValueError(
                f"Missing prediction(s) for endpoint '{endpoint}': every compound "
                "with a ground-truth value must have a prediction."
            )

        if endpoint in CLASSIFICATION_ENDPOINTS:
            # Integer class labels. Safe only after the NaN rows have been dropped.
            y_true = y_true.astype(int)
            y_pred = y_pred.astype(int)
        elif endpoint in LOG10_ENDPOINTS:
            y_pred = log10_transform(y_pred, f"{endpoint} predictions")
            y_true = log10_transform(y_true, f"{endpoint} ground truth")
            if y_true_upper is not None:
                y_true_upper = log10_transform(y_true_upper, f"{endpoint} upper bound")
            if y_true_lower is not None:
                y_true_lower = log10_transform(y_true_lower, f"{endpoint} lower bound")

        all_endpoint_bootstrap_results_list.append(
            bootstrap_metrics(
                y_pred,
                y_true,
                endpoint,
                n_bootstrap_samples=n_bootstrap_samples,
                metrics=_metrics_for_endpoint(endpoint),
                y_true_upper=y_true_upper,
                y_true_lower=y_true_lower,
            )
        )

    return pd.concat(all_endpoint_bootstrap_results_list, ignore_index=True)


def compute_macro_bootstrap_results(
    all_endpoint_bootstrap_results: pd.DataFrame,
    metrics: list[tuple[str, Callable]],
) -> pd.DataFrame:
    """Compute per-bootstrap-sample macro-averaged metrics across all endpoints.

    For every bootstrap sample, every metric is macro-averaged across endpoints
    with a plain arithmetic mean — including the correlations. A Fisher
    z-transform suits repeated estimates of one correlation, not different
    endpoints, and near ±1 it would let one or two near-perfect endpoints dominate.

    Parameters
    ----------
    all_endpoint_bootstrap_results : pd.DataFrame
        Per-endpoint bootstrap metrics for a single track, with "Sample",
        "Endpoint" and one column per metric.
    metrics : list[tuple[str, Callable]]
        The metric list to macro-average; only the names are used.

    Returns
    -------
    pd.DataFrame
        One row per bootstrap sample, with "Sample", "Endpoint"
        (``MACRO_ENDPOINT_LABEL``) and each metric's macro-average.

    """
    grouped = all_endpoint_bootstrap_results.groupby("Sample")
    macro_results = pd.DataFrame(index=grouped.size().index)
    for metric_name, _ in metrics:
        macro_results[metric_name] = grouped[metric_name].mean()
    macro_results = macro_results.reset_index()
    macro_results["Endpoint"] = MACRO_ENDPOINT_LABEL
    return macro_results


def add_macro_endpoint(
    all_endpoint_bootstrap_results: pd.DataFrame,
    endpoints: list[str],
    metrics: list[tuple[str, Callable]],
) -> pd.DataFrame:
    """Narrow to one track's endpoints and metrics, and append its macro "MA" rows.

    The macro average is only added when the track has more than one endpoint, so
    the regression track gets an "MA" row set (what MA-RAE ranks on) and the
    single-endpoint classification track does not.

    Parameters
    ----------
    all_endpoint_bootstrap_results : pd.DataFrame
        Output of ``score_activity_predictions``.
    endpoints : list[str]
        The track's real endpoints to keep.
    metrics : list[tuple[str, Callable]]
        The track's own metric list; only these columns are kept.

    Returns
    -------
    pd.DataFrame
        The track's rows, narrowed to its own metric columns, plus a macro "MA" row
        set when there is more than one endpoint.

    """
    metric_names = [name for name, _ in metrics]
    track_results = all_endpoint_bootstrap_results[
        all_endpoint_bootstrap_results["Endpoint"].isin(endpoints)
    ][["Sample", "Endpoint", *metric_names]]

    if len(endpoints) > 1:
        macro_bootstrap_results = compute_macro_bootstrap_results(
            track_results, metrics=metrics
        )
        track_results = pd.concat(
            [track_results, macro_bootstrap_results], ignore_index=True
        )
    return track_results


def average_bootstrap_results_by_endpoint(
    all_endpoint_bootstrap_results: pd.DataFrame,
) -> pd.DataFrame:
    """Average each endpoint's metrics over the bootstrap samples.

    The mean and standard deviation returned here are the "mean ± std" the
    leaderboard shows, and it sorts on the mean.

    Parameters
    ----------
    all_endpoint_bootstrap_results : pd.DataFrame
        The bootstrapped results for each endpoint.

    Returns
    -------
    pd.DataFrame
        Indexed by endpoint, with a ``{metric}_mean`` and ``{metric}_std`` column
        per metric.

    """
    agg_df = (
        all_endpoint_bootstrap_results.set_index("Sample")
        .groupby("Endpoint")
        .agg(["mean", "std"])
    )
    agg_df.columns = ["_".join(col).strip() for col in agg_df.columns.values]
    return agg_df


def pivot_endpoint_results_wide(by_endpoint_results: pd.DataFrame) -> pd.DataFrame:
    """Pivot per-endpoint mean/std results into one wide row.

    This is the shape the backend stores per submission, with every column prefixed
    by its endpoint (e.g. ``"MA_RAE_mean"``, ``"PPB_fu_MAE_std"``).

    Parameters
    ----------
    by_endpoint_results : pd.DataFrame
        Per-endpoint mean/std results, indexed by endpoint name (including
        ``MACRO_ENDPOINT_LABEL``).

    Returns
    -------
    pd.DataFrame
        A single-row DataFrame with one column per endpoint/metric/statistic.

    """
    wide_row: dict[str, float] = {}
    for endpoint, row in by_endpoint_results.iterrows():
        for column, value in row.items():
            wide_row[f"{endpoint}_{column}"] = value
    return pd.DataFrame([wide_row])


def score_submission(
    predictions: pd.DataFrame,
    ground_truth: pd.DataFrame,
    track: str = "regression",
    n_bootstrap_samples: int = BOOTSTRAP_SAMPLES,
) -> pd.DataFrame:
    """Score one track's predictions end to end, as the leaderboard would.

    Runs the whole pipeline: bootstrap each endpoint's metrics, macro-average
    across the track's endpoints, then average over the resamples.

    Use it on a held-out split of the *training* data to estimate where you'd land:
    the blind test labels aren't public while the challenge is open.

    Parameters
    ----------
    predictions : pd.DataFrame
        Predictions, with "Molecule_Name" and one column per endpoint of the track.
    ground_truth : pd.DataFrame
        True values, in the same shape. Only its compounds are scored, and a
        missing value excludes that compound from that endpoint.
    track : str
        "regression" or "classification".
    n_bootstrap_samples : int
        The number of bootstrap resamples.

    Returns
    -------
    pd.DataFrame
        Indexed by endpoint (plus "MA" for the regression track), with a
        ``{metric}_mean`` and ``{metric}_std`` column per metric. The regression
        track's leaderboard rank comes from the "MA" row's ``RAE_mean`` (lower is
        better); the classification track's from ``hERG_Tier``'s ``MCC_mean``
        (higher is better).

    Raises
    ------
    ValueError
        If ``track`` is not a known track name.

    """
    if track not in TRACK_ENDPOINTS:
        raise ValueError(
            f"Unknown track {track!r}; expected one of {sorted(TRACK_ENDPOINTS)}"
        )

    endpoints = TRACK_ENDPOINTS[track]
    metrics = TRACK_METRICS[track]

    bootstrap_results = score_activity_predictions(
        predictions, ground_truth, endpoints, n_bootstrap_samples=n_bootstrap_samples
    )
    with_macro = add_macro_endpoint(bootstrap_results, endpoints, metrics)
    return average_bootstrap_results_by_endpoint(with_macro)
