"""Scoring configuration for the OpenADMET x Phare Bio ADMET blind challenge.

Ported from the challenge backend, so scores computed with this package match what
you see on the leaderboard (given the same compounds and the same ground truth).

The only difference is ``BOOTSTRAP_SAMPLES``: the backend uses 10,000
resamples, which is slow for an interactive notebook, so this defaults to 1,000.
"""

from functools import partial

from scipy.stats import kendalltau, spearmanr
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    matthews_corrcoef,
    mean_absolute_error,
    precision_score,
    r2_score,
    recall_score,
)

from .custom_scoring_functions import rae, rae_soft_threshold_absolute_error

# ------------------------------------- Datasets -------------------------------------

IDENTIFIER_COLUMNS = ["SMILES", "Molecule_Name"]
# Rows in the blind test set.
ACTIVITY_DATASET_SIZE = 2789

# Regression endpoints, held in the linear units the training data uses.
#   HLM_CLint           µL/min/mg            scored on log10
#   MDCK-MDR1_Papp      10^-6 cm/s           scored on log10
#   PPB_fu              fraction unbound     scored on log10
#   RPTEC_Cytotoxicity  % cell death         scored as is
REGRESSION_ENDPOINTS = [
    "HLM_CLint",
    "MDCK-MDR1_Papp",
    "PPB_fu",
    "RPTEC_Cytotoxicity",
]
# Endpoints scored on log10
LOG10_ENDPOINTS = ("HLM_CLint", "MDCK-MDR1_Papp", "PPB_fu")

# Classification endpoints. hERG inhibition at 10 µM in three tiers:
# 0 = low risk (< 30%), 1 = moderate (30-70%), 2 = high risk (>= 70%).
CLASSIFICATION_ENDPOINTS = ["hERG_Tier"]
CLASSIFICATION_LABELS = [0, 1, 2]

# Columns holding each regression endpoint's credible interval in the ground truth.
REGRESSION_CREDIBLE_INTERVALS_UPPER_SUFFIX = "_conf_high"
REGRESSION_CREDIBLE_INTERVALS_LOWER_SUFFIX = "_conf_low"

# -------------------------------------- Scoring -------------------------------------

# Classification is multiclass (three hERG tiers), so precision, recall and F1 are
# macro-averaged over the classes; MCC is multiclass already. zero_division=0 scores
# a resample with no positive predictions as 0 instead of warning.
REGRESSION_METRICS = [
    ("RAE", rae),
    ("MAE", mean_absolute_error),
    ("R2", r2_score),
    ("Spearman_R", spearmanr),
    ("Kendall_Tau", kendalltau),
]
CLASSIFICATION_METRICS = [
    ("MCC", matthews_corrcoef),
    ("Accuracy", accuracy_score),
    ("Precision", partial(precision_score, average="macro", zero_division=0)),
    ("Recall", partial(recall_score, average="macro", zero_division=0)),
    ("F1", partial(f1_score, average="macro", zero_division=0)),
]
# Registered but unused here: ST-RAE needs per-compound credible-interval
ST_RAE = ("ST-RAE", rae_soft_threshold_absolute_error)

# Each track's primary metric, and which direction is better.
SORT_REGRESSION_LEADERBOARD_BY = "RAE"
REGRESSION_HIGHER_IS_BETTER = False
SORT_CLASSIFICATION_LEADERBOARD_BY = "MCC"
CLASSIFICATION_HIGHER_IS_BETTER = True

# Value used when a metric is undefined for a bootstrap sample. Rank correlations
# are NaN when predictions (or truth) have zero variance, e.g. a constant predictor:
# score that as no correlation rather than failing. Any other metric returning a
# non-finite value is a bug, so bootstrap_metrics raises.
METRIC_NAN_FALLBACK: dict[str, float] = {
    "Spearman_R": 0.0,
    "Kendall_Tau": 0.0,
}

# The macro-averaged pseudo-endpoint, scored alongside the real endpoints in every
# bootstrap sample. The regression track's overall leaderboard ranks on it (MA-RAE);
# the single-endpoint classification track has none.
MACRO_ENDPOINT_LABEL = "MA"

# Bootstrap resamples per submission. The backend uses 10,000 (see the module
# docstring); 1,000 keeps a notebook responsive.
BOOTSTRAP_SAMPLES = 1000
