"""Submission rules for the OpenADMET x Phare Bio ADMET blind challenge.

Ported from the challenge backend and Hugging Face Space, so a file that passes
the checks here passes the submission portal's own checks too.
"""

# Identifier columns every submission carries, in both tracks.
IDENTIFIER_COLUMNS = ("SMILES", "Molecule_Name")

# Rows a submission must have: one per blind test compound.
ACTIVITY_DATASET_SIZE = 2789

# Regression track. Submitted in the linear units the training data uses.
REGRESSION_ENDPOINTS = (
    "HLM_CLint",
    "MDCK-MDR1_Papp",
    "PPB_fu",
    "RPTEC_Cytotoxicity",
)
# Endpoints scored on log10. Predictions for these must be > 0: the backend takes
# log10 of your values, and a value of 0 or less has no log.
LOG10_ENDPOINTS = (
    "HLM_CLint",
    "MDCK-MDR1_Papp",
    "PPB_fu",
)

# Classification track: hERG inhibition at 10 uM in three tiers.
CLASSIFICATION_ENDPOINTS = ("hERG_Tier",)
# 0 = low risk (< 30% inhibition), 1 = moderate (30-70%), 2 = high risk (>= 70%).
CLASSIFICATION_LABELS = (0, 1, 2)

# Minimum coefficient of variation (std / |mean|) of each regression prediction
# column. A constant (or near-constant) column can be used to game a relative error
# metric, so the portal rejects one; see MIN_PREDICTION_CV in the Space's config.
MIN_PREDICTION_CV = 0.02

# File formats the portal accepts.
VALID_SUFFIXES = (".csv", ".parquet")
