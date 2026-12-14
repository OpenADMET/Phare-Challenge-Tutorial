# Phare-Challenge-Tutorial
[![Logo](https://img.shields.io/badge/OSMF-OpenADMET-%23002f4a)](https://openadmet.org/)

This repo provides starter notebooks, local scoring code and submission validation for the [**OpenADMET x Phare Bio ADMET Blind Challenge**](https://huggingface.co/spaces/openadmet/phare-challenge): a community benchmark for predicting five tier-one ADMET endpoints for compounds in **antibiotic-relevant chemical space**.

Antibiotic resistance caused an estimated 1.14M deaths in 2021, and is projected to contribute to 39.1M cumulative deaths by 2050. The pipeline is thin: the economics of antibiotic development are poor, and the pharmaceutical industry has largely exited the field.

ADMET liabilities make that worse, and they are intrinsically hard here: compounds that accumulate in Gram-negative bacteria tend to be polar and charged, which runs directly against permeability and favourable pharmacokinetics. Most antibiotic classes also violate heuristics like Lipinski's rule of five, so models trained on conventional drug chemistry generalise poorly to them. This challenge sets out to measure by how much.

The data come from [Phare Bio](https://www.pharebio.org/)'s profiling of roughly 10,000 compounds selected for predicted Gram-negative activity. Train and test are split by **Taylor–Butina scaffold cluster** within that same collection, so you are asked to generalise to chemical series you haven't seen.

For full challenge details and background, see the [challenge announcement](https://openadmet.ghost.io/expanding-the-admet-data-landscape-for-antibiotic-discovery/).

## ⚙️ Prerequisites & Setup

You'll need [conda](https://docs.conda.io/en/latest/) or [mamba](https://mamba.readthedocs.io/en/latest/) installed to set up the Python environment.

Create and activate the environment from [`environment.yaml`](./environment.yaml):

```bash
conda env create -f environment.yaml # or mamba env create -f environment.yaml
conda activate oadmet_phare_tutorial # or mamba activate oadmet_phare_tutorial
```

This installs Python along with RDKit, scikit-learn, LightGBM, JupyterLab, and the other dependencies needed to run the tutorial notebooks.

## 📦 Data

Training and test data are available on Hugging Face:
[`openadmet/pharebio-challenge-train-test`](https://huggingface.co/datasets/openadmet/pharebio-challenge-train-test)

| File | Contents |
| :--- | :--- |
| `pharebio-challenge-TRAIN.csv` | Training set. One row per compound, with measured values for the five endpoints. Measurements at or beyond an assay limit are left out, because a censored reading has no known numeric value. |
| `pharebio-challenge-TRAIN_raw.csv` | The same training data keeping every reported value, with a `<endpoint>_modifier` column per endpoint (`=` measured, `<` or `>` censored at an assay limit, blank where untested) plus `INCHIKEY`. Useful if you'd rather model censored values with a censored (Tobit-style) likelihood than discard them. |
| `pharebio-challenge-TEST-BLINDED.csv` | The 2,789 blind test compounds: `Molecule_Name` and `SMILES` only. |

Coverage is sparse, as each assay was run on a different subset of the collection. A compound with no measurement for an endpoint is excluded from that endpoint's evaluation, but you still have to submit a prediction for every row.

## 🧪 Challenge Tracks

The two tracks are scored independently and ranked on their own leaderboards. You can enter either or both; each is a separate file and a separate submission.

* **[Regression Track](./notebooks/regression_prediction.ipynb) — ADME & RPTEC:** Predict four continuous endpoints for all 2,789 blind test compounds.

  | Endpoint | What it is | Units | Scored on |
  | :--- | :--- | :--- | :--- |
  | `HLM_CLint` | Human liver microsomal intrinsic clearance, NADPH-supplemented | µL/min/mg | log₁₀ |
  | `MDCK-MDR1_Papp` | Apparent permeability, apical-to-basolateral only, with the P-gp inhibitor elacridar | 10⁻⁶ cm/s | log₁₀ |
  | `PPB_fu` | Fraction unbound in 10% human plasma | fraction unbound | log₁₀ |
  | `RPTEC_Cytotoxicity` | Renal proximal tubule epithelial cell death at 10 µM | % cell death | linear |

  - **Primary metric:** macro-averaged relative absolute error (**MA-RAE**), lower is better. RAE is the total absolute error of your predictions divided by that of a mean predictor, so an RAE below 1 beats predicting the mean. Being scale-free, it macro-averages across four endpoints with very different ranges without one dominating.
  - **Secondary metrics** (MAE, R², Spearman's ρ, Kendall's τ) are only reported on the intermediate and final leaderboards, bootstrapped over 10,000 resamples.
  - **Submit linear values**, under the same column names as the training data. Three of the four endpoints are *scored* on log₁₀, so predictions for those must be above 0. Fitting those endpoints on log₁₀ values is usually the better modelling choice (see the notebook).

* **[Classification Track](./notebooks/classification_prediction.ipynb) — hERG:** Predict `hERG_Tier`, mean hERG inhibition at 10 µM discretised into a three-tier traffic-light scheme.

  | Tier | Criterion | Potency class | Implied IC₅₀ (n_H = 1) |
  | :--- | :--- | :--- | :--- |
  | `0` | < 30% inhibition | low | > 23.3 µM |
  | `1` | 30–70% inhibition | medium | 4.3–23.3 µM |
  | `2` | ≥ 70% inhibition | high | ≤ 4.3 µM |

  - **Primary metric:** Matthews correlation coefficient (**MCC**), higher is better. Accuracy and macro-averaged precision, recall and F1 are only reported on the interim and final leaderboards.
  - **Submit the integer tier** (`0`, `1` or `2`) for every compound, not the probability.
  - This track's interim and final leaderboards rank on the **hidden half** of the test set only.

## What's in this repo

| Path | Contents |
| :--- | :--- |
| [`notebooks/`](./notebooks) | A baseline notebook per track: load and explore the data, train a per-endpoint LightGBM model, score a held-out split the way the leaderboard does, then build and validate a submission. |
| [`validation/`](./validation) | Local submission validation, mirroring the submission portal's own checks. Run it before uploading. |
| [`evaluation/`](./evaluation) | The challenge's scoring code, ported from the backend: RAE and the other metrics, bootstrapping and macro-averaging. Lets you reproduce leaderboard-style scores on your own held-out split. |

### Validating a submission

From a notebook:

```python
from validation import validate_regression_submission

is_valid, errors = validate_regression_submission(
    "outputs/my_regression_submission.csv",
    expected_ids=set(test_df["Molecule_Name"]),
)
```

Or from the command line:

```bash
python -m validation.cli --regression outputs/my_regression_submission.csv \
    --test-set hf://datasets/openadmet/pharebio-challenge-train-test/pharebio-challenge-TEST-BLINDED.csv
```

### Scoring locally

The blind test labels aren't public while the challenge is open, so the way to estimate your standing is to score a held-out split of the training data:

```python
from evaluation import score_submission

scores = score_submission(my_predictions, ground_truth, track="regression")
scores[["RAE_mean", "RAE_std"]]  # the "MA" row is what the leaderboard ranks on
```

Pass predictions in **linear** units, exactly as you'd submit them; the scorer applies the log₁₀ transform itself. It defaults to 1,000 bootstrap resamples rather than the backend's 10,000, to keep a notebook responsive.

## 📤 Submitting

Submissions are made on the **Submit** tab of the [challenge Space](https://huggingface.co/spaces/openadmet/phare-challenge), logged in with a personal Hugging Face account. A few rules worth knowing:

- **There is no API submission for this challenge**: every entry must be uploaded through the portal.
- Files are `.parquet` (preferred) or `.csv`, with exactly **2,789 rows** and case-sensitive column names.
- Submissions are **rate-limited to once every 12 hours** per track, per account, and only your latest valid submission counts. Make sure to validate locally first, as a rejected upload still costs you a submission.
- Entries need a **model report link** to appear on the final leaderboard.
- Please disclose any use of proprietary training data, and tick the open-source box if your code is public.

## 💬 Community

Join the [OpenADMET Discord](https://discord.gg/8RbRdzF8CG) for Q&A and discussion in the `#🦠-phare-challenge` channel. Automated submission receipts and error logs are posted in `#🦠-phare-challenge-submissions`.

## 📅 Key Dates

*All submission deadlines are 23:59 UTC.*

| Date | Action |
|:--- |:--- |
| **December 1, 2026** | Challenge announced |
| **December 15, 2026** | Training/Test sets released; submissions open 🚀 |
| **January 20, 2027** | Deadline for intermediate leaderboard submissions |
| **January 21, 2027** | Intermediate leaderboard released |
| **March 2, 2027** | Submissions close 🏁 |
| **From March 3, 2027** | Final leaderboard released, webinars, blog posts, and wrap-up |

Phare Bio will publish the full dataset openly after the challenge closes.

## Acknowledgements

The dataset was generated and curated by the team at Phare Bio, with compound selection guided by colleagues in the Collins Lab at MIT, and with support from ARPA-H under the TARGET project (award 1AY2AX000057-01). We thank them for making it available to the community as a blind challenge before public release — that can only happen once, since after data is public it ends up in everyone's training sets and can no longer serve as an unbiased test.

OpenADMET's work is supported by the Advanced Research Projects Agency for Health (ARPA-H) under AVOID-OME, and Award Number 1AY1AX000035. The contents are those of the authors and may not reflect the policies of the Department of Health and Human Services or the U.S. government.

## License

Licensed under the Apache License, Version 2.0 (see [`LICENSE`](LICENSE)).
