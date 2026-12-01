# Predicting Subsequent Equity Funding Using Machine Learning and SEC Form D Data

Can financial, structural and historical funding characteristics predict whether an issuer will report a new equity funding operation within the next 24 months?

This ESILV Year 4 project builds a filing-level classifier from the [SEC Form D quarterly datasets](https://www.sec.gov/data-research/sec-markets-data/form-d-data-sets). The outcome is a subsequent eligible SEC filing within 24 calendar months. The report evaluates regulatory filing prioritization.

[Final academic report](reports/final_report/Final_Report.pdf) · [LaTeX build and source inventory](reports/final_report/README.md) · [Final test analysis](reports/final_evaluation/final_evaluation_report.md) · [Final evaluation notebook](notebooks/10_final_test_evaluation.ipynb)

## Data and temporal evaluation

The constructed corpus has 121,302 filing anchors, 86,137 distinct issuers, 44 initial candidate features, four reference columns and one target. Fitting uses 2013–2017 (47,935 rows). Development validation uses 2020–2021 (22,811). Two calendar-year purges separate training, validation and the January–September 2024 test (7,006). Internal folds evaluate 2016 and 2017 with training and preprocessing limited to mature earlier observations. Decisions were frozen in December 2026 and the final test was evaluated retrospectively. Test scores were saved and hashed before joining individual test labels.

| Frozen model | Average precision | ROC-AUC | Brier |
|---|---:|---:|---:|
| Dummy Prior | 0.19212 | 0.50000 | 0.16013 |
| Logistic Full Standard | 0.51522 | 0.79137 | 0.12422 |
| XGBoost Full without filing year | 0.54208 | 0.81318 | 0.12327 |
| XGBoost L1 | 0.54212 | 0.81320 | 0.12339 |
| XGBoost Top-20 | 0.54267 | 0.81420 | 0.12332 |

The reserve contains 6,719 issuers and 1,346 positive filings (19.21%). L1 improves AP over logistic by 0.02691 (95% paired CIK-cluster interval 0.01313–0.04097). At its frozen main cutoff, L1 recall is 73.48% and precision 36.23%. The top 10% identifies 455 positive anchors in 701 reviewed filings (562 issuers), with lift 3.38. The comparative interval for L1 versus Top-20 includes zero.

Model probabilities can overstate outcomes. L1 averages 24.19% predicted against 19.21% observed and recall is lower without observable prior funding (51.06% versus 85.50%). The cohort measures eligible filings in a specific regulatory population and can include repeated issuers. Financial costs and live deployment were not observed.

## Project map

| Stage | Entry point | Consolidated evidence |
|---|---|---|
| Collect, merge and build the outcome | `prepare_sec_form_d.py`, `build_ml_dataset.py` | [EDA and data audit](reports/eda/eda_report.md) · [Leakage audit](reports/eda/data_leakage_report.md) |
| Prepare and encode | `exploratory_data_analysis.py`, `prepare_training_data.py`, `preprocessing.py` | [Preprocessing](reports/preprocessing/preprocessing_report.md) |
| Fit baseline and tree families | `baseline_models.py`, `advanced_models.py` | [Baselines](reports/baseline/baseline_report.md) · [Advanced models](reports/advanced_models/advanced_models_report.md) |
| Compare features and tune | `feature_selection.py`, `hyperparameter_tuning.py` | [Selection](reports/feature_selection/feature_selection_report.md) · [Tuning](reports/tuning/tuning_report.md) |
| Assess imbalance and calibration | `class_imbalance.py`, `calibration_threshold.py` | [Imbalance](reports/imbalance/imbalance_report.md) · [Calibration](reports/calibration/calibration_report.md) |
| Explain and evaluate the frozen models | `model_explainability.py`, `final_evaluation.py` | [SHAP](reports/explainability/explainability_report.md) · [Final test](reports/final_evaluation/final_evaluation_report.md) |

Configuration, including [frozen decisions](configs/frozen_decisions.json), lives in `configs/`. The [notebooks](notebooks/) follow the development stages in order. The unit tests live in `tests/`.

## Installation and reproduction

Use Python 3.12 and run commands from the repository root. The dependency list pins the versions used for the archived experiments.

```powershell
python -m venv .venv
.venv/Scripts/python -m pip install -r requirements.txt
```

**Read the published results from a clone.** The aggregate tables and figures are tracked. They and the report sources can be inspected without downloading SEC data or retraining. The [report build instructions](reports/final_report/README.md) list the LaTeX commands.

**Replay the archived evaluation.** Restore the original ignored `sec_form_d/` and `artifacts/` trees, including the input manifests, preprocessing metadata, fitted model bundles, `artifacts/final_evaluation/evaluation_lock.json` and the locked score file. Keep their original relative paths and use matching code and a compatible software environment. The lock checks source, model and evaluation-code hashes before reading outcomes.

```powershell
python final_evaluation.py evaluate
python -m unittest discover -s tests -q
```

Use the interpreter in which the dependencies were installed. Some tests require the local dataset and fitted artifacts. The archived replay previously reproduced all 41 public evaluation outputs. The report build does not rerun it.

**Reconstruct upstream artifacts when the originals are unavailable.** This is a separate workflow that fits models and executes development searches. Use the original SEC ZIP snapshot under `sec_form_d/raw/` if available. The following commands document the stage order. Review each stage's configuration before creating a reconstruction.

```powershell
python prepare_sec_form_d.py --local-only --first 2010q1 --last 2026q3
python build_ml_dataset.py
python exploratory_data_analysis.py
python prepare_training_data.py
python baseline_models.py
python advanced_models.py
python feature_selection.py
python hyperparameter_tuning.py
python class_imbalance.py
python calibration_threshold.py
python model_explainability.py
```

For acquisition from the SEC, the collector accepts `--email` with a real contact address instead of `--local-only`. Live archives can differ from the original snapshot. Artifact digests also depend on serialization and pipeline inputs. Reconstruction may therefore fail the original frozen hash checks. The archived `prepare` evaluation phase requires its recorded pre-evaluation reference commit `ebba5b5` and the corresponding evaluation code and assets. At the final evaluation commit `a90959a`, replay the existing lock with `evaluate`. A full clean-environment replay from a fresh clone was not run during report preparation.

Raw archives, large datasets, fitted models, local studies, individual identifiers, predictions and the evaluation lock are excluded from Git. Public results are aggregated.
