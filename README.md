## Quick Start

The published CSV and two fitted XGBoost bundles are sufficient for offline inference and candidate-only evaluation. The tracked frozen manifest pins the SHA-256 of all three binary files. The bundles include fitted cleaning, preprocessing, category encoding, source selection, classifier and thresholds. Both use original probabilities, so neither the standalone calibrators nor out-of-fold models are required.

```powershell
git clone https://github.com/nicolfr7/ProjetML.git
cd ProjetML
python -m venv .venv
.venv/Scripts/python -m pip install -r requirements.txt
.venv/Scripts/python -X utf8 quick_start.py
.venv/Scripts/python -X utf8 quick_start.py --evaluate
.venv/Scripts/python -X utf8 reports/presentation/rejouer_demo.py
.venv/Scripts/python -m unittest discover -s tests -p test_quick_start.py -v
```

On macOS or Linux, use `.venv/bin/python` instead. The clean verification uses 64-bit Windows and Python 3.12.10. The full requirements file pins the inference stack (NumPy 2.5.4, pandas 3.0.6, SciPy 1.18.1, scikit-learn 1.9.1, joblib 1.6.0, XGBoost 3.4.1 and Matplotlib 3.11.2) and the notebook and experimental tooling. Install dependencies before going offline. Load serialized joblib models only from a trusted checkout. SHA-256 checks rely on the trusted tracked manifest.

### Level 1 — Published models and predictions

`quick_start.py` checks the dataset and model digests before deserialization, validates metadata and partition counts, then scores a fixed-seed validation sample and applies each frozen F1 threshold. It verifies published inputs only. The original archival integrity checker still requires the separate private inputs it pins.

Use `--evaluate` to compare AP, ROC-AUC, Brier, F1, precision, recall and confusion counts on the original 7,006-row January–September 2024 holdout against `reports/final_evaluation/tables/model_comparison.csv`. This path performs inference and aggregate evaluation for the two released candidates. Baselines, bootstrap draws, full-period SHAP and the original evaluation lock remain part of the full archival workflow.

To use the fitted models programmatically:

```python
from quick_start import load_release, predictors, validation_sample

frame, models = load_release()
pipeline, threshold = models["l1_selected"]
score = pipeline.predict_proba(predictors(validation_sample(frame, size=1)))[0, 1]
decision = int(score >= threshold)
```

The portable presentation demo uses a different deterministic validation filing (L1 probability 0.553648, positive). The original probability 0.373381 can be replayed with `--archived` and the private aligned data and SHAP cache. Those files include row-level references and are excluded from publication.

### Level 2 — Experimental workflow and full archived evaluation

The complete discovery command is `python -m unittest discover -s tests -v` (55 existing tests and 3 release tests). In the clean publication snapshot, 42 tests passed. Four historical tests and five historical class setups errored because the private preprocessing and archive artifacts were absent. The tests that exercise the original hash chain and preprocessed split metadata require ignored local artifacts. The standalone release tests above require only the published files. The original experiments are documented in the stage reports and notebooks. To rerun them, the existing preprocessing entry point requires the merged SEC data and archive manifest for its reconstruction audit, along with the pinned dataset. Obtain matching files from the original archive or regenerate them at Level 3.

The original full evaluation command `python final_evaluation.py evaluate` requires the original ignored preprocessing outputs, raw-data provenance assets, intermediate checkpoints and manifests, baseline bundles, validation scores and locked final scores plus `artifacts/final_evaluation/evaluation_lock.json`. Restore the original tree and compatible versions, since a refit or a reserialization may produce different hashes. Use `quick_start.py --evaluate` for the published candidate-only path.

### Level 3 — Rebuild from SEC archives

To reconstruct inputs, place the 67 quarterly ZIPs from 2010 Q1 through 2026 Q3 in `sec_form_d/raw/`, then run the following. Preserve any original frozen assets separately when undertaking reconstruction.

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

For acquisition from the SEC, the collector accepts `--email` with a real contact address instead of `--local-only`. Live archives may differ from the original snapshot. Reconstruction is a separate workflow and may fail original frozen hash checks.

### Data provenance and redistribution

The [SEC Form D datasets](https://www.sec.gov/data-research/sec-markets-data/form-d-data-sets) are derived from public filings. The [SEC reuse FAQ](https://www.sec.gov/about/webmaster-frequently-asked-questions) permits reuse of EDGAR public filing content. This project publishes a derived research extract. It retains public accession, issuer CIK, offering file number and filing date for provenance and temporal grouping. It omits person or issuer name fields, street addresses, email and phone fields, raw notices and individual model prediction files. Public identifiers can still link back to EDGAR filings. The SEC notes that compiled data can contain inaccuracies and does not replace the original filings.
