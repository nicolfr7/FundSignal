# Predicting Subsequent Equity Funding Using Machine Learning and SEC Form D Data

Ce projet analyse la capacité de caractéristiques observées lors d’un dépôt SEC Form D à anticiper une nouvelle déclaration de financement en capital dans les 24 mois.

## Reproduire l’EDA

Depuis la racine du projet, avec Python 3.12 et les fichiers SEC existants sous `sec_form_d/` :

```powershell
python -m pip install -r requirements.txt
python exploratory_data_analysis.py
```

Le script lit le CSV compressé, le résumé de construction, les déclarations fusionnées, le manifeste et les métadonnées des ZIP locaux. Il écrit dans `reports/eda/`. L’option `--output CHEMIN` permet une autre destination. Aucun téléchargement, aucune reconstruction du CSV et aucun entraînement ne sont lancés. Le notebook [01_exploratory_data_analysis.ipynb](notebooks/01_exploratory_data_analysis.ipynb) utilise le même point d’entrée. Ouvrez-le dans VS Code avec le noyau Python où les dépendances sont installées.

## Résultats

- [Rapport EDA](reports/eda/eda_report.md)
- [Audit des variables historiques et de la cible](reports/eda/data_leakage_report.md)
- [Dictionnaire des variables](reports/eda/tables/data_dictionary.csv)
- [Évaluation des 44 candidates](reports/eda/tables/feature_assessment.csv)
- [Séparation temporelle](reports/eda/tables/temporal_split.csv)

Les analyses supervisées utilisent le développement, soit le train et la validation après purge. Les totaux à l’échelle du corpus sont repris du résumé existant. Le test est réservé à l’évaluation du pipeline final. L’audit explique les limites de la provenance du CSV et les écarts observés lors de la reconstitution indépendante.


## Data Cleaning & Preprocessing

Rejouer la construction à partir des déclarations fusionnées et générer les six pipelines et matrices locales depuis la racine du projet :

```powershell
python -m pip install -r requirements.txt
python prepare_training_data.py
python -m unittest discover -s tests -v
```

Le [notebook de preprocessing](notebooks/02_data_preprocessing.ipynb) utilise le même point d’entrée. Pour exécuter une variante sans l’année de dépôt et conserver les résultats de référence :

```powershell
python prepare_training_data.py --exclude-filing-year --reports reports/preprocessing_without_year --artifacts artifacts/preprocessing_without_year
```

Les matrices CSR `{configuration}_{mode}_{split}.npz` s’ouvrent avec `scipy.sparse.load_npz`. Lire les labels train et validation dans `{split}_labels.csv` et les identifiants dans `{split}_metadata.csv`. Les fichiers partagent l’ordre des lignes. Le test contient les entrées et métadonnées. Les labels de 2024 sont réservés à l’évaluation finale.

Pour une validation croisée chronologique ultérieure, placer `preprocessing.make_preprocessor(configuration="full", mode="linear")` dans le pipeline du modèle et l’ajuster de nouveau dans chaque pli avec sa propre purge de 24 mois calendaires. Les pipelines `.joblib` dépendent des classes du projet et des versions de `requirements.txt`.

- [Rapport de preprocessing](reports/preprocessing/preprocessing_report.md)
- [Rejeu du constructeur](reports/preprocessing/builder_verification.csv)
- [Dimensions des matrices](reports/preprocessing/dimensions.csv)
- [Variables par configuration](reports/preprocessing/feature_configurations.csv)

## Baseline models

Run the baseline experiment after generating the preprocessing artifacts.

```powershell
python baseline_models.py
python -m unittest discover -s tests -v
```

The experiment fits two dummy classifiers, six primary logistic regressions, and six paired sensitivity models without filing year. Training uses the chronological train window and evaluation uses the shared development rows. The runner checks reserve metadata for split integrity and leaves the 2024 features and labels unused.

- [Baseline report](reports/baseline/baseline_report.md)
- [Validation and train comparison](reports/baseline/tables/model_comparison.csv)
- [Notebook](notebooks/03_baseline_models.ipynb)

The fitted preprocessing-plus-classifier pipelines, run metadata, and aligned validation predictions are saved in `artifacts/baseline/`. Load only locally generated joblib files in the pinned Python environment.

## Advanced machine learning models

Install the pinned CPU XGBoost dependency and run the temporal tree experiments after the baseline stage.

```powershell
python -m pip install -r requirements.txt
python advanced_models.py
python -m unittest discover -s tests -v
```

The runner saves one atomic checkpoint per completed fit. Rerun the same command to resume.
Use `--fit-only` to stop after completing model checkpoints. Use `--force` to retrain and overwrite
checkpoints deliberately, or specify separate directories with `--artifacts` and `--reports`.
Each model checkpoint contains the fitted preprocessing and classifier pipeline at key `pipeline`.
Fit and prediction timings refer to the classifier on the transformed representation.

- [Advanced models report](reports/advanced_models/advanced_models_report.md)
- [Global model comparison](reports/advanced_models/tables/model_comparison.csv)
- [Advanced models notebook](notebooks/04_advanced_models.ipynb)

## Feature selection

Run staged fold-local evidence, purged subset evaluation, and frozen main validation after generating
the advanced-model artifacts.

```powershell
python -m pip install -r requirements.txt
python feature_selection.py
python -m unittest discover -s tests -v
```

The tool resumes compatible checkpoints by default. Use separate `--artifacts` and `--reports`
directories for another configuration. The 2024 labels are never loaded. Saved model bundles expose
the complete raw-feature-to-probability pipeline at `payload["pipeline"]`.

- [Feature selection report](reports/feature_selection/feature_selection_report.md)
- [Internal chronological comparisons](reports/feature_selection/tables/internal_cv_results.csv)
- [Selection notebook](notebooks/05_feature_selection.ipynb)

## Hyperparameter tuning

Run the SQLite-backed Optuna studies after feature selection.

```powershell
python -m pip install -r requirements.txt
python hyperparameter_tuning.py
python -m unittest discover -s tests -v
```

Use `--search-only` to complete and freeze the studies before the main validation.
Run the same command again to resume incomplete studies. Run a single process per SQLite file.
For a different configuration, use a new `--artifacts` directory and a separate `--reports` path.
Completed trial histories and model pipelines are saved locally, and the 2024 outcomes stay sealed.
The fitted inference pipeline is stored at `payload["pipeline"]` in each tuned joblib bundle.

- [Tuning report](reports/tuning/tuning_report.md)
- [Before-and-after comparison](reports/tuning/tables/model_comparison.csv)
- [Tuning notebook](notebooks/06_hyperparameter_tuning.ipynb)

## Class imbalance optimization

Run the fixed-parameter comparisons after generating the tuning artifacts.

```powershell
python -m pip install -r requirements.txt
python class_imbalance.py
python -m unittest discover -s tests -v
```

The script resumes compatible experiment checkpoints. Only internal training folds are resampled
during candidate selection. Final intervention fits use the full 2013–2017 train after decisions
are frozen. Model pipelines and aligned predictions are saved under `artifacts/imbalance/`.

- [Imbalance report](reports/imbalance/imbalance_report.md)
- [Matched operating points](reports/imbalance/tables/matched_operating_points.csv)
- [Imbalance notebook](notebooks/07_class_imbalance.ipynb)

## Probability calibration and threshold optimization

```powershell
python calibration_threshold.py
python -m unittest discover -s tests -v
```

The runner reconstructs out-of-fold scores and reuses the fitted full-train estimators. Local
checkpoints are reused when their input fingerprints match. The frozen manifest and pipelines
are under `artifacts/calibration/`. Final evaluation is a separate stage.

- [Academic report](reports/calibration/calibration_report.md)
- [Calibration notebook](notebooks/08_calibration_threshold.ipynb)

## Model explainability

```powershell
python model_explainability.py
python -m unittest discover -s tests -v
```

The runner verifies all pinned hashes and explains the frozen pipelines on 2020–2021 only.
Private predictions, case records and waterfall diagrams are stored in the ignored
`artifacts/explainability/` directory.

- [Explainability report](reports/explainability/explainability_report.md)
- [Final evaluation checklist](reports/explainability/final_evaluation_checklist.md)
- [Explainability notebook](notebooks/09_model_explainability.ipynb)
