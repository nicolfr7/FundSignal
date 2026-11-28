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

