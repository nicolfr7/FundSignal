# Rapport académique

Le rapport synthétise le projet de Machine Learning de l’ESILV à partir des résultats agrégés. La couverture et l’annexe des contributions signalent les informations d’équipe à confirmer. Nédra Mellouli est indiquée dans le support local du LAB 4.

## Compiler à partir de la source

À partir de ce répertoire, en utilisant pdfLaTeX et BibTeX (MiKTeX ou TeX Live):

```powershell
pdflatex -interaction=nonstopmode -halt-on-error -jobname=Final_Report main.tex
bibtex Final_Report
pdflatex -interaction=nonstopmode -halt-on-error -jobname=Final_Report main.tex
pdflatex -interaction=nonstopmode -halt-on-error -jobname=Final_Report main.tex
```

`main.tex` définit le document et la mise en page. `sections/` contient les sections, `appendices/` contient le dictionnaire des 49 colonnes et les tableaux complémentaires, et `references.bib` contient la bibliographie. Les figures sont des figures du projet composées en français. Le schéma du découpage temporel est composé en LaTeX à partir des effectifs vérifiés. La compilation ne nécessite ni les archives SEC ni les modèles.

## Sources des résultats

| Contenu du rapport | Sources dans le dépôt |
|---|---|
| Corpus, définitions des données et répartition | [tableaux exploratoires](../eda/tables), [audit de construction](../preprocessing/builder_verification.csv), [découpage temporel](../final_evaluation/tables/temporal_split.csv) |
| Données de référence et sélection des modèles | [Comparaison avancée](../advanced_models/tables/model_comparison.csv), [sélection des caractéristiques](../feature_selection/feature_selection_report.md), [résultats du réglage](../tuning/tables/model_comparison.csv) |
| Rééchantillonnage et étalonnage | [Points d'exploitation correspondants](../imbalance/tables/matched_operating_points.csv), [rapport d'étalonnage](../calibration/calibration_report.md), [manifeste figé](../../configs/frozen_decisions.json) |
| Discrimination et incertitude finales | [Comparaison de modèles](../final_evaluation/tables/model_comparison.csv), [comparaison de périodes](../final_evaluation/tables/validation_test_comparison.csv), [incertitude paire](../final_evaluation/tables/pairwise_comparisons.csv) |
| Attribution et application financière | [stabilité SHAP](../final_evaluation/tables/shap_stability.csv), [capacité et lift](../final_evaluation/tables/lift_analysis.csv), [coûts hypothétiques](../final_evaluation/tables/cost_scenarios.csv) |

Les deux AP de validation XGBoost complète, 0.5302 et 0.5326, s'appliquent respectivement aux configurations avec et sans année. Les tableaux de sélection et de réglage des fonctions indiquent différentes versions des modèles L1 et Top-20. Les résultats à seuil fixe et le développement F1 utilisent également des règles différentes.
