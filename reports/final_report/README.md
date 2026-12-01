# Academic report

The final report synthesizes the completed ESILV Machine Learning project. The PDF contains aggregate results only. The cover and contributions appendix mark the unconfirmed team information. Nédra Mellouli is identified on the local LAB 4 course handout.

## Compile from source

From this directory, using pdfLaTeX and BibTeX (MiKTeX or TeX Live):

```powershell
pdflatex -interaction=nonstopmode -halt-on-error -jobname=Final_Report main.tex
bibtex Final_Report
pdflatex -interaction=nonstopmode -halt-on-error -jobname=Final_Report main.tex
pdflatex -interaction=nonstopmode -halt-on-error -jobname=Final_Report main.tex
```

`main.tex` defines the document and layout. `sections/` contains the narrative, `appendices/` contains the complete 49-field dictionary and supporting tables, and `references.bib` contains the bibliography. The figures are copies of public plots produced during the project. The temporal split diagram is typeset in LaTeX from the verified cohort counts. The PDF build requires neither SEC archives nor model artifacts.

## Evidence map

| Report content | Repository evidence |
|---|---|
| Corpus, data definitions and split | [EDA tables](../eda/tables), [builder audit](../preprocessing/builder_verification.csv), [temporal split](../final_evaluation/tables/temporal_split.csv) |
| Baselines and model selection | [Advanced comparison](../advanced_models/tables/model_comparison.csv), [feature selection](../feature_selection/feature_selection_report.md), [tuning results](../tuning/tables/model_comparison.csv) |
| Resampling and calibration | [Matched operating points](../imbalance/tables/matched_operating_points.csv), [calibration report](../calibration/calibration_report.md), [frozen manifest](../../configs/frozen_decisions.json) |
| Final discrimination and uncertainty | [Model comparison](../final_evaluation/tables/model_comparison.csv), [period comparison](../final_evaluation/tables/validation_test_comparison.csv), [paired uncertainty](../final_evaluation/tables/pairwise_comparisons.csv) |
| Attribution and financial application | [SHAP stability](../final_evaluation/tables/shap_stability.csv), [capacity and lift](../final_evaluation/tables/lift_analysis.csv), [hypothetical costs](../final_evaluation/tables/cost_scenarios.csv) |

The two full XGBoost validation APs, 0.5302 and 0.5326, apply to the with-year and without-year recipes respectively. Feature selection and tuning tables report different versions of the L1 and Top-20 models. Fixed-threshold and development F1 results also use different rules. Review the cohort, recipe and threshold before comparing numbers.
