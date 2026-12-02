# Prédiction des financements en fonds propres ultérieurs par apprentissage automatique à partir des données SEC Form D

Projet de quatrième année à l’ESILV, majeure Informatique et Finance. **Les informations financières, structurelles et historiques connues au moment d’un dépôt permettent-elles de prévoir un nouveau dépôt éligible du même émetteur dans les 24 mois ?** Le score sert à prioriser des dossiers à examiner sur les marchés privés. La cible décrit un événement réglementaire observable.

[Rapport académique](reports/final_report/Final_Report.pdf) · [Soutenance](reports/presentation/Presentation_Finale.pdf) · [Notebooks](notebooks/) · [Évaluation finale](reports/final_evaluation/final_evaluation_report.md)

## Données et résultats

Les archives trimestrielles SEC Form D sont fusionnées au niveau du dépôt. Le projet retient les dépôts initiaux éligibles, déduplique les offres et reconstitue l’historique de l’émetteur à partir des dates strictement antérieures. Le jeu contient **121 302 dépôts**, **86 137 émetteurs**, **44 variables candidates**, quatre colonnes de référence et une cible. L’entraînement couvre 2013–2017, la validation 2020–2021 et le test janvier–septembre 2024. Deux purges de 24 mois séparent les trois cohortes. Les décisions ont été figées en décembre 2026 avant la jointure des scores avec les labels individuels du test rétrospectif.

| Modèle figé | Précision moyenne (AP) | ROC-AUC | Brier |
|---|---:|---:|---:|
| Dummy Prior | 0,19212 | 0,50000 | 0,16013 |
| Régression logistique Full | 0,51522 | 0,79137 | 0,12422 |
| XGBoost Full sans année | 0,54208 | 0,81318 | 0,12327 |
| XGBoost L1 | 0,54212 | 0,81320 | 0,12339 |
| XGBoost Top-20 | 0,54267 | 0,81420 | 0,12332 |

Sur 7 006 dépôts de test, L1 gagne 0,02691 d’AP sur la logistique, avec un intervalle à 95 % de [0,01313 ; 0,04097]. Le premier décile retrouve 455 dépôts positifs sur 701 dossiers, avec un lift de 3,38. La probabilité moyenne de L1 dépasse la fréquence observée (24,19 % contre 19,21 %) et son rappel est plus faible sans historique observable. Ces résultats soutiennent la priorisation de dépôts dans la population étudiée. L’utilité prospective et les coûts financiers réels restent à mesurer.

## Démarrage rapide

Les deux bundles XGBoost embarquent le prétraitement ajusté, les encodeurs, la sélection de variables et le classifieur. Ils utilisent les probabilités d’origine et les seuils du manifeste figé. Le script vérifie les empreintes des trois fichiers binaires avant de charger les modèles.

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

Sous macOS ou Linux, utiliser `.venv/bin/python`. La vérification en environnement propre a été réalisée sous Windows 64 bits avec Python 3.12.10. Le fichier `requirements.txt` fixe les versions, notamment NumPy 2.5.4, pandas 3.0.6, SciPy 1.18.1, scikit-learn 1.9.1, joblib 1.6.0, XGBoost 3.4.1 et Matplotlib 3.11.2. Installer les dépendances avant l’utilisation hors ligne. Charger les fichiers joblib depuis un dépôt de confiance.

### Tableau de bord interactif

Depuis la racine du dépôt, après avoir installé les dépendances ci-dessus :

```powershell
.venv/Scripts/python -m streamlit run app.py
```

Ouvrir [le tableau de bord local](http://127.0.0.1:8501). Sous macOS ou Linux, utiliser `.venv/bin/python`. L’application fonctionne hors ligne après installation. Streamlit 1.66.1 et Plotly 7.1.0 sont fixés dans les dépendances.

- **Exploration** donne accès aux 15 sections, aux filtres, aux graphiques et au rejeu du test 2024.
- **Soutenance** suit les 15 sections du support académique. Les boutons Précédent et Suivant et le menu Accès direct permettent de naviguer. Activer **Annexes** pour afficher les 13 sections techniques et **Projection** pour masquer le menu latéral. Le plein écran du navigateur s’active avec F11 sous Windows.
- **Prédiction en direct** calcule les scores des deux modèles figés à partir d’un dépôt réel de validation. Le cas par défaut est reproductible. La sélection par rang ou par tirage permet de changer de dépôt. La saisie financière libre est omise car plusieurs variables dépendent d’un historique vérifié. **Explicabilité SHAP** permet de vérifier la reconstruction du dernier score ou du cas par défaut.
- **Calibration et seuils** simule les décisions sur des points archivés de validation. **Résultats finaux** rejoue le test réservé avec les seuils figés.

Le tableau de bord vérifie le SHA-256 du dataset et des deux modèles avant leur chargement. Les visualisations historiques lisent les tables et figures publiées dans `reports/`. Les filtres et prédictions n’écrivent pas dans les données. Les tests autonomes du tableau de bord se lancent avec `python -m unittest discover -s tests -p test_dashboard.py -v`.

### Niveau 1 — Prédictions et métriques des modèles publiés

`quick_start.py` contrôle les empreintes, le schéma et les cohortes. Il affiche les scores d’un échantillon de validation reproductible. Avec `--evaluate`, il compare l’AP, la ROC-AUC, le Brier, le F1, la précision, le rappel et les matrices de confusion des deux candidats aux [résultats archivés](reports/final_evaluation/tables/model_comparison.csv).

```python
from quick_start import load_release, predictors, validation_sample

frame, models = load_release()
pipeline, threshold = models["l1_selected"]
score = pipeline.predict_proba(predictors(validation_sample(frame, size=1)))[0, 1]
decision = int(score >= threshold)
```

La démonstration portable donne le score L1 **0,553648** sur un dépôt de validation. Le cas original à **0,373381** nécessite l’option `--archived` et les données alignées et le cache SHAP privés. Les trois tests de publication sont autonomes.

### Niveau 2 — Expériences de développement et audit complet

Les [rapports intermédiaires](reports/) et les [notebooks](notebooks/) détaillent le prétraitement, les modèles de référence, la sélection de variables, le réglage Optuna, le rééquilibrage, la calibration et SHAP. Les scripts sont listés dans l’ordre au niveau suivant. Le prétraitement historique exige les données SEC fusionnées et le manifeste des archives. La commande `python final_evaluation.py evaluate` exige aussi les artefacts d’origine, notamment les métadonnées, les modèles de référence, les checkpoints, les scores individuels et le verrou.

La commande complète de tests est `python -m unittest discover -s tests -v`. Dans le projet équipé des artefacts historiques, les **58 tests** passent. Dans un clone propre, la suite complète compte 42 réussites. Quatre tests historiques et cinq initialisations de classes rencontrent une erreur liée aux artefacts privés absents.

### Niveau 3 — Reconstruire les données depuis les archives SEC

Placer les 67 archives trimestrielles, du T1 2010 au T3 2026, dans `sec_form_d/raw/`. Sauvegarder les artefacts figés avant toute reconstruction.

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

Pour télécharger les archives, le collecteur accepte `--email` avec une adresse de contact valide à la place de `--local-only`. Des archives mises à jour ou des artefacts recréés peuvent avoir des empreintes différentes. L’évaluation portable du niveau 1 doit utiliser les fichiers figés fournis.

### Provenance et redistribution

Les [données SEC Form D](https://www.sec.gov/data-research/sec-markets-data/form-d-data-sets) proviennent de dépôts publics. La [SEC autorise leur réutilisation](https://www.sec.gov/about/webmaster-frequently-asked-questions). Le CSV dérivé conserve l’accession, le CIK, le numéro d’offre et la date pour la traçabilité et le regroupement. Ces références publiques peuvent être rapprochées des dépôts EDGAR. Les champs de noms et coordonnées, les notices brutes et les fichiers individuels de prédiction sont exclus du jeu publié. En cas de divergence, consulter le dépôt original.
