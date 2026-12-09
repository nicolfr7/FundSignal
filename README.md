# Prédiction des financements en fonds propres ultérieurs par apprentissage automatique à partir des données SEC Form D

Projet de quatrième année à l’ESILV, majeure Informatique et Finance. **Les informations financières, structurelles et historiques connues au moment d’un dépôt permettent-elles de prévoir un nouveau dépôt éligible du même émetteur dans les 24 mois ?** Le score sert à prioriser des dossiers à examiner sur les marchés privés. La cible décrit un événement réglementaire observable.

[Rapport académique](reports/final_report/Final_Report.pdf) · [Soutenance](reports/presentation/Presentation_Finale.pdf) · [Notebooks](notebooks/) · [Évaluation finale](reports/final_evaluation/final_evaluation_report.md)

## Données et résultats

Les archives trimestrielles SEC Form D sont fusionnées au niveau du dépôt. Le projet retient les dépôts initiaux éligibles, déduplique les offres et reconstitue l’historique de l’émetteur à partir des dates strictement antérieures. Le jeu contient **121 302 dépôts**, **86 137 émetteurs**, **44 variables candidates**, quatre colonnes de référence et une cible. L’entraînement couvre 2013–2017, la validation 2020–2021 et le test janvier–septembre 2024. Deux purges de 24 mois séparent les trois cohortes. Les décisions ont été figées en décembre 2026 avant la jointure des scores avec les labels individuels du test rétrospectif.

| Modèle figé | Précision moyenne (AP) | ROC-AUC | Brier | F1 au seuil publié |
|---|---:|---:|---:|---:|
| Dummy Prior | 0,19212 | 0,50000 | 0,16013 | — |
| Régression logistique Full | 0,51522 | 0,79137 | 0,12422 | — |
| XGBoost Full sans année | 0,54208 | 0,81318 | 0,12327 | — |
| XGBoost L1 | 0,54212 | 0,81320 | 0,12339 | 0,48528 |
| XGBoost Top-20 | 0,54267 | 0,81420 | 0,12332 | 0,48471 |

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
.venv/Scripts/python -m pip check
.venv/Scripts/python -m unittest discover -s tests -v
```

L’installation et le fonctionnement ont été validés depuis un clone propre sous Windows 64 bits avec Python 3.12.10. macOS et Linux n’ont pas été testés. Leurs environnements virtuels utilisent habituellement `.venv/bin/python`. Le fichier `requirements.txt` fixe les versions, notamment NumPy 2.5.4, pandas 3.0.6, SciPy 1.18.1, scikit-learn 1.9.1, joblib 1.6.0, XGBoost 3.4.1 et Matplotlib 3.11.2. Installer les dépendances avant l’utilisation hors ligne. Charger les fichiers joblib depuis un dépôt de confiance.

### FundSignal 1.0

FundSignal estime le score d’un nouveau dépôt initial de financement éligible observable dans SEC Form D, pour le même émetteur sous 24 mois calendaires. La date de référence est le dépôt initial. Le constructeur déduplique par CIK et numéro d’offre, écarte les dépôts hors périmètre et calcule les variables historiques à partir de jours strictement antérieurs. Les lignes du jeu scientifique dont l’horizon n’est pas entièrement couvert sont exclues de la construction finale de la cible. Les dépôts opérationnels hors dataset publié restent sans cible attribuée.

Les seuils de classification **L1 0,30275804** et **Top-20 0,29118672** maximisent le F1 sur les scores uniques de la validation **2020–2021** des modèles retenus, avec scores non recalibrés et égalités conservées dans la même décision. Le F1 privilégie le compromis entre précision et rappel. Pour L1, passer de 0,5 au seuil retenu fait passer le rappel de 25,77 % à 74,19 % et la précision de 60,94 % à 41,65 % en validation. Pour Top-20, le rappel passe de 23,42 % à 77,97 % et la précision de 62,99 % à 40,37 %. Le test janvier–septembre 2024 a servi à la mesure finale. Les seuils de classification relèvent des modèles. [Rapport de calibration et de sélection des seuils](reports/calibration/calibration_report.md)

Depuis la racine du dépôt, après avoir installé les dépendances ci-dessus :

```powershell
.venv/Scripts/python -m streamlit run app.py
```

Ouvrir [FundSignal en local](http://127.0.0.1:8501). Les six pages s’ouvrent depuis le clone public sans configuration SEC. La recherche dans le jeu publié, les analyses manuelles et groupées, les explications, les rapports PDF et l’historique local fonctionnent hors ligne après installation. La recherche en ligne et la synchronisation nécessitent un contact SEC. L’indexation hors ligne des noms et des déclarations nécessite les archives trimestrielles.

- **Tableau de bord** et **Historique des analyses** suivent les dossiers enregistrés sur l’appareil. Les données persistent dans `.fundsignal/history.sqlite`, exclu de Git. Les suppressions demandent une confirmation.
- **Nouvelle analyse** construit les variables à partir du dépôt et des antécédents éligibles observés. Saisir les montants initiaux et les dates de dépôt de chaque offre distincte. Un historique inconnu ou incomplet empêche le calcul. Un montant restant absent reste manquant. Les résultats incluent les décisions aux seuils figés, TreeSHAP pour les deux modèles XGBoost et un rapport PDF généré avec ReportLab.
- **Recherche de financements** utilise les identifiants SEC publiés. Le modèle reçoit la ligne d’origine et la chronologie affichée reste informative. **Jeu de données** présente les distributions, les statistiques et le dictionnaire, avec un aperçu sans identifiants.
- **Analyse groupée** accepte un CSV UTF-8 séparé par des virgules, de 5 000 lignes et 10 Mio au maximum. Le modèle téléchargeable du format préparé utilise les 44 variables candidates et la date de dépôt. La validation contrôle la cohérence interne des variables, tandis que la provenance temporelle relève du producteur du fichier. Le format simplifié est réservé aux dépôts sans antécédent observé et requiert `history_status` à `Aucun financement antérieur observé`. Les autres historiques s’analysent par saisie ou via les variables préparées. SHAP est calculé à l’ouverture d’une fiche individuelle.

Les scores estiment un nouveau dépôt éligible observable à 24 mois dans SEC Form D. Ils peuvent être mal calibrés et aucune validation prospective n’a été réalisée. Les modèles et résultats historiques restent accessibles via `quick_start.py` et les rapports du dépôt. Tests applicatifs : `python -m unittest discover -s tests -p test_dashboard.py -v`.

Les catégories enregistrent les modalités d’origine. La saisie présente des libellés français et conserve les codes de localisation SEC pour les modalités sans libellé local. [Référentiel des codes EDGAR](https://www.sec.gov/submit-filings/filer-support-resources/edgar-state-country-codes)

#### Recherche automatique et synchronisation SEC

Configurez l’identification demandée par la SEC dans le fichier local `.env` à la racine du dépôt. La variable d’environnement du même nom est prioritaire. FundSignal ne dépend d’aucun jeton SEC.

```dotenv
FUNDSIGNAL_SEC_USER_AGENT=Nom de votre organisation contact@votre-domaine.fr
```

Dans PowerShell, vous pouvez également configurer la session puis lancer Streamlit.

```powershell
$env:FUNDSIGNAL_SEC_USER_AGENT = "Nom de votre organisation contact@votre-domaine.fr"
.venv/Scripts/python -m streamlit run app.py
```

1. Dans **Nouvelle analyse**, sélectionnez **Analyse automatique**, cherchez un nom ou un CIK et choisissez l’émetteur si plusieurs résultats sont proposés. Pour les données hors ligne, développez **Archives SEC locales et configuration** puis indexez les ZIP trimestriels présents dans `sec_form_d/raw/`. L’indexation reprend après interruption. Les noms et les variantes sont extraits des déclarations et ne font pas partie du dataset scientifique publié.
2. **Actualiser les données SEC** consulte les listes récentes et les partitions historiques d’EDGAR. Les XML déjà connus sont conservés. Une synchronisation complète retélécharge les documents. Le rapprochement se fait par accession, puis par CIK et numéro de dossier pour les offres initiales. Un Form D/A sans rattachement vérifiable reste à vérifier.
3. Sélectionnez une offre. Vérifiez le dépôt prérempli, rectifiez les champs nécessaires et lancez la prédiction. La date de référence est le **jour de dépôt**. Les modifications postérieures et les autres dépôts du même jour ne contribuent pas à l’historique. Une couverture insuffisante ou un dépôt initial ambigu peut bloquer le calcul. La couverture trimestrielle part de 2010 et les ancres de 2013, comme dans la construction d’origine.
4. La page **Jeu de données** permet de filtrer par origine, formulaire, éligibilité et disponibilité de la cible, de rechercher un nom, un CIK ou une accession, d’exporter les résultats et de transférer un dépôt. Dans **Couverture des noms historiques**, indexez uniquement les tables d’émetteurs des archives pour retrouver les noms et leurs variantes sans requêtes EDGAR individuelles ni import financier intégral. Avec les 67 archives locales testées, 86 136 des 86 137 émetteurs historiques ont été nommés. L’onglet **Statistiques du dataset publié** conserve les statistiques historiques.

La fiche affiche les deux décompositions TreeSHAP. La somme des contributions ajoutée à la marge de référence, puis convertie par la sigmoïde, retrouve le score. Les contributions s’expriment en log-odds et ne mesurent pas une relation causale. Le détail des variables lit les transformeurs ajustés des pipelines figés. Les nombres manquants de la branche numérique passent par l’imputation médiane, les indicateurs manquants par le code −1 et les catégories manquantes par un niveau d’encodage distinct. Aucun NaN brut n’est confié comme tel au traitement natif de XGBoost dans ces pipelines.

Les requêtes sont limitées à deux par seconde et mises en cache. En cas de HTTP 403, vérifiez l’identification et la connectivité avant de relancer. En cas de HTTP 429, l’application suspend les nouvelles requêtes selon `Retry-After` ou pendant 60 secondes si ce délai est absent. Les archives locales et les dépôts enregistrés restent consultables.

Le taux de complétude décrit les données disponibles avant le prétraitement. Les valeurs manquantes suivent les imputations des pipelines figés. Une valeur de cible provenant du dataset original est affichée comme connue. Les nouvelles observations restent indéterminées dans l’index. Une déclaration éligible observable est un proxy réglementaire, et certaines levées ne font l’objet d’aucun Form D. La fraîcheur des données dépend de la dernière synchronisation accessible. [Accès public EDGAR](https://www.sec.gov/search-filings/edgar-search-assistance/accessing-edgar-data)

**Codex CLI** est facultatif. Vérifiez `codex --version` et `codex login status`, puis activez **Compléter avec Codex** dans la recherche. Le nom public est transmis à Codex uniquement si la recherche locale et EDGAR ne donnent aucune correspondance. La CLI utilise une session ChatGPT existante. Les CIK suggérés sont vérifiés auprès d’EDGAR avant affichage. Les délais et limites d’utilisation peuvent rendre l’option indisponible. [Référence Codex CLI](https://developers.openai.com/codex/cli/reference)

Les anciens noms récupérés dans les archives et les métadonnées EDGAR facilitent l’identification. Une extension aux sites, années de création ou autres éléments de contexte demanderait une publication datée, une identité confirmée et une définition compatible avec le champ historique du Form D. Une date de création sur un site public peut désigner une autre entité ou un autre événement que l’année de constitution déclarée. Cette version ne transmet aucune donnée complémentaire issue de Codex aux modèles.

**Architecture SEC.** `sec_client.py` gère les requêtes et le cache, `sec_forms.py` adapte les déclarations, `sec_store.py` indexe les archives et journalise les synchronisations, `sec_analysis.py` reconstruit les variables à date, `sec_codex.py` fournit les suggestions et `sec_ui.py` orchestre Streamlit. Le stockage par défaut reste `.fundsignal/history.sqlite`. Pour isoler un audit, définissez `FUNDSIGNAL_STATE_FILE` vers un fichier SQLite dédié. Un index exhaustif des archives peut occuper plus d’un gigaoctet. Le dépôt Git exclut la base locale et les archives.

Tests ciblés : `python -m unittest discover -s tests -p test_sec.py -v`. Suite complète : `python -m unittest discover -s tests -v`.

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

Depuis un clone public, exécuter `.venv/Scripts/python -m unittest discover -s tests -v`. La suite compte **63 réussites, 0 échec et 16 tests ignorés**. Les tests ignorés nécessitent la configuration du prétraitement d’origine ou la copie privée du manifeste de calibration et les artefacts associés.

Pour exécuter la suite complète, restaurer les artefacts d’origine dans leurs sous-dossiers de `artifacts/`, dont `preprocessing/`, `baseline/`, `advanced_models/`, `feature_selection/`, `tuning/`, `imbalance/`, `calibration/` et `explainability/`. Les métadonnées et labels alignés, les checkpoints, les prédictions historiques et le cache SHAP restent privés. Activer le mode strict pour que l’absence d’un prérequis soit signalée comme une erreur. La suite équipée de ces artefacts totalise **79 réussites, 0 échec et 0 test ignoré**.

```powershell
$env:FUNDSIGNAL_REQUIRE_SCIENTIFIC_ARTIFACTS = "1"
.venv/Scripts/python -m unittest discover -s tests -v
Remove-Item Env:FUNDSIGNAL_REQUIRE_SCIENTIFIC_ARTIFACTS
```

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
