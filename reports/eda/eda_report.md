# Analyse exploratoire des financements SEC Form D

Le CSV contient **121,302 dépôts**, **49 colonnes**, **44 variables candidates** et **86,137 CIK** entre le 2013-01-02 et le 2024-09-27. 68,241 émetteurs ne figurent qu’une fois et 17,896 sont observés à plusieurs dates. La médiane est de 1 dépôt par CIK et le maximum de 61. Les contrôles comptent 0 lignes avec accession dupliquée et 0 lignes partageant CIK et jour.

L’inventaire fourni dénombre 28,213 positifs et 93,089 négatifs, soit 3.30 négatifs par positif. Les analyses supervisées portent sur 70,746 observations du train et de la validation, avec 25.39% de positifs. Un classifieur constant à 0 y atteint 74.61% d’accuracy, 50 % de balanced accuracy et 0 % de rappel positif.

## Données manquantes et extrêmes

- `funding_growth_rate` · 67.5% manquant, dont 81,843 lignes non applicables selon les règles contrôlées.
- `previous_single_round_amount` · 67.5% manquant, dont 81,843 lignes non applicables selon les règles contrôlées.
- `days_since_last_round` · 66.8% manquant, dont 81,066 lignes non applicables selon les règles contrôlées.
- `previous_average_round_amount` · 66.8% manquant, dont 81,066 lignes non applicables selon les règles contrôlées.
- `company_age` · 24.3% manquant, dont 0 lignes non applicables selon les règles contrôlées.
- `offering_amount` · 4.3% manquant, dont 0 lignes non applicables selon les règles contrôlées.
- `log_offering_amount` · 4.3% manquant, dont 0 lignes non applicables selon les règles contrôlées.

Les absences résiduelles peuvent mélanger non-déclaration, dénominateur inconnu et champs inapplicables. Le refus explicite de divulguer les revenus reste une catégorie. Examiner les taux par année et par classe avant de fixer un traitement sur train.

Le montant vendu maximal observé est de 104,999,999,994 USD et le montant offert maximal de 640,000,790,000 USD. Les contrôles signalent 0 ventes supérieures au montant offert et 114 cas avec davantage d’investisseurs non accrédités que d’investisseurs au total. Une borne IQR ou un dépassement de P99 déclenche une vérification. Les incohérences sont consignées séparément et aucune ligne n’est retirée.

## Associations financières

- `offering_amount` évolue entre **24.5%** ((1000000.0, 1680000.0], n=5,784) et **27.5%** ((22400165.0, 21625494000.0], n=6,780) parmi les groupes d’au moins 100 dépôts.
- `amount_sold` évolue entre **19.6%** ((80300.5, 195000.0], n=7,100) et **28.5%** ((15831944.5, 3500000000.0], n=7,075) parmi les groupes d’au moins 100 dépôts.
- `amount_remaining` évolue entre **23.8%** ((4999678.4, 21619262692.0], n=6,780) et **27.4%** ((43378.0, 314972.4], n=6,779) parmi les groupes d’au moins 100 dépôts.
- `minimum_investment` évolue entre **14.2%** ((25000.0, 71703.5], n=6,460) et **31.5%** ((-0.001, 3300.0], n=42,448) parmi les groupes d’au moins 100 dépôts.
- `investor_count` évolue entre **12.0%** ((41.0, 1400000.0], n=6,961) et **28.1%** ((-0.001, 1.0], n=12,193) parmi les groupes d’au moins 100 dépôts.
- `company_age` évolue entre **10.7%** (0.0, n=19,481) et **34.8%** (4.0, n=4,294) parmi les groupes d’au moins 100 dépôts.
- `previous_round_count` évolue entre **15.9%** (0, n=46,801) et **88.5%** (10+, n=860) parmi les groupes d’au moins 100 dépôts.
- `previous_reported_funding` évolue entre **17.3%** ((-0.001, 237066.0], n=49,522) et **44.8%** ((8731929.0, 5118066450.0], n=7,075) parmi les groupes d’au moins 100 dépôts.
- `days_since_last_round` évolue entre **25.6%** ((1168.0, 4276.0], n=2,392) et **65.1%** ((0.999, 84.0], n=2,400) parmi les groupes d’au moins 100 dépôts.
- `funding_completion_rate` évolue entre **18.9%** ((-0.000998, 0.133], n=6,808) et **29.7%** ((0.371, 0.584], n=6,780) parmi les groupes d’au moins 100 dépôts.
- `funding_growth_rate` évolue entre **40.3%** ((1.701, 3.157], n=2,346) et **46.7%** ((-0.32, 0.0], n=2,677) parmi les groupes d’au moins 100 dépôts.
- `related_person_count` évolue entre **15.3%** ((0.999, 2.0], n=25,803) et **38.2%** ((6.0, 8.0], n=6,624) parmi les groupes d’au moins 100 dépôts.
- `executive_count` évolue entre **19.6%** ((-0.001, 1.0], n=28,293) et **32.1%** ((3.0, 4.0], n=5,230) parmi les groupes d’au moins 100 dépôts.
- `director_count` évolue entre **12.0%** ((-0.001, 1.0], n=26,432) et **38.8%** ((6.0, 25.0], n=5,875) parmi les groupes d’au moins 100 dépôts.
- `promoter_count` évolue entre **17.2%** ((1.0, 24.0], n=6,512) et **26.2%** ((-0.001, 1.0], n=64,234) parmi les groupes d’au moins 100 dépôts.
- `industry` évolue entre **2.3%** (Residential, n=3,557) et **44.7%** (Insurance, n=425) parmi les groupes d’au moins 100 dépôts.

La fréquence des dépôts antérieurs et le délai depuis le dernier dépôt décrivent le rythme de retour au Form D. Les taux par secteur et par profil de gouvernance peuvent refléter des différences de structure juridique, de taille ou de pratique déclarative. La variation par montant vendu est non monotone sur les groupes observés.

Ces écarts comparent des cohortes de dépôts dont le secteur, la taille, la période et l’historique observé peuvent différer. Les valeurs aux extrémités résument les groupes, sans supposer une progression monotone. Les taux et leurs effectifs complets se trouvent dans les tableaux. Les intervalles à 95 % utilisent une variance groupée par CIK, avec au moins 30 CIK et 5 observations de chaque classe. Le contraste numérique utilise la même unité de regroupement. Les p-valeurs du Chi² restent indicatives car les dépôts d’un CIK peuvent être dépendants. La correction de Holm porte sur les tests calculables. Les tailles d’effet et les taux documentent des associations descriptives. Les modalités rares peuvent gonfler la MI empirique. Les estimateurs discrets et continus ont des biais différents.

## Redondances

- offering_amount et log_offering_amount · spearman r=1.000, n=67,799
- amount_sold et log_amount_sold · spearman r=1.000, n=70,746
- sales_commission et commission_share · pearson r=0.999, n=70,746
- nonaccredited_investor_count et nonaccredited_investor_share · spearman r=0.999, n=70,095
- nonaccredited_investor_count et nonaccredited_investor_share · pearson r=0.998, n=70,095
- sales_commission et commission_share · spearman r=0.998, n=70,746
- previous_round_count et days_since_first_observed_round · spearman r=0.978, n=70,746
- previous_round_count et previous_reported_funding · spearman r=0.968, n=70,746
- previous_reported_funding et days_since_first_observed_round · spearman r=0.963, n=70,746
- previous_average_round_amount et previous_single_round_amount · spearman r=0.938, n=23,458

Les montants bruts et leurs logarithmes représentent la même information. Les ratios réutilisent souvent un montant ou un effectif, même lorsque leur corrélation marginale est modérée. Comparer ces représentations sur les fenêtres chronologiques de développement avant toute sélection.

## Temps et protocole de validation

- **train** · 47935 dépôts, 36213 CIK, du 2013-01-02 au 2017-12-29, dernière cible arrivée à échéance le 2019-12-29.
- **validation** · 22811 dépôts, 19833 CIK, du 2020-01-02 au 2021-12-30, dernière cible arrivée à échéance le 2023-12-30.
- **purge** · 43550 dépôts, 36809 CIK, du 2018-01-02 au 2023-12-29, dernière cible arrivée à échéance le 2025-12-29.
- **test** · 7006 dépôts, 6719 CIK, du 2024-01-02 au 2024-09-27, dernière cible arrivée à échéance le 2026-09-27.
- **ineligible** · 0 dépôts, 0 CIK.

Le plus fort total nominal vendu est observé en 2018 (218.4 milliards USD). Le taux annuel sur les périodes explorées varie de 21.6% en 2021 à 29.5% en 2013. Les variations peuvent refléter la composition des cohortes, les cycles de financement et les pratiques de dépôt. Ces données seules ne permettent pas d’en isoler les effets. Les années d’extrémité peuvent être partielles.

La dérive des entrées est mesurée par la distance de variation totale face au train, avec seuils de classes numériques fixés sur train. En 2024, les plus grands écarts hors variables calendaires concernent state_or_country (0.12), revenue_range (0.12), industry (0.11), offering_amount (0.11). Un changement de taux global renseigne sur la prévalence. Le tableau des taux conditionnels compare le train et la validation par secteur, forme juridique et historique. Une variation au sein d’une cohorte peut encore refléter sa composition. Le test devra être ouvert après gel du pipeline.

Le test compte 1,216 entreprises déjà présentes en train ou validation et 5,503 nouvelles pour ces jeux. Rapporter ultérieurement les deux sous-groupes. Un CIK nouveau pour l’apprentissage peut disposer de dépôts SEC antérieurs. Généraliser à une entreprise sans historique observé pose un problème différent.

Les dates seuils sont le 1er janvier 2020 et le 1er janvier 2024. Les cibles du train doivent arriver à échéance strictement avant la validation et celles de la validation strictement avant le test. Les dates des lignes purgées et du test ne servent qu’à la couverture et à la description des entrées. Le total des classes sur le corpus provient de l’inventaire déjà publié.

- [Audit de fuite temporelle](data_leakage_report.md)
- [Évaluation des variables](tables/feature_assessment.csv)
- [Évolution temporelle](figures/temporal_trends.png)
