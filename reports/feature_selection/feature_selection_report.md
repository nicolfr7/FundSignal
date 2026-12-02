# Sélection des variables

## 1. Introduction

La tâche consiste à prévoir si un émetteur déclarera un autre financement en fonds propres éligible dans les 24 mois calendaires. La cible porte sur les dépôts. Elle peut manquer des financements privés hors SEC Form D ou compter des déclarations distinctes pour une même opération économique.

## 2. Objectifs de sélection des fonctions

L’analyse cherche à déterminer si un ensemble de variables plus compact préserve l’AP de validation, améliore les probabilités ou réduit les coûts de calcul et l’écart entraînement–validation. L’AP est le critère principal, complétée par la ROC-AUC et le Brier. Les métriques de classification utilisent le seuil de 0,5.

## 3. Méthode de validation temporelle

| Pli | Partition | lignes | Première date | Dernière date | Dernière échéance des labels | Prévalence |
| --- | --- | --- | --- | --- | --- | --- |
| 2016 | train | 8661 | 2013-01-02 00:00:00 | 2013-12-31 00:00:00 | 2015-12-31 00:00:00 | 0.2950 |
| 2016 | purge | 19362 | 2014-01-02 00:00:00 | 2015-12-31 00:00:00 | 2017-12-31 00:00:00 | 0.2584 |
| 2016 | validation | 9588 | 2016-01-04 00:00:00 | 2016-12-30 00:00:00 | 2018-12-30 00:00:00 | 0.2575 |
| 2017 | train | 18323 | 2013-01-02 00:00:00 | 2014-12-31 00:00:00 | 2016-12-31 00:00:00 | 0.2817 |
| 2017 | purge | 19288 | 2015-01-02 00:00:00 | 2016-12-30 00:00:00 | 2018-12-30 00:00:00 | 0.2523 |
| 2017 | validation | 10324 | 2017-01-03 00:00:00 | 2017-12-29 00:00:00 | 2019-12-29 00:00:00 | 0.2464 |

Pour chaque pli, la dernière date limite de l'étiquette de formation précède le premier dépôt de validation. Le masquage des sources, l'imputation, la mise à l'échelle et l'encodage de catégorie sont adaptés à l'aide seulement des dossiers de formation de pli. Toutes les entrées de classement utilisées pour évaluer une recette dans un pli provenaient de ses lignes d'entraînement. Held-out permutation et validation SHAP décrivent la stabilité et ne alimentent pas le candidat évalué dans cette fenêtre. La recette sélectionnée est appliquée à nouveau en utilisant l’entraînement 2013–2017 complet. Les résultats 2020–2021 entrent seulement après la décision de présélection. Les labels 2024 restent scellées. Une validation AP donne un poids égal aux deux années.

## 4. Définition du groupe de variables

La carte des colonnes candidates 44 pour les groupes canoniques admissibles 40. L'année de dépôt est exclue des expériences sous-ensembles. Deux colonnes log existantes et l'indicateur offering-availability sont groupés avec leurs champs de montant sous-jacents. Tous les niveaux d'une variable de voyage sélectionnée ensemble. Les cartes de présence Prior-financing vers le nombre prior-round. La cartographie enregistre explicitement des sources supplémentaires pour les ratios et les indicateurs de qualité conjoints. Le classement des budgets ajoute des groupes préalables lorsqu'ils sont en place. Dans les expériences réduites, les sources exclues sont masquées avant le nettoyage, et les colonnes dépendantes résiduelles sont omises. Les drapeaux de qualité agrégés sont calculés sur les entrées disponibles. Les comptes de groupes originaux et les colonnes codées sont déclarés indépendamment.

## 5. Méthodes de filtrage

Chaque pli indique la variance numérique, la part dominante, l'absence brute et structurelle, les corrélations Pearson et Spearman, l'information mutuelle et les associations point-biserial ou Cramer's V. Le MI numérique combine le MI manquant avec l'estimation observed-data nearest-neighbor. Le MI discret est empirique et peut favoriser une cardinalité plus élevée. P-values sont descriptifs et ignorent la dépendance within-issuer. Une corrélation élevée ou une absence structurelle n'est pas une règle de suppression.

| Pli | Méthode | Gauche | Droite | Corrélation |
| --- | --- | --- | --- | --- |
| 2017 | Poiréon | sales_commission | commission_share | 0.9999 |
| 2017 | Poiréon | nonaccredited_investor_count | nonaccredited_investor_share | 0.9990 |
| 2017 | Spearman | nonaccredited_investor_count | nonaccredited_investor_share | 0.9989 |
| 2017 | Spearman | sales_commission | commission_share | 0.9975 |
| 2017 | Spearman | previous_round_count | days_since_first_observed_round | 0.9752 |
| 2017 | Spearman | previous_round_count | previous_reported_funding | 0.9663 |
| 2017 | Spearman | previous_reported_funding | days_since_first_observed_round | 0.9631 |
| 2017 | Poiréon | previous_average_round_amount | previous_single_round_amount | 0.9511 |
| 2017 | Poiréon | offering_amount | amount_sold | 0.9454 |
| 2016 | Spearman | previous_average_round_amount | previous_single_round_amount | 0.9386 |
| 2016 | Spearman | previous_reported_funding | previous_average_round_amount | 0.9310 |
| 2017 | Spearman | amount_remaining | funding_completion_rate | -0.9092 |

## 6. Régularisation L1

Les modèles standardisés Sparse utilisent la liblinéaire avec la pénalité L1, une graine fixe et cinq valeurs C. Le candidat prédéclaré L1 utilise C=0.1. Le sentier évalue la stabilité et la sparsité dans les plis. Le classement final ne refait que le C fixe sur la fenêtre d'entraînement complète. À travers les plis, les niveaux et coefficients encodés sont comparés par nom.

| Pli | C | Coefficients non nuls | Groupes retenus | AP | Itérations |
| --- | --- | --- | --- | --- | --- |
| 2016 | 0.0010 | 1 | 1 | 0.3882 | 6 |
| 2016 | 0.0100 | 10 | 10 | 0.5012 | 18 |
| 2016 | 0.1000 | 48 | 31 | 0.5151 | 24 |
| 2016 | 1.0000 | 127 | 38 | 0.5118 | 30 |
| 2016 | 10.0000 | 153 | 40 | 0.5102 | 56 |
| 2017 | 0.0010 | 4 | 4 | 0.4126 | 15 |
| 2017 | 0.0100 | 15 | 14 | 0.5081 | 22 |
| 2017 | 0.1000 | 67 | 36 | 0.5303 | 26 |
| 2017 | 1.0000 | 157 | 39 | 0.5271 | 49 |
| 2017 | 10.0000 | 181 | 40 | 0.5239 | 78 |

## 7. Importance de la fonctionnalité XGBoost

Le modèle standard est équipé avec et sans année de classement sur chaque pli. Le gain total et le nombre de fractions sont des colonnes additives sur des colonnes codées. Le gain et la couverture sont moyens avec les poids partition-count. Les substituts corrélés et les multiples possibilités de partage peuvent avoir une incidence sur l'importance autochtone.

| Année de dépôt | Importance | Spearman entre plis |
| --- | --- | --- |
| Faux | gain | 0.8541 |
| Faux | total_gain | 0.9545 |
| Faux | Poids | 0.9902 |
| Faux | couverture | 0.7293 |
| Vrai | gain | 0.8706 |
| Vrai | total_gain | 0.9535 |
| Vrai | Poids | 0.9778 |
| Vrai | couverture | 0.7821 |

## 8. Importance de la permutation groupée

Chaque année held-out utilise jusqu'à 1,500 lignes et 3 fixed-seed répétitions par bloc. Les montants financiers, les champs d'information des investisseurs et les dossiers de sources historiques sont regroupés en blocs cohérents. Le préprocesseur recalcule les ratios et indicateurs dérivés actuels, et la moyenne historique et la croissance sont reconstruites à partir de leurs champs sources. Les classements individuels à l'intérieur d'un bloc commun sont donc évalués à l'aide d'autres éléments de preuve. Les effets négatifs peuvent résulter de la variation de l'échantillonnage, de la redondance ou d'un signal instable.

| Pli | Bloc | Perte d’AP | Écart-type de l’AP | Perte d’AUC | Hausse du Brier |
| --- | --- | --- | --- | --- | --- |
| 2017 | funding_history | 0.1651 | 0.0169 | 0.0827 | 0.0264 |
| 2016 | funding_history | 0.1206 | 0.0101 | 0.0736 | 0.0216 |
| 2017 | investor_disclosures | 0.0180 | 0.0083 | 0.0077 | 0.0027 |
| 2017 | offering_amounts | 0.0166 | 0.0047 | 0.0100 | 0.0026 |
| 2017 | entity_type | 0.0157 | 0.0034 | 0.0208 | 0.0053 |
| 2017 | Industrie | 0.0146 | 0.0063 | 0.0167 | 0.0039 |
| 2016 | entity_type | 0.0142 | 0.0054 | 0.0258 | 0.0057 |
| 2016 | offering_amounts | 0.0101 | 0.0047 | 0.0148 | 0.0032 |
| 2016 | state_or_country | 0.0082 | 0.0023 | 0.0041 | 0.0012 |
| 2016 | days_from_first_sale_to_filing | 0.0076 | 0.0034 | 0.0055 | 0.0012 |

## 9. Analyse SHAP

TreeExplainer a expliqué jusqu'à 500 lignes par modèle et partition. L'additivité de Per-row a été vérifiée par rapport à la marge brute de XGBoost. Les valeurs de groupe sont additionnées à travers les colonnes codées pour chaque ligne avant de calculer leur magnitude absolue moyenne. Ils décrivent la marge brute log-odds sous la formulation tree-path-dependent. La méthode est sensible aux corrélations et ne permet pas d'établir la causalité. [Documentation de l'EreeExplainer](https://shap.readthedocs.io/en/latest/generated/shap.TreeExplainer.html)

## 10. Expériences de sélection des variables

Il existe des évaluations chronologiques de la recette 22 XGBoost sur deux plis. Complet, réduit, No-history, six tailles Top-K, le support L1 et le consensus sont comparés. Top-K utilise le gain total de formation. Les moyennes de consensus sur l’entraînement seulement MI, L1, total-gain et la formation disponible SHAP rangent. La permutation chronologique held-out est un diagnostic. Le budget était limité à onze recettes par pli avec des paramètres XGBoost fixes. Leur classificateur mesuré correspond au temps d'ajustement total de 30.0 secondes. La série Top-K remplace une recherche d'élimination séquentielle dans ce protocole.

| Pli | Configuration | Nombre de groupes | Colonnes encodées | AP | ROC-AUC | Brier | Écart d’AP entraînement–validation |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 2016 | pleine | 40 | 188 | 0.5249 | 0.7743 | 0.1584 | 0.3076 |
| 2016 | réduit | 37 | 181 | 0.5272 | 0.7758 | 0.1584 | 0.3012 |
| 2016 | no_history | 33 | 171 | 0.4441 | 0.7465 | 0.1661 | 0.3569 |
| 2016 | top_10 | 10 | 53 | 0.5151 | 0.7657 | 0.1612 | 0.2675 |
| 2016 | top_15 | 15 | 62 | 0.5212 | 0.7728 | 0.1597 | 0.2962 |
| 2016 | top_20 | 20 | 145 | 0.5225 | 0.7727 | 0.1593 | 0.3045 |
| 2016 | top_25 | 25 | 154 | 0.5221 | 0.7726 | 0.1593 | 0.3130 |
| 2016 | top_30 | 30 | 175 | 0.5262 | 0.7740 | 0.1584 | 0.3099 |
| 2016 | top_35 | 35 | 183 | 0.5242 | 0.7739 | 0.1585 | 0.3052 |
| 2016 | l1_selected | 32 | 167 | 0.5267 | 0.7742 | 0.1586 | 0.3031 |
| 2016 | consensus | 20 | 146 | 0.5217 | 0.7733 | 0.1591 | 0.2934 |
| 2017 | pleine | 40 | 216 | 0.5349 | 0.7861 | 0.1498 | 0.2087 |
| 2017 | réduit | 37 | 209 | 0.5388 | 0.7879 | 0.1496 | 0.1972 |
| 2017 | no_history | 33 | 199 | 0.4563 | 0.7573 | 0.1576 | 0.2468 |
| 2017 | top_10 | 10 | 56 | 0.5255 | 0.7808 | 0.1515 | 0.1677 |
| 2017 | top_15 | 15 | 65 | 0.5301 | 0.7798 | 0.1512 | 0.1947 |
| 2017 | top_20 | 20 | 174 | 0.5365 | 0.7860 | 0.1499 | 0.1973 |
| 2017 | top_25 | 25 | 192 | 0.5364 | 0.7869 | 0.1497 | 0.2054 |
| 2017 | top_30 | 30 | 203 | 0.5348 | 0.7852 | 0.1500 | 0.2080 |
| 2017 | top_35 | 35 | 211 | 0.5396 | 0.7882 | 0.1493 | 0.2034 |
| 2017 | l1_selected | 37 | 211 | 0.5414 | 0.7887 | 0.1489 | 0.1968 |
| 2017 | consensus | 20 | 174 | 0.5352 | 0.7866 | 0.1496 | 0.1876 |

## 11. Stabilité des caractéristiques

Le tableau de stabilité montre funding-history et les caractéristiques de classement par degré de consensus moyen, écart-type de classement, fréquence de sélection two-fold L1 et fréquence Top-20. Le drapeau prior-funding partage le groupe prior-round-count. Deux fenêtres ne donnent que trois valeurs possibles de selection-frequency. Corrélation des grades, le chevauchement de Jaccard et l'accord de signature fournissent des contrôles complémentaires.

| Groupe | Rang moyen du consensus | Écart-type du rang du consensus | Fréquence de sélection L1 | Fréquence Top-20 |
| --- | --- | --- | --- | --- |
| previous_round_count | 2.5000 | 0.0000 | 1.0000 | 1.0000 |
| Industrie | 3.8750 | 0.5303 | 1.0000 | 1.0000 |
| days_since_last_round | 6.7500 | 0.7071 | 1.0000 | 1.0000 |
| director_count | 7.7500 | 2.1213 | 1.0000 | 1.0000 |
| previous_reported_funding | 12.1875 | 0.9723 | 0.0000 | 1.0000 |
| company_age | 13.5000 | 1.0607 | 1.0000 | 1.0000 |
| amount_sold | 14.3750 | 0.8839 | 1.0000 | 1.0000 |
| investor_count | 15.2500 | 2.1213 | 1.0000 | 1.0000 |
| funding_completion_rate | 15.3750 | 3.7123 | 1.0000 | 1.0000 |
| previous_average_round_amount | 17.6875 | 7.5130 | 0.0000 | 0.5000 |

| Mesure | Comparaison | Valeur |
| --- | --- | --- |
| rank_spearman | rank_mutual_information | 0.9456 |
| rank_spearman | rank_total_gain | 0.9274 |
| rank_spearman | rank_l1_strength | 0.8213 |
| rank_spearman | rank_mean_abs_shap | 0.8550 |
| rank_spearman | consensus_rank | 0.9094 |
| rank_spearman | rank_top_k | 0.9274 |
| group_jaccard | pleine | 1.0000 |
| group_jaccard | réduit | 1.0000 |
| group_jaccard | no_history | 1.0000 |
| group_jaccard | top_10 | 0.6667 |
| group_jaccard | top_15 | 0.7647 |
| group_jaccard | top_20 | 0.9048 |
| group_jaccard | top_25 | 0.9231 |
| group_jaccard | top_30 | 1.0000 |
| group_jaccard | top_35 | 1.0000 |
| group_jaccard | l1_selected | 0.8649 |
| group_jaccard | consensus | 0.9048 |
| l1_surviving_sign_agreement | C=0.001 | 1.0000 |
| l1_surviving_sign_agreement | C=0.01 | 1.0000 |
| l1_surviving_sign_agreement | C=0.1 | 0.9362 |
| l1_surviving_sign_agreement | C=1 | 0.8793 |
| l1_surviving_sign_agreement | C=10 | 0.8027 |
| rank_spearman | held_out_permutation_blocks | 0.3415 |
| rank_spearman | held_out_grouped_shap | 0.9090 |

## 12. Comparaison des performances du modèle

Le modèle Full reproduit donne AP 0.5326 sur la validation principale. Seules les recettes présélectionnées et les références complètes ont été adaptées pour cette comparaison. Les configurations restantes sont signalées sur les fenêtres internes. La régression logistique utilise la même liste de groupes avec son préprocesseur linéaire original.

| Modèle | Nombre de groupes | Colonnes encodées | AP en entraînement | AP | Δ AP | ROC-AUC | Brier | Écart d’AP entraînement–validation |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| xgboost_full | 40 | 247 | 0.6507 | 0.5326 | 0.0000 | 0.7911 | 0.1445 | 0.1180 |
| xgboost_l1_selected | 39 | 246 | 0.6461 | 0.5314 | -0.0012 | 0.7910 | 0.1446 | 0.1147 |
| xgboost_top_20 | 20 | 205 | 0.6401 | 0.5289 | -0.0038 | 0.7898 | 0.1450 | 0.1112 |
| logistic_full | 40 | 247 | 0.5466 | 0.5050 | -0.0276 | 0.7772 | 0.1486 | 0.0415 |
| logistic_l1_selected | 39 | 246 | 0.5466 | 0.5050 | -0.0276 | 0.7771 | 0.1486 | 0.0415 |
| logistic_top_20 | 20 | 205 | 0.5440 | 0.5032 | -0.0294 | 0.7762 | 0.1489 | 0.0408 |

## 13. Complexité et analyse pareto

L'ensemble non dominé maximise la moyenne interne AP tout en minimisant les groupes sources, Brier, les feuilles totales, le temps d'ajustement et la gamme AP à travers les plis. Parmi les ajustements non dominés dans la tolérance AP, l'option plus simple doit également avoir la plage de pli AP dans 0.010 de la gamme leader. Les tolérances sont des limites opérationnelles et n'établissent pas d'équivalence statistique.

| Configuration | Groupes | Colonnes encodées | AP | ROC-AUC | Brier | Ajustement (s) | Feuilles | Étendue de l’AP entre plis | Écart | pareto |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| l1_selected | 34.5000 | 189.0000 | 0.5340 | 0.7815 | 0.1537 | 1.5250 | 6950.5000 | 0.0147 | 0.2499 | Vrai |
| réduit | 37.0000 | 195.0000 | 0.5330 | 0.7818 | 0.1540 | 1.4618 | 6868.0000 | 0.0117 | 0.2492 | Vrai |
| top_35 | 35.0000 | 197.0000 | 0.5319 | 0.7811 | 0.1539 | 1.5115 | 6919.0000 | 0.0154 | 0.2543 | Vrai |
| top_30 | 30.0000 | 189.0000 | 0.5305 | 0.7796 | 0.1542 | 1.5180 | 7036.5000 | 0.0087 | 0.2589 | Vrai |
| pleine | 40.0000 | 202.0000 | 0.5299 | 0.7802 | 0.1541 | 1.5699 | 6961.0000 | 0.0099 | 0.2582 | Vrai |
| top_20 | 20.0000 | 159.5000 | 0.5295 | 0.7793 | 0.1546 | 1.3439 | 7142.5000 | 0.0140 | 0.2509 | Vrai |
| top_25 | 25.0000 | 173.0000 | 0.5292 | 0.7797 | 0.1545 | 1.4212 | 7116.5000 | 0.0143 | 0.2592 | Vrai |
| consensus | 20.0000 | 160.0000 | 0.5285 | 0.7800 | 0.1543 | 1.2692 | 6922.0000 | 0.0135 | 0.2405 | Vrai |
| top_15 | 15.0000 | 63.5000 | 0.5256 | 0.7763 | 0.1554 | 1.0185 | 7581.0000 | 0.0089 | 0.2455 | Vrai |
| top_10 | 10.0000 | 54.5000 | 0.5203 | 0.7732 | 0.1564 | 0.8927 | 7186.5000 | 0.0105 | 0.2176 | Vrai |
| no_history | 33.0000 | 185.0000 | 0.4502 | 0.7519 | 0.1619 | 1.4532 | 6850.5000 | 0.0122 | 0.3018 | Vrai |

| Tolérance | Meilleure AP | Choix parcimonieux | Écart d’AP |
| --- | --- | --- | --- |
| 0.0020 | l1_selected | l1_selected | 0.0000 |
| 0.0050 | l1_selected | top_20 | 0.0045 |
| 0.0100 | l1_selected | top_15 | 0.0084 |

## 14. Incertitude statistique

Il y a des répliques de bootstrap appariées 300 au niveau de l'émetteur. Chaque tirage conserve tous les enregistrements d'un échantillon CIK. Ces intervalles percentiles condition sur les prédictions fixes et les choix du modèle. Ils ne tiennent pas compte des chocs temporels communs, du réaménagement ou de l'utilisation antérieure de 2020–2021. Un intervalle couvrant zéro n'établit pas l'équivalence.

| Modèle ou contraste | Métrique | Borne basse | Borne haute |
| --- | --- | --- | --- |
| xgboost_l1_selected moins xgboost_full_standard_no_year | roc_auc | -0.0013 | 0.0010 |
| xgboost_l1_selected moins xgboost_full_standard_no_year | average_precision | -0.0031 | 0.0008 |
| xgboost_l1_selected moins xgboost_full_standard_no_year | Brier | -0.0001 | 0.0004 |
| xgboost_top_20 moins xgboost_full_standard_no_year | roc_auc | -0.0028 | 0.0001 |
| xgboost_top_20 moins xgboost_full_standard_no_year | average_precision | -0.0065 | -0.0012 |
| xgboost_top_20 moins xgboost_full_standard_no_year | Brier | 0.0001 | 0.0008 |
| logistic_full moins xgboost_full_standard_no_year | roc_auc | -0.0174 | -0.0099 |
| logistic_full moins xgboost_full_standard_no_year | average_precision | -0.0345 | -0.0204 |
| logistic_full moins xgboost_full_standard_no_year | Brier | 0.0031 | 0.0050 |
| logistic_l1_selected moins xgboost_full_standard_no_year | roc_auc | -0.0174 | -0.0099 |
| logistic_l1_selected moins xgboost_full_standard_no_year | average_precision | -0.0344 | -0.0203 |
| logistic_l1_selected moins xgboost_full_standard_no_year | Brier | 0.0031 | 0.0050 |
| logistic_top_20 moins xgboost_full_standard_no_year | roc_auc | -0.0185 | -0.0106 |
| logistic_top_20 moins xgboost_full_standard_no_year | average_precision | -0.0367 | -0.0223 |
| logistic_top_20 moins xgboost_full_standard_no_year | Brier | 0.0035 | 0.0053 |

## 15. Interprétation financière

La différence entre Full et No-history dans la moyenne interne AP est +0.0797. La récurrence de financements antérieurs peut refléter une activité d'émetteur répétée ou une propension à déclarer. Les montants actuels, les montants déjà vendus et le compte de l'investisseur décrivent la transaction à la date de dépôt. L'âge, la forme juridique, la gouvernance, le secteur et la compétence des émetteurs caractérisent la capacité, le contexte d'enregistrement et la composition des cohortes. Les valeurs manquantes peuvent décrire si une mesure financière est applicable ou si un détail a été divulgué. Co-movement entre ces champs limite l'interprétation de toute importance isolée.

## 16. Configurations des fonctionnalités sélectionnées

Les recettes figées sont **l1_selected, top_20**. Les classements sur l’entraînement complet Top-10, Top-15 et Top-20 non ajustés sont imbriqués dans la liste ci-dessous. L'adhésion à la recette Dependency-closed est enregistrée séparément.

- Classements 1–10 — entity_type, previous_reported_funding, previous_average_round_amount, industrie, previous_round_count, days_since_first_observed_round, days_since_last_round, director_count, amount_sold, investor_count.
- Classements 11–15 — average_investment, offering_amount, minimum_investment, incorporation_jurisdiction, company_age.
- Classements 16–20 — state_or_country, days_from_first_sale_to_filing, funding_completion_rate, executive_count, amount_remaining.

### l1_selected
- ** Caractéristiques de l'entreprise** — entity_type, incorporation_age_category, revenue_range, company_age.
- **Caractéristiques financières** — offering_amount, amount_sold, amount_remaining, minimum_investment, investor_count, nonaccredited_investor_count, sales_commission, finders_fee, has_nonaccredited_investors, funding_completion_rate, average_investment, nonaccredited_investor_share, commission_share.
- ** Historique du financement** — previous_round_count, previous_reported_funding, previous_average_round_amount, days_since_last_round, days_since_first_observed_round, previous_single_round_amount, funding_growth_rate.
- **Caractéristiques géographiques et sectorielles** — industrie, state_or_country, incorporation_jurisdiction.
- **Gouvernance** — proceeds_for_related_persons, related_person_count, executive_count, director_count, promoter_count, issuer_count.
- **Caractéristiques d'offre** — offering_over_one_year, includes_debt, includes_options, includes_acquirable_securities, includes_other_securities, filing_month.
- **Indicateurs de manque et de qualité des données** — Les indicateurs dépendent des champs sources retenus et du préprocesseur documenté.
- ** Groupes canoniques exclus** — days_from_first_sale_to_filing.

### top_20
- ** Caractéristiques de l'entreprise** — entity_type, company_age.
- **Caractéristiques financières** — offering_amount, amount_sold, amount_remaining, minimum_investment, investor_count, funding_completion_rate, average_investment.
- ** Historique du financement** — previous_round_count, previous_reported_funding, previous_average_round_amount, days_since_last_round, days_since_first_observed_round.
- **Caractéristiques géographiques et sectorielles** — industrie, state_or_country, incorporation_jurisdiction.
- **Gouvernance** — executive_count, director_count.
- **Caractéristiques d'offre** — days_from_first_sale_to_filing.
- **Indicateurs de manque et de qualité des données** — Les indicateurs dépendent des champs sources retenus et du préprocesseur documenté.
- ** Groupes canoniques exclus** — commission_share, filing_month, finders_fee, funding_growth_rate, has_nonaccredited_investors, includes_acquirable_securities, includes_debt, includes_options, includes_other_securities, incorporation_age_category, issuer_count, nonaccredited_investor_count, nonaccredited_investor_share, offering_over_one_year, previous_single_round_amount, proceeds_for_related_persons, promoter_count, related_person_count, revenue_range, sales_commission.


## 17. Limites

La taille de l'entraînement pliable est modeste et limitée aux premières années. La gamme AP est sensible aux taux de base et à la composition temporelle. L'absence historique structurelle diffère d'un véritable premier événement de collecte de fonds. Les contraintes de groupe dur peuvent conserver les domaines connexes conjointement. Le temps d'ajustement mesuré dépend de la charge et du matériel. Les résultats de la SEC et les comparaisons de validation antérieures limitent les allégations concernant la généralisation.

## 18. Recommandations pour le réglage de l'hyperparamètre

Reportez seulement les recettes figées dans la section 16. Utilisez la validation vers l'avant purgée pour régler une grille de paramètres limitée et évaluer la qualité de probabilité sur une fenêtre autorisée plus tard. Gardez le choix du seuil à l'écart du classement. Revisiter les attributions corrélées avant toute suppression définitive.

## 19. Conclusion

La validation temporelle interne présélectionne **l1_selected** et **top_20**. Top-20 conserve 20 groupes sur 40 et 205 colonnes sur 247. En validation principale, son AP varie de −0,0038 et son Brier de +0,0005. Son écart d’AP passe de 0,1180 à 0,1112. L1, en tête en interne, conserve 39 groupes et atteint 0,5314 d’AP en validation. Les deux configurations permettent de comparer compacité et capacité. Le test 2024 reste réservé jusqu’au gel.

- [Résultats du pli interne](tables/internal_cv_results.csv)
- [Fonctions sélectionnées](tables/selected_features.csv)
- [Comparaison de modèles](tables/model_comparison.csv)
- [Intervalles de confiance séparés](tables/confidence_intervals.csv)
- [Pareto frontier](figures/pareto_frontier.png)
