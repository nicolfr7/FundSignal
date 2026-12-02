# Apprentissage automatique avancé pour le financement ultérieur de SEC Form D

## 1. Introduction

Cette expérience mesure si des modèles d’arbres non linéaires améliorent la prévision d’un dépôt SEC Form D éligible dans les 24 mois calendaires. La cible porte sur le dépôt observé. Les financements non couverts et les opérations réparties entre plusieurs numéros restent des limites.

## 2. Méthodologie expérimentale

Les 18 combinaisons principales croisent la famille, les variables et la pondération. Six variantes Full appariées retirent l’année de dépôt, pour les deux pondérations de chaque famille. Dummy Prior donne une référence constante. Les probabilités des modèles de référence sont relues après vérification des identifiants, des labels et des paramètres. Le seuil commun est 0,5. L’AP pondère la précision par les incréments de rappel, la ROC-AUC mesure la discrimination et le Brier l’erreur quadratique des probabilités.

| Partition | lignes | Première date | Dernière date | Dernière échéance |
| --- | --- | --- | --- | --- |
| train | 47935 | 2013-01-02 | 2017-12-29 | 2019-12-29 |
| purge_before_validation | 21325 | 2018-01-02 | 2019-12-31 | 2021-12-31 |
| validation | 22811 | 2020-01-02 | 2021-12-30 | 2023-12-30 |
| purge_before_test | 22225 | 2022-01-03 | 2023-12-29 | 2025-12-29 |
| essai | 7006 | 2024-01-02 | 2024-09-27 | 2026-09-27 |

Les dates limites de formation et de validation précédent les prochaines dates d'évaluation. Les lignes de purge et la réserve 2024 ne fournissent aucun exemple supervisé. L'alignement de la ligne de base et les empreintes de source ont été vérifiés. Le préprocesseur d'arbre conserve les imputations train-fitted et les niveaux one-hot. Complet, réduit et No-history contiennent des colonnes encodées 248, 242 et 231, et Complet sans année contient 247.

## 3. Arbre de décision

L'arbre Gini utilise la profondeur au plus 8, une taille de fraction minimale de 50 et une taille minimale de feuille de 25. L'arbre AP-leading est decision_tree_full_balanced, avec la profondeur réelle 8 et les feuilles 178. Son AP est 0.5697 en train et 0.4908 en validation. La racine utilise `numeric__previous_reported_funding` à 276.5. Le tableau des chiffres et des règles expose les trois premiers niveaux et la formation compte.

## 4. Forêt aléatoire

La forêt a une moyenne d'arbres piégés 300 avec une profondeur maximale de 15 et square-root. La forêt AP-leading est random_forest_full_balanced. Sa validation AP diffère de l'arbre unique principal par +0.0304. Son écart entraînement–validation AP est +0.1388. La stabilité est examinée au cours des années de validation et les dessins de bootstrap issuer-cluster. Cette expérience fixed-seed n'estime pas la variabilité de la mise en conformité avec d'autres semences forestières.

## 5. XGBoost

Le booster d'histogramme utilise des arbres 400 et le taux d'apprentissage, la profondeur, l'échantillonnage et la régularisation prescrits. Il utilise CPU avec au plus des fils 4 et aucun arrêt précoce validation-driven. Le poids positif équilibré est 2.8128, calculé à partir du rapport negative-to-positive sur l’entraînement. Les entrées de flotteurs denses32 préservent des zéros significatifs, y compris des indicateurs et des zéros structurels. Une matrice clairsemée est conservée pour les autres estimateurs d'arbres. [Documentation XGBoost sur les entrées clairsemées](https://xgboost.readthedocs.io/en/stable/faq.html)

Le modèle AP-leading boosté est xgboost_full_standard. Son train AP est 0.6537 et la validation AP est 0.5302.

## 6. Comparaison de modèles

| Modèle | ROC-AUC | AP | Précision | Rappel | F1 | Brier | Perte logarithmique |
| --- | --- | --- | --- | --- | --- | --- | --- |
| dummy_prior | 0.5000 | 0.2364 | 0.0000 | 0.0000 | 0.0000 | 0.1812 | 0.5487 |
| full_standard | 0.7775 | 0.5060 | 0.6104 | 0.2092 | 0.3116 | 0.1484 | 0.4508 |
| decision_tree_full_balanced | 0.7720 | 0.4908 | 0.3866 | 0.7925 | 0.5197 | 0.1930 | 0.5756 |
| random_forest_full_balanced | 0.7866 | 0.5212 | 0.3822 | 0.8376 | 0.5249 | 0.1868 | 0.5373 |
| xgboost_full_standard | 0.7904 | 0.5302 | 0.6153 | 0.2459 | 0.3514 | 0.1446 | 0.4353 |

| Périmètre | Métrique | Modèle | Valeur |
| --- | --- | --- | --- |
| Primaire avancée | average_precision | xgboost_full_standard | 0.5302 |
| Tous les modèles et les ajustements de sensibilité | average_precision | xgboost_full_standard_no_year | 0.5326 |
| Primaire avancée | roc_auc | xgboost_full_standard | 0.7904 |
| Tous les modèles et les ajustements de sensibilité | roc_auc | xgboost_full_standard_no_year | 0.7911 |
| Primaire avancée | f1 | xgboost_full_balanced | 0.5309 |
| Tous les modèles et les ajustements de sensibilité | f1 | xgboost_full_balanced_no_year | 0.5310 |
| Primaire avancée | Brier | xgboost_full_standard | 0.1446 |
| Tous les modèles et les ajustements de sensibilité | Brier | xgboost_full_standard_no_year | 0.1445 |

Le modèle principal de l'arbre primaire par AP est **xgboost_full_standard**. Versus Full Standard La régression logistique, ses changements AP par +0.0242 (+4.78%), ROC-AUC par +0.0129, précision par +0.0049, et Brier par -0.0038. Le choix du modèle dépend du fait que le cas d'utilisation priorise le classement, les estimations de probabilité ou la classification sous une contrainte d'exploitation explicite. Voir le tableau global pour toutes les conceptions et changements relatifs.

## 7. Analyse de l'équilibre de classe

La prévalence positive est 26.23% dans l’entraînement et 23.64% dans la validation. La pondération déplace le point d'exploitation de la classification et peut modifier le classement et l'calibration. Les différences ci-dessous soustraitent l'ajustement de la norme correspondante de sa contrepartie équilibrée.

| Modèle | Référence | Δ ROC-AUC | Δ AP | Δ F1 | Δ Rappel | Δ Brier | Δ Précision | Δ FP |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| decision_tree_full_balanced | decision_tree_full_standard | 0.0018 | 0.0055 | 0.1815 | 0.5518 | 0.0422 | -0.1817 | 5796 |
| decision_tree_reduced_balanced | decision_tree_reduced_standard | 0.0008 | 0.0021 | 0.1654 | 0.5268 | 0.0431 | -0.1731 | 5595 |
| decision_tree_no_history_balanced | decision_tree_no_history_standard | -0.0057 | -0.0119 | 0.3107 | 0.6957 | 0.0512 | -0.2020 | 7314 |
| random_forest_full_balanced | random_forest_full_standard | 0.0014 | 0.0004 | 0.2137 | 0.6334 | 0.0405 | -0.2720 | 6720 |
| random_forest_reduced_balanced | random_forest_reduced_standard | 0.0009 | -0.0012 | 0.2111 | 0.6345 | 0.0414 | -0.2731 | 6757 |
| random_forest_no_history_balanced | random_forest_no_history_standard | -0.0023 | -0.0060 | 0.3443 | 0.7417 | 0.0429 | -0.2500 | 7424 |
| xgboost_full_balanced | xgboost_full_standard | -0.0007 | -0.0002 | 0.1796 | 0.5401 | 0.0368 | -0.2145 | 5507 |
| xgboost_reduced_balanced | xgboost_reduced_standard | -0.0012 | -0.0010 | 0.1852 | 0.5509 | 0.0377 | -0.2104 | 5603 |
| xgboost_no_history_balanced | xgboost_no_history_standard | -0.0005 | -0.0008 | 0.2934 | 0.6677 | 0.0395 | -0.2081 | 6707 |

## 8. Étude historique sur l'ablation du financement

| Modèle | Référence | Δ ROC-AUC | Δ AP | Δ F1 | Δ Rappel | Δ Brier |
| --- | --- | --- | --- | --- | --- | --- |
| decision_tree_full_standard | decision_tree_no_history_standard | 0.0279 | 0.0606 | 0.1522 | 0.1292 | -0.0060 |
| decision_tree_full_balanced | decision_tree_no_history_balanced | 0.0354 | 0.0780 | 0.0231 | -0.0146 | -0.0149 |
| random_forest_full_standard | random_forest_no_history_standard | 0.0245 | 0.0585 | 0.1432 | 0.1070 | -0.0066 |
| random_forest_full_balanced | random_forest_no_history_balanced | 0.0282 | 0.0649 | 0.0126 | -0.0013 | -0.0090 |
| xgboost_full_standard | xgboost_no_history_standard | 0.0302 | 0.0720 | 0.1346 | 0.1127 | -0.0080 |
| xgboost_full_balanced | xgboost_no_history_balanced | 0.0300 | 0.0726 | 0.0208 | -0.0148 | -0.0106 |

Pour comparaison, la régression logistique Full Standard gagne 0.0827 AP sur sa conception no-history. Les contrastes d'arbres utilisent des poids appariés et les mêmes classements de validation. Une différence mesure l'information différentielle pour le modèle spécifié et la conception codée.

## 9. Sensibilité à l’année de dépôt

Le préprocesseur complet est réaménagé à l'aide d'un train dont l'année est retirée. Les différences soustrèrent le modèle correspondant avec l'année. Les comparaisons des arbres utilisent les mêmes graines et les mêmes hyperparamètres après enlèvement. Un seul changement dans les colonnes disponibles peut également affecter quelles variables sont échantillonnées à une fraction.

| Modèle | Référence | Δ ROC-AUC | Δ AP | Δ F1 | Δ Rappel | Δ Brier |
| --- | --- | --- | --- | --- | --- | --- |
| decision_tree_full_standard_no_year | decision_tree_full_standard | 0.0004 | 0.0011 | 0.0034 | 0.0032 | -0.0001 |
| decision_tree_full_balanced_no_year | decision_tree_full_balanced | -0.0004 | -0.0007 | -0.0006 | -0.0080 | 0.0002 |
| random_forest_full_standard_no_year | random_forest_full_standard | -0.0005 | 0.0001 | 0.0065 | 0.0061 | 0.0001 |
| random_forest_full_balanced_no_year | random_forest_full_balanced | -0.0004 | -0.0007 | 0.0007 | 0.0037 | 0.0013 |
| xgboost_full_standard_no_year | xgboost_full_standard | 0.0008 | 0.0025 | 0.0140 | 0.0132 | -0.0001 |
| xgboost_full_balanced_no_year | xgboost_full_balanced | 0.0013 | 0.0020 | 0.0000 | 0.0072 | 0.0017 |

## 10. Importance des variables

L'importance autochtone est rapportée pour chaque arbre en forme. L'arbre de décision et la forêt aléatoire rapportent la réduction des impuretés. Les rapports XGBoost signifient un gain entre les fractions à l'aide de la fonctionnalité. Les valeurs normalisées résumées permettent le regroupement within-model, avec différentes définitions selon les familles. Les scores d'impureté peuvent favoriser les entrées high-cardinality. Les signaux corrélés peuvent partager ou se substituer à l'importance de l'autre.

Les estimations de AP-loss permutent chaque champ codé en groupe, y compris toutes les colonnes one-hot pour une catégorie de source. Ils utilisent les mêmes lignes de validation 6,000 et les mêmes permutations 3 par champ pour le leader AP de chaque famille. Les écarts types ne reflètent que la variabilité de la permutation. Les cartes de terrain et les estimateurs sauvegardés supportent une future analyse SHAP.

| Modèle | Variable source | Perte moyenne d’AP | Écart-type de perte d’AP |
| --- | --- | --- | --- |
| decision_tree_full_balanced | previous_reported_funding | 0.1607 | 0.0059 |
| xgboost_full_standard | previous_round_count | 0.0621 | 0.0101 |
| decision_tree_full_balanced | previous_round_count | 0.0588 | 0.0012 |
| decision_tree_full_balanced | entity_type | 0.0412 | 0.0025 |
| decision_tree_full_balanced | days_since_last_round | 0.0327 | 0.0041 |
| random_forest_full_balanced | days_since_last_round | 0.0268 | 0.0006 |
| xgboost_full_standard | days_since_last_round | 0.0260 | 0.0016 |
| random_forest_full_balanced | previous_round_count | 0.0235 | 0.0043 |
| xgboost_full_standard | Industrie | 0.0171 | 0.0009 |
| xgboost_full_standard | previous_reported_funding | 0.0154 | 0.0016 |
| xgboost_full_standard | entity_type | 0.0125 | 0.0025 |
| random_forest_full_balanced | previous_reported_funding | 0.0112 | 0.0019 |
| decision_tree_full_balanced | Industrie | 0.0106 | 0.0009 |
| random_forest_full_balanced | entity_type | 0.0102 | 0.0015 |
| decision_tree_full_balanced | related_person_count | 0.0091 | 0.0043 |
| random_forest_full_balanced | days_since_first_observed_round | 0.0088 | 0.0018 |
| decision_tree_full_balanced | incorporation_jurisdiction | 0.0086 | 0.0012 |
| xgboost_full_standard | days_since_first_observed_round | 0.0082 | 0.0005 |
| xgboost_full_standard | previous_average_round_amount | 0.0081 | 0.0010 |
| random_forest_full_balanced | Industrie | 0.0050 | 0.0007 |
| random_forest_full_balanced | previous_average_round_amount | 0.0049 | 0.0019 |

Pour les champs d'intérêt du financement et de l'émetteur, les pertes moyennes par groupe AP sont:

| Variable source | decision_tree_full_balanced | random_forest_full_balanced | xgboost_full_standard |
| --- | --- | --- | --- |
| previous_round_count | 0.0588 | 0.0235 | 0.0621 |
| has_previous_funding | 0.0000 | 0.0042 | 0.0000 |
| previous_reported_funding | 0.1607 | 0.0112 | 0.0154 |
| days_since_last_round | 0.0327 | 0.0268 | 0.0260 |
| company_age | 0.0014 | 0.0006 | 0.0000 |
| amount_sold | 0.0050 | -0.0020 | 0.0025 |
| investor_count | -0.0000 | 0.0001 | 0.0019 |
| director_count | 0.0005 | 0.0014 | 0.0023 |
| Industrie | 0.0106 | 0.0050 | 0.0171 |

## 11. Étalonnage de probabilité

| Modèle | Prévalence | Probabilité moyenne | Brier | Perte logarithmique |
| --- | --- | --- | --- | --- |
| dummy_prior | 0.2364 | 0.2623 | 0.1812 | 0.5487 |
| full_standard | 0.2364 | 0.2252 | 0.1484 | 0.4508 |
| decision_tree_full_balanced | 0.2364 | 0.4185 | 0.1930 | 0.5756 |
| random_forest_full_balanced | 0.2364 | 0.4226 | 0.1868 | 0.5373 |
| xgboost_full_standard | 0.2364 | 0.2449 | 0.1446 | 0.4353 |

Les bacs de probabilité sont approximativement des déciles soumis à des liens de pointage. Le classifieur naïf précédent utilise la prévalence de l’entraînement. Les scores équilibrés reflètent des pondérations de formation modifiées, de sorte qu'ils peuvent s'écarter du taux de classement de validation observé. Le tableau de calibration contient les nombres de bacs, les plages de scores et les résultats observés. Aucun recalibrage de probabilité n'a été installé.

## 12. Analyse des seuils

La seuil primaire reste 0.5. Le seuil de balayage indique le rappel, la précision, F1, la spécificité, la précision équilibrée et le nombre d'erreurs. La comparaison ci-dessous trouve le rappel réalisable le plus proche de 0.5. Une correspondance exacte peut ne pas être possible avec des scores à égalité. Ces points utilisent des labels de validation et sont descriptifs.

| Modèle | Seuil | Rappel | Précision | FP | FN |
| --- | --- | --- | --- | --- | --- |
| decision_tree_full_standard | 0.3916 | 0.5615 | 0.4371 | 3900 | 2365 |
| decision_tree_full_balanced | 0.6338 | 0.4378 | 0.4765 | 2594 | 3032 |
| random_forest_full_standard | 0.3732 | 0.5001 | 0.4679 | 3067 | 2696 |
| random_forest_full_balanced | 0.6118 | 0.5001 | 0.4710 | 3029 | 2696 |
| xgboost_full_standard | 0.3763 | 0.5001 | 0.4836 | 2880 | 2696 |
| xgboost_full_balanced | 0.6221 | 0.5001 | 0.4820 | 2898 | 2696 |

## 13. Généralisation et analyse des sous-groupes

Le tableau montre xgboost_full_standard par année, les chevauchements entre les émetteurs de trains, les antécédents de financement et l'industrie suffisamment représentée. Les émetteurs absents de l’entraînement peuvent toujours avoir l'historique pre-filing. Dans 2020 et 2021, AP est 0.5777 et 0.4895. La prévalence de la classe passe de 26.29% à 21.64%. Comparer le classement et la prévalence conjointement.

| Segment | Groupe | Effectif | Prévalence | ROC-AUC | AP | Brier |
| --- | --- | --- | --- | --- | --- | --- |
| issuer_overlap | Vus dans l’entraînement | 3424 | 0.4001 | 0.7075 | 0.6535 | 0.2057 |
| issuer_overlap | Absent de l’entraînement | 19387 | 0.2075 | 0.7963 | 0.4785 | 0.1338 |
| Historique | Financement précédemment observé | 7719 | 0.4081 | 0.6797 | 0.6196 | 0.2160 |
| Historique | Aucun financement précédemment observé | 15092 | 0.1486 | 0.8001 | 0.3427 | 0.1081 |
| année | 2020 | 9824 | 0.2629 | 0.8014 | 0.5777 | 0.1504 |
| année | 2021 | 12987 | 0.2164 | 0.7806 | 0.4895 | 0.1402 |
| Industrie | Autres technologies | 5377 | 0.3314 | 0.6306 | 0.4662 | 0.2101 |
| Industrie | Autres | 5188 | 0.3196 | 0.7397 | 0.5772 | 0.1825 |
| Industrie | Commerce | 2147 | 0.0205 | 0.6923 | 0.1281 | 0.0190 |
| Industrie | Résidentiel | 1453 | 0.0275 | 0.7044 | 0.1175 | 0.0258 |
| Industrie | Autres soins de santé | 1357 | 0.2727 | 0.6543 | 0.4133 | 0.1881 |
| Industrie | Autres biens immobiliers | 1331 | 0.0338 | 0.7992 | 0.3391 | 0.0270 |
| Industrie | Biotechnologie | 1112 | 0.3354 | 0.6266 | 0.4925 | 0.2126 |
| Industrie | REITS et Finances | 882 | 0.0272 | 0.9344 | 0.4840 | 0.0188 |
| Industrie | Investir | 739 | 0.1543 | 0.8892 | 0.7596 | 0.0684 |
| Industrie | Industrie manufacturière | 373 | 0.2922 | 0.7108 | 0.5632 | 0.1769 |
| Industrie | Commerce de détail | 353 | 0.2946 | 0.6666 | 0.4376 | 0.1940 |
| Industrie | Produits pharmaceutiques | 337 | 0.3234 | 0.7036 | 0.5633 | 0.1940 |
| Industrie | Autres services bancaires et financiers | 319 | 0.3103 | 0.7171 | 0.5301 | 0.1869 |

## 14. Incertitude statistique

Intervalles utiliser 300 apparié issuer-level bootstrap répliques avec la semence fixe 42. L'unité de rééchantillonnage est CIK, et tous ses enregistrements de validation sont conservés ensemble. Ces intervalles de condition sur les modèles montés et sélectionnés et n'incluent pas les chocs time-wide ou l'incertitude model-refitting. Ils décrivent l'ensemble de validation partagée après l'identification des chefs de famille.

| Modèle ou contraste | Métrique | Émetteurs | Réplications | Borne basse | Borne haute |
| --- | --- | --- | --- | --- | --- |
| decision_tree_full_balanced moins full_standard | roc_auc | 19833 | 300 | -0.0105 | -0.0010 |
| decision_tree_full_balanced moins full_standard | average_precision | 19833 | 300 | -0.0233 | -0.0078 |
| random_forest_full_balanced moins full_standard | roc_auc | 19833 | 300 | 0.0051 | 0.0125 |
| random_forest_full_balanced moins full_standard | average_precision | 19833 | 300 | 0.0074 | 0.0241 |
| xgboost_full_standard moins full_standard | roc_auc | 19833 | 300 | 0.0092 | 0.0162 |
| xgboost_full_standard moins full_standard | average_precision | 19833 | 300 | 0.0174 | 0.0314 |
| xgboost_full_standard_no_year moins full_standard | roc_auc | 19833 | 300 | 0.0096 | 0.0170 |
| xgboost_full_standard_no_year moins full_standard | average_precision | 19833 | 300 | 0.0195 | 0.0335 |

On trouvera ci-dessous des intervalles de modèles individuels, avant de prendre des différences appariées.

| Modèle ou contraste | Métrique | Borne basse | Borne haute |
| --- | --- | --- | --- |
| full_standard | roc_auc | 0.7703 | 0.7848 |
| full_standard | average_precision | 0.4843 | 0.5251 |
| full_standard | f1 | 0.2867 | 0.3325 |
| full_standard | Brier | 0.1453 | 0.1514 |
| decision_tree_full_balanced | roc_auc | 0.7649 | 0.7788 |
| decision_tree_full_balanced | average_precision | 0.4707 | 0.5108 |
| decision_tree_full_balanced | f1 | 0.5088 | 0.5310 |
| decision_tree_full_balanced | Brier | 0.1903 | 0.1957 |
| random_forest_full_balanced | roc_auc | 0.7800 | 0.7936 |
| random_forest_full_balanced | average_precision | 0.5013 | 0.5424 |
| random_forest_full_balanced | f1 | 0.5140 | 0.5356 |
| random_forest_full_balanced | Brier | 0.1846 | 0.1891 |
| xgboost_full_standard | roc_auc | 0.7832 | 0.7975 |
| xgboost_full_standard | average_precision | 0.5092 | 0.5522 |
| xgboost_full_standard | f1 | 0.3292 | 0.3741 |
| xgboost_full_standard | Brier | 0.1420 | 0.1472 |
| xgboost_full_standard_no_year | roc_auc | 0.7844 | 0.7979 |
| xgboost_full_standard_no_year | average_precision | 0.5107 | 0.5545 |
| xgboost_full_standard_no_year | f1 | 0.3425 | 0.3876 |
| xgboost_full_standard_no_year | Brier | 0.1420 | 0.1469 |

## 15. Efficacité informatique

| Modèle | Ajustement (s) | Prédiction validation (s) | Taille (octets) | Arbres | Feuilles |
| --- | --- | --- | --- | --- | --- |
| decision_tree_full_balanced | 3.1899 | 0.0106 | 21307 | 1 | 178.0000 |
| random_forest_full_balanced | 38.4827 | 0.6927 | 9181921 | 300 | 168944.0000 |
| xgboost_full_standard | 8.2547 | 0.0906 | 271050 | 400 | 8527.0000 |

Les timings d'ajustement sont des secondes murales classifier-only. Les délais de prévision sont la médiane de trois passes de validation à chaud sur la représentation transformée. La taille des artefacts comprend le préprocesseur et le classificateur et utilise la sérialisation compressée. Les temps dépendent du processeur et de la charge du processus. Les ajustements logistiques existants sont référencés sans attribuer rétroactivement des temps d'entraînement non mesurés.

## 16. Interprétation financière

Les feuilles les plus grandes du principal arbre autonome illustrent les combinaisons d'historiques de financement, de montants, de calendrier et d'attributs d'émetteur associés à sa partition ajustée. La note reflète son schéma de pondération. Les seuils encodés sont sur l'échelle de prétraitement des arbres. Une scission près de 0.5 pour une variable binaire sépare la présence de l'absence. Un nombre de prior-round divisé sous un seul émetteur sépare les émetteurs qui n'ont pas observé d'opérations antérieures. Les chemins sont des descriptions conditionnelles du comportement de classement.

- 10,870 rangées de trains, score ajusté 7.8%. financement précédent déclaré <= 276.5 et société de type entité <= 0.5 et industrie autres technologies <= 0.5 et âge de l'entreprise en années <= 1.5 et catégorie d'âge d'incorporation plus de cinq ans <= 0.5 et industrie autres <= 0.5 et biotechnologie industrielle <= 0.5 et industrie autres soins de santé <= 0.5.
- 4,321 rangées de trains, scores ajustés 63.2% du financement précédent déclaré <= 276.5 et société de type entité > 0.5 et montant vendu au dépôt en USD > 3.1728e+05 et catégorie d'âge d'incorporation dans les cinq ans > 0.5 et investissement minimum <= 53684 et le taux d ' achèvement du financement > 0.43624 et taux d'achèvement du financement inconnu <= 0.5 et âge de la société en années <= 2.5.
- 2,409 rangées de trains, score ajusté 67.2%. financement précédent déclaré > 276.5 et jours depuis le dernier tour observé > 457.5 et jours depuis le dernier tour observé <= 749.5 et nombre de personnes liées > 3.5 et offrant un montant en USD <= 3.8875e+07 et état ou pays mn <= 0.5 et juridiction d'incorporation britannique columbia, canada <= 0.5 et état ou pays tn <= 0.5.

## 17. Limites

Il s'agit d'une cible d'observation définie par les dépôts admissibles. De solides antécédents peuvent refléter la récurrence du comportement de dépôt, de la couverture de déclaration et de la composition de l'émetteur. La validation temporelle s'étend sur deux ans. Les lacunes Training-to-validation sont compatibles avec le surajustement et le changement de distribution, et aucune des sources n'est isolée ici. Les points de décision correspondants et les intervalles entre les chefs de famille sont exploratoires. La fermeture finale reste scellée.

## 18. Recommandations pour l'optimisation de l'hyperparamètre

Portez le candidat non linéaire AP-leading, la régression logistique Full Standard et le candidat le plus probable dans la validation avancée purgée. Comparer des variantes peu profondes ou plus régularisées en utilisant AP et Brier, et conserver l'ablation historique. Définissez n'importe quel poids de classe ou seuil opérationnel en utilisant seulement des fractions antérieures, avec une fenêtre de calibration séparée vers l'avant. Examiner l'attribution des fonctions groupées avant la sélection finale des fonctions.

## 19. Conclusion

Dans les expériences principales, `xgboost_full_standard` obtient la meilleure AP parmi les modèles non linéaires. Il gagne +0,0242 sur la logistique et améliore aussi le Brier observé. Le contraste apparié en validation soutient sa sélection pour la suite. La réserve 2024 reste nécessaire pour évaluer la spécification finale.

- [Toutes les mesures du modèle et les gains de base](tables/model_comparison.csv)
- [Mesures de formation](tables/train_metrics.csv)
- [Ablations mixtes](tables/ablation_results.csv)
- [Intervalles d'incertitude](tables/confidence_intervals.csv)
- [Bin de calibration](tables/calibration_results.csv)
- [Courbes du ROC](figures/global_roc.png)
- [Courbes de précision–rappel](figures/global_precision_recall.png)
- [Arbre de décision](figures/decision_tree.png)
