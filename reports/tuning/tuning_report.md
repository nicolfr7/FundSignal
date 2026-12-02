# Réglage des hyperparamètres

## 1. Introduction

La cible est une déclaration Form D éligible de financement en fonds propres dans les 24 mois calendaires. Elle décrit les dépôts observés, avec une couverture incomplète des levées économiques.

## 2. Objectifs d'optimisation de l'hyperparamètre

Le critère est l’AP moyenne de deux plis temporels de même poids. L’AP pondère la précision par les incréments de rappel. La ROC-AUC complète le classement et le Brier mesure l’erreur quadratique des probabilités. Le seuil de classification reste 0,5 et le poids de la classe positive vaut un.

## 3. Méthode de validation temporelle

| Pli | Partition | lignes | Première date | Dernière date | Dernière échéance des labels | Prévalence |
| --- | --- | --- | --- | --- | --- | --- |
| 2016 | train | 8661 | 2013-01-02 00:00:00 | 2013-12-31 00:00:00 | 2015-12-31 00:00:00 | 0.2950 |
| 2016 | purge | 19362 | 2014-01-02 00:00:00 | 2015-12-31 00:00:00 | 2017-12-31 00:00:00 | 0.2584 |
| 2016 | validation | 9588 | 2016-01-04 00:00:00 | 2016-12-30 00:00:00 | 2018-12-30 00:00:00 | 0.2575 |
| 2017 | train | 18323 | 2013-01-02 00:00:00 | 2014-12-31 00:00:00 | 2016-12-31 00:00:00 | 0.2817 |
| 2017 | purge | 19288 | 2015-01-02 00:00:00 | 2016-12-30 00:00:00 | 2018-12-30 00:00:00 | 0.2523 |
| 2017 | validation | 10324 | 2017-01-03 00:00:00 | 2017-12-29 00:00:00 | 2019-12-29 00:00:00 | 0.2464 |

La date limite de l'étiquette de formation 24-calendar-month est strictement antérieure à la prochaine fenêtre de validation.
Le train principal se compose de fichiers 47,935 de 2013–2017, et la validation principale se compose de
Dépôts 22,811 à partir de 2020–2021. Les deux intervalles de purge externe sont inchangés et 2024 reste scellé.
Nous avons vérifié la recette précédente et reconstruit Top-20 et L1 en utilisant seulement la formation admissible de chaque pli
les dépôts et les labels. Les raccords de prétraitement sont fixés à l'intérieur de chaque pli.

| Recette | Pli | AP de référence | AP de l’essai 0 | Écart d’AP | Groupes identiques |
| --- | --- | --- | --- | --- | --- |
| l1_selected | 2016 | 0.5267 | 0.5267 | 0.0000 | Vrai |
| l1_selected | 2017 | 0.5414 | 0.5414 | 0.0000 | Vrai |
| top_20 | 2016 | 0.5225 | 0.5225 | 0.0000 | Vrai |
| top_20 | 2017 | 0.5365 | 0.5365 | 0.0000 | Vrai |

## 4. Définition de l'espace de recherche

| Paramètre | Échelle | Minimum | Maximum |
| --- | --- | --- | --- |
| n_estimators | Int | 100.0000 | 800.0000 |
| max_depth | Int | 2.0000 | 7.0000 |
| learning_rate | journal | 0.0100 | 0.2000 |
| min_child_weight | flotteur | 1.0000 | 30.0000 |
| sous-échantillon | flotteur | 0.5000 | 1.0000 |
| colsample_bytree | flotteur | 0.5000 | 1.0000 |
| gamma | flotteur | 0.0000 | 5.0000 |
| reg_alpha | flotteur | 0.0000 | 10.0000 |
| reg_lambda | journal | 0.1000 | 30.0000 |

L'estimateur est le modèle logistique binaire CPU histogram XGBoost. La recherche définit directement le nombre d'arbres.
Tous les raccords préservent des zéros significatifs en convertissant en float dense32 après prétraitement,
comme dans la phase feature-selection originale. L'audit zéro vérifie l'accord relatif à l'éparpillement/l'épaisseur et
l'absence de NaNs dans les matrices d'ajustement résultantes.

## 5. Optimisation bayésienne avec Optuna

Un échantillonneur TPE séquentiel propose chaque essai à partir de l'historique complété. Chaque étude commence
avec les hyperparamètres précédents. SQLite préserve les états complétés et les statistiques per-fold, y compris
des dossiers partiels pour un procès interrompu. Redémarrer récupère le budget restant. Arrêt précoce,
Le rééchantillonnage et l'optimisation class-weight sont en dehors de ce protocole.
[Optuna guide de reproductibilité](https://optuna.readthedocs.io/en/stable/faq.html)

## 6. Résultats de l'optimisation

Essais terminés : 80 pour les deux recettes. La plage de scores comprend la référence.

| Recette | Minimum | Médiane | Maximum |
| --- | --- | --- | --- |
| l1_selected | 0.5333 | 0.5416 | 0.5438 |
| top_20 | 0.5295 | 0.5415 | 0.5439 |

| Recette | Essai | n_estimators | max_depth | learning_rate | min_child_weight | subsample | colsample_bytree | gamma | reg_alpha | reg_lambda | AP | Écart-type de l’AP | Brier | Écart d’AP entraînement–validation | Feuilles |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| top_20 | 39 | 160 | 6 | 0.0289 | 15.4158 | 0.6908 | 0.9078 | 3.8257 | 3.4472 | 0.1361 | 0.5439 | 0.0024 | 0.1516 | 0.0834 | 2054.5000 |
| l1_selected | 5 | 179 | 7 | 0.0887 | 11.1926 | 0.8538 | 0.8998 | 3.2278 | 4.1460 | 5.6095 | 0.5431 | 0.0022 | 0.1515 | 0.1069 | 1213.0000 |

## 7. Importance de l'hyperparamètre

Les estimations de fANOVA décrivent la variation par rapport à la distribution étudiée. Colonnes de corrélation
sont des associations de grade avec AP interne et l'écart de validation train-train. TPE explore préférentiellement
Certaines régions et certains paramètres interagissent, ce sont donc des résultats descriptifs de sensibilité.

| Recette | Paramètre | Importance fANOVA | Corrélation avec l’AP | Corrélation avec l’écart |
| --- | --- | --- | --- | --- |
| l1_selected | gamma | 0.5163 | 0.2383 | -0.3285 |
| top_20 | gamma | 0.4303 | 0.4529 | -0.4251 |
| top_20 | n_estimators | 0.1710 | -0.3422 | 0.5355 |
| top_20 | min_child_weight | 0.1500 | 0.0775 | -0.0529 |
| l1_selected | reg_lambda | 0.1407 | 0.3797 | -0.1191 |
| l1_selected | min_child_weight | 0.0996 | 0.0863 | -0.0683 |
| top_20 | reg_alpha | 0.0598 | -0.0696 | -0.6570 |
| l1_selected | max_depth | 0.0577 | 0.6583 | -0.1713 |

## 8. Analyse du surajustement et de la régularisation

Les écarts les plus extrêmes entre l’entraînement et la validation et les valeurs AP les plus basses montrent comment la complexité des essais varie.

| Recette | Essai | Diagnostic | max_depth | min_child_weight | gamma | reg_alpha | reg_lambda | subsample | colsample_bytree | AP en entraînement | AP | Écart d’AP entraînement–validation | Écart-type de l’AP | Feuilles |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| l1_selected | 3 | écart le plus important | 5 | 3.2414 | 0.2426 | 1.6332 | 0.1937 | 0.7222 | 0.7364 | 0.7942 | 0.5368 | 0.2574 | 0.0047 | 16292.0000 |
| top_20 | 3 | écart le plus important | 5 | 3.2414 | 0.2426 | 1.6332 | 0.1937 | 0.7222 | 0.7364 | 0.7870 | 0.5330 | 0.2541 | 0.0026 | 16410.0000 |
| l1_selected | 17 | formation la plus basse AP | 6 | 11.7775 | 4.8008 | 8.5005 | 4.0720 | 0.8391 | 0.7086 | 0.6089 | 0.5405 | 0.0684 | 0.0035 | 680.5000 |
| top_20 | 19 | formation la plus basse AP | 6 | 19.2362 | 4.5730 | 4.8858 | 0.1418 | 0.5300 | 0.8398 | 0.5993 | 0.5378 | 0.0615 | 0.0001 | 1288.5000 |

Une plus faible profondeur et des pénalités fractionnées plus fortes freinent la croissance. Sous-échantillonnage de la fonction et de la ligne alter partition
les possibilités et la variation de l'ensemble. Le tableau de corrélation quantifie leurs associations en
ces procès. Un faible écart accompagné d'une mauvaise formation et d'une mauvaise validation AP
Je ne suis pas à la hauteur. Le train élevé AP et un faible held-out AP peuvent indiquer un surajustement ou un changement de cohortes.

## 9. Comparaison avant et après réglage

| Modèle | Nombre de groupes | Colonnes encodées | AP interne | AP en entraînement | AP | ROC-AUC | Brier | F1 | Écart d’AP entraînement–validation |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| xgboost_full_standard_no_year | 40 | 247 | 0.5299 | 0.6507 | 0.5326 | 0.7911 | 0.1445 | 0.3654 | 0.1180 |
| l1_selected_tuned | 39 | 246 | 0.5431 | 0.6099 | 0.5321 | 0.7918 | 0.1445 | 0.3623 | 0.0778 |
| xgboost_l1_selected | 39 | 246 | 0.5340 | 0.6461 | 0.5314 | 0.7910 | 0.1446 | 0.3616 | 0.1147 |
| top_20_tuned | 20 | 205 | 0.5439 | 0.5844 | 0.5296 | 0.7898 | 0.1447 | 0.3414 | 0.0547 |
| xgboost_top_20 | 20 | 205 | 0.5295 | 0.6401 | 0.5289 | 0.7898 | 0.1450 | 0.3593 | 0.1112 |
| full_standard | 41 | 248 | 0.5184 | 0.5469 | 0.5060 | 0.7775 | 0.1484 | 0.3116 | 0.0409 |
| dummy_prior | 0 | 0 | 0.2520 | 0.2623 | 0.2364 | 0.5000 | 0.1812 | 0.0000 | 0.0259 |

| Modèle | Référence | Δ AP interne | Δ AP | Variation relative d’AP | Δ ROC-AUC | Δ Brier | Δ F1 | Variation de l’écart d’AP |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| top_20_tuned | xgboost_top_20 | 0.0144 | 0.0008 | 0.0014 | -0.0000 | -0.0002 | -0.0179 | -0.0565 |
| l1_selected_tuned | xgboost_l1_selected | 0.0091 | 0.0008 | 0.0014 | 0.0008 | -0.0001 | 0.0007 | -0.0369 |

top_20_tuned change de validation principale AP par +0.0008 et l'écart de validation de l’entraînement AP par -0.0565. l1_selected_tuned change de validation principale AP par +0.0008 et l'écart de validation de l’entraînement AP par -0.0369. Un delta AP positif indique une amélioration du classement et un delta Brier négatif indique un carré inférieur
erreur de probabilité. L'ensemble du tableau comprend des comparaisons appariées avec les autres références.

## 10. Comparaison de la configuration des variables

La AP la plus élevée observée dans les modèles notés est la 0.5326 pour
**xgboost_full_standard_no_year**. Le résultat le plus fort est **l1_selected_tuned**, avec
Groupes sources 39 et colonnes 246.
Les recettes complètes et non ajustées conservent leurs prédictions de validation principale existantes.

## 11. Évaluation de l'calibration de probabilité

| Modèle | Prévalence | Probabilité moyenne | Brier | Perte logarithmique |
| --- | --- | --- | --- | --- |
| xgboost_full_standard_no_year | 0.2364 | 0.2486 | 0.1445 | 0.4350 |
| l1_selected_tuned | 0.2364 | 0.2517 | 0.1445 | 0.4350 |
| xgboost_l1_selected | 0.2364 | 0.2493 | 0.1446 | 0.4353 |
| top_20_tuned | 0.2364 | 0.2526 | 0.1447 | 0.4366 |
| xgboost_top_20 | 0.2364 | 0.2489 | 0.1450 | 0.4361 |
| full_standard | 0.2364 | 0.2252 | 0.1484 | 0.4508 |
| dummy_prior | 0.2364 | 0.2623 | 0.1812 | 0.5487 |

Les bacs de calibration sont commandés par probabilité prédite et les scores liés d'honneur. C'est une
l'évaluation des probabilités initiales avant le recalibrage formel.

## 12. Généralisation temporelle

| Modèle | Groupe | Effectif | Prévalence | AP | ROC-AUC | Brier |
| --- | --- | --- | --- | --- | --- | --- |
| top_20_tuned | 2020 | 9824 | 0.2629 | 0.5763 | 0.8003 | 0.1507 |
| l1_selected_tuned | 2020 | 9824 | 0.2629 | 0.5809 | 0.8030 | 0.1498 |
| top_20_tuned | 2021 | 12987 | 0.2164 | 0.4898 | 0.7805 | 0.1402 |
| l1_selected_tuned | 2021 | 12987 | 0.2164 | 0.4898 | 0.7818 | 0.1405 |

Pour le meilleur candidat, les segments issuer-level montrent la variation suivante.

| Segment | Groupe | Effectif | Prévalence | AP | ROC-AUC | Brier |
| --- | --- | --- | --- | --- | --- | --- |
| issuer_overlap | Vus dans l’entraînement | 3424 | 0.4001 | 0.6579 | 0.7143 | 0.2040 |
| issuer_overlap | Absent de l’entraînement | 19387 | 0.2075 | 0.4793 | 0.7968 | 0.1340 |
| Historique | Financement précédemment observé | 7719 | 0.4081 | 0.6214 | 0.6829 | 0.2154 |
| Historique | Aucun financement précédemment observé | 15092 | 0.1486 | 0.3442 | 0.8006 | 0.1082 |

Les secteurs adéquatement représentés sont inclus dans le tableau complet du sous-groupe. Variations de AP entre les années
sont interprétées parallèlement à l'évolution de la prévalence.

## 13. Incertitude statistique

300 appaired percentile bootstrap réplique tous les groupes CIK.
Condition des intervalles sur les candidats équipés et réutilisation des mêmes observations de validation qui ont été
utilisé pendant le développement. Les chocs temporels courants et la variabilité de l'ajustement sont à l'extérieur de cette
calcul. L'intervalle AP jumelé comprend zéro pour chaque comparaison before-and-after. Un intervalle de passage de zéro n'établit pas l'équivalence.

| Modèle ou contraste | Métrique | Borne basse | Borne haute |
| --- | --- | --- | --- |
| top_20_tuned moins xgboost_top_20 | roc_auc | -0.0019 | 0.0017 |
| top_20_tuned moins xgboost_top_20 | average_precision | -0.0027 | 0.0040 |
| top_20_tuned moins xgboost_top_20 | Brier | -0.0007 | 0.0002 |
| top_20_tuned moins xgboost_full_standard_no_year | roc_auc | -0.0033 | 0.0004 |
| top_20_tuned moins xgboost_full_standard_no_year | average_precision | -0.0063 | 0.0008 |
| top_20_tuned moins xgboost_full_standard_no_year | Brier | -0.0002 | 0.0007 |
| top_20_tuned moins full_standard | roc_auc | 0.0084 | 0.0151 |
| top_20_tuned moins full_standard | average_precision | 0.0163 | 0.0305 |
| top_20_tuned moins full_standard | Brier | -0.0047 | -0.0027 |
| l1_selected_tuned moins xgboost_l1_selected | roc_auc | -0.0007 | 0.0025 |
| l1_selected_tuned moins xgboost_l1_selected | average_precision | -0.0020 | 0.0036 |
| l1_selected_tuned moins xgboost_l1_selected | Brier | -0.0005 | 0.0002 |
| l1_selected_tuned moins xgboost_full_standard_no_year | roc_auc | -0.0010 | 0.0024 |
| l1_selected_tuned moins xgboost_full_standard_no_year | average_precision | -0.0033 | 0.0026 |
| l1_selected_tuned moins xgboost_full_standard_no_year | Brier | -0.0004 | 0.0004 |
| l1_selected_tuned moins full_standard | roc_auc | 0.0105 | 0.0175 |
| l1_selected_tuned moins full_standard | average_precision | 0.0186 | 0.0332 |
| l1_selected_tuned moins full_standard | Brier | -0.0050 | -0.0028 |

## 14. Efficacité informatique

| Modèle | Ajustement (s) | Prédiction (s) | Taille (octets) | Feuilles |
| --- | --- | --- | --- | --- |
| xgboost_full_standard_no_year | 6.4287 | 0.0727 | 269535 | 8443.0000 |
| l1_selected_tuned | 2.5670 | 0.0415 | 199407 | 2514.0000 |
| xgboost_l1_selected | 3.6439 | 0.0490 | 369699 | 8254.0000 |
| top_20_tuned | 2.5796 | 0.0337 | 229482 | 3651.0000 |
| xgboost_top_20 | 3.2039 | 0.0441 | 370294 | 8366.0000 |
| full_standard | N.A. | N.A. | 9096 | N.A. |
| dummy_prior | 0.0027 | 0.0012 | 6108 | N.A. |

Les temps concernent le classificateur sur les entrées encodées et peuvent varier avec la charge CPU. Taille des artefacts sauvegardés
inclure le pipeline d'inférence complet lorsqu'il est disponible et refléter l'emballage du serializer.
Les délais logistiques antérieurs n'étaient pas disponibles.

## 15. Modèles sélectionnés

La fenêtre de liaison prédéclarée est 0.001 AP à partir du meilleur essai interne. Essais admissibles
sont commandés par dispersion AP pliée, score Brier, feuilles totales, temps d'ajustement et numéro d'essai. Les deux choix
ont été figés avant de calculer leurs prévisions 2020–2021. Les recettes et les prétraitements étaient alors
de se réadapter à l'ensemble d'entraînement.

## 16. Limites

Deux plis vers l'avant offrent des preuves limitées de stabilité temporelle plus large. Validation 2020–2021
a été utilisé plus tôt dans le développement, et la réserve reste non ouverte. Les estimations d'importance sont sensibles
La fiabilité des probabilités n'est évaluée que sur les cohortes disponibles.

## 17. Prochaines étapes

Utilisez les deux recettes de caractéristiques figées comme candidats pour l'expérience de déséquilibre de classe, avec le
modèle complet non ajusté comme référence de classement. Comparer les variantes class-weight à l'exploitation correspondante
de pointer et de réserver une fenêtre séparée purgée pour les décisions de calibration.

## 18. Conclusion

Les recettes compactes et plus larges sont évaluées sur les mêmes périodes et au même seuil. `xgboost_full_standard_no_year` obtient la meilleure AP en validation principale. Le meilleur modèle réglé est `l1_selected_tuned` à 0,5321. Pour Top-20 réglé, l’AP varie de +0,0008 et l’écart entraînement–validation de −0,0565. Pour L1 réglé, les variations sont +0,0008 et −0,0369. Les intervalles appariés avant–après incluent zéro. Les modèles réglés sont conservés pour leur complexité réduite et leurs performances proches de la référence Full.

- [Tous les essais Optuna](tables/optuna_trials.csv)
- [Chiffres figés](tables/best_hyperparameters.csv)
- [Comparaison du modèle des pays alignés](tables/model_comparison.csv)
- [Intervalles réguliers](tables/confidence_intervals.csv)
- [Sous-groupes](tables/subgroup_performance.csv)
