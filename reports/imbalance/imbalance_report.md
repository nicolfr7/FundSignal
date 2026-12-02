# Déséquilibre de classe dans le financement ultérieur de SEC Form D

## 1. Introduction

La classe positive correspond à un nouveau dépôt éligible auprès de la SEC dans les 24 mois calendaires. Le jeu recense des déclarations observables et couvre une partie des financements économiques.

## 2. Évaluation de l'équilibre de la catégorie

| Périmètre | lignes | Positifs | Négatifs | Prévalence | Négatifs / positifs |
| --- | --- | --- | --- | --- | --- |
| fold_2016_train | 8661 | 2555 | 6106 | 0.2950 | 2.3898 |
| fold_2016_purge | 19362 | 5004 | 14358 | 0.2584 | 2.8693 |
| fold_2016_validation | 9588 | 2469 | 7119 | 0.2575 | 2.8834 |
| fold_2017_train | 18323 | 5161 | 13162 | 0.2817 | 2.5503 |
| fold_2017_purge | 19288 | 4867 | 14421 | 0.2523 | 2.9630 |
| fold_2017_validation | 10324 | 2544 | 7780 | 0.2464 | 3.0582 |
| train | 47935 | 12572 | 35363 | 0.2623 | 2.8128 |
| train_2013 | 8661 | 2555 | 6106 | 0.2950 | 2.3898 |
| train_2014 | 9662 | 2606 | 7056 | 0.2697 | 2.7076 |
| train_2015 | 9700 | 2398 | 7302 | 0.2472 | 3.0450 |
| train_2016 | 9588 | 2469 | 7119 | 0.2575 | 2.8834 |
| train_2017 | 10324 | 2544 | 7780 | 0.2464 | 3.0582 |
| validation | 22811 | 5393 | 17418 | 0.2364 | 3.2297 |
| validation_2020 | 9824 | 2583 | 7241 | 0.2629 | 2.8033 |
| validation_2021 | 12987 | 2810 | 10177 | 0.2164 | 3.6217 |

## 3. Méthode de validation temporelle

Le train est 2013–2017 et la validation principale est 2020–2021. L'extérieur de 2018–2019 et 2022–2023
Les purges sont conservées. Les validations internes utilisent les fenêtres 2016 et 2017 précédemment vérifiées.
Les listes de fonctionnalités Fold-local proviennent des artefacts d'accord signés et le prétraitement est réaménagé sur le
train pliant d'origine. Les cohortes d'évaluation conservent leur prévalence initiale. Les résultats 2024
Restez scellés. Les réglages standard reproduisent la AP interne sauvegardée. Les zéros numériques explicites sont
conservé dans des matrices de flotteurs denses32.

| Recette | Pli | AP | AP de référence | Zéros explicites en entraînement |
| --- | --- | --- | --- | --- |
| top_20 | 2016 | 0.5415 | 0.5415 | 1112251 |
| top_20 | 2017 | 0.5463 | 0.5463 | 2895759 |
| l1_selected | 2016 | 0.5409 | 0.5409 | 1267081 |
| l1_selected | 2017 | 0.5453 | 0.5453 | 3464698 |

## 4. Pondération des classes

Les poids sont 1, 1.25, 1.5, 2, 2.5, 3, 4 et le rapport train-only negative-to-positive.
Les poids réalisés en double sont ignorés. La pondération change la division et l'optimisation des feuilles tout en
garder chaque ligne d'entraînement originale.

| Recette | Expérience | AP | Rappel | Précision | Taux de faux positifs | Brier |
| --- | --- | --- | --- | --- | --- | --- |
| l1_selected | standard | 0.5431 | 0.3114 | 0.5919 | 0.0734 | 0.1515 |
| l1_selected | weight_1.25 | 0.5411 | 0.4305 | 0.5273 | 0.1310 | 0.1552 |
| l1_selected | weight_1.5 | 0.5395 | 0.5330 | 0.4909 | 0.1866 | 0.1601 |
| l1_selected | weight_2 | 0.5390 | 0.6618 | 0.4467 | 0.2763 | 0.1717 |
| l1_selected | weight_2.5 | 0.5357 | 0.7341 | 0.4245 | 0.3353 | 0.1837 |
| l1_selected | weight_3 | 0.5358 | 0.7879 | 0.4150 | 0.3740 | 0.1941 |
| l1_selected | weight_4 | 0.5324 | 0.8507 | 0.4006 | 0.4286 | 0.2140 |
| l1_selected | weight_train_ratio | 0.5379 | 0.7292 | 0.4270 | 0.3295 | 0.1825 |
| top_20 | standard | 0.5439 | 0.2895 | 0.6107 | 0.0632 | 0.1516 |
| top_20 | weight_1.25 | 0.5441 | 0.4147 | 0.5400 | 0.1202 | 0.1548 |
| top_20 | weight_1.5 | 0.5433 | 0.5311 | 0.4978 | 0.1810 | 0.1599 |
| top_20 | weight_2 | 0.5429 | 0.6812 | 0.4394 | 0.2927 | 0.1725 |
| top_20 | weight_2.5 | 0.5429 | 0.7767 | 0.4201 | 0.3610 | 0.1859 |
| top_20 | weight_3 | 0.5422 | 0.8344 | 0.4042 | 0.4142 | 0.1991 |
| top_20 | weight_4 | 0.5421 | 0.8864 | 0.3887 | 0.4694 | 0.2226 |
| top_20 | weight_train_ratio | 0.5430 | 0.7746 | 0.4193 | 0.3614 | 0.1850 |

## 5. Suréchantillonnage aléatoire

Le suréchantillonneur aléatoire duplique des lignes positives originales aux rapports positive-to-negative cibles
0.5, 0.75 et 1. Les transformations des données sont déjà adaptées à la distribution de la formation naturelle.
La formation AP est toujours mesurée sur les lignes originales. Les doubles comptages et les chronométrages sont montrés
avec sous-échantillonnage ci-dessous. Les rapports les plus prometteurs pour chaque méthode sont en outre évalués.
avec deux graines alternées fixes. L'échantillonnage est isolé de la pondération de classe.

## 6. Sous-échantillonnage aléatoire

Un sous-échantillonnage aléatoire supprime les lignes négatives originales sans remplacement. Les émetteurs sont comptés une fois
par secteur après échantillonnage. L'audit sectoriel fait état à la fois des émetteurs et des dépôts uniques, y compris les
cohorte négative séparément. Les lignes ci-dessous montrent la plus faible rétention parmi les secteurs négatifs avec
au moins les dépôts originaux de 50. Les moyens dans la table d'échantillonnage sont sur les deux recettes et les deux plis.

| Méthode | Configuration | Entraînement avant | Entraînement après | Dupliqués | Retirés | Ajustement (s) |
| --- | --- | --- | --- | --- | --- | --- |
| au-delà | 0.5000 | 13492.0000 | 14451.0000 | 959.0000 | 0.0000 | 1.0936 |
| au-delà | 0.7500 | 13492.0000 | 16859.0000 | 3367.0000 | 0.0000 | 1.1941 |
| au-delà | 1.0000 | 13492.0000 | 19268.0000 | 5776.0000 | 0.0000 | 1.3201 |
| sous | 0.5000 | 13492.0000 | 11574.0000 | 0.0000 | 1918.0000 | 0.9508 |
| sous | 0.7500 | 13492.0000 | 9001.5000 | 0.0000 | 4490.5000 | 0.8276 |
| sous | 1.0000 | 13492.0000 | 7716.0000 | 0.0000 | 5776.0000 | 0.7505 |

| Recette | Pli | Expérience | Secteur | Lignes avant | Lignes après | Émetteurs avant | Émetteurs après |
| --- | --- | --- | --- | --- | --- | --- | --- |
| top_20 | 2016 | under_1 | Services aux entreprises | 88 | 28 | 88 | 28 |
| l1_selected | 2016 | under_1 | Services aux entreprises | 88 | 28 | 88 | 28 |
| top_20 | 2017 | under_1 | Télécommunications | 124 | 40 | 124 | 40 |
| l1_selected | 2017 | under_1 | Télécommunications | 124 | 40 | 124 | 40 |
| top_20 | 2016 | under_1 | Commerce de détail | 132 | 47 | 132 | 47 |
| l1_selected | 2016 | under_1 | Commerce de détail | 132 | 47 | 132 | 47 |

- [Sensibilité des yeux](tables/seed_sensitivity.csv)
- [Vérification complète de la rétention par secteur et par émetteur](tables/undersampling_coverage.csv)

## 7. Évaluation synthétique du suréchantillonnage des minorités

La matrice one-hot contient des indicateurs binaires, des nombres entiers d'investisseurs et de ronds, et des données connexes.
valeurs financières. L'interpolation ordinaire peut créer des indicateurs ou des comptages fractionnels.
SMOTENC gère les catégories nominales avant l'encodage mais n'applique pas la cohérence chronologique,
l'absence structurelle, la comptabilisation intégrale ou la comparaison des ratios monétaires avec leurs montants de source.
Les entrées historiques sont des agrégats des dépôts antérieurs des émetteurs. Reconstruire une synthèse cohérente
La trajectoire de l'émetteur nécessiterait un modèle générique validé séparément. Aucune rangée synthétique n'était
généré. Les dénombrements minoritaires sont suffisants pour cinq voisins, de sorte que l'intégrité des données est la contrainte.
[SMOTENC documentation](https://imbalanced-learn.org/stable/references/generated/imblearn.over_sampling.SMOTENC.html)

## 8. Résultats expérimentaux

Il y a des ajustements internes primaires 56,
16 seed-sensitivity s'adapte et
deux nouvelles combinaisons sur l’entraînement complet. AP est la métrique de classement primaire. F2 donne le rappel quatre fois le poids
de précision dans leur moyenne harmonique pondérée. Les paramètres de confusion et de seuil utilisent 0.5.

| Modèle | Expérience | AP | ROC-AUC | Précision | Rappel | F1 | F2 | Brier | FP | FN |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| xgboost_full_standard_no_year | standard | 0.5326 | 0.7911 | 0.6198 | 0.2590 | 0.3654 | 0.2932 | 0.1445 | 857 | 3996 |
| l1_selected_tuned | standard | 0.5321 | 0.7918 | 0.6094 | 0.2577 | 0.3623 | 0.2914 | 0.1445 | 891 | 4003 |
| l1_selected_rebalanced | under_0.75 | 0.5297 | 0.7896 | 0.4217 | 0.7024 | 0.5270 | 0.6199 | 0.1698 | 5194 | 1605 |
| top_20_tuned | standard | 0.5296 | 0.7898 | 0.6299 | 0.2342 | 0.3414 | 0.2678 | 0.1447 | 742 | 4130 |
| top_20_rebalanced | weight_1.25 | 0.5294 | 0.7898 | 0.5657 | 0.3289 | 0.4160 | 0.3590 | 0.1476 | 1362 | 3619 |
| full_standard | standard | 0.5060 | 0.7775 | 0.6104 | 0.2092 | 0.3116 | 0.2408 | 0.1484 | 720 | 4265 |
| dummy_prior | standard | 0.2364 | 0.5000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.1812 | 0 | 5393 |

## 9. Compromis entre précision et rappel

top_20_rebalanced modifie la validation AP par -0.0002, Brier par +0.0029, et faux positifs par +620. l1_selected_rebalanced modifie la validation AP par -0.0024, Brier par +0.0253, et faux positifs par +4,303. Les changements à un seuil fixe combinent le mouvement de l'échelle de notation et les changements de
classement. Un rappel plus élevé de la pondération ou du rééchantillonnage ne permet pas d'établir un gain de classement utile.

## 10. Comparaison à points de décision appariés

Pour chaque étage de rappel, la limite est le seuil de score le plus élevé qui l'atteint. Les liens demeurent
intact. L'appariement de précision minimise l'écart absolu, puis favorise un rappel plus élevé et
une seuil plus élevée. Il n'y a pas d'interpolation entre les décisions réalisables. Niveaux atteints et
les écarts par rapport aux cibles sont signalés. Ces points sont exploratoires sur la validation principale.

| Modèle | Cible | Seuil | Rappel | Précision | Taux de faux positifs | FP | FN |
| --- | --- | --- | --- | --- | --- | --- | --- |
| top_20_tuned | 0.3000 | 0.4626 | 0.3000 | 0.5856 | 0.0657 | 1145.0000 | 3775.0000 |
| top_20_tuned | 0.5000 | 0.3741 | 0.5001 | 0.4772 | 0.1697 | 2955.0000 | 2696.0000 |
| top_20_tuned | 0.7000 | 0.3232 | 0.7002 | 0.4228 | 0.2959 | 5154.0000 | 1617.0000 |
| top_20_tuned | 0.8000 | 0.2804 | 0.8001 | 0.3958 | 0.3782 | 6587.0000 | 1078.0000 |
| top_20_tuned | 0.9000 | 0.2116 | 0.9001 | 0.3679 | 0.4788 | 8339.0000 | 539.0000 |
| l1_selected_tuned | 0.3000 | 0.4729 | 0.3000 | 0.5831 | 0.0664 | 1157.0000 | 3775.0000 |
| l1_selected_tuned | 0.5000 | 0.3859 | 0.5001 | 0.4830 | 0.1657 | 2887.0000 | 2696.0000 |
| l1_selected_tuned | 0.7000 | 0.3199 | 0.7002 | 0.4266 | 0.2914 | 5076.0000 | 1617.0000 |
| l1_selected_tuned | 0.8000 | 0.2724 | 0.8001 | 0.3980 | 0.3747 | 6527.0000 | 1078.0000 |
| l1_selected_tuned | 0.9000 | 0.2007 | 0.9001 | 0.3680 | 0.4785 | 8335.0000 | 539.0000 |
| l1_selected_rebalanced | 0.3000 | 0.6611 | 0.3000 | 0.5852 | 0.0659 | 1147.0000 | 3775.0000 |
| l1_selected_rebalanced | 0.5000 | 0.5767 | 0.5001 | 0.4762 | 0.1703 | 2967.0000 | 2696.0000 |
| l1_selected_rebalanced | 0.7000 | 0.5015 | 0.7002 | 0.4230 | 0.2957 | 5151.0000 | 1617.0000 |
| l1_selected_rebalanced | 0.8000 | 0.4367 | 0.8001 | 0.3955 | 0.3786 | 6595.0000 | 1078.0000 |
| l1_selected_rebalanced | 0.9000 | 0.3388 | 0.9001 | 0.3674 | 0.4798 | 8357.0000 | 539.0000 |
| top_20_rebalanced | 0.3000 | 0.5170 | 0.3000 | 0.5841 | 0.0661 | 1152.0000 | 3775.0000 |
| top_20_rebalanced | 0.5000 | 0.4268 | 0.5001 | 0.4804 | 0.1675 | 2917.0000 | 2696.0000 |
| top_20_rebalanced | 0.7000 | 0.3737 | 0.7002 | 0.4222 | 0.2967 | 5168.0000 | 1617.0000 |
| top_20_rebalanced | 0.8000 | 0.3285 | 0.8001 | 0.3975 | 0.3754 | 6539.0000 | 1078.0000 |
| top_20_rebalanced | 0.9000 | 0.2476 | 0.9001 | 0.3670 | 0.4806 | 8371.0000 | 539.0000 |

| Modèle | Cible | Δ Précision | Δ Taux de faux positifs | Δ FP | Δ FN |
| --- | --- | --- | --- | --- | --- |
| top_20_rebalanced | 0.3000 | -0.0015 | 0.0004 | 7.0000 | 0.0000 |
| top_20_rebalanced | 0.5000 | 0.0032 | -0.0022 | -38.0000 | 0.0000 |
| top_20_rebalanced | 0.7000 | -0.0007 | 0.0008 | 14.0000 | 0.0000 |
| top_20_rebalanced | 0.8000 | 0.0018 | -0.0028 | -48.0000 | 0.0000 |
| top_20_rebalanced | 0.9000 | -0.0009 | 0.0018 | 32.0000 | 0.0000 |
| l1_selected_rebalanced | 0.3000 | 0.0021 | -0.0006 | -10.0000 | 0.0000 |
| l1_selected_rebalanced | 0.5000 | -0.0068 | 0.0046 | 80.0000 | 0.0000 |
| l1_selected_rebalanced | 0.7000 | -0.0036 | 0.0043 | 75.0000 | 0.0000 |
| l1_selected_rebalanced | 0.8000 | -0.0025 | 0.0039 | 68.0000 | 0.0000 |
| l1_selected_rebalanced | 0.9000 | -0.0006 | 0.0013 | 22.0000 | 0.0000 |

top_20_tuned atteint le rappel de l'intervention à le seuil 0.4461, avec 1,351 faux positifs versus 1,362. l1_selected_tuned atteint le rappel de l'intervention à le seuil 0.3188, avec 5,113 faux positifs versus 5,194. Les points de fonctionnement internes complets couvrent chaque intervention primaire.

- [Points d'exploitation correspondants internes](tables/internal_matched_points.csv)
- [Scores standard au rappel 0.5 de l'intervention](tables/fixed_recall_comparison.csv)

## 11. Étalonnage de probabilité

| Modèle | Prévalence | Probabilité moyenne | Brier | Perte logarithmique |
| --- | --- | --- | --- | --- |
| xgboost_full_standard_no_year | 0.2364 | 0.2486 | 0.1445 | 0.4350 |
| l1_selected_tuned | 0.2364 | 0.2517 | 0.1445 | 0.4350 |
| l1_selected_rebalanced | 0.2364 | 0.3739 | 0.1698 | 0.4936 |
| top_20_tuned | 0.2364 | 0.2526 | 0.1447 | 0.4366 |
| top_20_rebalanced | 0.2364 | 0.2865 | 0.1476 | 0.4436 |
| full_standard | 0.2364 | 0.2252 | 0.1484 | 0.4508 |
| dummy_prior | 0.2364 | 0.2623 | 0.1812 | 0.5487 |

Les diagrammes de fiabilité et les bacs quantiles approximatifs comparent les taux de production prévus et observés.
L'échantillonnage modifie la formation préalable et la pondération change la perte, donc les scores bruts des candidats exigent
Évaluation de l'calibration. Aucune cartographie de calibration n'a été mise en place.

## 12. Analyse des coûts des décisions financières

Un faux positif est un émetteur signalé sans dépôt admissible observé. Un faux négatif est
un dépôt admissible observé que la règle de décision a été omise. Chaque perte illustrative
(FP + r × FN) divisé par des dépôts de validation, où r est le ratio de coût supposé FN-to-FP.
Les coûts sont hypothétiques et ne représentent pas des pertes d'investissement mesurées. Chaque entrée ci-dessous est
le meilleur coût observé pour cette validation sur les seuils réalisables. L'optimiseur de seuil
utilise la même validation et les minima sont descriptifs.

| Modèle | 1 | 2 | 5 | 10 |
| --- | --- | --- | --- | --- |
| l1_selected_rebalanced | 0.2110 | 0.3602 | 0.4724 | 0.5269 |
| l1_selected_tuned | 0.2123 | 0.3565 | 0.4737 | 0.5242 |
| top_20_rebalanced | 0.2122 | 0.3613 | 0.4741 | 0.5274 |
| top_20_tuned | 0.2120 | 0.3608 | 0.4753 | 0.5266 |

## 13. Généralisation temporelle

| Modèle | Groupe | Effectif | Prévalence | AP | Rappel | Précision | Brier |
| --- | --- | --- | --- | --- | --- | --- | --- |
| top_20_tuned | 2020 | 9824 | 0.2629 | 0.5763 | 0.2482 | 0.6848 | 0.1507 |
| l1_selected_tuned | 2020 | 9824 | 0.2629 | 0.5809 | 0.2787 | 0.6660 | 0.1498 |
| l1_selected_rebalanced | 2020 | 9824 | 0.2629 | 0.5759 | 0.7259 | 0.4696 | 0.1693 |
| top_20_rebalanced | 2020 | 9824 | 0.2629 | 0.5763 | 0.3453 | 0.6186 | 0.1517 |
| top_20_tuned | 2021 | 12987 | 0.2164 | 0.4898 | 0.2214 | 0.5819 | 0.1402 |
| l1_selected_tuned | 2021 | 12987 | 0.2164 | 0.4898 | 0.2384 | 0.5583 | 0.1405 |
| l1_selected_rebalanced | 2021 | 12987 | 0.2164 | 0.4898 | 0.6808 | 0.3834 | 0.1702 |
| top_20_rebalanced | 2021 | 12987 | 0.2164 | 0.4896 | 0.3139 | 0.5207 | 0.1445 |

Le tableau complet du sous-groupe indique les chevauchements entre les émetteurs, les antécédents observables et les secteurs
nombre suffisant de classes. Year-to-year AP reflète la prévalence et les changements de classement conjointement.

## 14. Incertitude statistique

Les dessins de bootstrap 300 appariés CIK conservent toutes les observations d'un émetteur échantillonné.
Les seuils Matched-recall sont recalculés à l'intérieur de chaque tirage. La condition des intervalles sur le fixe
les modèles et sur un ensemble de validation déjà utilisé dans le développement. Ils omettent de réaménager et time-wide
les chocs. Zero-crossing n'établit pas d'équivalence.

| Modèle ou contraste | Métrique | Borne basse | Borne haute |
| --- | --- | --- | --- |
| top_20_rebalanced moins top_20_tuned | roc_auc | -0.0003 | 0.0004 |
| top_20_rebalanced moins top_20_tuned | average_precision | -0.0010 | 0.0006 |
| top_20_rebalanced moins top_20_tuned | f1 | 0.0655 | 0.0843 |
| top_20_rebalanced moins top_20_tuned | Brier | 0.0025 | 0.0034 |
| l1_selected_rebalanced moins l1_selected_tuned | roc_auc | -0.0035 | -0.0008 |
| l1_selected_rebalanced moins l1_selected_tuned | average_precision | -0.0053 | 0.0003 |
| l1_selected_rebalanced moins l1_selected_tuned | f1 | 0.1471 | 0.1800 |
| l1_selected_rebalanced moins l1_selected_tuned | Brier | 0.0236 | 0.0271 |
| top_20_rebalanced moins top_20_tuned | precision_at_recall_0.3 | -0.0060 | 0.0067 |
| top_20_rebalanced moins top_20_tuned | precision_at_recall_0.5 | -0.0016 | 0.0072 |
| top_20_rebalanced moins top_20_tuned | precision_at_recall_0.7 | -0.0031 | 0.0019 |
| top_20_rebalanced moins top_20_tuned | precision_at_recall_0.8 | -0.0010 | 0.0034 |
| top_20_rebalanced moins top_20_tuned | precision_at_recall_0.9 | -0.0023 | 0.0011 |
| l1_selected_rebalanced moins l1_selected_tuned | precision_at_recall_0.3 | -0.0134 | 0.0155 |
| l1_selected_rebalanced moins l1_selected_tuned | precision_at_recall_0.5 | -0.0181 | 0.0015 |
| l1_selected_rebalanced moins l1_selected_tuned | precision_at_recall_0.7 | -0.0093 | 0.0018 |
| l1_selected_rebalanced moins l1_selected_tuned | precision_at_recall_0.8 | -0.0071 | 0.0017 |
| l1_selected_rebalanced moins l1_selected_tuned | precision_at_recall_0.9 | -0.0032 | 0.0020 |

## 15. Efficacité informatique

| Modèle | Ajustement (s) | Prédiction (s) | Feuilles |
| --- | --- | --- | --- |
| xgboost_full_standard_no_year | 6.4287 | 0.0727 | 8443.0000 |
| l1_selected_tuned | 2.5670 | 0.0415 | 2514.0000 |
| l1_selected_rebalanced | 1.8974 | 0.0325 | 2207.0000 |
| top_20_tuned | 2.5796 | 0.0337 | 3651.0000 |
| top_20_rebalanced | 2.5705 | 0.0395 | 4022.0000 |
| full_standard | N.A. | N.A. | N.A. |
| dummy_prior | 0.0027 | 0.0012 | N.A. |

Les temps de formation concernent l'estimateur sur les données codées. Le temps de rééchantillonnage est indiqué séparément.
Le suréchantillonnage ajoute des duplicata et un sous-échantillonnage pour réduire la couverture.

## 16. Modèles sélectionnés

L'intervention sélectionnée pour chaque recette maximise la moyenne interne AP dans un prédéclaré
Tolérance 0.001. Dans la bande, plus faible variabilité Brier, plus faible variabilité AP,
moins de feuilles, un temps d'entraînement plus court et l'ordre des noms résolvent les liens. La norme reste fixe
Référence. Les recettes des candidats ont été figées avant d'évaluer la validation principale.

| Recette | Méthode | Expérience | AP | Brier | Rappel | Précision |
| --- | --- | --- | --- | --- | --- | --- |
| l1_selected | au-delà | over_0.5 | 0.5412 | 0.1551 | 0.4246 | 0.5309 |
| l1_selected | sous | under_0.75 | 0.5444 | 0.1696 | 0.6486 | 0.4536 |
| l1_selected | Poids | weight_1.25 | 0.5411 | 0.1552 | 0.4305 | 0.5273 |
| top_20 | au-delà | over_0.5 | 0.5418 | 0.1550 | 0.4023 | 0.5368 |
| top_20 | sous | under_0.5 | 0.5436 | 0.1548 | 0.4056 | 0.5401 |
| top_20 | Poids | weight_1.25 | 0.5441 | 0.1548 | 0.4147 | 0.5400 |

## 17. Limites

Seulement deux fenêtres internes et deux années principales de validation sont disponibles. Les secteurs et les entreprises varient
Avec le temps. Des seuils assortis et des coûts hypothétiques ont été évalués sur la validation principale réutilisée.
Les différences de points autour des liens de score et des limites finite-support peuvent être bruyantes.

## 18. Recommandations pour l'calibration et l'optimisation des seuils

Utilisez le L1 standard et le Top-20 compact comme candidats de probabilité primaire, sauf
Les résultats matched-recall appariés montrent un avantage constant pour une intervention. Estimations éventuelles
la cartographie de calibration ou le seuil d'exploitation avec un modèle chronologique purgé. Gardez la
2024 réserve intacte jusqu'à ce que la règle de décision complète soit fixée.

## 19. Conclusion

Les interventions retenues ne montrent pas de gain d’AP dans les estimations ponctuelles. `top_20_rebalanced` modifie l’AP de −0,0002 et le Brier de +0,0029, avec 620 faux positifs de plus. Pour `l1_selected_rebalanced`, les variations sont −0,0024, +0,0253 et +4 303 faux positifs. Les comparaisons appariées vérifient si un seuil différent sur le modèle standard retrouve le même compromis entre précision et rappel.

- [Expériences internes](tables/internal_cv_results.csv)
- [Comparaison de modèles](tables/model_comparison.csv)
- [Points d'exploitation correspondants](tables/matched_operating_points.csv)
- [Scénarios de coût](tables/cost_scenarios.csv)
- [Intervalles de confiance groupés](tables/confidence_intervals.csv)
