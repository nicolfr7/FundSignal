# Calibration des probabilités et seuils de décision

## 1. Introduction

La cible est un dépôt éligible de financement dans les 24 mois calendaires. Le score estime la probabilité d’un événement Form D observable. Un même émetteur peut contribuer plusieurs dépôts.

## 2. Objectifs de calibration de probabilité

Le score de Brier est le principal critère probabiliste, complété par la perte logarithmique et les courbes de fiabilité. L’AP et la ROC-AUC évaluent le classement. Les métriques de classification décrivent les décisions à un seuil donné.

## 3. Protocole d ' calibration temporel

| Pli | Partition | lignes | Première date | Dernière date | Dernière échéance des labels | Prévalence |
| --- | --- | --- | --- | --- | --- | --- |
| 2016 | train | 8661 | 2013-01-02 00:00:00 | 2013-12-31 00:00:00 | 2015-12-31 00:00:00 | 0.2950 |
| 2016 | purge | 19362 | 2014-01-02 00:00:00 | 2015-12-31 00:00:00 | 2017-12-31 00:00:00 | 0.2584 |
| 2016 | validation | 9588 | 2016-01-04 00:00:00 | 2016-12-30 00:00:00 | 2018-12-30 00:00:00 | 0.2575 |
| 2017 | train | 18323 | 2013-01-02 00:00:00 | 2014-12-31 00:00:00 | 2016-12-31 00:00:00 | 0.2817 |
| 2017 | purge | 19288 | 2015-01-02 00:00:00 | 2016-12-30 00:00:00 | 2018-12-30 00:00:00 | 0.2523 |
| 2017 | validation | 10324 | 2017-01-03 00:00:00 | 2017-12-29 00:00:00 | 2019-12-29 00:00:00 | 0.2464 |

Les scores de 2016–2017 OOF ont été reconstruits avec des hyperparamètres figés, les recettes de la fonction issu du pli
et le prétraitement s'adapte, puis vérifié par rapport aux points de contrôle standard de déséquilibre. Il y a 19,912
Adhérants OOF distincts par recette. Les résultats des deux cohortes OOF sont matures avant janvier 2020.
Les prévisions 2020–2021 sur l’entraînement complet sont utilisées pour l'élaboration de la stratégie, les résultats arrivant à maturité avant
Janvier 2024. La réserve 2024 reste ouverte.

## 4. Évaluation de la probabilité non étalonnée

| Recette | Méthode | Brier | Perte logarithmique | ECE | MCE | Ordonnée de calibration | Pente de calibration | Probabilité moyenne | Prévalence | AP | ROC-AUC | Scores distincts |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| xgboost_full_standard_no_year | originale | 0.1445 | 0.4350 | 0.0168 | 0.0457 | -0.1196 | 0.9510 | 0.2486 | 0.2364 | 0.5326 | 0.7911 | 22455 |
| full_standard | originale | 0.1484 | 0.4508 | 0.0187 | 0.0542 | -0.0038 | 0.9136 | 0.2252 | 0.2364 | 0.5060 | 0.7775 | 22506 |
| dummy_prior | originale | 0.1812 | 0.5487 | 0.0259 | 0.0259 | N.A. | N.A. | 0.2623 | 0.2364 | 0.2364 | 0.5000 | 1 |
| top_20 | originale | 0.1447 | 0.4366 | 0.0192 | 0.0469 | -0.0564 | 1.0719 | 0.2526 | 0.2364 | 0.5296 | 0.7898 | 21778 |
| l1_selected | originale | 0.1445 | 0.4350 | 0.0176 | 0.0553 | -0.1054 | 0.9987 | 0.2517 | 0.2364 | 0.5321 | 0.7918 | 22246 |

L'interception et la pente de l'calibration proviennent d'une régression logistique non pénalisée du résultat sur clippé
log-odds. Les valeurs idéales sont zéro et une. Ils ne sont pas définis pour un score constant.

## 5. Calibration de Platt

Un modèle logistique univarié non pénalisé cartographie les probabilités de logit clippé aux labels OOF observées.
La liaison de seuil est 1e-12. Sa pente positive préserve le classement sur les scores réalisés.

## 6. Régression isotonique

Les clips d'ajustement non décroissant extrapolent à la limite la plus proche apprise. Les plateaux créent des liens
et peut modifier AP et ROC-AUC. Des scores uniques et la fraction duplicate-score sont rapportés.
Une plus grande flexibilité peut amplifier les différences entre les distributions de scores smaller-fold et complete-train.

## 7. Comparaison des méthodes d ' calibration

| Recette | Méthode | Brier | Perte logarithmique | ECE | MCE | Ordonnée de calibration | Pente de calibration | Probabilité moyenne | Prévalence | AP | ROC-AUC | Scores distincts |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| xgboost_full_standard_no_year | originale | 0.1445 | 0.4350 | 0.0168 | 0.0457 | -0.1196 | 0.9510 | 0.2486 | 0.2364 | 0.5326 | 0.7911 | 22455 |
| full_standard | originale | 0.1484 | 0.4508 | 0.0187 | 0.0542 | -0.0038 | 0.9136 | 0.2252 | 0.2364 | 0.5060 | 0.7775 | 22506 |
| dummy_prior | originale | 0.1812 | 0.5487 | 0.0259 | 0.0259 | N.A. | N.A. | 0.2623 | 0.2364 | 0.2364 | 0.5000 | 1 |
| top_20 | originale | 0.1447 | 0.4366 | 0.0192 | 0.0469 | -0.0564 | 1.0719 | 0.2526 | 0.2364 | 0.5296 | 0.7898 | 21778 |
| top_20 | Platt | 0.1445 | 0.4355 | 0.0079 | 0.0588 | 0.0274 | 0.9847 | 0.2307 | 0.2364 | 0.5296 | 0.7898 | 21778 |
| top_20 | isotonique | 0.1447 | 0.4775 | 0.0122 | 0.0688 | -0.2849 | 0.6212 | 0.2321 | 0.2364 | 0.5138 | 0.7887 | 80 |
| l1_selected | originale | 0.1445 | 0.4350 | 0.0176 | 0.0553 | -0.1054 | 0.9987 | 0.2517 | 0.2364 | 0.5321 | 0.7918 | 22246 |
| l1_selected | Platt | 0.1442 | 0.4344 | 0.0073 | 0.0361 | 0.0135 | 0.9691 | 0.2308 | 0.2364 | 0.5321 | 0.7918 | 22246 |
| l1_selected | isotonique | 0.1443 | 0.4737 | 0.0105 | 0.0559 | -0.2640 | 0.6419 | 0.2322 | 0.2364 | 0.5202 | 0.7914 | 155 |

Une cartographie doit améliorer Brier d'au moins 0.0005, éviter d'augmenter la perte logarithmique, perdre
au plus 0.002 AP, et aggraver Brier par 0.001.
Au sein de 0.0002 du meilleur Brier admissible, la préférence est originale, Platt, puis isotonique. Ces
sont des marges de sélection pratiques sur les données de développement réutilisées.

## 8. Analyse des erreurs de calibration

ECE est l ' écart absolu de count-weighted entre la moyenne prédite et le taux observé dans chaque
bac non vide. Le MCE est le plus grand écart de ce type. Nous utilisons des bacs 5, 10 et 20 equal-width et quantile.
Les limites quantiles s'effondrent quand les scores sont égaux. Les deux erreurs dépendent du binning et les petits bacs peuvent
gonfler le MCE. Les intervalles normaux nominaux 95% CIK-cluster décrivent les taux observés dans les bacs avec au moins
Les émetteurs 30 et les deux classes observées. Les binaires et toutes les sensibilités d'erreur sont enregistrés séparément.

## 9. Analyse du seuil de classification

Les balayages utilisent 0.01–0.99 en incréments de 0.01. Exact optima énumére les seuils de score uniques
et la limite no-alert. Les prédictions sont positives au seuil >= du score. Précision avec non
Les alertes sont déclarées comme zéro avec un drapeau non défini. Les liens de pointage ne sont jamais divisés pour les règles de seuil.

## 10. Seuils optimaux de décision

| Modèle | Stratégie | Réalisable | Seuil | Précision | Rappel | F1 | F2 | Exactitude équilibrée | MCC | FP | FN |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| top_20_original | par défaut | Vrai | 0.5000 | 0.6299 | 0.2342 | 0.3414 | 0.2678 | 0.5958 | 0.2875 | 742.0000 | 4130.0000 |
| top_20_original | f1 | Vrai | 0.2912 | 0.4037 | 0.7797 | 0.5319 | 0.6573 | 0.7115 | 0.3609 | 6212.0000 | 1188.0000 |
| top_20_original | f2 | Vrai | 0.1569 | 0.3560 | 0.9368 | 0.5160 | 0.7063 | 0.7061 | 0.3612 | 9138.0000 | 341.0000 |
| top_20_original | balanced_accuracy | Vrai | 0.2535 | 0.3838 | 0.8522 | 0.5292 | 0.6850 | 0.7143 | 0.3646 | 7380.0000 | 797.0000 |
| top_20_original | mcc | Vrai | 0.2535 | 0.3838 | 0.8522 | 0.5292 | 0.6850 | 0.7143 | 0.3646 | 7380.0000 | 797.0000 |
| top_20_original | recall_0.3 | Vrai | 0.4625 | 0.5857 | 0.3004 | 0.3971 | 0.3328 | 0.6173 | 0.3054 | 1146.0000 | 3773.0000 |
| top_20_original | recall_0.5 | Vrai | 0.3741 | 0.4772 | 0.5001 | 0.4884 | 0.4953 | 0.6652 | 0.3252 | 2955.0000 | 2696.0000 |
| top_20_original | recall_0.7 | Vrai | 0.3232 | 0.4228 | 0.7002 | 0.5273 | 0.6190 | 0.7021 | 0.3519 | 5154.0000 | 1617.0000 |
| top_20_original | recall_0.8 | Vrai | 0.2804 | 0.3958 | 0.8005 | 0.5297 | 0.6646 | 0.7111 | 0.3591 | 6589.0000 | 1076.0000 |
| top_20_original | recall_0.9 | Vrai | 0.2116 | 0.3679 | 0.9001 | 0.5223 | 0.6981 | 0.7106 | 0.3625 | 8339.0000 | 539.0000 |
| top_20_original | precision_0.4 | Vrai | 0.2860 | 0.4004 | 0.7901 | 0.5314 | 0.6613 | 0.7118 | 0.3609 | 6382.0000 | 1132.0000 |
| top_20_original | precision_0.5 | Vrai | 0.3907 | 0.5002 | 0.4413 | 0.4689 | 0.4520 | 0.6524 | 0.3187 | 2378.0000 | 3013.0000 |
| top_20_original | precision_0.6 | Vrai | 0.4799 | 0.6000 | 0.2698 | 0.3722 | 0.3032 | 0.6071 | 0.2951 | 970.0000 | 3938.0000 |
| l1_selected_original | par défaut | Vrai | 0.5000 | 0.6094 | 0.2577 | 0.3623 | 0.2914 | 0.6033 | 0.2926 | 891.0000 | 4003.0000 |
| l1_selected_original | f1 | Vrai | 0.3028 | 0.4165 | 0.7419 | 0.5335 | 0.6416 | 0.7100 | 0.3615 | 5606.0000 | 1392.0000 |
| l1_selected_original | f2 | Vrai | 0.1416 | 0.3539 | 0.9438 | 0.5147 | 0.7078 | 0.7051 | 0.3611 | 9294.0000 | 303.0000 |
| l1_selected_original | balanced_accuracy | Vrai | 0.2645 | 0.3949 | 0.8151 | 0.5320 | 0.6721 | 0.7142 | 0.3641 | 6736.0000 | 997.0000 |
| l1_selected_original | mcc | Vrai | 0.2129 | 0.3726 | 0.8886 | 0.5250 | 0.6958 | 0.7126 | 0.3643 | 8070.0000 | 601.0000 |
| l1_selected_original | recall_0.3 | Vrai | 0.4726 | 0.5838 | 0.3009 | 0.3972 | 0.3332 | 0.6173 | 0.3046 | 1157.0000 | 3770.0000 |
| l1_selected_original | recall_0.5 | Vrai | 0.3858 | 0.4831 | 0.5010 | 0.4919 | 0.4973 | 0.6675 | 0.3309 | 2891.0000 | 2691.0000 |
| l1_selected_original | recall_0.7 | Vrai | 0.3199 | 0.4266 | 0.7002 | 0.5302 | 0.6206 | 0.7044 | 0.3564 | 5076.0000 | 1617.0000 |
| l1_selected_original | recall_0.8 | Vrai | 0.2722 | 0.3981 | 0.8010 | 0.5319 | 0.6662 | 0.7130 | 0.3624 | 6532.0000 | 1073.0000 |
| l1_selected_original | recall_0.9 | Vrai | 0.2007 | 0.3680 | 0.9001 | 0.5224 | 0.6982 | 0.7108 | 0.3627 | 8335.0000 | 539.0000 |
| l1_selected_original | precision_0.4 | Vrai | 0.2755 | 0.4001 | 0.7949 | 0.5322 | 0.6639 | 0.7129 | 0.3625 | 6429.0000 | 1106.0000 |
| l1_selected_original | precision_0.5 | Vrai | 0.3999 | 0.5004 | 0.4613 | 0.4801 | 0.4687 | 0.6594 | 0.3280 | 2484.0000 | 2905.0000 |
| l1_selected_original | precision_0.6 | Vrai | 0.4918 | 0.6012 | 0.2715 | 0.3740 | 0.3049 | 0.6079 | 0.2968 | 971.0000 | 3929.0000 |

Les maxima métriques préfèrent des seuils plus élevés sur les liens. Les planchers de rappel maximisent la précision puis le rappel et
Seuil. Les planchers de précision maximisent le rappel puis la précision et le seuil. Main-period F1 est le gelé
règle primaire. La seuil 0.5 et la règle 70% recall-floor sont des comparaisons secondaires figées.

## 11. Analyse des décisions financières Cost-sensitive

| Modèle | Ratio | Règle | Seuil | FP | FN | Coût total | Coût par dépôt |
| --- | --- | --- | --- | --- | --- | --- | --- |
| top_20_original | 1 | empirique | 0.5254 | 522 | 4313 | 4835 | 0.2120 |
| top_20_original | 1 | théorique | 0.5000 | 742 | 4130 | 4872 | 0.2136 |
| top_20_original | 2 | empirique | 0.3496 | 4053 | 2089 | 8231 | 0.3608 |
| top_20_original | 2 | théorique | 0.3333 | 4780 | 1776 | 8332 | 0.3653 |
| top_20_original | 5 | empirique | 0.1698 | 8953 | 378 | 10843 | 0.4753 |
| top_20_original | 5 | théorique | 0.1667 | 9005 | 372 | 10865 | 0.4763 |
| top_20_original | 10 | empirique | 0.0893 | 10453 | 156 | 12013 | 0.5266 |
| top_20_original | 10 | théorique | 0.0909 | 10409 | 165 | 12059 | 0.5286 |
| l1_selected_original | 1 | empirique | 0.5395 | 559 | 4283 | 4842 | 0.2123 |
| l1_selected_original | 1 | théorique | 0.5000 | 891 | 4003 | 4894 | 0.2145 |
| l1_selected_original | 2 | empirique | 0.3568 | 3759 | 2186 | 8131 | 0.3565 |
| l1_selected_original | 2 | théorique | 0.3333 | 4593 | 1799 | 8191 | 0.3591 |
| l1_selected_original | 5 | empirique | 0.1644 | 8930 | 375 | 10805 | 0.4737 |
| l1_selected_original | 5 | théorique | 0.1667 | 8897 | 390 | 10847 | 0.4755 |
| l1_selected_original | 10 | empirique | 0.0860 | 10388 | 157 | 11958 | 0.5242 |
| l1_selected_original | 10 | théorique | 0.0909 | 10276 | 180 | 12076 | 0.5294 |

Les coûts utilisent le FP pour un coût et le FN pour un coût égal au ratio spécifié. Le seuil analytique
1/(1+ratio) suppose des probabilités étalonnées, des coûts d'erreur additifs constants et des coûts indépendants
des décisions sans contrainte de capacité. Minima empirique utilise cette validation elle-même.
Il s'agit d'unités de pertes hypothétiques et ne permettent pas d'estimer les pertes financières réelles.

## 12. Analyse de précision@K et de lift

| Budget | Dépôts | Émetteurs distincts | Positifs détectés | Fausses alertes | Précision@K | Rappel@K | Lift | Modèle |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0.0100 | 229 | 66 | 207 | 22 | 0.9039 | 0.0384 | 3.8234 | top_20_original |
| 0.0500 | 1141 | 563 | 820 | 321 | 0.7187 | 0.1520 | 3.0398 | top_20_original |
| 0.1000 | 2282 | 1386 | 1385 | 897 | 0.6069 | 0.2568 | 2.5671 | top_20_original |
| 0.2000 | 4563 | 3165 | 2307 | 2256 | 0.5056 | 0.4278 | 2.1385 | top_20_original |
| 0.3000 | 6844 | 5034 | 3122 | 3722 | 0.4562 | 0.5789 | 1.9295 | top_20_original |
| 0.0100 | 229 | 64 | 207 | 22 | 0.9039 | 0.0384 | 3.8234 | l1_selected_original |
| 0.0500 | 1141 | 587 | 808 | 333 | 0.7082 | 0.1498 | 2.9953 | l1_selected_original |
| 0.1000 | 2282 | 1385 | 1390 | 892 | 0.6091 | 0.2577 | 2.5764 | l1_selected_original |
| 0.2000 | 4563 | 3195 | 2331 | 2232 | 0.5108 | 0.4322 | 2.1608 | l1_selected_original |
| 0.3000 | 6844 | 5046 | 3156 | 3688 | 0.4611 | 0.5852 | 1.9505 | l1_selected_original |

Les budgets sont arrondis à des dépôts entiers. L'adhésion rompt les liens de score sans utiliser les labels.
Precision@K égale les dépôts détectés divisés par les dépôts sélectionnés. La précision de l'lift divise
par la prévalence de la cohorte. Le nombre d'émetteurs distincts est déclaré séparément.

## 13. Généralisation temporelle

| Recette | Méthode | Période | Effectif | Prévalence | Probabilité moyenne | Brier | AP |
| --- | --- | --- | --- | --- | --- | --- | --- |
| top_20 | originale | 2020 | 9824 | 0.2629 | 0.2606 | 0.1507 | 0.5763 |
| top_20 | originale | 2021 | 12987 | 0.2164 | 0.2465 | 0.1402 | 0.4898 |
| top_20 | Platt | 2020 | 9824 | 0.2629 | 0.2387 | 0.1514 | 0.5763 |
| top_20 | Platt | 2021 | 12987 | 0.2164 | 0.2246 | 0.1393 | 0.4898 |
| top_20 | isotonique | 2020 | 9824 | 0.2629 | 0.2403 | 0.1520 | 0.5602 |
| top_20 | isotonique | 2021 | 12987 | 0.2164 | 0.2259 | 0.1392 | 0.4746 |
| l1_selected | originale | 2020 | 9824 | 0.2629 | 0.2601 | 0.1498 | 0.5809 |
| l1_selected | originale | 2021 | 12987 | 0.2164 | 0.2453 | 0.1405 | 0.4898 |
| l1_selected | Platt | 2020 | 9824 | 0.2629 | 0.2391 | 0.1506 | 0.5809 |
| l1_selected | Platt | 2021 | 12987 | 0.2164 | 0.2246 | 0.1394 | 0.4898 |
| l1_selected | isotonique | 2020 | 9824 | 0.2629 | 0.2406 | 0.1510 | 0.5681 |
| l1_selected | isotonique | 2021 | 12987 | 0.2164 | 0.2259 | 0.1392 | 0.4790 |

Les réoptimisations annuelles sont descriptives et sont disponibles dans le tableau des seuils. Pas de 2020-to-2021
un recalibrage prospectif est réclamé parce que les résultats 2020 n'étaient pas matures en janvier 2021.

## 14. Performance du sous-groupe

| Modèle | Segment | Groupe | Effectif | Prévalence | Probabilité moyenne | Brier | AP | Précision | Rappel | F1 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| top_20_original | issuer_overlap | Vus dans l’entraînement | 3424 | 0.4001 | 0.4278 | 0.2056 | 0.6529 | 0.4648 | 0.8672 | 0.6052 |
| top_20_original | issuer_overlap | Absent de l’entraînement | 19387 | 0.2075 | 0.2216 | 0.1340 | 0.4787 | 0.3838 | 0.7499 | 0.5077 |
| top_20_original | Historique | Financement précédemment observé | 7719 | 0.4081 | 0.4325 | 0.2158 | 0.6198 | 0.4450 | 0.9111 | 0.5980 |
| top_20_original | Historique | Aucun financement précédemment observé | 15092 | 0.1486 | 0.1605 | 0.1084 | 0.3417 | 0.3364 | 0.5952 | 0.4299 |
| top_20_original | année | 2020 | 9824 | 0.2629 | 0.2606 | 0.1507 | 0.5763 | 0.4447 | 0.7995 | 0.5715 |
| top_20_original | année | 2021 | 12987 | 0.2164 | 0.2465 | 0.1402 | 0.4898 | 0.3707 | 0.7616 | 0.4987 |
| l1_selected_original | issuer_overlap | Vus dans l’entraînement | 3424 | 0.4001 | 0.4205 | 0.2040 | 0.6579 | 0.4909 | 0.8051 | 0.6099 |
| l1_selected_original | issuer_overlap | Absent de l’entraînement | 19387 | 0.2075 | 0.2218 | 0.1340 | 0.4793 | 0.3937 | 0.7204 | 0.5092 |
| l1_selected_original | Historique | Financement précédemment observé | 7719 | 0.4081 | 0.4314 | 0.2154 | 0.6214 | 0.4630 | 0.8660 | 0.6034 |
| l1_selected_original | Historique | Aucun financement précédemment observé | 15092 | 0.1486 | 0.1597 | 0.1082 | 0.3442 | 0.3427 | 0.5675 | 0.4273 |
| l1_selected_original | année | 2020 | 9824 | 0.2629 | 0.2601 | 0.1498 | 0.5809 | 0.4592 | 0.7611 | 0.5728 |
| l1_selected_original | année | 2021 | 12987 | 0.2164 | 0.2453 | 0.1405 | 0.4898 | 0.3821 | 0.7242 | 0.5002 |

La méthodologie fait également état de secteurs suffisamment soutenus. Un seuil commun surgelé est appliqué
dans chaque règle, sans les décisions sector-specific.

## 15. Incertitude statistique

300 appaired bootstrap samples resample CIKs avec tous leurs fichiers.
Les seuils et les transformations des scores restent fixes. Condition d'intervalle lors du développement antérieur
sélection et omettre les chocs time-wide et la variabilité de sélection.

| Contraste | Métrique | Émetteurs | Réplications | Borne basse | Borne haute |
| --- | --- | --- | --- | --- | --- |
| top_20_original f1 moins la valeur par défaut originale | f1 | 19833 | 300 | 0.1714 | 0.2097 |
| top_20_original f1 moins la valeur par défaut originale | précision | 19833 | 300 | -0.2478 | -0.2032 |
| top_20_original f1 moins la valeur par défaut originale | rappel | 19833 | 300 | 0.5297 | 0.5615 |
| top_20_original f1 moins la valeur par défaut originale | cost_ratio_1 | 19833 | 300 | 0.1033 | 0.1214 |
| l1_selected_original f1 moins la valeur par défaut originale | f1 | 19833 | 300 | 0.1535 | 0.1880 |
| l1_selected_original f1 moins la valeur par défaut originale | précision | 19833 | 300 | -0.2131 | -0.1744 |
| l1_selected_original f1 moins la valeur par défaut originale | rappel | 19833 | 300 | 0.4665 | 0.4996 |
| l1_selected_original f1 moins la valeur par défaut originale | cost_ratio_1 | 19833 | 300 | 0.0852 | 0.1003 |

## 16. Quelques règles de calibration et de décision

top_20 conserve l'original avec le seuil F1 0.2911867201. l1_selected conserve l'original avec le seuil F1 0.3027580380.

| Modèle | Stratégie | AP | ROC-AUC | Brier | Précision | Rappel | F1 | TP | TN | FP | FN |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| xgboost_full_standard_no_year | par défaut | 0.5326 | 0.7911 | 0.1445 | 0.6198 | 0.2590 | 0.3654 | 1397 | 16561 | 857 | 3996 |
| full_standard | par défaut | 0.5060 | 0.7775 | 0.1484 | 0.6104 | 0.2092 | 0.3116 | 1128 | 16698 | 720 | 4265 |
| dummy_prior | par défaut | 0.2364 | 0.5000 | 0.1812 | 0.0000 | 0.0000 | 0.0000 | 0 | 17418 | 0 | 5393 |
| top_20_original | par défaut | 0.5296 | 0.7898 | 0.1447 | 0.6299 | 0.2342 | 0.3414 | 1263 | 16676 | 742 | 4130 |
| top_20_original | f1 | 0.5296 | 0.7898 | 0.1447 | 0.4037 | 0.7797 | 0.5319 | 4205 | 11206 | 6212 | 1188 |
| top_20_original | recall_0.7 | 0.5296 | 0.7898 | 0.1447 | 0.4228 | 0.7002 | 0.5273 | 3776 | 12264 | 5154 | 1617 |
| top_20_platt | par défaut | 0.5296 | 0.7898 | 0.1445 | 0.6607 | 0.2066 | 0.3147 | 1114 | 16846 | 572 | 4279 |
| top_20_isotonic | par défaut | 0.5138 | 0.7887 | 0.1447 | 0.6160 | 0.2481 | 0.3537 | 1338 | 16584 | 834 | 4055 |
| l1_selected_original | par défaut | 0.5321 | 0.7918 | 0.1445 | 0.6094 | 0.2577 | 0.3623 | 1390 | 16527 | 891 | 4003 |
| l1_selected_original | f1 | 0.5321 | 0.7918 | 0.1445 | 0.4165 | 0.7419 | 0.5335 | 4001 | 11812 | 5606 | 1392 |
| l1_selected_original | recall_0.7 | 0.5321 | 0.7918 | 0.1445 | 0.4266 | 0.7002 | 0.5302 | 3776 | 12342 | 5076 | 1617 |
| l1_selected_platt | par défaut | 0.5321 | 0.7918 | 0.1442 | 0.6501 | 0.2153 | 0.3234 | 1161 | 16793 | 625 | 4232 |
| l1_selected_isotonic | par défaut | 0.5202 | 0.7914 | 0.1443 | 0.6294 | 0.2336 | 0.3408 | 1260 | 16676 | 742 | 4133 |

Le modèle, le pipeline, la cartographie et tous les seuils sont sérialisés ensemble. Le manifeste
enregistre la provenance, les empreintes digitales et les échéances.

## 17. Limites

Les hyperparamètres ont été sélectionnés en utilisant les mêmes deux plis, de sorte que leurs scores OOF ne sont pas entièrement
indépendamment des choix de développement. Les estimateurs de pli sont formés à moins de données que les
L'estimateur complet. La validation principale est réutilisée et ses résultats de décision sont optimistes après la sélection.
L'évaluation finale 2024 est nécessaire pour quantifier les performances sur la période réservée.

## 18. Recommandations pour l'explicitabilité du modèle

Expliquer la marge brute de l'estimateur primaire et la distinguer de la probabilité de gel
cartographie et seuil. Utilisez des exemples de filing-level et décrivez les observations répétées de l'émetteur.
Conserver les résultats finaux des tests scellés jusqu'à ce que le protocole d'évaluation soit ouvert.

## 19. Conclusion

Top-20 conserve ses probabilités d’origine et le seuil F1 de 0,2911867201. L1 conserve ses probabilités d’origine et le seuil F1 de 0,3027580380. Les métriques de classement dépendent des scores. Le seuil modifie la précision et la couverture de la règle de décision. L’évaluation finale applique les règles figées.

- [Scores de probabilité et calibration ](tables/calibration_comparison.csv)
- [Seuils et matrices de confusion](tables/optimal_thresholds.csv)
- [Scénarios de coût](tables/cost_scenarios.csv)
- [CI pour tous les contrastes](tables/confidence_intervals.csv)
- [Livré et gains](tables/lift_analysis.csv)
