# Évaluation finale sur la cohorte 2024

Prédiction des financements en fonds propres ultérieurs par apprentissage automatique à partir des données SEC Form D

## 1. Évaluation finale sur le test réservé

Cette évaluation rétrospective porte sur la présélection des dépôts SEC Form D à partir d’un suivi de 24 mois calendaires.

## 2. Question de recherche

Les caractéristiques financières, structurelles et historiques connues au moment d’un dépôt permettent-elles de prévoir un nouveau dépôt éligible dans les 24 mois ?

## 3. Objectifs

La précision moyenne (AP) est la métrique principale. scikit-learn la calcule en pondérant les précisions par les incréments de rappel. L’analyse couvre également la discrimination, les probabilités, les règles de décision, l’incertitude et la capacité de revue.

## 4. Intégrité des modèles figés

Les deux manifestes et toutes les empreintes SHA-256 vérifiées concordent. Les pipelines ajustés reproduisent les cinq séries de probabilités de validation. L1 et Top-20 conservent leurs scores d’origine, les poids standard et les seuils exacts. Ils utilisent respectivement 246 et 205 colonnes pour 179 et 160 arbres. La source et les cinq modèles ont de nouveau été vérifiés après évaluation. Les prédictions de validation des références et la signature du calcul des modèles avancés corroborent la provenance. L’empreinte du bundle logistique est enregistrée dans le verrou. L’empreinte SHA-256 des scores verrouillés est `aeb6a1a77a5b7dc2c36d04dcb95daaf79e290fe782e94cbf2b1f6b1f153fe94b`.

## 5. Protocole temporel

Le découpage est de 47 935 dépôts d’entraînement, 21 325 pour la première purge, 22 811 en validation, 22 225 pour la seconde purge et 7 006 en test. Les 67 trimestres locaux consécutifs couvrent jusqu’au 2026-09-29, au-delà de la dernière échéance de suivi du test (2026-09-27). Le rejeu des seuls historiques retrouve les valeurs archivées, y compris avec seuil trimestrielle. Les labels de développement sont mûrs au 2023-12-30. Le gel est enregistré au 2026-12-01T10:32:59+01:00, après les dépôts de test. L’analyse exploratoire antérieure a utilisé des agrégats. Les prédictions et le protocole ont été figés avant la jointure aux labels individuels du test. Il s’agit d’une évaluation rétrospective d’une cohorte ultérieure.

## 6. Caractéristiques de la cohorte

Les [tableaux de distribution](tables/dataset_distribution.csv) détaillent mois, trimestres, secteurs et types d’entité. Les dépôts, les émetteurs et les levées économiques sont des unités distinctes.

| Période | Dépôts | Émetteurs | Positifs | Négatifs | Prévalence | Négatifs / positifs | Présent en entraînement | Historique observé |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| train | 47935 | 36213 | 12572 | 35363 | 0.2623 | 2.8128 | 1.0000 | 0.3385 |
| validation | 22811 | 19833 | 5393 | 17418 | 0.2364 | 3.2297 | 0.1501 | 0.3384 |
| essai | 7006 | 6719 | 1346 | 5660 | 0.1921 | 4.2051 | 0.0769 | 0.3356 |

## 7. Comparaison aux modèles de référence

| Modèle | AP | ROC-AUC | Brier | Perte logarithmique | Précision | Rappel | F1 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| XGBoost L1 | 0.5421 | 0.8132 | 0.1234 | 0.3855 | 0.6631 | 0.3217 | 0.4332 |
| XGBoost Top-20 | 0.5427 | 0.8142 | 0.1233 | 0.3865 | 0.6787 | 0.3076 | 0.4233 |
| XGBoost complet | 0.5421 | 0.8132 | 0.1233 | 0.3851 | 0.6600 | 0.3172 | 0.4285 |
| Logistique complète | 0.5152 | 0.7914 | 0.1242 | 0.3935 | 0.7063 | 0.2162 | 0.3311 |
| Dummy Prior | 0.1921 | 0.5000 | 0.1601 | 0.5029 | 0.0000 | 0.0000 | 0.0000 |

## 8. Discrimination finale

L1 atteint 0,5421 d’AP et 0,8132 de ROC-AUC. L’écart d’AP sur Dummy Prior vaut +0,3500 (IC à 95 % de +0,3187 à +0,3793). Face à la régression logistique, il vaut +0,0269 (IC à 95 % de +0,0131 à +0,0410). L’intervalle apparié soutient un avantage de L1. Face à XGBoost Full, l’écart est +0,0000 (IC à 95 % de −0,0072 à +0,0071), avec zéro dans l’intervalle.

## 9. Calibration des probabilités

La probabilité moyenne de L1 est de 24,19 % pour 19,21 % observés. Avec dix tranches fixes, l’ECE vaut 0,0519 et la MCE 0,1119. L’ordonnée à l’origine du diagnostic de calibration vaut −0,287 et sa pente 1,124. Le gain relatif en Brier face à Dummy Prior est de 0,229. L’interprétation mobilise les courbes de fiabilité et la sensibilité aux tranches. La pente et l’ordonnée à l’origine sont indéterminées pour le score constant.

## 10. Classification aux seuils figés

Le logiciel affiche une précision de zéro quand aucune prédiction positive n’est émise. Le tableau conserve l’indication que la précision est indéfinie dans ce cas.

| Modèle | Règle | Seuil | Précision | Rappel | F1 | TP | TN | FP | FN |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| XGBoost L1 | par défaut | 0.5000 | 0.6631 | 0.3217 | 0.4332 | 433 | 5440 | 220 | 913 |
| XGBoost L1 | f1 | 0.3028 | 0.3623 | 0.7348 | 0.4853 | 989 | 3919 | 1741 | 357 |
| XGBoost L1 | recall_0.7 | 0.3199 | 0.3768 | 0.6917 | 0.4878 | 931 | 4120 | 1540 | 415 |
| XGBoost Top-20 | par défaut | 0.5000 | 0.6787 | 0.3076 | 0.4233 | 414 | 5464 | 196 | 932 |
| XGBoost Top-20 | f1 | 0.2912 | 0.3510 | 0.7831 | 0.4847 | 1054 | 3711 | 1949 | 292 |
| XGBoost Top-20 | recall_0.7 | 0.3232 | 0.3780 | 0.7058 | 0.4924 | 950 | 4097 | 1563 | 396 |
| XGBoost complet | par défaut | 0.5000 | 0.6600 | 0.3172 | 0.4285 | 427 | 5440 | 220 | 919 |
| Logistique complète | par défaut | 0.5000 | 0.7063 | 0.2162 | 0.3311 | 291 | 5539 | 121 | 1055 |
| Dummy Prior | par défaut | 0.5000 | 0.0000 | 0.0000 | 0.0000 | 0 | 5660 | 0 | 1346 |

## 11. Comparaison entre validation et test

L’AP dépend de la prévalence. Le rapport AP sur prévalence, la ROC-AUC et les métriques probabilistes éclairent les évolutions du classement et de la généralisation. Une différence entre périodes ne suffit pas à identifier un surajustement.

| Métrique | Validation | Test | Écart | Écart relatif |
| --- | --- | --- | --- | --- |
| average_precision | 0.5321 | 0.5421 | 0.0100 | 0.0187 |
| ap_over_prevalence | 2.2508 | 2.8218 | 0.5709 | 0.2537 |
| roc_auc | 0.7918 | 0.8132 | 0.0214 | 0.0271 |
| Brier | 0.1445 | 0.1234 | -0.0211 | -0.1460 |
| log_loss | 0.4350 | 0.3855 | -0.0495 | -0.1139 |
| précision | 0.4165 | 0.3623 | -0.0542 | -0.1301 |
| rappel | 0.7419 | 0.7348 | -0.0071 | -0.0096 |
| f1 | 0.5335 | 0.4853 | -0.0482 | -0.0903 |

## 12. Incertitude statistique

Les intervalles percentiles proviennent de 1 000 tirages bootstrap appariés par CIK, partagés entre les modèles. Les ajustements et seuils demeurent fixes. Les seuils F1 propres à chaque modèle comparent des règles de décision complètes. Le regroupement prend en compte les émetteurs récurrents. Les chocs calendaires, les trois seuls trimestres de test et les comparaisons multiples non corrigées limitent l’inférence. Un intervalle contenant zéro ne démontre pas l’équivalence.

| Modèle | Référence | Écart | Borne basse | Borne haute |
| --- | --- | --- | --- | --- |
| l1_selected | dummy_prior | 0.3500 | 0.3187 | 0.3793 |
| l1_selected | full_standard | 0.0269 | 0.0131 | 0.0410 |
| l1_selected | xgboost_full_standard_no_year | 0.0000 | -0.0072 | 0.0071 |
| l1_selected | top_20 | -0.0005 | -0.0057 | 0.0051 |
| top_20 | full_standard | 0.0275 | 0.0140 | 0.0416 |

## 13. Dérive des données

Les tranches numériques reposent sur les quantiles d’entraînement. Les valeurs manquantes forment une tranche. Les modalités inédites sont regroupées et suivies. Le PSI applique un faible plancher de probabilité, la divergence JS utilise la base 2 et Wasserstein conserve les unités des variables. Les changements de covariables et de prévalence restent descriptifs. Établir un changement de relation prédictive demanderait d’autres éléments.

| Variable | Psi | Divergence JS | Wasserstein | Manquants en entraînement | Manquants dans la période | Part de modalités inédites |
| --- | --- | --- | --- | --- | --- | --- |
| filing_year | 26.0230 | 0.9999 | 8.9322 | 0.0000 | 0.0000 | — |
| filing_month | 2.9777 | 0.1416 | 1.6008 | 0.0000 | 0.0000 | — |
| state_or_country | 0.1526 | 0.0237 | — | 0.0000 | 0.0000 | 0.0013 |
| incorporation_jurisdiction | 0.1311 | 0.0203 | — | 0.0002 | 0.0001 | 0.0006 |
| Industrie | 0.0952 | 0.0163 | — | 0.0000 | 0.0000 | 0.0000 |

## 14. Généralisation par trimestre

| Groupe | Dépôts | Émetteurs | Positifs | Prévalence | AP | ROC-AUC | Brier | Précision | Rappel | F1 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 2024Q1 | 2432 | 2393 | 450 | 0.1850 | 0.5642 | 0.8298 | 0.1163 | 0.3736 | 0.7356 | 0.4955 |
| 2024Q2 | 2355 | 2326 | 466 | 0.1979 | 0.5268 | 0.7927 | 0.1306 | 0.3485 | 0.7210 | 0.4699 |
| 2024Q3 | 2219 | 2187 | 430 | 0.1938 | 0.5396 | 0.8167 | 0.1235 | 0.3659 | 0.7488 | 0.4916 |

## 15. Performances par sous-groupe

Les autres secteurs et types d’entité figurent dans les [performances par sous-groupe](tables/subgroup_performance.csv). Les métriques sont masquées sous 150 dépôts ou 15 observations dans l’une des classes.

| Dimension | Groupe | Dépôts | Émetteurs | Positifs | Prévalence | AP | ROC-AUC | Brier | Précision | Rappel | F1 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| émetteur | Vus dans l’entraînement | 539 | 478 | 242 | 0.4490 | 0.7449 | 0.7731 | 0.1917 | 0.5520 | 0.8554 | 0.6710 |
| émetteur | Absent de l’entraînement | 6467 | 6241 | 1104 | 0.1707 | 0.4858 | 0.8051 | 0.1177 | 0.3321 | 0.7083 | 0.4522 |
| Historique | Observé | 2351 | 2152 | 876 | 0.3726 | 0.6502 | 0.7308 | 0.1971 | 0.4408 | 0.8550 | 0.5817 |
| Historique | Aucune observation | 4655 | 4655 | 470 | 0.1010 | 0.2529 | 0.7881 | 0.0862 | 0.2328 | 0.5106 | 0.3198 |

## 16. Scénarios de décision financière

Les coûts sont exprimés en unités hypothétiques. Un faux positif coûte 1. Les règles théoriques supposent des probabilités suffisamment calibrées et des coûts constants. Le tableau présente les scénarios définis avant l’évaluation. Aucun profit ni aucune perte n’a été observé.

| Ratio FN/FP | Modèle | Règle | FP | FN | Coût par dépôt |
| --- | --- | --- | --- | --- | --- |
| 1 | l1_selected | f1 | 1741 | 357 | 0.2995 |
| 1 | l1_selected | théorique | 220 | 913 | 0.1617 |
| 1 | all_negative | trivial | 0 | 1346 | 0.1921 |
| 1 | all_positive | trivial | 5660 | 0 | 0.8079 |
| 2 | l1_selected | f1 | 1741 | 357 | 0.3504 |
| 2 | l1_selected | théorique | 1380 | 458 | 0.3277 |
| 2 | all_negative | trivial | 0 | 1346 | 0.3842 |
| 2 | all_positive | trivial | 5660 | 0 | 0.8079 |
| 5 | l1_selected | f1 | 1741 | 357 | 0.5033 |
| 5 | l1_selected | théorique | 2816 | 95 | 0.4697 |
| 5 | all_negative | trivial | 0 | 1346 | 0.9606 |
| 5 | all_positive | trivial | 5660 | 0 | 0.8079 |
| 10 | l1_selected | f1 | 1741 | 357 | 0.7581 |
| 10 | l1_selected | théorique | 3329 | 45 | 0.5394 |
| 10 | all_negative | trivial | 0 | 1346 | 1.9212 |
| 10 | all_positive | trivial | 5660 | 0 | 0.8079 |

## 17. Précision@K et lift

Le score détermine l’ordre, puis l’accession départage les ex æquo. La capacité est arrondie à l’entier supérieur, comme en validation. La file rétrospective peut compter plusieurs dépôts du même émetteur. Une utilisation en conditions réelles demanderait un test prospectif, avec une capacité fixée par période.

| Budget | Dépôts | Émetteurs distincts | Positifs détectés | Fausses alertes | Précision@K | Rappel@K | Lift |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 0.0100 | 71 | 36 | 63 | 8 | 0.8873 | 0.0468 | 4.6186 |
| 0.0500 | 351 | 249 | 266 | 85 | 0.7578 | 0.1976 | 3.9446 |
| 0.1000 | 701 | 562 | 455 | 246 | 0.6491 | 0.3380 | 3.3785 |
| 0.2000 | 1402 | 1230 | 684 | 718 | 0.4879 | 0.5082 | 2.5394 |
| 0.3000 | 2102 | 1909 | 851 | 1251 | 0.4049 | 0.6322 | 2.1073 |

## 18. Analyse des erreurs

Au seuil F1 de L1, 64,4 % des faux négatifs sont sans historique observable en 2024, contre 69,7 % en validation. Pour un faux positif, aucun dépôt ultérieur éligible n’a été observé. Les profils complets couvrent les montants, l’ancienneté, le secteur et le type d’entité pour les deux modèles. Une prédiction est proche du seuil à une distance d’au plus 0,02. Les erreurs à score extrême sont les faux positifs de score au moins 0,8 et les faux négatifs de score au plus 0,1.

| Période | Résultat | Effectif | Part sans historique | Montant vendu médian | Montant d’offre médian | Part proche du seuil | Part des erreurs à score extrême |
| --- | --- | --- | --- | --- | --- | --- | --- |
| validation | Pays tiers | 4001 | 0.3182 | 2687050.0000 | 3844217.0000 | 0.0685 | — |
| validation | TN | 11812 | 0.8811 | 1500000.0000 | 3000000.0000 | 0.0508 | — |
| validation | FP | 5606 | 0.4356 | 3926174.0000 | 5000000.0000 | 0.1095 | 0.0061 |
| validation | FN | 1392 | 0.6968 | 1687496.5000 | 3500000.0000 | 0.1523 | 0.1430 |
| essai | Pays tiers | 989 | 0.2427 | 1999999.0000 | 3093968.0000 | 0.0698 | — |
| essai | TN | 3919 | 0.8660 | 1250000.0000 | 3000000.0000 | 0.0536 | — |
| essai | FP | 1741 | 0.4543 | 3999997.0000 | 5000000.0000 | 0.1361 | 0.0086 |
| essai | FN | 357 | 0.6443 | 1492103.0000 | 3864618.5000 | 0.1625 | 0.1513 |

## 19. Stabilité des attributions SHAP

TreeExplainer utilise les chemins des arbres et les log-odds bruts sur les matrices sauvegardées en float32 dense. La somme des contributions est vérifiée contre la marge et la sigmoïde contre les probabilités verrouillées. Les contributions sont sommées dans chaque groupe avant la moyenne des importances absolues. Les attributions décrivent les modèles ajustés.

| Modèle | Niveau | Spearman |
| --- | --- | --- |
| XGBoost L1 | source_group | 0.9981 |
| XGBoost L1 | financial_block | 1.0000 |
| XGBoost Top-20 | source_group | 0.9965 |
| XGBoost Top-20 | financial_block | 1.0000 |

| Modèle | Variable | Rang en validation | Rang en test | Part en validation | Part en test |
| --- | --- | --- | --- | --- | --- |
| XGBoost L1 | Entreprise et secteur | 1 | 1 | 0.3959 | 0.3858 |
| XGBoost L1 | Financement historique | 2 | 2 | 0.3276 | 0.3340 |
| XGBoost Top-20 | Entreprise et secteur | 1 | 1 | 0.4080 | 0.3988 |
| XGBoost Top-20 | Financement historique | 2 | 2 | 0.3477 | 0.3530 |

## 20. Modèle principal et modèle compact

L’AP de Top-20 vaut 0,5427 contre 0,5421 pour L1. L’écart L1 moins Top-20 est de −0,0005 (IC à 95 % de −0,0057 à +0,0051). L’ordre reste incertain. La corrélation de Pearson des probabilités vaut 0,9909 et les décisions F1 concordent à 94,02 %. Les temps correspondent à un seul lot mesuré sur la machine du projet.

| Modèle | Groupes sources | Colonnes encodées | Arbres | Feuilles | Octets | Transformation (s) | Inférence (s) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| XGBoost L1 | 39.0000 | 246 | 179.0000 | 2514.0000 | 95149 | 0.2926 | 0.0228 |
| XGBoost Top-20 | 20.0000 | 205 | 160.0000 | 3651.0000 | 127099 | 0.2790 | 0.0161 |

## 21. Interprétation financière

Dans le premier centile, 63 dépôts positifs figurent parmi 71 dossiers, soit 4,62 fois la prévalence. La règle F1 atteint 73,5 % de rappel pour 36,2 % de précision. La capacité de revue, la tolérance aux dossiers manqués et la fiabilité des probabilités déterminent la pertinence de l’usage.

## 22. Réponse à la question de recherche

L’écart d’AP de L1 sur Dummy Prior vaut +0,3500 (IC à 95 % de +0,3187 à +0,3793). Sur la logistique, il vaut +0,0269 (IC à 95 % de +0,0131 à +0,0410). Le test soutient donc l’existence d’un signal de classement. Les tableaux SHAP et de sous-groupes détaillent les contributions historiques et structurelles. Le rappel le plus faible des sous-groupes d’émetteurs et d’historiques retenus est de 51,1 %, sans historique observable.

## 23. Limites

La population réglementaire SEC ne couvre qu’une partie des financements. Un événement économique peut correspondre à plusieurs dépôts. Les historiques peuvent être incomplets et les émetteurs se répéter. L’horizon de 24 mois, l’écart temporel avec l’entraînement et les trois trimestres de 2024 limitent la généralisation. Les coûts sont hypothétiques et les attributions descriptives. Les labels de développement sont mûrs avant 2024, mais la sélection documentée est rétrospective.

## 24. Perspectives

Évaluer une file de revue prospective avec une capacité fixée par période, mesurer les coûts réels, valider sur d’autres cohortes matures et tester la généralisation aux émetteurs avec peu d’historique.

## 25. Conclusion

L1 obtient une AP de 0,5421, une ROC-AUC de 0,8132 et un lift de 3,38 dans le premier décile. Le test documente son utilité pour la présélection réglementaire. Le déploiement et les décisions monétaires fondées sur les probabilités restent à évaluer prospectivement. Les figures prioritaires sont les courbes précision-rappel, les intervalles appariés d’AP, la fiabilité, la capacité et la stabilité SHAP.
