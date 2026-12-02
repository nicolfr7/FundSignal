# Modèles de référence pour le financement ultérieur de SEC Form D

## 1. Introduction

Nous évaluons la capacité à prévoir un autre dépôt éligible de financement en fonds propres dans les 24 mois calendaires. La cible décrit un événement réglementaire observable. Un même financement économique peut couvrir plusieurs numéros d’offre. D’autres financements peuvent être hors périmètre.

## 2. Méthodologie expérimentale

Deux classifieurs naïfs scikit-learn, six régressions logistiques principales et six variantes appariées sans année utilisent les mêmes observations. Les modèles principaux réemploient les matrices linéaires creuses et les pipelines ajustés. Les variantes réajustent le prétraitement sur l’entraînement sans l’année de dépôt. La régression applique une pénalité L2 avec C=1, le solveur LBFGS compatible avec les matrices creuses et au plus 2 000 itérations. Sur les 12 ajustements, le nombre d’itérations varie de 295 à 449 et aucun avertissement n’est enregistré. Cette étape ne fixe pas de seuil, de variables ni d’hyperparamètres pour la production.

## 3. Séparation temporelle des données

| Partition | lignes | Première date | Dernière date | Dernière échéance |
| --- | --- | --- | --- | --- |
| train | 47935 | 2013-01-02 | 2017-12-29 | 2019-12-29 |
| purge_before_validation | 21325 | 2018-01-02 | 2019-12-31 | 2021-12-31 |
| validation | 22811 | 2020-01-02 | 2021-12-30 | 2023-12-30 |
| purge_before_test | 22225 | 2022-01-03 | 2023-12-29 | 2025-12-29 |
| essai | 7006 | 2024-01-02 | 2024-09-27 | 2026-09-27 |

La dernière date limite pour l'étiquette de formation est fixée avant le début de la validation. La dernière date limite pour la validation de l'étiquette tombe avant le début du test. Les observations purgées ne contribuent à aucune ligne supervisée. Les dépôts admissibles Point-in-time peuvent contribuer à l'historique d'un émetteur ultérieur. La réserve 2024 est représentée ici par des métadonnées pour une vérification fractionnée seulement.

## 4. Mesures d'évaluation

Les décisions de classe utilisent P(y=1) à 0.5 ou au-dessus. ROC-AUC et la précision moyenne (AP) utilisent les probabilités. AP est calculé comme la précision recall-increment-weighted et est déclaré séparément de toute définition trapézoïdale. Les tableaux fournissent également la précision, la précision équilibrée, la précision, le rappel, la spécificité, F1, MCC, Brier score, perte logarithmique et les comptes de confusion. La précision est rapportée comme zéro avec un drapeau non défini séparé quand aucun positif n'est prédit. ROC-AUC est vide pour les groupes single-class.

Intervalles utilisent le bootstrap percentile 300 des répliques de l'ensemble des émetteurs de validation, avec la semence 2026. Les contrastes combinés réutilisent les mêmes tirages. Cette condition d'intervalle sur les modèles équipés, et le rééchantillonnage issuer-level ne peut pas représenter des chocs partagés par les périodes de classement ou l'incertitude découlant du réajustement du modèle.

## 5. Résultats des classifieurs naïfs

La prévalence positive était **26.23%** dans l’entraînement et **23.64%** lors de la validation. Le classifieur naïf majoritaire prédit la classe 0 et sa précision de validation **76.36%** égale la prévalence négative de validation. Sa probabilité zéro positive produit de lourdes pénalités log-loss sur les lignes positives. Le classifieur naïf stratifié dessine une forte probabilité 0 ou 1 en utilisant la prévalence de la classe d'entraînement. Sa variabilité de validation sur les graines fixes 30 est montrée ci-dessous.

| Métrique | Moyenne | Écart-type | Minimum | Maximum |
| --- | --- | --- | --- | --- |
| précision | 0.6256 | 0.0029 | 0.6205 | 0.6320 |
| f1 | 0.2500 | 0.0056 | 0.2379 | 0.2589 |
| roc_auc | 0.5008 | 0.0037 | 0.4930 | 0.5061 |
| average_precision | 0.2367 | 0.0013 | 0.2340 | 0.2387 |

## 6. Résultats de la régression logistique

| Modèle | ROC-AUC | AP | F1 | Précision | Rappel | Brier |
| --- | --- | --- | --- | --- | --- | --- |
| dummy_most_frequent | 0.5000 | 0.2364 | 0.0000 | 0.0000 | 0.0000 | 0.2364 |
| dummy_stratified | 0.5001 | 0.2364 | 0.2496 | 0.2365 | 0.2642 | 0.3756 |
| full_standard | 0.7775 | 0.5060 | 0.3116 | 0.6104 | 0.2092 | 0.1484 |
| full_balanced | 0.7769 | 0.5045 | 0.5169 | 0.4159 | 0.6829 | 0.1787 |
| reduced_standard | 0.7763 | 0.5032 | 0.3119 | 0.5862 | 0.2125 | 0.1491 |
| reduced_balanced | 0.7755 | 0.5014 | 0.5072 | 0.4137 | 0.6555 | 0.1786 |
| no_history_standard | 0.7389 | 0.4233 | 0.1616 | 0.5606 | 0.0944 | 0.1573 |
| no_history_balanced | 0.7377 | 0.4201 | 0.4848 | 0.3732 | 0.6913 | 0.1897 |

Parmi les modèles primaires, **full_standard** possède le plus haut ROC-AUC (0.7775), **full_standard** possède le plus haut AP (0.5060) et **full_balanced** possède le plus haut F1 à 0.5 (0.5169). L'intervalle AP de validation pour full_standard est [0.4818, 0.5260].

### Résultats de la formation

| Modèle | ROC-AUC | AP | F1 | Précision | Rappel | Brier |
| --- | --- | --- | --- | --- | --- | --- |
| dummy_most_frequent | 0.5000 | 0.2623 | 0.0000 | 0.0000 | 0.0000 | 0.2623 |
| dummy_stratified | 0.5000 | 0.2623 | 0.2624 | 0.2623 | 0.2626 | 0.3872 |
| full_standard | 0.7799 | 0.5469 | 0.3824 | 0.6024 | 0.2801 | 0.1563 |
| full_balanced | 0.7792 | 0.5444 | 0.5536 | 0.4325 | 0.7689 | 0.1937 |
| reduced_standard | 0.7793 | 0.5449 | 0.3807 | 0.5953 | 0.2798 | 0.1566 |
| reduced_balanced | 0.7786 | 0.5422 | 0.5544 | 0.4335 | 0.7689 | 0.1940 |
| no_history_standard | 0.7432 | 0.4598 | 0.2348 | 0.5493 | 0.1493 | 0.1663 |
| no_history_balanced | 0.7418 | 0.4545 | 0.5302 | 0.3991 | 0.7897 | 0.2081 |

## 7. Analyse de l'équilibre de classe

Pour la régression logistique complète, les changements d'équilibrage se rappellent de 0.209 à 0.683, la précision de 0.610 à 0.416, F1 de 0.312 à 0.517 et les faux positifs de 720 à 5,173. Les poids train-only sont 0.678 pour les classes 0 et 1.906 pour les classes 1. AP est complètement équilibré et passe de 0.5060 à 0.5045. La comparaison des seuils mesure l'effet combiné du modèle adapté et de la règle de décision commune 0.5.

| Modèle | Référence | Δ ROC-AUC | Δ AP | Δ F1 | Δ Rappel | Δ Brier |
| --- | --- | --- | --- | --- | --- | --- |
| full_balanced | full_standard | -0.0006 | -0.0015 | 0.2054 | 0.4738 | 0.0303 |
| reduced_balanced | reduced_standard | -0.0008 | -0.0018 | 0.1953 | 0.4430 | 0.0295 |
| no_history_balanced | no_history_standard | -0.0012 | -0.0032 | 0.3232 | 0.5969 | 0.0324 |

## 8. Comparaison de la configuration des variables

Les modèles complets, réduits et no-history ont des colonnes 248, 242, et 231. Les modèles no-year ont chacun une colonne de moins. La réduction supprime trois champs sources et les indicateurs de manque correspondants. Les comparaisons appariées ci-dessous utilisent le même ordre de ligne, les mêmes périodes d'ajustement et les mêmes paramètres d'optimisation.

| Modèle | Référence | Δ ROC-AUC | Δ AP | Δ F1 | Δ Rappel | Δ Brier |
| --- | --- | --- | --- | --- | --- | --- |
| full_standard | reduced_standard | 0.0012 | 0.0028 | -0.0004 | -0.0033 | -0.0007 |
| full_balanced | reduced_balanced | 0.0014 | 0.0031 | 0.0097 | 0.0274 | 0.0001 |

## 9. Étude historique sur l'ablation du financement

No-history supprime les caractéristiques de financement antérieures, les variables dérivées et les indicateurs historiques de manque. Sa comparaison avec les estimations complètes de la valeur prédictive différentielle de ce bloc selon la même spécification. Pour la régression logistique standard, l'historique augmente ROC-AUC par 0.0386, AP par 0.0827 et F1 par 0.1500. L'intervalle issuer-bootstrap jumelé pour la différence AP est [0.0667, 0.0954]. Cohorte et le comportement de classement peuvent aider à expliquer l'association observée.

| Modèle | Référence | Δ ROC-AUC | Δ AP | Δ F1 | Δ Rappel | Δ Brier |
| --- | --- | --- | --- | --- | --- | --- |
| full_standard | no_history_standard | 0.0386 | 0.0827 | 0.1500 | 0.1148 | -0.0089 |
| reduced_standard | no_history_standard | 0.0374 | 0.0800 | 0.1504 | 0.1181 | -0.0082 |
| full_balanced | no_history_balanced | 0.0392 | 0.0844 | 0.0322 | -0.0083 | -0.0110 |
| reduced_balanced | no_history_balanced | 0.0378 | 0.0813 | 0.0225 | -0.0358 | -0.0111 |

## 10. Sensibilité à l’année de dépôt

Ces différences soustraitent le modèle assorti à l'année de classement de l'ajustement sans celui-ci. L'échelle train-fitted de l'année civile extrapole à des dates ultérieures, de sorte que son utilisation peut affecter le niveau de probabilité prédit ainsi que le classement. Pour la norme complète, les changements d'année d'émission AP par -0.0010 et F1 par +0.0499 à le seuil fixe. Dans tous les cas, reduced_balanced_no_year possède le F1 le plus élevé (0.5261). Il s'agit d'un résultat de sensibilité sur l'ensemble de validation partagée.

| Modèle | Référence | Δ ROC-AUC | Δ AP | Δ F1 | Δ Rappel | Δ Brier |
| --- | --- | --- | --- | --- | --- | --- |
| full_standard_no_year | full_standard | -0.0004 | -0.0010 | 0.0499 | 0.0543 | 0.0002 |
| full_balanced_no_year | full_balanced | -0.0004 | -0.0010 | 0.0089 | 0.0890 | 0.0113 |
| reduced_standard_no_year | reduced_standard | -0.0003 | -0.0007 | 0.0624 | 0.0706 | 0.0004 |
| reduced_balanced_no_year | reduced_balanced | -0.0003 | -0.0007 | 0.0189 | 0.1244 | 0.0145 |
| no_history_standard_no_year | no_history_standard | -0.0005 | -0.0009 | 0.0697 | 0.0560 | 0.0004 |
| no_history_balanced_no_year | no_history_balanced | -0.0005 | -0.0010 | 0.0186 | 0.1057 | 0.0163 |

## 11. Interprétation financière des coefficients

Les coefficients proviennent d'une régression logistique standard complète, sauf indication contraire. Un changement numérique one-unit signifie un écart-type de formation sur l'échelle de travail réelle. Pour un montant log-transformed, il s'agit d'un changement de log(1 + montant), pas d'un dollar. Pour un indicateur binaire, exp(coefficient) donne le multiplicateur de cotes conditionnelles pour un changement one-unit. Pour deux catégories d'industries A et B, exp(beta_A − beta_B) compare leurs cotes ajustées tout en maintenant d'autres entrées fixes. Les coefficients de catégorie individuelle dépendent de l'encodage et de l'interception régularisée. Les antécédents corrélés, la taille des transactions et les ratios dérivés peuvent redistribuer les poids, et L2 réduit les coefficients. Le coefficient de quantité cumulative positive et le coefficient de quantité moyenne historique négatif illustrent comment le dénombrement, le total et la moyenne inclus conjointement décrivent différentes comparaisons conditionnelles. Plusieurs de ces entrées ne peuvent pas varier indépendamment dans les dépôts réels. La taille du coefficient de part de la commission mérite prudence, car l'échelle des trains comprend des ratios importants et cette variable est étroitement liée à la commission déclarée. Il s'agit d'associations conditionnelles prédictives.

| Variable | Coefficient | Rapport de cotes | Échelle |
| --- | --- | --- | --- |
| numeric__log_amount_sold | 0.0623 | 1.0643 | une formation au développement durable sur l'échelle de travail |
| numeric__log_investor_count | 0.0284 | 1.0288 | une formation au développement durable sur l'échelle de travail |
| numeric__director_count | 0.2219 | 1.2485 | une formation au développement durable sur l'échelle de travail |
| numeric__company_age | 0.0527 | 1.0541 | une formation au développement durable sur l'échelle de travail |
| numeric__funding_completion_rate | 0.1017 | 1.1071 | une formation au développement durable sur l'échelle de travail |
| numeric__previous_round_count | 0.7195 | 2.0535 | une formation au développement durable sur l'échelle de travail |
| numeric__log_previous_reported_funding | 1.5312 | 4.6238 | une formation au développement durable sur l'échelle de travail |
| numeric__days_since_last_round | -0.1901 | 0.8269 | une formation au développement durable sur l'échelle de travail |
| indicator__has_previous_funding | 1.6251 | 5.0790 | Changement de l'indicateur one-unit |

Coefficients négatifs et positifs les plus importants:

| Variable | Coefficient | Rapport de cotes | Échelle |
| --- | --- | --- | --- |
| category__industry_residential | -1.7274 | 0.1777 | Coefficient one-hot; comparer dans le champ |
| catégorie__reits_industrie_et finances | -1.6563 | 0.1908 | Coefficient one-hot; comparer dans le champ |
| category__state_or_country_d0 | -1.5481 | 0.2126 | Coefficient one-hot; comparer dans le champ |
| category__industry_commercial | -1.5457 | 0.2132 | Coefficient one-hot; comparer dans le champ |
| indicator__previous_day_ambiguous | -1.4034 | 0.2458 | Changement de l'indicateur one-unit |
| indicator__has_previous_funding | 1.6251 | 5.0790 | Changement de l'indicateur one-unit |
| numeric__commission_share | 1.5495 | 4.7092 | une formation au développement durable sur l'échelle de travail |
| numeric__log_previous_reported_funding | 1.5312 | 4.6238 | une formation au développement durable sur l'échelle de travail |
| category__incorporation_jurisdiction_alaska | 0.9044 | 2.4704 | Coefficient one-hot; comparer dans le champ |
| catégorie__industrie_investissement bancaire | 0.7651 | 2.1493 | Coefficient one-hot; comparer dans le champ |

Coefficients industriels les plus bas et les plus élevés:

| Variable | Coefficient | Rapport de cotes | Échelle |
| --- | --- | --- | --- |
| category__industry_residential | -1.7274 | 0.1777 | Coefficient one-hot; comparer dans le champ |
| catégorie__reits_industrie_et finances | -1.6563 | 0.1908 | Coefficient one-hot; comparer dans le champ |
| category__industry_commercial | -1.5457 | 0.2132 | Coefficient one-hot; comparer dans le champ |
| catégorie__industrie_investissement bancaire | 0.7651 | 2.1493 | Coefficient one-hot; comparer dans le champ |
| category__industry_insurance | 0.7553 | 2.1282 | Coefficient one-hot; comparer dans le champ |
| category__industry_biotechnology | 0.4874 | 1.6281 | Coefficient one-hot; comparer dans le champ |

## 12. Analyse du seuil de classification

Les diagnostics de seuil pour full_standard montrent la charge de travail et les occasions manquées en modifiant le seuil. Tous les seuils ici sont exploratoires sur le même ensemble de validation. Si une limite opérationnelle est nécessaire plus tard, estimez-la à partir des prévisions de formation hors pli avancées avec la purge 24-month et une contrainte de coût ou de capacité explicite.

| Seuil | Précision | Rappel | Spécificité | F1 | Exactitude équilibrée | FP | FN |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 0.2500 | 0.4103 | 0.7243 | 0.6777 | 0.5239 | 0.7010 | 5613 | 1487 |
| 0.5000 | 0.6104 | 0.2092 | 0.9587 | 0.3116 | 0.5839 | 720 | 4265 |
| 0.7500 | 0.8295 | 0.0469 | 0.9970 | 0.0888 | 0.5220 | 52 | 5140 |

## 13. Étalonnage de probabilité

| Modèle | Prévalence | Probabilité moyenne | Brier | Perte logarithmique |
| --- | --- | --- | --- | --- |
| dummy_most_frequent | 0.2364 | 0.0000 | 0.2364 | 8.5215 |
| dummy_stratified | 0.2364 | 0.2641 | 0.3756 | 13.5383 |
| full_standard | 0.2364 | 0.2252 | 0.1484 | 0.4508 |
| full_balanced | 0.2364 | 0.3908 | 0.1787 | 0.5228 |
| reduced_standard | 0.2364 | 0.2232 | 0.1491 | 0.4525 |
| reduced_balanced | 0.2364 | 0.3882 | 0.1786 | 0.5230 |
| no_history_standard | 0.2364 | 0.2209 | 0.1573 | 0.4706 |
| no_history_balanced | 0.2364 | 0.3957 | 0.1897 | 0.5428 |

La pondération des classes modifie la contribution relative des observations positives et négatives à la perte logarithmique. Par conséquent, un modèle pondéré peut classer plus de positifs à 0.5 tout en surestimant la probabilité absolue sous la prévalence de validation observée. Pour la régression complète, la pondération déplace la probabilité moyenne de 22.52% vers 39.08% à une prévalence de validation de 23.64%. Brier augmente de 0.1484 à 0.1787 et la perte logarithmique augmente de 0.4508 à 0.5228. Les bacs de calibration préservent les scores à égalité et peuvent avoir des nombres inégaux. Les bacs suivants pour full_standard sont commandés par probabilité prédite.

| Tranche | Effectif | Probabilité moyenne | Fréquence observée |
| --- | --- | --- | --- |
| 1 | 2282 | 0.0147 | 0.0197 |
| 2 | 2281 | 0.0256 | 0.0206 |
| 3 | 2281 | 0.0518 | 0.0522 |
| 4 | 2281 | 0.1142 | 0.1245 |
| 5 | 2281 | 0.1782 | 0.2039 |
| 6 | 2281 | 0.2350 | 0.2880 |
| 7 | 2281 | 0.2769 | 0.3336 |
| 8 | 2281 | 0.3294 | 0.3376 |
| 9 | 2281 | 0.4170 | 0.4042 |
| 10 | 2281 | 0.6097 | 0.5800 |

## 14. Performance du sous-groupe

Le tableau montre full_standard pour les groupes dont l'émetteur se chevauche, le statut historique, l'année et l'industrie. Les industries exigent au moins des lignes 300 et des observations 20 dans chaque classe. Des estimations détaillées pour chaque ajustement sont enregistrées séparément. Un émetteur absent de l’entraînement peut toujours avoir un historique de financement point-in-time.

| Segment | Groupe | Effectif | Positifs | Prévalence | ROC-AUC | AP | F1 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| issuer_overlap | Vus dans l’entraînement | 3424 | 1370 | 0.4001 | 0.6924 | 0.6244 | 0.4883 |
| issuer_overlap | Absent de l’entraînement | 19387 | 4023 | 0.2075 | 0.7829 | 0.4558 | 0.2353 |
| Historique | Financement précédemment observé | 7719 | 3150 | 0.4081 | 0.6605 | 0.5899 | 0.4505 |
| Historique | Aucun financement précédemment observé | 15092 | 2243 | 0.1486 | 0.7860 | 0.3234 | 0.0027 |
| année | 2020 | 9824 | 2583 | 0.2629 | 0.7932 | 0.5631 | 0.3478 |
| année | 2021 | 12987 | 2810 | 0.2164 | 0.7630 | 0.4551 | 0.2774 |
| Industrie | Autres technologies | 5377 | 1782 | 0.3314 | 0.6131 | 0.4544 | 0.2244 |
| Industrie | Autres | 5188 | 1658 | 0.3196 | 0.7232 | 0.5540 | 0.3978 |
| Industrie | Commerce | 2147 | 44 | 0.0205 | 0.5903 | 0.0435 | 0.0000 |
| Industrie | Résidentiel | 1453 | 40 | 0.0275 | 0.6273 | 0.0859 | 0.0000 |
| Industrie | Autres soins de santé | 1357 | 370 | 0.2727 | 0.6284 | 0.3763 | 0.1728 |
| Industrie | Autres biens immobiliers | 1331 | 45 | 0.0338 | 0.6964 | 0.2845 | 0.0000 |
| Industrie | Biotechnologie | 1112 | 373 | 0.3354 | 0.6157 | 0.4628 | 0.3184 |
| Industrie | REITS et Finances | 882 | 24 | 0.0272 | 0.7520 | 0.3021 | 0.0800 |
| Industrie | Investir | 739 | 114 | 0.1543 | 0.8738 | 0.7221 | 0.4636 |
| Industrie | Industrie manufacturière | 373 | 109 | 0.2922 | 0.6974 | 0.5317 | 0.3357 |
| Industrie | Commerce de détail | 353 | 104 | 0.2946 | 0.6595 | 0.4491 | 0.1789 |
| Industrie | Produits pharmaceutiques | 337 | 109 | 0.3234 | 0.6760 | 0.5099 | 0.3056 |
| Industrie | Autres services bancaires et financiers | 319 | 99 | 0.3103 | 0.7160 | 0.5198 | 0.3231 |

## 15. Généralisation et limitations

Pour full_standard, ROC-AUC passe de 0.7799 dans l’entraînement à 0.7775 lors de la validation. AP change de 0.5469 à 0.5060. Entre 2020 et 2021,, la prévalence positive varie de 26.29% à 21.64% et ROC-AUC de 0.7932 à 0.7630. Les différences de formation-validation combinent optimisme d'estimation et changements dans les cohortes de classement. Deux années de validation, les différences class-rate et les changements de composition limitent les conclusions sur la dérive temporelle. La couverture SEC et la fenêtre d'historique disponible limitent également l'interprétation.

## 16. Recommandations pour les modèles avancés

Comparer l'arbre de décision, la forêt aléatoire et la XGBoost par rapport aux niveaux de référence fixes sur les mêmes accessions de validation. Réfit prétraitement dans chaque pli d'entraînement temporel purgé utilisé pour l'accordage. Portez des conceptions complètes et no-history pour quantifier l'historique incrémental non linéaire, et comparez la qualité des probabilités avec AP, Brier et la perte logarithmique. Évaluer tout étalon de probabilité sur une fenêtre avant séparée de sa fenêtre d'ajustement. Ouvrez la réserve 2024 après que les spécifications et les règles d'évaluation soient fixées.

## 17. Conclusion

Sur les comparaisons principales, `full_standard` arrive en tête en ROC-AUC et en AP. Au seuil fixe, `full_balanced` obtient le meilleur F1. Ces références éclairent les compromis de classement, de décision et de qualité des probabilités.

- [métriques de validation](tables/validation_metrics.csv)
- [Mesures de formation](tables/train_metrics.csv)
- [Intervalles de confiance et contrastes appariés](tables/bootstrap_intervals.csv)
- [Toutes les comparaisons de sensibilité](tables/ablation_results.csv)
- [Plan de calibration](figures/calibration.png)
- [Courbes du ROC](figures/roc.png)
- [Courbes de précision–rappel](figures/precision_recall.png)
