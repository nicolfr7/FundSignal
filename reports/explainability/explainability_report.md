# Explicabilité des modèles avec SHAP

## 1. Introduction

La cible est un nouveau dépôt Form D éligible et observable dans les 24 mois. Les financements économiques hors périmètre ne sont pas observés.

## 2. Modèle Explicabilité Objectifs

Nous expliquons le score figé, ses composantes financières et la décision au seuil enregistré. L’association prédictive relie les observations à la cible. Les attributions décrivent le score du modèle ajusté. L’interprétation économique contextualise ces motifs sans identifier de causalité.

## 3. Intégrité du modèle figé

Les deux manifestes et chaque entrée épinglée correspondaient à leur Digest SHA-256. Les paramètres du paquet, les groupes sources,
des hyperparamètres et des seuils exacts ont été vérifiés. Les scores de validation complets ont reproduit les étapes précédentes.
Toutes les transformations ont utilisé des prétraitements installés existants et des objets XGBoost. Aucune note ou étiquette final-reserve n'a été chargée.

| Partition | lignes | Première date | Dernière date | Dernière échéance |
| --- | --- | --- | --- | --- |
| train | 47935 | 2013-01-02 00:00:00 | 2017-12-29 00:00:00 | 2019-12-29 00:00:00 |
| purge_before_validation | 21325 | 2018-01-02 00:00:00 | 2019-12-31 00:00:00 | 2021-12-31 00:00:00 |
| validation | 22811 | 2020-01-02 00:00:00 | 2021-12-30 00:00:00 | 2023-12-30 00:00:00 |
| purge_before_test | 22225 | 2022-01-03 00:00:00 | 2023-12-29 00:00:00 | 2025-12-29 00:00:00 |
| essai | 7006 | 2024-01-02 00:00:00 | 2024-09-27 00:00:00 | 2026-09-27 00:00:00 |

## 4. SHAP Contexte théorique

TreeSHAP décompose une marge de modèle en contributions de caractéristiques de référence et additives. Une contribution
possède des unités log-odds. Un changement de la marge est une cartographie non linéaire des probabilités et n'a pas de constante
Interprétation de percentage-point. [Documentation de l'Expéditeur](https://shap.readthedocs.io/en/latest/generated/shap.TreeExplainer.html)

## 5. Méthode TreeSHAP

L'analyse primaire couvre tous les fichiers de validation 22,811 pour les deux modèles. Il utilise la production brute,
La pondération tree-path-dependent et les entrées float32 denses d'origine. Le nombre de parcours de formation fournit
la référence pour l'explication primaire, sans ensemble de données d'arrière-plan séparé. Les contrôles de vérification
les marges reconstruites et les probabilités sigmoïdes. Les erreurs numériques sont exportées à pleine précision.

| Recette | lignes | Colonnes encodées | Valeurs | Marge attendue | Secondes | Version de SHAP | Version de XGBoost |
| --- | --- | --- | --- | --- | --- | --- | --- |
| top_20 | 22811 | 205 | 4676255 | -1.0377 | 2.8540 | 0.54.1 | 3.4.1 |
| l1_selected | 22811 | 246 | 5611506 | -1.0475 | 2.2224 | 0.54.1 | 3.4.1 |

L'abeille chaude utilise un sous-ensemble visuel aléatoire fixe. L'analyse de sensibilité interventionnelle utilise
Dossiers de validation 128 et dossiers de formation 64 tirés avec des semences fixes.
L'accord Spearman en importance absolue groupée sur le même sous-ensemble de validation est l1_selected rho=0.993; top_20 rho=0.988.
Les attributions peuvent varier selon les hypothèses relatives à la dépendance des caractéristiques.

## 6. Importance globale des variables

Le tableau encodé comprend les moyennes signées et absolues, les écarts types, les médianes absolues,
fractions positives et négatives, et les rangs. Les colonnes catégoriques et manquantes peuvent avoir des rôles différents.
Les comparaisons L1 avec des diagnostics antérieurs sont group_gain rho=0.863 (n=39), total_gain rho=0.962 (n=39), ap_loss rho=0.566 (n=22), rank_top_k rho=0.934 (n=39), consensus_rank rho=0.944 (n=39). Les valeurs de permutation antérieures s'appliquent.
à des blocs d'assemblage, le cas échéant. Les comparaisons dans le graphique de classement n'utilisent que des champs partagés. Gain autochtone
résume les choix fractionnés, tandis que SHAP calcule la moyenne des contributions locales et mesure de la permutation
la sensibilité aux intrants perturbés dans le cadre de la conception antérieure de l'évaluation.

## 7. Explicabilité par groupe de variables

Les colonnes codées appartiennent à un groupe chacun. Les valeurs signées sont résumées avant de prendre des moyens absolus.
Le tableau indique également les montants des moyennes absolues par colonne, qui ignorent l'annulation. Nombre de sources
sont 39 et 20. Les indicateurs auxiliaires sont comptabilisés séparément. Le groupe source de la série précédente
count comprend l'indicateur prior-funding.

| Rang | Variable | Moyenne absolue | Moyenne signée |
| --- | --- | --- | --- |
| 1 | entity_type | 0.3918 | -0.1110 |
| 2 | Industrie | 0.3116 | -0.1770 |
| 3 | previous_reported_funding | 0.2636 | -0.0701 |
| 4 | director_count | 0.1312 | -0.0402 |
| 5 | previous_round_count | 0.1302 | -0.0374 |
| 6 | previous_average_round_amount | 0.1251 | -0.0344 |
| 7 | days_since_last_round | 0.1074 | 0.0227 |
| 8 | days_since_first_observed_round | 0.0957 | -0.0442 |
| 9 | company_age | 0.0626 | 0.0010 |
| 10 | investor_count | 0.0611 | -0.0172 |
| 11 | funding_completion_rate | 0.0595 | 0.0044 |
| 12 | incorporation_jurisdiction | 0.0521 | -0.0025 |
| 13 | amount_sold | 0.0478 | 0.0043 |
| 14 | executive_count | 0.0414 | -0.0120 |
| 15 | minimum_investment | 0.0385 | 0.0003 |
| 16 | average_investment | 0.0382 | -0.0041 |
| 17 | previous_single_round_amount | 0.0363 | -0.0177 |
| 18 | related_person_count | 0.0350 | -0.0127 |
| 19 | offering_amount | 0.0334 | -0.0085 |
| 20 | state_or_country | 0.0266 | -0.0003 |

| Rang | Variable | Moyenne absolue | Moyenne signée |
| --- | --- | --- | --- |
| 1 | entity_type | 0.3956 | -0.1113 |
| 2 | Industrie | 0.2626 | -0.1379 |
| 3 | previous_average_round_amount | 0.1997 | -0.0575 |
| 4 | previous_round_count | 0.1491 | -0.0492 |
| 5 | director_count | 0.1450 | -0.0550 |
| 6 | previous_reported_funding | 0.1360 | -0.0402 |
| 7 | days_since_first_observed_round | 0.1182 | -0.0429 |
| 8 | days_since_last_round | 0.1168 | 0.0309 |
| 9 | company_age | 0.0641 | 0.0050 |
| 10 | investor_count | 0.0537 | -0.0162 |

## 8. Analyse des éléments financiers

L'entreprise et le secteur mènent les deux modèles. Le financement historique contribue à 32.8%
de l'importance du bloc résumé pour L1 et 34.8% pour Top-20. Ce sont les
les parts des contributions absolues moyennes en bloc et n'estiment pas la variation expliquée.

| Recette | Variable | Moyenne absolue | Moyenne signée | Part normalisée |
| --- | --- | --- | --- | --- |
| top_20 | Entreprise et secteur | 0.6412 | -0.2442 | 0.4080 |
| top_20 | Financement historique | 0.5466 | -0.1588 | 0.3477 |
| top_20 | Gouvernance | 0.1584 | -0.0666 | 0.1008 |
| top_20 | Financement actuel | 0.1124 | -0.0013 | 0.0715 |
| top_20 | Investisseurs | 0.0537 | -0.0162 | 0.0341 |
| top_20 | Géographie | 0.0467 | 0.0003 | 0.0297 |
| top_20 | Calendrier | 0.0128 | -0.0016 | 0.0082 |
| top_20 | Qualité des données | 0.0000 | 0.0000 | 0.0000 |
| l1_selected | Entreprise et secteur | 0.6919 | -0.2823 | 0.3959 |
| l1_selected | Financement historique | 0.5725 | -0.1823 | 0.3276 |
| l1_selected | Gouvernance | 0.1651 | -0.0656 | 0.0945 |
| l1_selected | Financement actuel | 0.1343 | -0.0016 | 0.0768 |
| l1_selected | Investisseurs | 0.0698 | -0.0191 | 0.0399 |
| l1_selected | Géographie | 0.0634 | -0.0028 | 0.0363 |
| l1_selected | Structure et coûts de l'offre | 0.0358 | -0.0114 | 0.0205 |
| l1_selected | Calendrier | 0.0151 | -0.0005 | 0.0086 |
| l1_selected | Qualité des données | 0.0000 | 0.0000 | 0.0000 |

## 9. Caractéristiques historiques du financement

Le montant de financement, le nombre et la date de réception précédents décrivent les activités de dépôt répétées observables à partir du
l'ancre. Le même émetteur peut déposer plus d'une fois. Une quantité cumulée zéro observée et une absence
champ recency ont des significations différentes. Les casiers distincts rapportent cette distinction.

| Tranche | Effectif | Moyenne signée |
| --- | --- | --- |
| 1 à 113 | 968 | 0.3179 |
| 114 à 237 | 972 | 0.2330 |
| 238 à 349 | 970 | 0.1381 |
| 350 à 461 | 956 | 0.0500 |
| 462 à 617 | 962 | -0.1102 |
| 618 à 834 | 961 | -0.2103 |
| 835 à 1.25e+03 | 966 | -0.2951 |
| 1.26e+03 vers 4.28e+03 | 964 | -0.3801 |
| [faible] | 15092 | 0.0505 |

## 10. Caractéristiques actuelles du financement

Les montants déclarés vendus, la taille de l'offre et le nombre d'investisseurs caractérisent la transaction divulguée actuelle.
Pour L1, la contribution de amount-sold est négative à la plus petite fourchette, positive en intermédiaire
gammes et négatifs dans la gamme supérieure. Ce n'est pas une relation linéaire.

| Tranche | Effectif | Moyenne signée |
| --- | --- | --- |
| 1 à 1.25e+05 | 3189 | -0.1044 |
| 1.25e+05 vers 4.61e+05 | 2514 | -0.0048 |
| 4.62e+05 vers 1.06e+06 | 2851 | 0.0306 |
| 1.06e+06 vers 2.15e+06 | 2852 | 0.0389 |
| 2.15e+06 vers 4.05e+06 | 2851 | 0.0349 |
| 4.05e+06 vers 7.61e+06 | 2851 | 0.0377 |
| 7.61e+06 vers 1.83e+07 | 2851 | 0.0366 |
| 1.83e+07 vers 2.23e+09 | 2852 | -0.0236 |

## 11. Relations de caractéristiques non linéaires

Les parcelles publiques présentent des médianes binnées et des intervalles interquartiles sur les unités d'origine, avec un support minimal
de 30 par bin affiché. Les axes monétaires utilisent un affichage logarithmique symétrique. Tableaux de dépendance
inclure les groupes séparés zéro et manquants. Âge de l'entreprise, achèvement, taille de l'offre, minimum
les investissements et les investissements par investisseur sont disponibles aux côtés des diagnostics funding-history.
Les parcelles de secteur et de legal-form comparent les modalités peuplées.

## 12. Interactions des caractéristiques

Les interactions path-dependent TreeSHAP utilisent la validation 128 sélectionnée au hasard
lignes par modèle. Les termes symétriques off-diagonal sont résumés entre les groupes et doublés pour rapporter
la contribution combinée de la paire. Les montants de ligne Tensor reproduits les valeurs principales de SHAP. Ces small-sample
Les classements de paires décrivent les interactions dans le modèle et sont sensibles à la composition de l'échantillon.

| Recette | Gauche | Droite | Moyenne absolue | Moyenne signée |
| --- | --- | --- | --- | --- |
| l1_selected | previous_reported_funding | entity_type | 0.1053 | -0.0371 |
| l1_selected | Industrie | entity_type | 0.0932 | -0.0565 |
| top_20 | previous_average_round_amount | entity_type | 0.0786 | -0.0293 |
| top_20 | company_age | entity_type | 0.0738 | -0.0267 |
| l1_selected | previous_reported_funding | days_since_last_round | 0.0720 | -0.0481 |
| top_20 | Industrie | entity_type | 0.0709 | -0.0372 |
| top_20 | previous_average_round_amount | days_since_last_round | 0.0679 | -0.0434 |
| l1_selected | company_age | entity_type | 0.0575 | -0.0207 |
| top_20 | previous_round_count | days_since_last_round | 0.0518 | -0.0190 |
| l1_selected | previous_average_round_amount | entity_type | 0.0476 | -0.0170 |

## 13. Explications de prédictions locales

Pour chaque modèle, une graine fixe tire deux exemples sans remplacement au sein de chacun des modèles suivants :
TP, TN, FP et FN. Deux lignes closest-to-cutoff non sélectionnées sont ajoutées. Une rangée est tirée de
zéro historique et la queue supérieure de l'activité historique. Diagrammes de cascade privés trace groupe
contributions à la marge brute. Les dossiers privés portent la probabilité sigmoïde, le seuil,
le logit du seuil, les intrants financiers et le résultat réel. Des notes individuelles exactes,
Les identificateurs et les dossiers de cas restent à l'extérieur des rapports suivis. Seules les explications agrégées sont publiées.

## 14. Faux positif et faux négatif analyse

| Recette | Résultat | Effectif | Part sans historique | Probabilité moyenne | Part proche du seuil | Ancienneté médiane | Montant vendu médian | Montant d’offre médian | Nombre médian d’investisseurs | Nombre médian de tours antérieurs |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| top_20 | Pays tiers | 4205 | 0.3175 | 0.4670 | 0.0787 | 2.0000 | 2849999.0000 | 4000000.0000 | 8.0000 | 1.0000 |
| top_20 | TN | 11206 | 0.9117 | 0.0979 | 0.0726 | 0.0000 | 1400000.0000 | 2800000.0000 | 11.0000 | 0.0000 |
| top_20 | FP | 6212 | 0.4239 | 0.3971 | 0.1306 | 2.0000 | 4000000.0000 | 5054998.0000 | 9.0000 | 1.0000 |
| top_20 | FN | 1188 | 0.7643 | 0.1967 | 0.2264 | 1.0000 | 1357660.0000 | 3000000.0000 | 5.0000 | 0.0000 |
| l1_selected | Pays tiers | 4001 | 0.3182 | 0.4862 | 0.0852 | 2.0000 | 2687050.0000 | 3844217.0000 | 8.0000 | 1.0000 |
| l1_selected | TN | 11812 | 0.8811 | 0.1006 | 0.0640 | 0.0000 | 1500000.0000 | 3000000.0000 | 10.0000 | 0.0000 |
| l1_selected | FP | 5606 | 0.4356 | 0.4146 | 0.1443 | 2.0000 | 3926174.0000 | 5000000.0000 | 9.0000 | 1.0000 |
| l1_selected | FN | 1392 | 0.6968 | 0.2037 | 0.1904 | 1.0000 | 1687496.5000 | 3500000.0000 | 6.0000 | 0.0000 |

Les faux positifs n'ont pas de dépôt futur satisfaisant à la définition de l'étiquette. Ils peuvent avoir d'autres financements.
Leur activité historique et la taille des billets sont des profils descriptifs. Les faux négatifs ont souvent
aucun financement préalable observable. L'attribution Error-type signifie décrire le comportement du modèle dans le
des cohortes sélectionnées. Ils ne prouvent pas pourquoi les résultats économiques se sont produits.

## 15. Explicabilité temporelle

| Recette | Périmètre | top_k | spearman | jaccard |
| --- | --- | --- | --- | --- |
| top_20 | 2020 versus 2021 | 10 | 0.9956 | 1.0000 |
| top_20 | 2020 versus 2021 | 20 | 0.9956 | 1.0000 |
| l1_selected | 2020 versus 2021 | 10 | 0.9979 | 0.8182 |
| l1_selected | 2020 versus 2021 | 20 | 0.9979 | 1.0000 |

Les deux années utilisent les mêmes estimateurs et la même règle d'explication. Classements annuels, changements signés et échantillon
les tailles sont exportées. La composition et la prévalence changent d'une année à l'autre et peuvent modifier la répartition des attributions.

## 16. Explicabilité du sous-groupe

| Sous-groupe | Effectif | Variable | Moyenne absolue | Moyenne signée | Prévalence |
| --- | --- | --- | --- | --- | --- |
| Émetteur vu | 3424 | previous_reported_funding | 0.2837 | 0.2836 | 0.4001 |
| Émetteur vu | 3424 | entity_type | 0.1606 | 0.0973 | 0.4001 |
| Émetteur invisible | 19387 | entity_type | 0.4327 | -0.1478 | 0.2075 |
| Émetteur invisible | 19387 | previous_reported_funding | 0.2600 | -0.1326 | 0.2075 |
| Historique observé | 7719 | previous_reported_funding | 0.2861 | 0.2856 | 0.4081 |
| Historique observé | 7719 | entity_type | 0.1649 | 0.0938 | 0.4081 |
| Aucun historique observé | 15092 | entity_type | 0.5079 | -0.2157 | 0.1486 |
| Aucun historique observé | 15092 | previous_reported_funding | 0.2520 | -0.2520 | 0.1486 |
| Faible score | 4563 | entity_type | 0.6788 | -0.6697 | 0.0114 |
| Faible score | 4563 | previous_reported_funding | 0.3143 | -0.3143 | 0.0114 |
| Score élevé | 4563 | previous_reported_funding | 0.3122 | 0.2589 | 0.5108 |
| Score élevé | 4563 | entity_type | 0.1986 | 0.1579 | 0.5108 |
| Secteur : Autres technologies | 5377 | entity_type | 0.2367 | 0.1815 | 0.3314 |
| Secteur : Autres technologies | 5377 | previous_reported_funding | 0.2133 | 0.0219 | 0.3314 |
| Secteur: autres | 5188 | entity_type | 0.3138 | 0.0506 | 0.3196 |
| Secteur: autres | 5188 | previous_reported_funding | 0.2574 | 0.0007 | 0.3196 |
| Secteur: commercial | 2147 | entity_type | 0.7011 | -0.6955 | 0.0205 |
| Secteur: commercial | 2147 | previous_reported_funding | 0.3135 | -0.2908 | 0.0205 |
| Secteur : Résidentiel | 1453 | entity_type | 0.6669 | -0.6499 | 0.0275 |
| Secteur : Résidentiel | 1453 | previous_reported_funding | 0.3097 | -0.2810 | 0.0275 |
| Secteur : Autres soins de santé | 1357 | entity_type | 0.3070 | 0.0486 | 0.2727 |
| Secteur : Autres soins de santé | 1357 | previous_reported_funding | 0.2498 | 0.0087 | 0.2727 |
| Secteur : Autres biens immobiliers | 1331 | entity_type | 0.7305 | -0.6914 | 0.0338 |
| Secteur : Autres biens immobiliers | 1331 | previous_reported_funding | 0.3025 | -0.2681 | 0.0338 |
| Secteur : Biotechnologie | 1112 | entity_type | 0.2530 | 0.1845 | 0.3354 |
| Secteur : Biotechnologie | 1112 | previous_reported_funding | 0.2284 | 0.0704 | 0.3354 |
| Secteur : REITS et Finances | 882 | entity_type | 0.4137 | -0.3333 | 0.0272 |
| Secteur : REITS et Finances | 882 | previous_reported_funding | 0.3277 | -0.2939 | 0.0272 |
| Secteur : Investir | 739 | entity_type | 0.5458 | -0.5002 | 0.1543 |
| Secteur : Investir | 739 | previous_reported_funding | 0.3453 | -0.1619 | 0.1543 |
| Secteur: Industrie manufacturière | 373 | entity_type | 0.3067 | 0.0258 | 0.2922 |
| Secteur: Industrie manufacturière | 373 | previous_reported_funding | 0.2608 | 0.0033 | 0.2922 |
| Secteur: Commerce de détail | 353 | entity_type | 0.3155 | 0.1023 | 0.2946 |
| Secteur: Commerce de détail | 353 | previous_reported_funding | 0.2377 | -0.0316 | 0.2946 |
| Secteur : Produits pharmaceutiques | 337 | entity_type | 0.2816 | 0.2293 | 0.3234 |
| Secteur : Produits pharmaceutiques | 337 | previous_reported_funding | 0.2298 | 0.0575 | 0.3234 |
| Secteur : Autres services bancaires et financiers | 319 | entity_type | 0.3658 | -0.0265 | 0.3103 |
| Secteur : Autres services bancaires et financiers | 319 | previous_reported_funding | 0.2719 | -0.0234 | 0.3103 |

Le tableau complet comprend le chevauchement des émetteurs, la présence d'historiques, les queues de points et les secteurs ayant
moins de fichiers 300. L'importance parmi les émetteurs invisibles n'implique pas
absence d'historique de pre-filing.

## 17. Comparaison entre L1 et Top-20

| lignes | Pearson des probabilités | Spearman des probabilités | Écart absolu moyen des probabilités | Accord de décision | L1 seul | Top-20 seul | Groupes sources communs | Spearman des rangs communs |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 22811 | 0.9900 | 0.9884 | 0.0205 | 0.9445 | 228 | 1038 | 19 | 0.9684 |

| Groupe de décision | Effectif | Prévalence | Part sans historique | Probabilité moyenne L1 | Probabilité moyenne Top-20 |
| --- | --- | --- | --- | --- | --- |
| Les deux sont positifs | 9379 | 0.4194 | 0.3787 | 0.4473 | 0.4376 |
| Négatif | 12166 | 0.0921 | 0.9010 | 0.0972 | 0.1043 |
| L1 seulement | 228 | 0.2939 | 0.7149 | 0.3257 | 0.2723 |
| Top-20 seulement | 1038 | 0.2611 | 0.4008 | 0.2787 | 0.3145 |

Tant les notes que les décisions sont alignées sur l'adhésion. Les différences dans les taux d'alerte reflètent la
les seuils respectifs figés. Cela inclut la similitude de classement des scores sans égaler la
les marges attendues des modèles. La comparaison des parts de blocs se normalise au sein de chaque modèle.

## 18. Interprétation financière

La forme juridique et le secteur fournissent un contexte structurel. Les montants reçus et les montants antérieurs indiquent
le rythme de financement observé de l'émetteur. Ces signaux peuvent refléter l'entrée dans le dépôt observable
l'univers et le comportement de rapport. Une contribution négative de SHAP est une marge inférieure par rapport à
le modèle de référence pour ce dépôt. Il ne s'agit pas d'une sanction économique ou d'un effet causal.

## 19. Stabilité statistique

300 Les répliques issuer-cluster conservent tous les dépôts de validation de chaque
l'émetteur échantillonné. Intervalles décrivant l'attribution absolue moyenne groupée conditionnellement au gel
estimateurs et règle path-dependent. Ils omettreont les chocs temporels courants et l'incertitude du modèle approprié.

| Variable | Borne basse | Borne haute | Fréquence Top-10 |
| --- | --- | --- | --- |
| entity_type | 0.3887 | 0.3953 | 1.0000 |
| Industrie | 0.3064 | 0.3167 | 1.0000 |
| previous_reported_funding | 0.2618 | 0.2653 | 1.0000 |
| director_count | 0.1294 | 0.1330 | 1.0000 |
| previous_round_count | 0.1246 | 0.1362 | 1.0000 |
| previous_average_round_amount | 0.1243 | 0.1259 | 1.0000 |
| days_since_last_round | 0.1057 | 0.1092 | 1.0000 |
| days_since_first_observed_round | 0.0950 | 0.0965 | 1.0000 |
| company_age | 0.0617 | 0.0634 | 1.0000 |
| investor_count | 0.0595 | 0.0628 | 0.9467 |
| funding_completion_rate | 0.0588 | 0.0602 | 0.0533 |
| incorporation_jurisdiction | 0.0511 | 0.0530 | 0.0000 |
| amount_sold | 0.0473 | 0.0485 | 0.0000 |
| executive_count | 0.0408 | 0.0420 | 0.0000 |
| minimum_investment | 0.0381 | 0.0389 | 0.0000 |
| average_investment | 0.0376 | 0.0388 | 0.0000 |
| previous_single_round_amount | 0.0360 | 0.0366 | 0.0000 |
| related_person_count | 0.0346 | 0.0353 | 0.0000 |
| offering_amount | 0.0328 | 0.0340 | 0.0000 |
| state_or_country | 0.0260 | 0.0271 | 0.0000 |

## 20. Limites

La validation a été utilisée pour le développement avant cette analyse. Les champs associés peuvent partager ou échanger
L'importance. Les estimations de l'interaction sont limitées aux lignes échantillonnées. Des histoires manquantes peuvent refléter
Couverture. L'accord type n'implique pas de performance sur la réserve non ouverte.

## 21. Recommandations pour l'évaluation finale des essais

Gardez les deux rôles de modèle, les probabilités initiales et les seuils exacts. Suivez la [liste de contrôle d'évaluation finale](final_evaluation_checklist.fr.md).
La réserve finale reste scellée.

## 22. Conclusion

L’historique financier apporte un signal important. Le bloc entreprise et secteur représente la contribution la plus élevée pour les deux modèles. Top-20 conserve la structure générale des attributions de L1, avec des différences entre variables historiques. Les modèles et leurs règles de décision restent figés.

### Chiffres pour le rapport et la défense

- [Comparaison de SHAP groupée](figures/grouped_shap.png)
- [Blocks financiers](figures/financial_blocks.png)
- [Dépendance historique](figures/historical_dependence.png)
- [Interaction exacte thermomap](figures/interaction_heatmap.png)
- [Contributions d'erreur](figures/error_contributions.png)
- [Stabilisation de l'attribution temporaire](figures/temporal_importance.png)
- [Accord de probabilité](figures/model_agreement.png)
- [L1 beeswarm](figures/l1_selected_beeswarm.png)
