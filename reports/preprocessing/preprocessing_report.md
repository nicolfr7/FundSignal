# Nettoyage et prétraitement des données

## Vérification de la construction et découpage

Le constructeur restauré a été rejoué en mémoire à partir des dépôts SEC fusionnés et du manifeste d’archives vérifié. Les 61 comparaisons concordent. La comparaison de la cible porte sur 70 746 lignes de développement. Le rejeu restreint génère les labels uniquement pour les ancres d’entraînement et de validation. Les labels de test sont écartés à la lecture. Le CSV source et les fichiers SEC bruts sont utilisés en lecture seule.

Le constructeur retient les déclarations initiales non amendées qui comportent des fonds propres, un montant vendu positif, une date de première vente valide, un CIK principal et un numéro d’offre. Il exclut les fonds et les regroupements d’entreprises. Pour un couple CIK et numéro d’offre, il conserve le premier dépôt, puis utilise l’accession pour départager les dépôts de même date. Les sept variables historiques portent sur les jours strictement antérieurs. Si le dernier jour précédent contient plusieurs offres, le montant de la dernière offre et le taux de croissance restent indéfinis. Les jours à plusieurs offres sont exclus comme ancres, mais contribuent à l’historique ultérieur. La cible recherche le prochain jour éligible dans les 24 mois calendaires, échéance incluse, avec un suivi complet. Les offres déjà déposées pendant les purges peuvent entrer dans l’historique d’une ancre ultérieure.

| Partition | Lignes | Premier dépôt | Dernier dépôt | Dernière échéance |
|---|---:|---|---|---|
| Entraînement | 47 935 | 2013-01-02 | 2017-12-29 | 2019-12-29 |
| Purge avant validation | 21 325 | 2018-01-02 | 2019-12-31 | 2021-12-31 |
| Validation | 22 811 | 2020-01-02 | 2021-12-30 | 2023-12-30 |
| Purge avant test | 22 225 | 2022-01-03 | 2023-12-29 | 2025-12-29 |
| Test | 7 006 | 2024-01-02 | 2024-09-27 | 2026-09-27 |

Le dernier label d’entraînement arrive à maturité avant la validation. Le dernier label de validation arrive à maturité avant le test. Les contrôles ne trouvent aucun doublon de ligne complète, d’accession, de couple CIK–offre ni de couple CIK–jour d’ancre.

## Règles de validité

| Règle | Lignes |
|---|---:|
| `investor_counts_inconsistent` | 114 |
| `positive_sales_zero_investors` | 1 085 |
| `commission_share_above_one` | 695 |
| `amounts_inconsistent` | 0 |
| `invalid_current_value` | 114 |
| `invalid_history_value` | 0 |
| `previous_day_ambiguous` | 777 |

Ces effectifs portent sur toutes les partitions, purges comprises. Plusieurs règles peuvent concerner une même ligne. Avant imputation, les valeurs négatives hors domaine, les nombres non finis, les effectifs non entiers, les indicateurs invalides, les âges supérieurs à 200 ans et les effectifs dépendants incohérents sont rendus manquants. Le taux de croissance peut descendre jusqu’à −1. Les ratios sont recalculés à partir des entrées nettoyées.

En présence d’effectifs d’investisseurs incohérents, le nombre d’investisseurs non accrédités et la proportion dérivée deviennent inconnus. Le total d’investisseurs reste tel que déclaré. Si l’effectif contredit l’indicateur de présence, celui-ci devient aussi inconnu. Un indicateur positif avec un effectif nul est possible, car l’indicateur couvre aussi les ventes prévues, alors que le nombre concerne les investisseurs déjà présents. Le formulaire ne fournit aucun nombre indépendant d’investisseurs accrédités. [Form D, rubriques 14 et 15](https://www.sec.gov/about/forms/formd.pdf)

Les ventes positives sans investisseur, les commissions supérieures aux ventes et les montants d’offre incohérents reçoivent des indicateurs. Un nombre nul d’investisseurs rend les ratios par investisseur inapplicables. Les commissions supérieures aux ventes peuvent refléter le calendrier des opérations, donc leur montant et le ratio restent disponibles. Un solde incohérent masque le montant restant. Un montant vendu supérieur au montant offert masque le taux de réalisation. Les extrêmes déclarés restent dans les données. Le P99 d’entraînement et les maxima par partition sont documentés. Les maxima vendus et offerts atteignent respectivement 104 999 999 994 et 640 000 790 000 USD. Le rejeu les retrouve dans les dépôts. Les montants représentent les capitaux déclarés à la date du dépôt. Le dédoublonnage par numéro ne permet pas de confirmer l’identité économique des offres portant des numéros différents.

## Valeurs manquantes et transformations

Un dénominateur nul ou l’absence de financement antérieur rend certains champs inapplicables. Ils reçoivent un zéro déterministe et un indicateur. L’historique distingue l’absence de financement observable, l’ambiguïté du dernier jour et les autres valeurs inconnues. L’indicateur d’ambiguïté repose sur la convention vérifiée du constructeur. Les valeurs numériques inconnues sont imputées par la médiane des valeurs de travail de l’entraînement, zéros structurels compris. Une colonne totalement manquante reçoit zéro. Un indicateur binaire inconnu reçoit −1. Certaines variables numériques disposent d’un indicateur dédié.

Les modalités manquantes, les refus de déclaration du chiffre d’affaires, les modalités rares regroupées et les modalités inédites restent distincts. La casse et les espaces sont normalisés. Les seuils de 1, 10, 30 (configuration retenue) et 100 lignes d’entraînement ont été examinés à partir des effectifs. Le seuil ne dépend ni de la validation ni de la cible.

Les pipelines linéaires utilisent `log1p` pour les deux montants déjà log-transformés et six autres variables financières non négatives. Le délai depuis le dernier tour reste sur l’échelle brute car `log1p` ne réduit pas l’asymétrie absolue sur les observations d’entraînement où ce délai s’applique. Les représentations brute et logarithmique d’une même variable ne coexistent pas. Les variables continues des modèles linéaires sont standardisées après imputation, tandis que les indicateurs et catégories encodées conservent leur échelle. Les arbres utilisent les valeurs brutes. Le taux de croissance reste signé. Cette étape ne plafonne pas les extrêmes, ne rééchantillonne pas, n’ajuste pas de classifieur et ne sélectionne pas définitivement de variables.

## Configurations et sorties

| Variante | Mode | Candidates | Variables construites | Colonnes encodées |
|---|---|---:|---:|---:|
| Full | Linéaire | 44 | 66 | 248 |
| Full | Arbres | 44 | 66 | 248 |
| Reduced | Linéaire | 44 | 60 | 242 |
| Reduced | Arbres | 44 | 60 | 242 |
| No-history | Linéaire | 44 | 49 | 231 |
| No-history | Arbres | 44 | 49 | 231 |

Avec l’année de dépôt, Full emploie 42 représentations sources après regroupement de deux couples brut–log. Les indicateurs supplémentaires décrivent la qualité et les valeurs manquantes. Reduced retire la part des commissions, la part d’investisseurs non accrédités et le délai depuis le premier tour. No-history retire les sept variables historiques et tous leurs indicateurs. Les informations du dépôt courant et l’année restent disponibles. L’accession, le CIK, le numéro d’offre, la date exacte et la cible sont exclus des entrées des modèles.

Les matrices creuses sont alignées sur les métadonnées de partition. Le test fournit les matrices et métadonnées. En développement, les labels, identifiants et prédicteurs sont séparés. En validation croisée chronologique, le pipeline doit être ajusté au sein de chaque pli. Les artefacts de ce rapport utilisent un seul ajustement sur 2013–2017 pour les partitions de développement et de test.

- [Décisions par variable](feature_configurations.csv)
- [Ordre des colonnes encodées](encoded_features.csv)
- [Dimensions des matrices](dimensions.csv)
- [Effectifs par règle de nettoyage](cleaning_summary.csv)
- [Comparaisons du rejeu](builder_verification.csv)
- [Valeurs extrêmes par partition](financial_extremes.csv)
- [Diagnostic des transformations d’entraînement](feature_transformations.csv)
- [Rareté des modalités en entraînement](rare_categories.csv)
