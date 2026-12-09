# Audit de la cible et de la fuite de données

## Constat confirmé sur le code

`research/data_preparation/build_ml_dataset.py` lit le CSV compressé, l’exporte avec séparateur point-virgule et imprime les dimensions. Le producteur de ce CSV manque dans le projet examiné. `research/data_preparation/prepare_sec_form_d.py` montre la fusion à l’accession, le choix de l’émetteur principal, le comptage des personnes liées et un filtrage provisoire, avant la construction des features ML et de la cible. La logique de production ne peut donc pas être certifiée par inspection.

## Contrôles empiriques

- declarations sans correspondance · 0
- ecarts cik · 0
- ecarts file number · 0
- ecarts jour depot · 0
- declarations non initiales · 0
- accession precedente renseignee · 0
- montants vendus nuls ou negatifs · 0
- montants vendus source manquants · 0
- dossiers manquants dans les candidats · 0
- candidats positifs crible initial · 180423
- candidats positifs apres filtres complementaires · 169560
- candidats positifs selon resume · 169560
- evenements distincts selon resume · 169428
- delai historique nul dans le csv · 0
- repetitions cik file number · 132
- evenements distincts hypothese · 169428
- evenements dans la fenetre ml avant exclusion intra journaliere · 125139
- evenements ecartes dans la fenetre pour jour ambigu · 3837
- lignes attendues apres filtres · 121302
- accessions attendues absentes du csv · 0
- accessions du csv hors cohorte attendue · 0
- dossiers ml hors evenements hypothese · 0
- lignes apres date eligible · 0
- lignes avant amorce historique · 0
- trimestres zip absent ou invalide · 0
- trimestres sans declaration fusionnee · 0
- ecarts manifest merge · 0
- lignes avec plusieurs operations le dernier jour anterieur · 777
- lignes avec plusieurs operations le jour courant · 0

Les trimestres sont confrontés aux ZIP locaux et aux volumes de la fusion et du manifeste. Le contrôle ZIP vérifie la structure reconnue par Python. Il ne relit pas chaque archive ni ne mesure l’exhaustivité des déclarations SEC. La borne prudente de suivi est le 2026-09-29 et la dernière date éligible déclarée est le 2024-09-29.

## Reconstitution indépendante

Le rejeu retient les dépôts D initiaux, explicitement non amendés, avec composante equity, hors fonds selon le crible de préparation et avec un montant vendu strictement positif. Les opérations de regroupement d’entreprises sont exclues. Une date de première vente au plus tard le jour du dépôt est exigée, avec un indicateur de vente future différent de oui. Le dépôt doit intervenir au plus tard à la borne prudente. À CIK et dossier identiques, le premier dépôt est retenu. Le rejeu reproduit les accessions du CSV en écartant les jours à plusieurs opérations pour un même CIK comme dates de prédiction. Ces opérations restent dans la chronologie qui sert à construire l’historique et la cible. L’historique exclut le jour courant. Le dernier montant et la croissance sont indéfinis si le dernier jour antérieur contient plusieurs opérations. La cible cherche le premier événement strictement après le jour courant, jusqu’à la borne calendaire inclusive. La variante à 730 jours et la règle calendaire sont évaluées sur le développement.

- amount_sold vs dépôt original · 121,302 concordances sur 121,302, 0 écarts.
- offering_amount vs dépôt original · 121,302 concordances sur 121,302, 0 écarts.
- amount_remaining vs dépôt original · 121,302 concordances sur 121,302, 0 écarts.
- sales_commission vs dépôt original · 121,302 concordances sur 121,302, 0 écarts.
- finders_fee vs dépôt original · 121,302 concordances sur 121,302, 0 écarts.
- funding_completion_rate · 121,302 concordances sur 121,302, 0 écarts.
- average_investment · 121,302 concordances sur 121,302, 0 écarts.
- nonaccredited_investor_share · 121,302 concordances sur 121,302, 0 écarts.
- commission_share · 121,302 concordances sur 121,302, 0 écarts.
- commission_share avec finders_fee · 119,248 concordances sur 121,302, 2,054 écarts.
- offering_amount_unavailable · 121,302 concordances sur 121,302, 0 écarts.
- log_amount_sold · 121,302 concordances sur 121,302, 0 écarts.
- log_offering_amount · 121,302 concordances sur 121,302, 0 écarts.
- previous_round_count · 121,302 concordances sur 121,302, 0 écarts.
- previous_reported_funding · 121,302 concordances sur 121,302, 0 écarts.
- previous_average_round_amount · 121,302 concordances sur 121,302, 0 écarts.
- previous_single_round_amount · 121,302 concordances sur 121,302, 0 écarts.
- days_since_last_round · 121,302 concordances sur 121,302, 0 écarts.
- days_since_first_observed_round · 121,302 concordances sur 121,302, 0 écarts.
- funding_growth_rate · 121,302 concordances sur 121,302, 0 écarts.
- calendar_target · 70,746 concordances sur 70,746, 0 écarts.
- 730_day_target · 70,742 concordances sur 70,746, 4 écarts.

La comparaison des montants avec les champs du dépôt original permet de repérer des écarts compatibles avec une mise à jour ou une transformation. Les concordances appuient la provenance au dépôt. Un numéro distinct identifie un dossier réglementaire. L’identité économique d’une levée et les regroupements entre dossiers restent à confirmer, en particulier pour les coémetteurs ou dossiers peu renseignés. Une même journée ne doit pas produire d’antériorité avec un point de prédiction défini au jour. Les résultats des sept comparaisons historiques et les traces émetteurs documentent cette hypothèse.

## Vérifications par émetteur

- **CIK 1001171, 4 septembre 2013**. Les deux opérations antérieures valent 150 000 et 50 000 USD. Leur cumul de 200 000 USD et le dernier montant de 50 000 USD correspondent au CSV. Le 22 octobre 2014 tombe dans l’horizon et la cible vaut 1.
- **CIK 1006028, 17 décembre 2013**. Quatre dossiers sont datés du 16 décembre. Le délai vaut un jour et les quatre montants contribuent au cumul. Le dernier montant et la croissance sont indéfinis. Un nouveau dépôt intervient le 19 décembre.

## Conséquences pour la modélisation

Réserver accession, CIK, dossier et date brute au chaînage, à la séparation et à l’audit. Les 44 candidates sont définies hors de ces quatre champs. Si la date de prédiction réelle précède le dépôt, les montants et la gouvernance contenus dans la déclaration ne seraient pas encore disponibles.

Avant entraînement, récupérer le producteur du CSV ou établir une construction versionnée à partir des sources fusionnées. Confirmer la clé d’opération et les conditions d’observation des négatifs. La fenêtre historique démarre en 2010, donc les premières opérations observées peuvent appartenir à des entreprises ayant déjà levé avant le début des archives.

- [Comparaisons chiffrées](tables/leakage_reconstruction_checks.csv)
- [Échantillon ML](tables/manual_audit_ml_trace.csv)
- [Événements source correspondants](tables/manual_audit_sec_trace.csv)
- [Couverture par trimestre](tables/archive_coverage.csv)
