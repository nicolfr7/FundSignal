# Fiche de révision technique

## Cible binaire et horizon

- **Principe** · Une ligne porte un résultat dans une fenêtre fixée. y=1 si la première date éligible strictement future tombe au plus tard à t+24 mois calendaires.
- **Dans le projet** · On suit le CIK, sur une fenêtre mature, en ignorant les événements hors périmètre.
- **Exemple** · Dans l’exemple fictif, avril 2021 suivi de février 2022 est positif.
- **Résultat** · 28 213 positifs sur 121 302.
- **À dire** · « Nous prédisons l’observation d’un dépôt éligible dans les 24 mois. »

## Purge et fuite temporelle

- **Principe** · Une fuite donne au modèle une information indisponible au moment de la décision. Pour entraîner avant s, exiger t+24 mois < s.
- **Dans le projet** · Train 2013–2017, validation 2020–2021, réserve jan.–sept. 2024. Les deux purges écartent des ancres.
- **Exemple** · Une ancre fin 2017 peut mûrir fin 2019.
- **Résultat** · 47 935, 22 811 et 7 006 dépôts sur les trois partitions évaluées.
- **À dire** · « Nous séparons date du dépôt et date de maturité du label. »

## Valeurs manquantes et médiane

- **Principe** · Une médiane partage les valeurs observées en deux moitiés. Une quantité inapplicable garde un indicateur différent d’un inconnu.
- **Dans le projet** · Les médianes et indicateurs sont appris ou définis à partir du train.
- **Exemple** · Sans offre antérieure, le délai depuis la dernière offre ne peut pas être mesuré.
- **Résultat** · Le manque d’historique s’accompagne d’un rappel de 51,06 % contre 85,50 % avec historique.
- **À dire** · « Le zéro de travail est interprété grâce à un indicateur d’applicabilité. »

## One-Hot et groupes sources

- **Principe** · Une modalité active une colonne indicatrice. Un groupe source rassemble les colonnes d’une même information.
- **Dans le projet** · Les modalités rares sont identifiées sur le train. Les identifiants sont exclus de X.
- **Exemple** · Un secteur peut engendrer plusieurs colonnes, mais compte comme un groupe.
- **Résultat** · 39 groupes donnent 246 colonnes pour L1, 20 en donnent 205 dans Top-20.
- **À dire** · « Les nombres de groupes et de colonnes ne mesurent pas la même chose. »

## Logarithmes et standardisation

- **Principe** · log(1+x) compresse les échelles positives. Standardiser revient à soustraire la moyenne et diviser par l’écart-type du train.
- **Dans le projet** · Transformations de montants pour la logistique. XGBoost utilise les échelles brutes après nettoyage.
- **Exemple** · Pour un montant nul, log(1+0)=0.
- **Résultat** · La logistique Full donne 0,51522 d’AP sur le test.
- **À dire** · « Nous gardons une préparation adaptée à la famille de modèles. »

## Dummy Prior

- **Principe** · Un prédicteur constant attribue le taux positif du train à chaque dépôt. L’AP d’un score constant vaut la prévalence évaluée.
- **Dans le projet** · Référence minimale du classement et du score de Brier.
- **Exemple** · Une règle toujours négative donne 80,79 % d’accuracy en 2024 et aucun vrai positif.
- **Résultat** · AP 0,19212 et ROC-AUC 0,5.
- **À dire** · « L’accuracy seule peut récompenser une règle qui ne retrouve aucun dépôt positif. »

## Régression logistique

- **Principe** · Une marge z=b+β·x donne p=1/(1+exp(−z)). La perte logistique pénalise fortement une erreur confiante.
- **Dans le projet** · Baseline Full standard avec régularisation L2, qui pénalise les grands coefficients.
- **Exemple** · À z=0, p=0,5.
- **Résultat** · AP 0,51522, ECE à dix classes 0,0124 sur le test.
- **À dire** · « La logistique donne une référence additive robuste et un point de comparaison pour la calibration. »

## Arbre et Random Forest

- **Principe** · Un arbre segmente les caractéristiques. Gini = 1−Σp². La forêt moyenne les probabilités d’arbres entraînés avec bootstraps et sous-ensembles de variables.
- **Dans le projet** · L’arbre est borné en profondeur, la forêt combine 300 arbres dans l’expérience avancée.
- **Exemple** · Un arbre peut appliquer des seuils différents selon le secteur.
- **Résultat** · AP 0,4908 pour l’arbre et 0,5212 pour la forêt, variantes Full équilibrées en validation.
- **À dire** · « La forêt réduit la variance d’un arbre en moyennant des partitions différentes. »

## Gradient Boosting et XGBoost

- **Principe** · La marge devient fₘ=fₘ₋₁+ηhₘ. Le nouvel arbre exploite les dérivées de la perte et XGBoost régularise feuilles et poids.
- **Dans le projet** · Deux recettes XGBoost figées à 179 et 160 arbres. L’objectif est logistique.
- **Exemple** · Une branche peut utiliser le montant vendu dans certaines catégories d’entreprise seulement.
- **Résultat** · L1 atteint 0,54212 d’AP et 0,81320 de ROC-AUC.
- **À dire** · « Les arbres sont ajoutés pour corriger la perte de l’ensemble courant. »

## Information mutuelle et sélection

- **Principe** · L’information mutuelle mesure une dépendance statistique. Une pénalité L1 proportionnelle à Σ|β| favorise des zéros. La permutation mesure la perte de performance lorsqu’on brouille un groupe.
- **Dans le projet** · Filtres statistiques, L1, importance native et Top-K sont comparés dans les plis autorisés.
- **Exemple** · Permuter ensemble les indicatrices d’un secteur conserve une modalité cohérente.
- **Résultat** · 40 / 39 / 20 groupes. AP interne 0,4502 sans historique contre 0,5340 pour L1.
- **À dire** · « L’ablation quantifie la valeur prédictive de l’historique dans ce protocole. »

## Optuna et généralisation

- **Principe** · TPE est un moteur de recherche séquentiel. Le train sert à ajuster, la validation interne à comparer les propositions.
- **Dans le projet** · Deux études de 40 essais. Dans la zone à 0,001 d’AP, la dispersion, le Brier et les feuilles font partie des critères.
- **Exemple** · Contrôler profondeur et nombre d’arbres limite des interactions très spécifiques.
- **Résultat** · Écart train–validation L1 de 0,1147 à 0,0778. Gain d’AP de validation modeste.
- **À dire** · « Le tuning a surtout réduit l’écart de généralisation observé. »

## Déséquilibre et rééquilibrage

- **Principe** · Pondérer, dupliquer les positifs ou retirer des négatifs change l’influence des classes sur la perte.
- **Dans le projet** · Les essais utilisent la pondération et les échantillonnages aléatoires sur le train. Les modèles standards ont finalement été retenus.
- **Exemple** · À rappel commun de 70,02 %, L1 standard fait légèrement moins de fausses alertes que la recette sous-échantillonnée.
- **Résultat** · Précision 42,66 % contre 42,30 % à rappel commun en validation.
- **À dire** · « À rappel identique, la recette rééquilibrée ne montre pas de gain de classement. »

## Précision, rappel et F1

- **Principe** · Précision=VP/(VP+FP), rappel=VP/(VP+FN), F1=2VP/(2VP+FP+FN).
- **Dans le projet** · Seuils F1 choisis en validation et réutilisés tels quels sur le test.
- **Exemple** · L1 signale 2 730 dépôts à son seuil principal.
- **Résultat** · 989 VP, 3 919 VN, 1 741 FP, 357 FN. F1 0,48528, précision 36,23 %, rappel 73,48 %.
- **À dire** · « Un seuil fixe transforme un score en décision et détermine la charge de revue. »

## AP et ROC-AUC

- **Principe** · AP = Σ Δrappel × précision. ROC-AUC = P(score positif > score négatif) + ½ P(égalité).
- **Dans le projet** · AP est la métrique principale. La ROC-AUC complète l’analyse du classement.
- **Exemple** · Un score constant donne une AP égale à la prévalence. L’AP n’est pas calculée par trapèzes.
- **Résultat** · L1 gagne 0,02691 d’AP sur la logistique en 2024.
- **À dire** · « Le classement peut s’améliorer tandis que le F1 baisse à un seuil particulier. »

## Calibration, Brier et ECE

- **Principe** · Brier = moyenne de (p−y)². ECE est l’écart absolu entre score moyen et fréquence observée, pondéré par la taille des classes de score.
- **Dans le projet** · Platt et isotonique ont été comparés sur validation. La règle exigeait 0,0005 de gain Brier.
- **Exemple** · Si dix dossiers ont un score de 0,4, ils devraient être positifs environ quatre fois en moyenne sous bonne calibration.
- **Résultat** · L1 moyenne 24,19 % pour 19,21 % observés. ECE 0,0519.
- **À dire** · « Une meilleure hiérarchie des dossiers ne garantit pas des probabilités fiables. »

## Bootstrap apparié par CIK

- **Principe** · On tire des grappes d’émetteurs avec remise et compare les modèles sur les mêmes tirages. Les quantiles 2,5 % et 97,5 % donnent un intervalle percentile.
- **Dans le projet** · 1 000 réplications sur les modèles et les seuils déjà figés.
- **Exemple** · Un CIK tiré deux fois apporte deux fois ses dépôts associés.
- **Résultat** · IC gain L1/logistique [0,01313 ; 0,04097]. L1/Top-20 inclut zéro.
- **À dire** · « L’intervalle tient compte du regroupement par émetteur, avec seulement trois trimestres observés. »

## SHAP et log-odds

- **Principe** · La marge est la référence plus la somme des contributions. Les log-odds valent log(p/(1−p)). La sigmoïde convertit la marge.
- **Dans le projet** · Les colonnes sont regroupées avant le calcul des amplitudes. L1 utilise TreeSHAP sur l’échelle de marge.
- **Exemple** · Une contribution de +0,3 augmente la marge de 0,3. L’effet en probabilité dépend du point de départ.
- **Résultat** · Groupes L1 ρ=0,9981 entre validation et test. Historique 33,40 % de l’importance absolue groupée en test.
- **À dire** · « SHAP explique la sortie du modèle et ne démontre pas une causalité. »

## Lift et capacité

- **Principe** · Lift@K = (positifs dans les K premiers / K) / prévalence.
- **Dans le projet** · Ordre décroissant des scores puis accession pour départager. Effectif de revue arrondi vers le haut.
- **Exemple** · Dix pour cent de 7 006 donne 701 dépôts.
- **Résultat** · 455 positifs sur 701, 562 CIK distincts, lift 3,38.
- **À dire** · « À capacité fixée, le classement concentre les dossiers éligibles à examiner. »

## Coûts et décision

- **Principe** · Coût = coût FP × FP + coût FN × FN. Sous bonne calibration et coûts constants, seuil = coût FP/(coût FP+coût FN).
- **Dans le projet** · Les ratios testés sont hypothétiques et n’ont déterminé aucun nouveau seuil empirique sur 2024.
- **Exemple** · Si un FN coûte cinq fois un FP, le seuil théorique vaut 1/6.
- **Résultat** · À ce ratio, L1 représente 0,4697 unité par dépôt au seuil théorique et 0,5033 au seuil F1.
- **À dire** · « Ces hypothèses illustrent un compromis et ne mesurent pas une rentabilité. »
