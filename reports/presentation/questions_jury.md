# Questions du jury et réponses

## 01 · Pourquoi SEC Form D ?

Les archives trimestrielles donnent des dépôts structurés, datés et rattachables à un CIK. On peut reconstituer des historiques et observer la présence d’un dépôt ultérieur selon des règles auditables. La portée est limitée aux événements observés dans ce périmètre réglementaire.

## 02 · Pourquoi choisir 24 mois ?

C’est un compromis de conception entre une fenêtre assez longue pour capter des dépôts ultérieurs et un délai d’observation exploitable. L’horizon a été fixé avant l’évaluation. Aucun essai ne montre que 24 mois est optimal.

## 03 · Pourquoi ne pas prédire Series B ?

Les formulaires ne fournissent pas une taxonomie fiable des étapes d’investissement. Une Series B peut être absente, décrite différemment ou impossible à identifier dans les données. La cible réglementaire est observable et reproductible.

## 04 · Pourquoi une classification binaire ?

La question est l’existence d’au moins un événement dans une fenêtre fixe. Cela donne une réponse 0/1 exploitable en classement. La durée jusqu’à l’événement demanderait un modèle de survie et une gestion explicite de la censure.

## 05 · Comment construire exactement la cible ?

Pour le CIK du dépôt d’ancrage, cherchez le prochain jour avec une offre éligible. Si la date est strictement postérieure et au plus tard à la date d’ancrage plus 24 mois calendaires, la cible vaut un. Sans événement dans une fenêtre complètement couverte, elle vaut zéro.

## 06 · Qu’est-ce qu’une offre éligible ?

Il s’agit d’un dépôt initial avec fonds propres déclarés, un montant vendu positif, un émetteur et une offre identifiables, ainsi qu’une première vente valide au plus tard au dépôt. Le projet écarte notamment les fonds d’investissement et certains regroupements d’entreprises.

## 07 · Comment traiter les amendements et doublons ?

On écarte les amendements et conserve le premier dépôt initial éligible par couple CIK et numéro d’offre. Ce regroupement évite des répétitions administratives. Deux numéros peuvent néanmoins concerner des opérations économiquement liées.

## 08 · Que faites-vous des dépôts du même jour pour un émetteur ?

Les dates comportant plusieurs offres éligibles sont exclues comme ancres. Les événements servent à l’historique des jours ultérieurs. Le calcul du passé exclut le jour courant pour éviter une antériorité artificielle.

## 09 · Que représente exactement un CIK ?

C’est un identifiant SEC d’émetteur. Il sert à aligner l’historique, dédupliquer avec le numéro d’offre, et grouper le bootstrap. Il ne fait pas partie des variables prédictives.

## 10 · À quoi servent les périodes de purge ?

Elles évitent qu’une ancre utilisée pour l’entraînement ou la sélection ait une fenêtre de label qui atteigne la période évaluée ensuite. Une ancre tardive de 2017 peut avoir un label mûr seulement en 2019. Les dépôts de purge peuvent tout de même être connus au moment d’une ancre ultérieure.

## 11 · Qu’est-ce qu’une fuite d’information ?

C’est l’emploi d’une information indisponible au moment de la prédiction ou issue de l’ensemble d’évaluation pour un choix d’entraînement. Exemples ici, historique après le dépôt et médiane calculée sur le test. On borne l’historique et ajuste le pipeline sur chaque train.

## 12 · Pourquoi éviter le découpage aléatoire ?

Il mélange les dates de dépôt, ignore la maturité temporelle des labels et peut faire apprendre sur des émetteurs ou des périodes futurs par rapport au jeu évalué. Il répondrait à une question de permutation des lignes plutôt qu’à une question de généralisation vers une période ultérieure.

## 13 · Le test était-il prospectif ?

L’ordre des cohortes est chronologique, mais le gel des décisions date de décembre 2026. Les scores du test ont été verrouillés avant leur association aux labels individuels. Les travaux antérieurs avaient accès à certains agrégats du corpus. Il s’agit d’une évaluation rétrospective sur une réserve temporelle.

## 14 · Quelles sont les limites des plis internes ?

Deux plis évaluent 2016 et 2017. Leurs périodes de train se recouvrent, donc ils ne représentent pas deux expériences indépendantes. La validation principale a aussi été réutilisée pour plusieurs choix, ce qui motive le test final réservé.

## 15 · Pourquoi séparer inconnu et inapplicable ?

Sans historique, le délai depuis le dernier dépôt n’a pas de valeur conceptuelle. Une modalité ou un indicateur préserve ce sens. Une donnée numérique inconnue peut être imputée avec une statistique calculée sur le train.

## 16 · Pourquoi utiliser log(1+x) et la standardisation ?

Le logarithme réduit l’effet d’échelle des montants très asymétriques et accepte zéro pour les variables non négatives. La standardisation aide l’optimisation et la pénalisation de la logistique. Les arbres utilisent des seuils sur les valeurs et ne nécessitent pas cette standardisation.

## 17 · Comment traiter les catégories rares et inconnues ?

Les fréquences sont calculées sur le train autorisé. Les modalités rares, inconnues ou absentes suivent les règles fixées du pipeline. L’encodage par indicatrices transforme ensuite la modalité en colonnes binaires.

## 18 · Pourquoi utiliser une régression logistique ?

C’est une baseline interprétable dont la marge est linéaire et additive. Une sigmoïde transforme la marge en probabilité. Elle montre ici qu’un modèle simple est compétitif et mieux calibré selon l’ECE du test.

## 19 · Que fait le Dummy Prior ?

Il attribue à chaque dépôt la fréquence positive du train, indépendamment des caractéristiques. Le classement constant a une AP égale à la prévalence de la cohorte évaluée et une ROC-AUC de 0,5. À 0,5, il ne signale aucun positif.

## 20 · Comment fonctionne un arbre de décision ?

Il segmente les observations par seuil jusqu’aux feuilles. L’arbre étudié optimise des réductions d’impureté de Gini. Une limite de profondeur et un effectif minimal des feuilles réduisent la flexibilité.

## 21 · Comment fonctionne Random Forest ?

Elle entraîne plusieurs arbres sur des échantillons bootstrap et choisit un sous-ensemble aléatoire de variables pour les séparations. La moyenne des probabilités réduit la variance par rapport à un arbre seul. Les arbres sont construits séparément.

## 22 · Comment fonctionne le Gradient Boosting ?

On construit un ensemble additif. À chaque étape, une nouvelle fonction apprend une correction liée au gradient de la perte courante. Une petite vitesse d’apprentissage réduit la taille de chaque correction.

## 23 · Qu’ajoute XGBoost ?

XGBoost exploite le gradient et la courbure de la perte, et régularise la structure des arbres et les poids des feuilles. La marge additive est convertie par une sigmoïde pour l’objectif logistique. Les réglages de profondeur, d’échantillonnage et de régularisation limitent la complexité.

## 24 · Pourquoi Average Precision ?

On veut concentrer des positifs minoritaires en tête de liste. L’AP est la somme des précisions aux seuils pondérées par les incréments de rappel. Pour un score constant, la référence est la prévalence de la cohorte.

## 25 · Quelle différence entre AP et ROC-AUC ?

La ROC-AUC mesure la probabilité qu’un positif soit mieux classé qu’un négatif, avec demi-crédit pour les égalités. L’AP décrit la précision lorsque le rappel progresse et dépend davantage de la prévalence. Elle n’est pas l’aire trapézoïdale de la courbe précision-rappel.

## 26 · Pourquoi l’accuracy est-elle trompeuse ici ?

Sur 2024, une règle toujours négative atteint 80,79 % d’accuracy car la plupart des dépôts sont négatifs. Son rappel est nul. Elle échoue donc si l’objectif est de retrouver les dépôts positifs.

## 27 · Comment fonctionne la sélection L1 ?

Une pénalité proportionnelle à la somme des valeurs absolues des coefficients favorise des coefficients exactement nuls. Les colonnes survivantes sont regroupées par variable source avant de retenir un groupe. Cela ne rend pas les coefficients causaux et des variables corrélées peuvent se remplacer.

## 28 · Qu’apporte la permutation groupée ?

On permute ensemble les colonnes d’un même groupe puis on mesure la variation de performance. Cela évite de détruire une seule indicatrice de façon incohérente. Des variables corrélées peuvent se substituer et masquer une partie de l’importance.

## 29 · Que montre l’ablation de l’historique ?

Le retrait de l’historique abaisse l’AP moyenne interne à 0,4502, contre 0,5340 pour la recette L1. Une ablation change les informations accessibles à un modèle ajusté. Elle mesure leur valeur prédictive sous ce protocole, pas l’effet économique d’un financement antérieur.

## 30 · Comment fonctionne Optuna dans ce projet ?

Le TPE propose des valeurs en exploitant les évaluations déjà obtenues. Il y a eu 40 essais par recette et deux plis temporels par essai. Après présélection à 0,001 d’AP du meilleur, la sélection tient compte notamment de la stabilité, du Brier et des feuilles.

## 31 · Pourquoi ne pas utiliser SMOTE ?

L’interpolation peut créer des combinaisons incohérentes d’indicateurs, de montants et de dates. SMOTENC traite des types distincts mais ne garantit pas les relations entre variables. Les expériences réalisées utilisent pondération, suréchantillonnage aléatoire et sous-échantillonnage aléatoire.

## 32 · Pourquoi conserver la pondération standard ?

Le rééquilibrage relève surtout le rappel à seuil 0,5. À rappel presque identique de 70,02 %, L1 standard atteint 42,66 % de précision contre 42,30 % pour l’intervention retenue. Le Brier de L1 se dégrade avec le rééquilibrage. Le gain de classement n’est pas établi.

## 33 · Pourquoi conserver les probabilités originales ?

Platt améliore légèrement le Brier mais reste sous le seuil pratique fixé à 0,0005. L’isotonique produit davantage d’ex æquo et dégrade ici la log loss. Les deux candidats gardent leur score original pour le test.

## 34 · Comment le seuil F1 est-il choisi ?

On évalue les seuils réalisables sur les scores de validation et on retient la règle retenue par le pipeline de sélection. Les valeurs sont 0,3027580380439758 pour L1 et 0,2911867201328277 pour Top-20. Le test applique ces valeurs sans les modifier.

## 35 · Pourquoi F1 et quelles limites ?

F1 combine précision et rappel et donne une règle reproductible en l’absence de coût financier mesuré. Il omet les vrais négatifs et ne code pas directement un budget de revue ni une perte économique. Un Top-K peut répondre à une autre décision.

## 36 · Comment fonctionne SHAP ?

Il répartit l’écart entre une prédiction et sa référence selon une logique de contributions marginales. TreeSHAP exploite la structure des arbres. Dans le projet, on agrège les colonnes d’un groupe avant de résumer les magnitudes absolues.

## 37 · Qu’est-ce qu’un log-odds ?

Le log-odds vaut log(p/(1−p)). Une somme de contributions en log-odds se reconvertit en probabilité par sigmoïde. Une contribution de +0,3 n’équivaut pas à +30 points de probabilité.

## 38 · Un classement SHAP stable est-il causal ?

La corrélation des rangs L1 est 0,9981 entre validation et test. Elle montre que les groupes dominants restent proches dans les prédictions de ce modèle. Les dépendances entre variables et le plan non expérimental empêchent d’en déduire une causalité.

## 39 · Qu’est-ce que le bootstrap groupé par CIK ?

Chaque tirage rééchantillonne des émetteurs avec remise et inclut tous leurs dépôts associés. Les mêmes tirages servent à comparer les modèles, sur 1 000 réplications. Cela préserve la dépendance au sein d’un émetteur et laisse les chocs calendaires ou l’incertitude de réajustement hors de l’intervalle.

## 40 · Pourquoi conserver L1 alors que Top-20 a une AP plus élevée ?

L1 était désigné comme modèle principal avant l’ouverture des labels individuels. L’écart d’AP L1 moins Top-20 vaut −0,00055, avec IC à 95 % [−0,00573 ; +0,00507]. Les données ne départagent pas les deux et aucune marge d’équivalence n’a été testée.

## 41 · Le modèle est-il surappris ?

L’écart d’AP train–validation L1 passe de 0,1147 à 0,0778 après tuning, ce qui indique une réduction de cet écart observé. Un écart reflète à la fois la flexibilité et la différence de période. Le test réservé et les comparaisons par trimestre aident à juger la généralisation.

## 42 · Pourquoi la précision diminue-t-elle en 2024 ?

La prévalence baisse de 23,64 % à 19,21 %. À rappel et taux de faux positifs constants, un taux de base plus faible réduit la précision. Nos autres taux ne sont pas strictement constants, donc on ne peut pas attribuer toute la baisse à une seule cause. Le classement de L1 s’améliore malgré la baisse du F1 au seuil figé.

## 43 · Les probabilités sont-elles fiables ?

L1 prédit 24,19 % en moyenne contre 19,21 % observés, et son ECE à dix classes est 0,0519 contre 0,0124 pour la logistique. L1 reste intéressant pour classer les dossiers. L’usage d’une probabilité absolue exige une calibration mieux établie dans la population cible.

## 44 · Que signifie un lift de 3,38 ?

Le premier décile a une précision de 64,91 %, divisée par la prévalence de 19,21 %, soit 3,38. Il capte 455 dépôts positifs sur 1 346. Ce ratio mesure un enrichissement, pas un rendement financier.

## 45 · Le modèle est-il exploitable financièrement ?

Le test montre une aide au tri en file rétrospective. Sur 701 dossiers, 455 positifs sont retrouvés, pour 562 émetteurs distincts. Un usage réel demanderait une capacité par période, des règles de regroupement et une mesure des coûts de revue.

## 46 · Comment interpréter les scénarios de coûts ?

Le total hypothétique vaut coût FP × FP + coût FN × FN. Les rapports de coûts testés prennent les valeurs 1, 2, 5 et 10 avec coût FP unitaire. Les seuils théoriques supposent des probabilités calibrées. Ces unités ne correspondent pas à des profits observés.

## 47 · Quelles sont les limites les plus importantes ?

La couverture est réglementaire et l’historique incomplet. Les dépôts d’un même CIK ne sont pas indépendants. La validation de développement a été réutilisée et le test couvre trois trimestres seulement. En test, rappel et calibration se dégradent pour certains usages.

## 48 · Quelle différence entre CIK absent du train et sans historique ?

Un émetteur peut avoir des dépôts dans une période de purge, donc un historique observable sans être dans le train. À l’inverse, la disponibilité d’un historique dépend de l’ancre et de l’éligibilité des événements antérieurs. On analyse ces groupes séparément.

## 49 · Comment améliorer le projet ?

Évaluer une file de revue prospective, mesurer les coûts, calibrer sur une cohorte mature indépendante et comparer avec des données externes point-in-time. Une approche de survie permettrait d’examiner l’horizon sans réduire l’information au seul indicateur à 24 mois.

## 50 · Le projet est-il reproductible depuis un clone ?

Les scripts, notebooks, rapports, tableaux publics et paramètres sont disponibles dans Git. La reproduction à l’identique requiert les archives, modèles, métadonnées et scores verrouillés ignorés par Git. La soutenance rejoue un cas d’inférence déjà expliqué et ne réentraîne aucun modèle.
