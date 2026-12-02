# Texte oral de soutenance

Les durées sont indicatives. La trame principale prévoit 15 min 40 s avec pauses de lecture des graphiques et transitions. La version condensée est prévue pour 10 minutes environ à un rythme posé, pauses comprises. La démonstration et les questions du jury sont à chronométrer séparément.

## Trame principale

### Diapositive 01 · Page de garde

**À prononcer.** Bonjour. Nous allons présenter notre projet de Machine Learning appliqué aux financements en fonds propres sur les marchés privés. Nous sommes partis d’une question d’analyste. Lorsqu’un dépôt SEC Form D arrive, est-ce que les informations dont on dispose à cet instant permettent de repérer les dossiers qui feront l’objet d’un nouveau dépôt dans les deux ans ? Nous allons expliquer comment nous avons construit cette cible, comment nous avons séparé les périodes, puis ce que le classement apporte en pratique. Passons d’abord au problème concret de l’analyste.

- **Temps indicatif** 35 s
- **Notions et chiffres** Horizon de 24 mois, dépôt comme unité d’observation.
- **Point de vigilance** Le sujet porte sur un dépôt éligible.
- **Question possible** Quel événement cherchez-vous à prévoir ?

### Diapositive 02 · Contexte financier

**À prononcer.** Sur les marchés privés, une entreprise peut solliciter des fonds propres à plusieurs moments de son développement. Les investisseurs et les analystes ont une visibilité inégale sur ces opérations. Un dossier peut être documenté, tandis qu’un autre fournit peu de contexte historique. Dans une file de plusieurs milliers de dépôts, lire chaque dossier avec le même niveau d’attention a un coût. Notre idée est d’utiliser les informations disponibles au dépôt pour ordonner cette file. L’analyste conserve la décision de revue et l’interprétation du dossier. Le score lui donne un ordre de départ, que nous pouvons évaluer en comptant les positifs retrouvés dans les premières positions. Pour mesurer cette utilité, il faut définir un événement observable.

- **Temps indicatif** 50 s
- **Notions et chiffres** Asymétrie d’information, revue sous contrainte de capacité.
- **Point de vigilance** Une priorité de revue n’est pas un conseil d’investissement.
- **Question possible** Quelle décision le score aide-t-il à prendre ?

### Diapositive 03 · Problématique

**À prononcer.** La question est la suivante. Les caractéristiques financières, structurelles et historiques d’un émetteur permettent-elles de prévoir la déclaration d’un nouveau financement en fonds propres dans les 24 mois ? Les caractéristiques financières décrivent l’offre et les montants vendus. Les caractéristiques structurelles décrivent notamment le secteur et le type d’entité. L’historique résume les financements déjà observés. Nous avons deux critères de réussite. D’abord, comparer le classement à celui d’une régression logistique sur une période réservée. Ensuite, mesurer combien de cas positifs apparaissent dans la partie de la file qu’un analyste peut effectivement lire. Voici comment nous avons rendu cette question mesurable.

- **Temps indicatif** 45 s
- **Notions et chiffres** Signal prédictif, AP, budget de revue.
- **Point de vigilance** La cible dépend du périmètre de déclaration.
- **Question possible** Pourquoi ne pas prendre la réussite de l’entreprise comme cible ?

### Diapositive 04 · Construction du jeu SEC Form D

**À prononcer.** La SEC publie des archives trimestrielles contenant des déclarations structurées. Nous avons fusionné les informations du dépôt, de l’offre, de l’émetteur et des personnes liées. Le CIK sert à suivre l’émetteur dans le temps. Le couple CIK et numéro d’offre nous permet d’écarter plusieurs déclarations du même événement en conservant le premier dépôt éligible. Les amendements sont écartés. Pour éviter qu’un dépôt d’un même jour ne devienne artificiellement un antécédent, l’historique est calculé par jours strictement précédents. Le jeu final comprend cent vingt et un mille trois cent deux dépôts, pour quatre-vingt-six mille cent trente-sept émetteurs. Parmi les quarante-neuf colonnes, quarante-quatre sont des variables candidates. Les autres servent à identifier, dater ou étiqueter les observations. À partir du dépôt d’ancrage, avançons maintenant de 24 mois.

- **Temps indicatif** 65 s
- **Notions et chiffres** 121 302 dépôts, 86 137 émetteurs, 49 colonnes, 44 candidates. CIK–offre.
- **Point de vigilance** Des dépôts peuvent partager un émetteur.
- **Question possible** Comment distinguez-vous un émetteur d’une offre ?

### Diapositive 05 · Variable cible

**À prononcer.** Le modèle traite chaque dépôt éligible comme une observation. On regarde ensuite si le même émetteur déclare au moins un autre événement éligible, strictement après la date d’ancrage et jusqu’à la fin des vingt-quatre mois calendaires, incluse. Dans cet exemple fictif, le dépôt d’avril 2021 est suivi d’un autre dépôt en février 2022. La cible vaut donc un. Quand aucun dépôt éligible n’est observé et que la fenêtre est complète, la cible vaut zéro. Une offre éligible comporte notamment une composante en fonds propres, un montant vendu positif et une première vente datée au plus tard au dépôt. Une levée déclarée ailleurs, une opération hors périmètre ou une déclaration absente ne sont pas observables avec cette définition. C’est pourquoi nous parlons de prédiction d’un dépôt réglementaire. Avec cette définition, regardons la fréquence du résultat.

- **Temps indicatif** 65 s
- **Notions et chiffres** 24 mois calendaires, date future stricte, échéance incluse, suivi complet.
- **Point de vigilance** Un négatif exige une fenêtre complète.
- **Question possible** Peut-on mettre en négatif un dossier sans suivi complet ?

### Diapositive 06 · Analyse exploratoire

**À prononcer.** Le corpus compte vingt-huit mille deux cent treize positifs et quatre-vingt-treize mille quatre-vingt-neuf négatifs, soit environ vingt-trois pour cent de positifs. Le graphique montre, sur le développement, que la fréquence d’un dépôt ultérieur augmente avec le nombre d’opérations déjà observées. Les groupes ont des tailles et des profils différents, donc cette relation est descriptive. Les montants présentent aussi de longues queues, avec des valeurs extrêmes déclarées. Enfin, si aucun financement antérieur n’est visible, le délai depuis le dernier dépôt est inapplicable. On ne peut pas traiter ce cas exactement comme une information manquante par erreur. Ces constats ont guidé le prétraitement et la comparaison de modèles avec ou sans historique. Voyons comment nous avons empêché des informations futures d’entrer dans ces calculs.

- **Temps indicatif** 55 s
- **Notions et chiffres** 23,26 % de positifs, valeurs structurelles, asymétrie, analyse descriptive.
- **Point de vigilance** Une relation par groupe reste descriptive.
- **Question possible** Pourquoi le graphique ne prouve-t-il pas un effet causal ?

### Diapositive 07 · Validation temporelle

**À prononcer.** Le point clé est que la date d’un dépôt est différente de la date à laquelle son label est certain. Un dépôt de fin 2017 peut nécessiter un suivi jusqu’à fin 2019. Si l’on mélangeait des lignes au hasard, on pourrait entraîner un modèle sur des dépôts postérieurs à une observation de validation, ou sur des labels dont la fenêtre déborde sur cette période. Nous avons donc entraîné sur 2013 à 2017, puis placé une purge en 2018 et 2019. La validation couvre 2020 et 2021. Une deuxième purge précède les sept mille six dépôts réservés de janvier à septembre 2024. Une purge retire des ancres d’apprentissage. Elle ne rend pas les dépôts déjà publics inutilisables dans l’historique d’un dossier ultérieur. Les derniers labels d’entraînement étaient mûrs le 29 décembre 2019, et ceux de validation le 30 décembre 2023. Les décisions ont été figées en décembre 2026, puis les scores de 2024 ont été sauvegardés avant d’être joints aux labels individuels. C’est une évaluation rétrospective, sur une cohorte temporelle réservée. Cette séparation se retrouve jusque dans les transformations des variables.

- **Temps indicatif** 90 s
- **Notions et chiffres** 47 935 train, 22 811 validation, 7 006 test. Deux purges et gel rétrospectif.
- **Point de vigilance** L’année de gel est 2026.
- **Question possible** Pourquoi purger exactement deux années ici ?

### Diapositive 08 · Prétraitement

**À prononcer.** Nous distinguons les quantités inapplicables des valeurs inconnues, avec des indicateurs qui donnent leur sens aux valeurs de travail. Les valeurs numériques inconnues sont imputées avec une médiane calculée sur l’entraînement. Les catégories sont encodées en indicatrices. Une modalité rare est traitée selon sa fréquence dans la période d’entraînement. Pour les modèles linéaires, nous transformons certains montants avec le logarithme de un plus la valeur, puis nous standardisons les quantités continues. Les arbres utilisent les échelles brutes. Enfin, les compteurs et les montants historiques utilisent les jours précédant le dépôt. Ces règles sont appliquées avec des pipelines ajustés uniquement sur les observations d’entraînement autorisées, y compris dans les plis internes. Ces choix permettent de comparer des familles de modèles sur les mêmes observations.

- **Temps indicatif** 55 s
- **Notions et chiffres** Médiane, One-Hot, log(1+x), standardisation, historique strictement antérieur.
- **Point de vigilance** Les statistiques du test ne servent pas à ajuster le pipeline.
- **Question possible** Pourquoi standardiser la logistique et pas les arbres ?

### Diapositive 09 · Comparaison des modèles

**À prononcer.** Nous avons commencé par un modèle constant, Dummy Prior. Son AP est égale à la prévalence de la validation, soit environ zéro virgule vingt-quatre. La régression logistique fournit une baseline plus exigeante, avec une AP de zéro virgule cinq zéro six. L’arbre seul est légèrement en dessous. La forêt combine plusieurs arbres et atteint zéro virgule cinq deux un deux. XGBoost construit les arbres successivement et obtient la meilleure AP parmi les configurations affichées. Le modèle Full avec l’année atteint zéro virgule cinq trois zéro deux, et la variante sans année zéro virgule cinq trois deux six. Ce sont deux recettes distinctes sur le même ensemble de validation. Ces résultats expliquent pourquoi la suite des essais porte sur XGBoost. Restait à savoir si autant de variables étaient nécessaires.

- **Temps indicatif** 55 s
- **Notions et chiffres** AP validation 0,2364 / 0,5060 / 0,4908 / 0,5212 / 0,5302 / 0,5326.
- **Point de vigilance** Les variantes avec et sans année sont distinctes.
- **Question possible** Pourquoi l’AP et non l’accuracy ?

### Diapositive 10 · Sélection de variables

**À prononcer.** Une variable source peut donner plusieurs colonnes, par exemple un secteur sous forme d’indicatrices. Nos décomptes parlent donc de groupes sources. Nous avons examiné les corrélations, les associations statistiques et l’information mutuelle. La pénalisation L1 permet ensuite d’annuler certains coefficients, qui sont ramenés aux groupes sources. Nous avons aussi comparé l’importance native des arbres, la permutation groupée et des tailles Top-K. La recette Full sans année compte quarante groupes, L1 trente-neuf et Top-20 vingt. L’étude d’ablation fournit un autre résultat. En retirant l’historique, l’AP interne moyenne est de zéro virgule quatre cinq zéro deux, contre zéro virgule cinq trois quatre pour la recette L1. Cette perte indique que les antécédents apportent un signal dans ce protocole. Nous avons ensuite ajusté la complexité et décidé comment utiliser les scores.

- **Temps indicatif** 60 s
- **Notions et chiffres** 40 / 39 / 20 groupes. AP interne 0,4502 sans historique contre 0,5340 pour L1.
- **Point de vigilance** Un groupe source peut donner plusieurs colonnes.
- **Question possible** Que signifie une permutation groupée ?

### Diapositive 11 · Optimisation

**À prononcer.** Nous avons réalisé quatre étapes. D’abord, quatre-vingts essais Optuna sur les deux recettes, avec des plis temporels. Pour L1, l’écart d’AP train–validation passe d’environ zéro virgule onze cinq à zéro virgule zéro sept huit. L’AP de validation augmente très peu. Le résultat le plus clair concerne donc la complexité et l’écart de généralisation observé. Ensuite, le rééquilibrage améliore le rappel au seuil de zéro virgule cinq, mais le gain de classement n’est pas démontré. À rappel comparable, le modèle standard tient sa place. Troisièmement, Platt améliore légèrement le score de Brier, sous le gain pratique exigé de zéro virgule zéro zéro zéro cinq. Nous gardons donc les probabilités originales. Enfin, nous choisissons les seuils de décision F1 sur la validation. Le seuil principal de L1 est proche de zéro virgule trois zéro trois et celui de Top-20 de zéro virgule deux neuf un. Nous pouvons maintenant présenter les résultats avec ces décisions figées.

- **Temps indicatif** 70 s
- **Notions et chiffres** 80 essais, seuil pratique Brier 0,0005, L1 0,302758, Top-20 0,291187.
- **Point de vigilance** Les optimisations ne garantissent pas un gain d’AP.
- **Question possible** Pourquoi garder le modèle standard au lieu de rééquilibrer ?

### Diapositive 12 · Résultats 2024

**À prononcer.** Le test contient sept mille six dépôts, dont mille trois cent quarante-six positifs, soit dix-neuf virgule vingt et un pour cent. L1 atteint une AP de zéro virgule cinq quatre deux un et une ROC-AUC de zéro virgule huit un trois deux. Face à la logistique, l’écart d’AP est de plus zéro virgule zéro deux six neuf. Son intervalle à quatre-vingt-quinze pour cent, calculé par bootstrap apparié d’émetteurs, va de zéro virgule zéro un trois un à zéro virgule zéro quatre zéro neuf. Pour Top-20, l’AP ponctuelle est légèrement supérieure à celle de L1, mais l’intervalle de l’écart inclut zéro. Il reste impossible de départager les deux sur cette base. Au seuil F1 de L1, le rappel est de soixante-treize virgule quarante-huit pour cent et la précision de trente-six virgule vingt-trois pour cent. Le F1 baisse entre validation et test malgré le meilleur classement. La prévalence est plus basse, le seuil est fixe, et le score moyen de vingt-quatre virgule dix-neuf pour cent dépasse la fréquence observée. Le classement et la fiabilité des probabilités sont donc deux résultats différents. Pour comprendre les scores, regardons les contributions du modèle.

- **Temps indicatif** 95 s
- **Notions et chiffres** AP 0,54212, ROC-AUC 0,81320, gain +0,02691, IC [0,01313 ; 0,04097], rappel 73,48 %.
- **Point de vigilance** Un intervalle contenant zéro ne démontre pas l’équivalence.
- **Question possible** Pourquoi AP et F1 évoluent-ils dans des directions différentes ?

### Diapositive 13 · Explicabilité SHAP

**À prononcer.** SHAP répartit l’écart entre une marge de référence et la marge calculée pour un dossier. Pour nos arbres, ces contributions s’additionnent sur l’échelle des log-odds. Les colonnes issues d’une même variable sont regroupées avant de mesurer l’importance. Sur 2024, entreprise et secteur représentent trente-huit virgule cinquante-huit pour cent de l’importance absolue groupée de L1, et l’historique financier trente-trois virgule quarante. Le type d’entité, le secteur, les montants historiques, le nombre de financements et le délai depuis le dernier dépôt figurent parmi les groupes importants. En validation, l’effet attribué monte par paliers avec le nombre de financements et décroît pour de longs délais. La corrélation des rangs entre validation et test est proche de un. Cette stabilité décrit la façon dont le modèle utilise les variables, dans les deux cohortes étudiées. Elle ne démontre aucun effet causal. Le score et ses explications peuvent alimenter une file de revue.

- **Temps indicatif** 70 s
- **Notions et chiffres** 38,58 % structure, 33,40 % historique, Spearman L1 0,9981, log-odds.
- **Point de vigilance** Les contributions SHAP ne sont pas causales.
- **Question possible** Pourquoi sommer les colonnes d’un même groupe avant de prendre la valeur absolue ?

### Diapositive 14 · Application financière

**À prononcer.** Imaginons qu’un analyste ne puisse examiner qu’un dixième des dépôts. Nous trions les dossiers par score et comptons combien de positifs se trouvent dans cette tranche. Sur 2024, les sept cent un dépôts les mieux classés représentent cinq cent soixante-deux émetteurs distincts. Ils contiennent quatre cent cinquante-cinq dépôts positifs, soit trente-trois virgule quatre-vingts pour cent de tous les positifs. La précision est de soixante-quatre virgule quatre-vingt-onze pour cent, soit trois virgule trente-huit fois la prévalence. Pour un budget d’un pour cent, la précision monte à quatre-vingt-huit virgule soixante-treize pour cent, mais le nombre récupéré est beaucoup plus faible. Un score de ce type peut donc aider à choisir où commencer une revue. Une file prospective demanderait de fixer le budget par période, de gérer les émetteurs répétés et de mesurer les coûts réellement supportés. Cette application résume à la fois l’intérêt et les limites du résultat.

- **Temps indicatif** 70 s
- **Notions et chiffres** Top 1 % 88,73 % / 4,62. Top 5 % 75,78 % / 3,94. Top 10 % 64,91 % / 3,38.
- **Point de vigilance** Les positifs recensés sont des dépôts.
- **Question possible** Pourquoi 455 positifs ne signifient-ils pas 455 émetteurs ?

### Diapositive 15 · Conclusion

**À prononcer.** Les caractéristiques disponibles au dépôt contiennent bien un signal pour anticiper un nouveau dépôt réglementaire éligible. XGBoost améliore le classement face à la régression logistique. Top-20 obtient des résultats proches en utilisant moins de groupes sources. L’usage le mieux étayé est de prioriser les dossiers lorsque le temps de revue est limité. Deux points demandent encore du travail. Les probabilités moyennes sont surestimées sur le test, et le rappel baisse de quatre-vingt-cinq virgule cinquante pour cent avec un historique observable à cinquante et un virgule zéro six sans historique. Pour aller plus loin, nous testerions le système sur des cohortes plus récentes, avec une capacité de revue fixée au fil de l’eau, une mesure des coûts et un suivi de la calibration lorsque les labels mûrissent. Merci, nous sommes prêts à répondre à vos questions. Merci pour votre attention.

- **Temps indicatif** 60 s
- **Notions et chiffres** Rappel 85,50 % avec historique, 51,06 % sans historique.
- **Point de vigilance** La performance prospective reste à mesurer.
- **Question possible** Quelle serait la première expérience à faire avant un déploiement ?

## Version condensée · environ 10 minutes

**01 · Page de garde**

Bonjour. Notre projet cherche à déterminer si un dépôt SEC Form D permet d’anticiper un nouveau dépôt éligible du même émetteur dans les 24 mois. Nous présentons le problème financier, la méthode et les résultats sur 2024. Le sujet est commun à l’ingénierie des données et à l’analyse financière. Il faut relier des dépôts, construire un résultat observable et mesurer si le score aide réellement à organiser la revue.

**02 · Contexte financier**

Sur les marchés privés, l’information sur les entreprises et leurs opérations est fragmentée. Lorsque la capacité de revue est limitée, un score permet de choisir dans quel ordre étudier les dépôts. La décision et l’interprétation restent du ressort de l’analyste. Cette utilisation correspond à une contrainte simple. Si nous n’avons le temps de lire qu’un dossier sur dix, la manière de constituer cette liste change le nombre de positifs retrouvés.

**03 · Problématique**

La question porte sur la déclaration d’un financement ultérieur. Nous utilisons trois familles de données, les données financières, structurelles et historiques. Nous cherchons d’abord un gain de classement face à la logistique, puis un gain de concentration des cas positifs à capacité de revue fixée. La performance doit être interprétée sur des dépôts comparables. Évaluer le modèle sur les mêmes observations que la baseline permet de comparer directement les classements.

**04 · Construction du jeu SEC Form D**

Les archives trimestrielles sont fusionnées au niveau du dépôt. Le CIK identifie l’émetteur et le numéro d’offre aide à dédupliquer. Nous conservons les dépôts initiaux éligibles et construisons l’historique à partir des jours précédents. Le jeu contient 121 302 dépôts, 86 137 émetteurs et 44 variables candidates. Parmi les 49 colonnes, les autres servent à identifier, dater ou étiqueter les observations. Le CIK reste un outil de préparation et de contrôle.

**05 · Variable cible**

Dans l’exemple fictif, février 2022 tombe dans les 24 mois après avril 2021, donc la classe vaut un. Elle vaut zéro si aucun dépôt éligible n’est observé sur une fenêtre complète. Le financement économique peut exister hors de notre champ d’observation. L’événement étudié exige en particulier un montant vendu positif et une déclaration initiale éligible. Le cas où le suivi est incomplet ne suffit pas pour conclure à un négatif.

**06 · Analyse exploratoire**

Le corpus contient 23,26 % de positifs. Les montants sont très asymétriques et certaines valeurs manquantes sont structurelles. Sur le développement, le taux positif varie fortement avec le nombre de financements déjà observés. Cette association motive l’ablation de l’historique. Sur le graphique, les groupes diffèrent par leur taille et leur composition. La tendance nous indique une piste utile pour la prédiction, sans isoler un effet économique.

**07 · Validation temporelle**

Un label de fin 2017 peut nécessiter un suivi jusqu’à fin 2019. Pour éviter qu’un label de train empiète sur la validation, nous séparons 2013–2017 de 2020–2021 par une purge de deux ans. Une deuxième purge précède le test de 2024. Le gel des décisions date de décembre 2026. Les scores du test ont été verrouillés avant la jointure aux labels individuels, dans une évaluation rétrospective. L’historique d’une ancre peut toutefois utiliser un dépôt de purge déjà public à sa date. La purge porte sur l’usage des ancres et leurs fenêtres de résultat.

**08 · Prétraitement**

Les médianes et catégories sont apprises sur le train. Les indicateurs distinguent une donnée inconnue d’une quantité inapplicable. La logistique emploie des logarithmes et une standardisation des valeurs continues. Les arbres conservent les échelles brutes. Les variables historiques n’utilisent que les jours strictement antérieurs. Le cas d’un délai inapplicable est important. Il véhicule une information qui serait perdue si on utilisait la médiane indistinctement pour toutes les absences.

**09 · Comparaison des modèles**

Sur les mêmes 22 811 dépôts de validation, la logistique atteint 0,5060 d’AP, l’arbre 0,4908 et la forêt 0,5212. Le meilleur Full sans année atteint 0,5326. C’est la raison de poursuivre avec XGBoost. Dummy Prior donne la référence de prévalence, environ 0,2364. Le Full avec année atteint 0,5302. C’est une variante distincte du Full sans année, évaluée toutefois sur le même ensemble de validation.

**10 · Sélection de variables**

Nous comptons des groupes sources, pas des colonnes encodées. L’information mutuelle, L1, les importances et les comparaisons Top-K conduisent à distinguer Full, L1 et Top-20, avec 40, 39 et 20 groupes. Sans historique, l’AP interne moyenne baisse à 0,4502 contre 0,5340 pour L1. Une variable catégorielle peut fournir beaucoup de colonnes. La réduction à vingt groupes ne divise donc pas la taille de la matrice encodée par deux.

**11 · Optimisation**

Optuna réalise 80 essais. Il réduit l’écart train–validation pour L1, avec un gain d’AP limité. Le rééquilibrage augmente surtout le rappel à 0,5. Platt gagne moins que les 0,0005 de Brier exigés. Les probabilités originales sont conservées et les seuils F1 sont figés avant le test. Nous conservons les deux fonctions du score, ordonner la file et déclencher une alerte. Le seuil utilisé pour déclencher l’alerte n’affecte pas l’Average Precision.

**12 · Résultats 2024**

Sur 7 006 dépôts, L1 atteint une AP de 0,54212 et une ROC-AUC de 0,81320. Le gain d’AP sur la logistique est de 0,02691, avec un intervalle bootstrap de 0,01313 à 0,04097. Top-20 est très proche et l’intervalle de l’écart inclut zéro. Au seuil F1, L1 retrouve 73,48 % des positifs. Le F1 baisse sur le test. La prévalence recule, et le score moyen de 24,19 % dépasse les 19,21 % observés. Le résultat mesuré dépend aussi de la fréquence du résultat. Un seuil utile pour une cohorte peut donc entraîner une charge ou une précision différente ailleurs.

**13 · Explicabilité SHAP**

SHAP explique la marge du modèle en log-odds. Le type d’entité, le secteur et l’historique ressortent. Le bloc entreprise et secteur représente 38,58 % et l’historique 33,40 % des importances groupées de L1. Les rangs sont très stables entre validation et test. Ce sont des contributions au score, avec des relations non linéaires, sans interprétation causale. Par exemple, une contribution SHAP positive pour l’historique augmente la marge de ce dossier. Pour lire son effet en probabilité, il faut appliquer la sigmoïde.

**14 · Application financière**

Sur le premier décile, 701 dépôts correspondent à 562 émetteurs. On y retrouve 455 positifs, soit 33,80 % des positifs du test. La précision atteint 64,91 %, pour un lift de 3,38. Le score aide à ordonner une revue. La performance d’une file en temps réel et sa rentabilité restent à établir. Le Top 1 % a une précision de 88,73 % avec un lift de 4,62. Augmenter le budget permet de retrouver plus de positifs, avec une précision moyenne plus faible.

**15 · Conclusion**

Le signal existe pour le dépôt éligible. XGBoost améliore le classement, et Top-20 reste proche avec moins de groupes. La calibration et le rappel des émetteurs sans historique limitent l’usage. La prochaine étape serait une revue prospective avec mesure des coûts et suivi de la calibration. Merci. Ce suivi devrait utiliser des cohortes dont les labels ont eu le temps de mûrir. Il permettrait de vérifier si le gain observé se maintient dans une file réelle.

## Annexes · réponses orales de réserve

### Diapositive 16 · Dictionnaire

**À prononcer.** Les 49 colonnes sont détaillées dans l’annexe A du rapport. Ici, nous distinguons les identifiants, les mesures du dépôt et l’historique. Un identifiant de jointure ne fait pas partie des variables prédictives.

- **Notions et chiffres** 49 colonnes · 44 candidates
- **Point de vigilance** Situer la cohorte et la règle comparée avant d’interpréter le chiffre.
- **Transition** Revenir à la question du jury après l’explication.
- **Question possible** Est-ce que le CIK entre dans X ?

### Diapositive 17 · Cible détaillée

**À prononcer.** On repère le prochain jour éligible du CIK. Un label positif nécessite une date strictement ultérieure et comprise dans les 24 mois calendaires. On exige une couverture suffisante pour conserver l’ancre.

- **Notions et chiffres** 2026 : échéance 27 septembre, couverture 29 septembre
- **Point de vigilance** Situer la cohorte et la règle comparée avant d’interpréter le chiffre.
- **Transition** Revenir à la question du jury après l’explication.
- **Question possible** Pourquoi exclure les jours à plusieurs offres comme ancres ?

### Diapositive 18 · Plis internes

**À prononcer.** Nous avons deux fenêtres internes. La première entraîne sur 2013 et valide sur 2016. La seconde entraîne sur 2013–2014 et valide sur 2017. On refait la préparation sur les observations éligibles de chaque pli.

- **Notions et chiffres** 9 588 / 10 324 dépôts évalués
- **Point de vigilance** Situer la cohorte et la règle comparée avant d’interpréter le chiffre.
- **Transition** Revenir à la question du jury après l’explication.
- **Question possible** Les deux plis sont-ils indépendants ?

### Diapositive 19 · Métriques

**À prononcer.** Précision et rappel dépendent du seuil. L’AP résume la précision à mesure que le rappel augmente. La ROC-AUC mesure l’ordre entre un positif et un négatif. Brier et log loss évaluent les probabilités.

- **Notions et chiffres** AP ≠ aire trapézoïdale ; lift = précision / prévalence
- **Point de vigilance** Situer la cohorte et la règle comparée avant d’interpréter le chiffre.
- **Transition** Revenir à la question du jury après l’explication.
- **Question possible** Que vaut l’AP du modèle constant ?

### Diapositive 20 · XGBoost

**À prononcer.** Le boosting ajoute de petits prédicteurs successivement. XGBoost utilise les dérivées de la perte et des pénalités sur les arbres. La sigmoïde transforme la somme des contributions de feuilles en probabilité.

- **Notions et chiffres** Marge, sigmoïde, shrinkage
- **Point de vigilance** Situer la cohorte et la règle comparée avant d’interpréter le chiffre.
- **Transition** Revenir à la question du jury après l’explication.
- **Question possible** Différence avec Random Forest ?

### Diapositive 21 · Hyperparamètres

**À prononcer.** Les deux modèles ont conservé une pondération positive égale à un et un objectif logistique binaire. Les 179 et 160 arbres correspondent aux recettes figées, sur 246 et 205 colonnes encodées.

- **Notions et chiffres** 179 / 160 arbres, 246 / 205 colonnes
- **Point de vigilance** Situer la cohorte et la règle comparée avant d’interpréter le chiffre.
- **Transition** Revenir à la question du jury après l’explication.
- **Question possible** Un modèle avec moins d’arbres est-il toujours plus léger ?

### Diapositive 22 · Matrices de confusion

**À prononcer.** On lit les quatre effectifs à chaque seuil sur le même test. Par exemple, au seuil F1, L1 identifie 989 vrais positifs et produit 1 741 faux positifs. Abaisser le seuil augmente la file à traiter.

- **Notions et chiffres** L1 F1 : VP 989, VN 3 919, FP 1 741, FN 357
- **Point de vigilance** Situer la cohorte et la règle comparée avant d’interpréter le chiffre.
- **Transition** Revenir à la question du jury après l’explication.
- **Question possible** Pourquoi le modèle Dummy n’a-t-il pas de précision définie ?

### Diapositive 23 · ROC et précision-rappel

**À prononcer.** La ROC compare le rappel au taux de faux positifs. La courbe PR compare le rappel à la précision. Sur PR, le trait de référence est la prévalence de la cohorte.

- **Notions et chiffres** Prévalence 19,21 %
- **Point de vigilance** Situer la cohorte et la règle comparée avant d’interpréter le chiffre.
- **Transition** Revenir à la question du jury après l’explication.
- **Question possible** Pourquoi afficher les deux ?

### Diapositive 24 · Incertitude

**À prononcer.** Nous rééchantillonnons des émetteurs plutôt que des dépôts indépendants. Les modèles sont comparés sur les mêmes tirages. Les intervalles reflètent ce test et des modèles déjà ajustés.

- **Notions et chiffres** 1 000 réplications ; gain L1/logistique +0,02691
- **Point de vigilance** Situer la cohorte et la règle comparée avant d’interpréter le chiffre.
- **Transition** Revenir à la question du jury après l’explication.
- **Question possible** Pourquoi ne pas conclure à l’équivalence de L1 et Top-20 ?

### Diapositive 25 · Calibration

**À prononcer.** Si les probabilités étaient bien calibrées, les fréquences observées suivraient la diagonale. Le score moyen de L1 est supérieur à la prévalence. La logistique a un ECE plus faible dans ce découpage.

- **Notions et chiffres** ECE L1 0,0519, logistique 0,0124
- **Point de vigilance** Situer la cohorte et la règle comparée avant d’interpréter le chiffre.
- **Transition** Revenir à la question du jury après l’explication.
- **Question possible** Un meilleur Brier signifie-t-il une meilleure calibration partout ?

### Diapositive 26 · Sous-groupes

**À prononcer.** Le rappel varie fortement selon la disponibilité d’un historique. Une partie de cette différence peut venir de la composition du groupe. Les sous-groupes restent descriptifs.

- **Notions et chiffres** 85,50 % avec historique, 51,06 % sans
- **Point de vigilance** Situer la cohorte et la règle comparée avant d’interpréter le chiffre.
- **Transition** Revenir à la question du jury après l’explication.
- **Question possible** L’émetteur absent du train est-il nécessairement sans historique ?

### Diapositive 27 · Dépendances SHAP

**À prononcer.** La contribution moyenne de l’historique change selon le nombre de financements et le délai. Chaque groupe compare des observations différentes. On explique la marge prédite.

- **Notions et chiffres** Marge L1, validation
- **Point de vigilance** Situer la cohorte et la règle comparée avant d’interpréter le chiffre.
- **Transition** Revenir à la question du jury après l’explication.
- **Question possible** Un effet SHAP élevé prouve-t-il une cause ?

### Diapositive 28 · Reproductibilité

**À prononcer.** Le dépôt contient les scripts, les notebooks et les résultats publics. Le test se rejoue à partir du verrou et des scores locaux. Les données identifiantes et les artefacts lourds restent locaux.

- **Notions et chiffres** 043aabd ; 55 tests archivés
- **Point de vigilance** Situer la cohorte et la règle comparée avant d’interpréter le chiffre.
- **Transition** Revenir à la question du jury après l’explication.
- **Question possible** Que peut-on reproduire depuis un clone sans les artefacts ?

