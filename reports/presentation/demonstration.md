# Démonstration hors ligne · 90 à 120 secondes

## Depuis un clone GitHub

Lancer `python -X utf8 reports/presentation/rejouer_demo.py` après installation des dépendances. Le cas portable est un autre dépôt de validation sélectionné avec la graine 42. Il présente deux financements antérieurs, un score L1 de **0,553648** et une classe **positive** au même seuil figé **0,3027580380439758**. Le script calcule les contributions SHAP avec le booster fourni et vérifie que la marge reconstruite correspond au score. La commande portable n’affiche ni identifiant ni date.

## Cas original, avec les artefacts privés

La démonstration rejoue le premier cas déjà expliqué de la validation 2020–2021. Il s’agit d’un dépôt réel présenté sans identifiant, date exacte, nom ni montant. Le cas a été choisi pour montrer le mécanisme de prédiction. Il ne sert pas à estimer la performance.

Depuis la racine du projet, avec l’environnement Python du projet et les artefacts locaux vérifiés :

```powershell
python -X utf8 reports/presentation/rejouer_demo.py --archived
```

| Temps indicatif | Action | À dire |
|---|---|---|
| 0–20 s | Introduire un dépôt de validation avec zéro financement antérieur observé. | « Pour ce dépôt, nous n’avons aucune opération antérieure observable. Le délai depuis la dernière opération est donc inapplicable. » |
| 20–40 s | Lancer le script et montrer les 246 colonnes en float32. | « Le pipeline déjà ajusté transforme une ligne. Le script compare le résultat à la représentation sauvegardée. » |
| 40–65 s | Montrer le score et le seuil exact utilisé dans le script. | « L1 donne environ 0,373381. Au seuil F1 de 0,302758, le dossier est classé positif. » |
| 65–100 s | Lire la marge de référence et deux contributions archivées. | « Le type d’entité contribue +0,31766 à la marge. Le montant historiquement déclaré contribue −0,17299. Les contributions s’additionnent en log-odds et la sigmoïde ramène la marge au score. » |
| 100–120 s | Conclure sur le geste financier. | « Je placerais ce dossier dans la file de revue selon le budget et les autres scores. La prédiction est un signal de tri. » |

## Résultat de secours vérifié

| Élément | Valeur |
|---|---:|
| Financements antérieurs observés | 0 |
| Délai historique | Inapplicable |
| Représentation du pipeline | 246 colonnes, float32 |
| Score L1 | 0,373381 |
| Seuil F1 L1 affiché | 0,302758 |
| Classe prédite | 1 |
| Marge SHAP de référence | −1,04750 |
| Type d’entité | +0,31766 |
| Montant historiquement déclaré | −0,17299 |
| Marge reconstruite, tous groupes | −0,51774 |

Si le modèle ou le cache local est indisponible, montrer ce tableau. Expliquer qu’il s’agit d’un rejeu documenté d’un cas de développement. Le script ne calcule aucun nouveau SHAP, n’ajuste aucun modèle et n’ouvre pas les labels individuels du test. La transformation et la prédiction sont comparées aux valeurs archivées. La sélection du cas ne doit pas servir à mesurer une fréquence de succès.

**Prérequis locaux** · Le CSV source SEC, les artefacts d’entraînement et de validation, les deux manifestes et le modèle figé de L1, puis les fichiers privés `l1_selected_private_cases.joblib` et `l1_selected_aligned_arrays.npz` sous `artifacts/explainability/`. Les fichiers individuels restent hors Git et hors du diaporama.
