# Soutenance finale · SEC Form D

La présentation contient 15 diapositives principales et 13 annexes techniques. Le texte oral principal est minuté à 15 min 40 s, avec une version condensée d’environ 10 minutes. Ces durées sont indicatives. La démonstration dure environ 90 à 120 secondes, à ajouter si elle fait partie de l’oral. Le LAB4 local indique un oral en anglais. Le présent support suit la consigne spécifique de soutenance en français.

| Support | Utilisation |
|---|---|
| [Présentation PowerPoint](Presentation_Finale.pptx) | Version 16:9 modifiable, avec notes orales. Les textes, tableaux et frises sont des objets PowerPoint. Les graphiques scientifiques sont insérés comme images. |
| [Version PDF](Presentation_Finale.pdf) | Projection et consultation en lecture seule. |
| [Texte oral](texte_oral.md) | Trame principale, version condensée et prises de parole pour les annexes. |
| [Questions du jury](questions_jury.md) | 50 réponses sur les données, le protocole, les modèles et les limites. |
| [Fiche de révision](fiche_revision.md) | Notions techniques, définitions, exemples et formulations utilisables à l’oral. |
| [Démonstration](demonstration.md) | Rejeu d’un cas de validation sans identifiant et tableau de secours vérifié. |

**À compléter** · Les noms de l’équipe sont à renseigner sur la couverture dès confirmation. Nédra Mellouli est la personne indiquée dans le LAB4 local.

## Reproduire les fichiers

Depuis la racine du dépôt sous Windows, utiliser Microsoft PowerPoint installé, PowerShell et l’environnement Python du projet. Les graphiques relisent les tableaux existants. Pour les courbes ROC et précision-rappel, prévoir le CSV source SEC et les scores locaux figés avec leur verrou. Aucun nouvel entraînement, aucune optimisation des seuils et aucune écriture dans les artefacts de modélisation.

```powershell
python -X utf8 reports/presentation/figures_soutenance.py
powershell -NoProfile -File reports/presentation/generer_presentation.ps1
python -X utf8 reports/presentation/rejouer_demo.py
```

Le script PowerShell utilise les titres, chiffres et textes de `contenu_slides.json`, puis importe les textes à prononcer dans les notes. Pour un rendu d’essai, utiliser `-Destination artifacts/presentation_build`. Les fichiers précompilés sont lisibles sans les données SEC ni les artefacts privés.

Les sources principales sont le [rapport académique](../final_report/Final_Report.pdf), les [tableaux du test temporel](../final_evaluation/tables), le [manifeste](../../configs/frozen_decisions.json) et les [notebooks](../../notebooks). Les graphiques d’exploration et SHAP reprennent les données des graphiques publiés, avec des axes et libellés en français.

