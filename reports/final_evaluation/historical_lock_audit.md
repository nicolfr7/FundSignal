# Audit du verrou de l’évaluation finale

Le fichier local `artifacts/final_evaluation/evaluation_lock.json` indique une création le **1er décembre 2026 à 10:31:04.210375 UTC** (11:31:04 à Paris). Il provient de la phase `prepare` de l’évaluation du test temporel 2024. Cette phase calcule les scores sans lire les résultats individuels du test et fixe leurs empreintes avec celles des entrées. Le verrou cite `ebba5b5312bfb4fd0914701db753343d8ddf592f` comme commit de référence. Les scripts de l’évaluation et le notebook 10 apparaissent dans le commit ultérieur `a90959a109768927aad345a8dfffe600ab8314f7` du même jour. Le manifeste des décisions a son propre commit, `bf515f1`. Le verrou consigne `decisions_documented_before_test: false`.

## Empreintes des sources

La colonne v1.0.0 donne les SHA-256 des fichiers effectivement extraits dans un clone Windows du tag, au commit `2bf9433d31760aed8ff025e15ddb40f004fdeb50`. La comparaison a aussi porté sur les blobs Git normalisés en LF. L’empreinte actuelle est calculée sur les octets du fichier de travail à l’emplacement indiqué.

| Fichier actuel | SHA-256 attendu par le verrou | SHA-256 du clone v1.0.0 | SHA-256 du fichier de travail |
|---|---|---|---|
| [`research/data_preparation/build_ml_dataset.py`](../../research/data_preparation/build_ml_dataset.py) | `44041f000e309af0cc19175ec40d82743572aa1d5b8a4c90cca5dacd389d4b31` | `44041f000e309af0cc19175ec40d82743572aa1d5b8a4c90cca5dacd389d4b31` | `664a6526e1d06476a24c433d7ee82cd1402dbbefb31428f393bf2bf52c17f17e` |
| [`research/calibration/calibration_methods.py`](../../research/calibration/calibration_methods.py) | `0c34b5e99783e8cfca4b2eb87f0e5ad62f8d7114fb13cd08b1fcae4eafcc70bd` | `e748e3eed2a240027c50ef5242ba46103655c4157ce6554ecbddabf19b08d486` | `0c34b5e99783e8cfca4b2eb87f0e5ad62f8d7114fb13cd08b1fcae4eafcc70bd` |
| [`research/explainability/explainability_methods.py`](../../research/explainability/explainability_methods.py) | `4fb0b8e6e5c2bc62789b38fac28aee40b8481fe31505ab82735fb65f238b8812` | `078e2c54daab0f59fbe6b19087764a148b28a7a4a88adaf1839d7ae2ca1dc335` | `7a5475725281b9963d910d9ccdbba570c03abfd3aba1941c085aeed7bba844d1` |
| [`research/evaluation/final_evaluation.py`](../../research/evaluation/final_evaluation.py) | `aa8ba4d19448769dad2712a44ce6f95fed4e839f263441dccb49736659318d11` | `74916c5904ce017b6ee552e4b41e277728ecadcd43b31ecd16cc09d2d1b78662` | `db2ce9784bdd63d4b29fea9866bde1f41013eaf503c1da94ca1283cb687e1191` |
| [`research/evaluation/final_evaluation_figures.py`](../../research/evaluation/final_evaluation_figures.py) | `64ffdb4467a7e36e813c997630c58f39a7c874828b877ec81da43abbcb462d57` | `b68e99de3a3bc9935409afd9d029bfbd916d99597c803a84dcbb5be7ff3e338c` | `0eec40e16e1536735881b094908dbb69e03fc639edb9e17d7ea650baa75d6f32` |
| [`research/evaluation/final_evaluation_methods.py`](../../research/evaluation/final_evaluation_methods.py) | `b1b796a3ac9f64cc2e26f18c135a2d48867282bbfbd3ff2af693613d7584a9f4` | `528177aef01cb29377e165a6c55d0363adc04f68d22305727fbf9f7cbb58e3b4` | `4307f18993000c25cc5b3f406715e926e041dd162d3bc08e99a9b339877eecbc` |
| [`research/evaluation/final_evaluation_report.py`](../../research/evaluation/final_evaluation_report.py) | `de9c3e7042057c91f138cb76180edf7a717f23748ef33ebbd13b85fabc3a1b22` | `460c6229bdf3340ee7d17aff0acb3e3a94a123a1bd18d89f4256805742b53160` | `fbad397994c8377ea9f3a612d1f14e7019afce5acd731f994ea20b2057c85ce5` |
| [`research/evaluation/model_evaluation.py`](../../research/evaluation/model_evaluation.py) | `4ccfe486b5a4920ea00bdd9448617c07a7ad94552a3f44031cb3e737187495f7` | `1e3832273a21577df4f35b833c84d7f3529515d860014c3117853e42ca9e6b7f` | `4ccfe486b5a4920ea00bdd9448617c07a7ad94552a3f44031cb3e737187495f7` |
| [`research/calibration/threshold_methods.py`](../../research/calibration/threshold_methods.py) | `6337b5b2a9967207d35a9f7963b94cfa55d0bc55cafa1df3ea01d8981df8cb02` | `f41b26f97ac04d4645ad42d29f64fc7b21a55b1a1e882642fb17b83f63237df6` | `34a1288d2b030345b4441d8b1a2bf4caa2f90c984cb2bd1c01c598d6b6c804c9` |


## Conclusions sur les différences

- **Huit écarts sont antérieurs à la réorganisation.** Dans le clone Windows de v1.0.0, seul `build_ml_dataset.py` correspond au verrou. Les huit autres fichiers divergent également sous la forme LF stockée par Git.
- **Trois sources exactes ont été authentifiées.** `build_ml_dataset.py` a été retrouvé dans le clone v1.0.0. La version déplacée ajuste uniquement le chemin par défaut de `sec_form_d/`. Pour `calibration_methods.py` et `model_evaluation.py`, les fichiers déplacés conservent les octets exacts attendus. Leur texte est identique à v1.0.0 après normalisation des fins de ligne. L’écart du clone v1.0.0 pour ces deux fichiers est donc dû aux fins de ligne.
- **Six sources exactes restent introuvables dans les copies auditées.** Il s’agit de `explainability_methods.py`, `final_evaluation.py`, `final_evaluation_figures.py`, `final_evaluation_methods.py`, `final_evaluation_report.py` et `threshold_methods.py`. Faute d’originaux authentifiés, les divergences historiques de ces six scripts restent indéterminées. La comparaison entre v1.0.0 et la branche actuelle montre des changements d’imports pour cinq de ces scripts. Dans `final_evaluation.py`, elle montre aussi l’adaptation des chemins suivis par le verrou. Les calculs scientifiques sont conservés dans cette comparaison.
- La recherche a couvert les branches, tags et objets Git disponibles localement, y compris les objets non référencés, les copies temporaires connues, les répertoires de projet et de sauvegarde accessibles, les historiques locaux d’éditeur et les archives de projet repérées. Les variantes LF, CRLF et avec BOM ont été comparées aux empreintes. L’audit a aussi testé les fins de ligne mixtes plausibles sur les octets issus de v1.0.0.

## Quatre vérifications distinctes

| Vérification | Résultat |
|---|---|
| Performances des modèles figés | `python quick_start.py --evaluate` recalcule et retrouve les métriques archivées des deux modèles sur 7 006 dépôts de test. |
| Intégrité des artefacts | Les 19 empreintes du manifeste scientifique sont conformes. Séparément, les 25 entrées hors scripts du verrou privé et le fichier de scores individuels sont conformes. |
| Intégrité des scripts historiques | Trois des neuf sources attendues ont été authentifiées. Six restent à retrouver. |
| Reproduction intégrale du protocole | Le notebook 10 et la commande `python -m research.evaluation.final_evaluation evaluate` s’arrêtent sur le contrôle des sources avec les fichiers disponibles. |

Un instantané original complet permettrait de relancer la phase `evaluate` dans une copie isolée disposant du verrou, des scores, des artefacts privés et des versions logicielles d’origine. Il faudrait vérifier les neuf empreintes de sources avant le rejeu, conserver le verrou existant et comparer les sorties aux résultats archivés. Les deux modèles publiés et les seuils resteraient inchangés.
