# Liste de contrôle de l’évaluation finale

- Vérifier les deux manifestes figés, l’empreinte SHA‑256 du jeu de données source, les bundles de modèles et toutes les entrées référencées par une empreinte.
- Conserver L1 Standard comme modèle principal et Top‑20 Standard comme modèle compact.
- Utiliser leurs pipelines sauvegardés, leurs hyperparamètres figés et les probabilités d’origine.
- Appliquer les seuils F1 exacts du manifeste et conserver les comparaisons au seuil de 0,5 et aux seuils orientés rappel.
- Préserver la cohorte de dépôts de 2024 et les règles de maturité des labels. Ouvrir la réserve uniquement pendant l’évaluation finale autorisée.
- Évaluer sur la même cohorte les références XGBoost Full, régression logistique Full Standard et Dummy Prior.
- Présenter l’AP, la ROC-AUC, le score de Brier, la perte logarithmique, la calibration et les effectifs de confusion. Comparer les modèles sur les mêmes dépôts.
- Garder localement les prédictions individuelles. Publier des statistiques agrégées et distinguer le dépôt réglementaire d’une levée de fonds économique.
- Maintenir les variables, la calibration et les seuils figés après consultation des résultats finaux.

Cette traduction accompagne l’[original d’audit](final_evaluation_checklist.md), dont l’empreinte est inscrite dans le verrou de l’évaluation finale.
