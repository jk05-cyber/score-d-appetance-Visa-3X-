# BMCI Visa 3 Fois — Scoring d'appétence V2

Cette version vise une **précision élevée** sur la data synthétique fournie. Elle ne garantit pas la même performance sur la vraie data BMCI, mais la structure du projet est prête pour un vrai dataset.

## Contenu
- data synthétique déjà générée
- pipeline de préparation
- sélection de modèle entre Logistic Regression, Random Forest et XGBoost
- optimisation du seuil de décision pour viser `precision >= 0.85`
- scoring final avec bonus métier

## Variables supplémentaires incluses
- `montant_moyen_transaction`
- `montant_max_transaction`
- `ratio_ecommerce`
- `jours_depuis_derniere_transaction`
- `revenu_estime_mensuel`

## Exécution
```bash
pip install -r requirements.txt
python src/generate_synthetic_data.py
python src/train.py
python src/score.py
```

## Fichiers de sortie
- `models/model_metrics.json`
- `data/processed/train_dataset.csv`
- `data/processed/scored_clients.csv` : export complet des clients avec probabilitÃ©s et prÃ©dictions
- `outputs/clients_appetence_predictions.csv` : livrable mÃ©tier complet pour exploitation
- `outputs/clients_cibles_visa3x.csv` : clients prÃ©dits comme cibles prioritaires
- `outputs/segmentation_summary.csv`
- `outputs/scoring_report.txt`
- `outputs/scoring_export_report.txt`

## Remarque importante
Le score élevé est obtenu ici sur une **data synthétique conçue pour être apprenable**. Sur la vraie data, atteindre `precision = 0.85` dépendra de la qualité de la target, des variables comportementales réelles, du volume d'historique, et de l'absence de bruit métier.
