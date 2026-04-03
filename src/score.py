import json
import joblib
import pandas as pd

from config import DATA_PROCESSED, MODELS_DIR, OUTPUTS_DIR, ID_COL
from data_prep import load_data, prepare_data
from features import FEATURES_NUM, FEATURES_CAT


def apply_business_bonus(df: pd.DataFrame, proba_col: str = 'score_modele') -> pd.DataFrame:
    df = df.copy()
    df['bonus_metier'] = (
        0.03 * df['has_salary_domiciliation']
        + 0.025 * df['has_credit_habitat']
        + 0.02 * df['has_credit_conso']
        + 0.02 * df['has_facilite_caisse']
    )
    df['score_final'] = (df[proba_col] + df['bonus_metier']).clip(0, 1)
    df['segment_appetence'] = pd.cut(
        df['score_final'], bins=[-0.01, 0.30, 0.65, 1.0], labels=['Faible', 'Moyenne', 'Forte']
    )
    return df


def build_client_exports(df: pd.DataFrame, threshold: float) -> tuple[pd.DataFrame, pd.DataFrame]:
    scored = df.copy()
    scored['prediction_modele'] = (scored['score_modele'] >= threshold).astype(int)
    scored['prediction_appetence'] = (scored['score_final'] >= threshold).astype(int)
    scored['libelle_prediction'] = scored['prediction_appetence'].map({
        1: 'Appetence positive',
        0: 'Appetence negative',
    })
    scored['segment_appetence'] = scored['segment_appetence'].astype(str)
    scored['seuil_decision'] = threshold
    scored['rang_appetence'] = scored['score_final'].rank(method='first', ascending=False).astype(int)

    export_cols = [
        ID_COL,
        'score_modele',
        'bonus_metier',
        'score_final',
        'seuil_decision',
        'prediction_modele',
        'prediction_appetence',
        'libelle_prediction',
        'segment_appetence',
        'rang_appetence',
        'marche_segment',
        'libelle_court_segment',
        'segment',
        'code_sexe',
        'age',
        'anciennete_relation_mois',
        'has_salary_domiciliation',
        'has_credit_habitat',
        'has_credit_conso',
        'has_facilite_caisse',
        'nb_transactions_mois',
        'montant_moyen_transaction',
        'ratio_ecommerce',
        'jours_depuis_derniere_transaction',
        'revenu_estime_mensuel',
        'nb_produits',
        'score_activite_simple',
    ]
    client_export = scored[export_cols].sort_values(
        ['prediction_appetence', 'score_final', 'score_modele'],
        ascending=[False, False, False],
    )

    client_export = client_export.rename(columns={
        ID_COL: 'client_id',
        'score_modele': 'probabilite_modele',
        'bonus_metier': 'bonus_metier_applique',
        'score_final': 'probabilite_finale',
        'seuil_decision': 'seuil_prediction',
    })

    targeted_clients = client_export[client_export['prediction_appetence'] == 1].copy()
    return client_export, targeted_clients


def main():
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    DATA_PROCESSED.mkdir(parents=True, exist_ok=True)

    model = joblib.load(MODELS_DIR / 'visa3x_model.pkl')
    with open(MODELS_DIR / 'model_metrics.json', 'r', encoding='utf-8') as f:
        metrics = json.load(f)
    threshold = float(metrics['selected_threshold'])

    df = prepare_data(load_data())
    X = df[FEATURES_NUM + FEATURES_CAT]
    df['score_modele'] = model.predict_proba(X)[:, 1]
    df = apply_business_bonus(df)
    client_export, targeted_clients = build_client_exports(df, threshold)

    client_export.to_csv(DATA_PROCESSED / 'scored_clients.csv', index=False)
    client_export.to_csv(OUTPUTS_DIR / 'clients_appetence_predictions.csv', index=False)
    targeted_clients.to_csv(OUTPUTS_DIR / 'clients_cibles_visa3x.csv', index=False)

    summary = df['segment_appetence'].value_counts(dropna=False).rename_axis('segment_appetence').reset_index(name='nb_clients')
    summary.to_csv(OUTPUTS_DIR / 'segmentation_summary.csv', index=False)
    with open(OUTPUTS_DIR / 'scoring_export_report.txt', 'w', encoding='utf-8') as f:
        f.write('Scoring BMCI Visa 3x\n')
        f.write(f'Seuil de prediction: {threshold:.4f}\n')
        f.write(f'Nombre total de clients scores: {len(client_export)}\n')
        f.write(f'Nombre de clients cibles: {len(targeted_clients)}\n')
        f.write('\nRepartition par segment d appetence:\n')
        f.write(summary.to_string(index=False))

    print('[OK] Scoring completed')
    print(summary)


if __name__ == '__main__':
    main()
