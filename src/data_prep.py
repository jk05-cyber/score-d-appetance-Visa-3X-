import numpy as np
import pandas as pd
from config import DATA_RAW


def load_data(path=DATA_RAW):
    return pd.read_csv(path)


def standardize_binary(val):
    if pd.isna(val):
        return 0
    val_str = str(val).strip().lower()
    if val_str in {'1', 'o', 'oui', 'true', 'y', 'yes'}:
        return 1
    return 0


def prepare_data(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df['date_naissance'] = pd.to_datetime(df['date_naissance'], errors='coerce')
    df['date_entree_relation'] = pd.to_datetime(df['date_entree_relation'], errors='coerce')
    today = pd.Timestamp.today().normalize()

    df['age'] = ((today - df['date_naissance']).dt.days / 365.25).clip(lower=18, upper=85)
    df['anciennete_relation_mois'] = ((today - df['date_entree_relation']).dt.days / 30.44).clip(lower=0)

    numeric_cols = [
        'solde', 'encours_moyen_comptable_credit', 'encours_moyen_comptable_debit',
        'nb_transactions_mois', 'top_tiers_actifs', 'top_tiers_inactifs', 'top_cav',
        'top_epargne', 'top_assurance', 'top_packages', 'top_chab', 'top_credit_conso',
        'top_facilite_caisse', 'top_visa_3fois', 'client_actif',
        'montant_moyen_transaction', 'montant_max_transaction', 'ratio_ecommerce',
        'jours_depuis_derniere_transaction', 'revenu_estime_mensuel'
    ]
    for col in numeric_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors='coerce').fillna(0)

    df['has_salary_domiciliation'] = df['domiciliation_salaire'].apply(standardize_binary)
    df['is_male'] = (df['code_sexe'].astype(str).str.upper() == 'M').astype(int)
    df['is_female'] = (df['code_sexe'].astype(str).str.upper() == 'F').astype(int)

    df['encours_credit'] = df['encours_moyen_comptable_credit'].fillna(0)
    df['encours_debit'] = df['encours_moyen_comptable_debit'].fillna(0)
    df['encours_total'] = df['encours_credit'] + df['encours_debit']
    df['ratio_debit_credit'] = np.where(df['encours_credit'] == 0, 0, df['encours_debit'] / np.maximum(df['encours_credit'], 1))

    product_map = {
        'has_cav': 'top_cav',
        'has_epargne': 'top_epargne',
        'has_assurance': 'top_assurance',
        'has_package': 'top_packages',
        'has_credit_habitat': 'top_chab',
        'has_credit_conso': 'top_credit_conso',
        'has_facilite_caisse': 'top_facilite_caisse',
    }
    for new_col, src_col in product_map.items():
        df[new_col] = (df[src_col].fillna(0) > 0).astype(int)

    df['client_actif_flag'] = np.where(
        (df.get('client_actif', 0).fillna(0) == 1) |
        (df['nb_transactions_mois'] > 2) |
        (df['jours_depuis_derniere_transaction'] <= 45), 1, 0
    )

    df['nb_produits'] = df[list(product_map.keys())].sum(axis=1)
    df['score_activite_simple'] = (
        0.45 * df['nb_transactions_mois'].clip(lower=0)
        + 0.20 * df['top_tiers_actifs'].clip(lower=0)
        - 0.10 * df['top_tiers_inactifs'].clip(lower=0)
        + 1.5 * df['client_actif_flag']
        + 0.02 * df['montant_moyen_transaction'].clip(lower=0)
        - 0.03 * df['jours_depuis_derniere_transaction'].clip(lower=0)
    )
    df['ratio_ecommerce'] = df['ratio_ecommerce'].clip(lower=0, upper=1)
    df['ratio_solde_revenu'] = df['solde'] / np.maximum(df['revenu_estime_mensuel'].replace(0, np.nan), 1)
    df['ratio_solde_revenu'] = df['ratio_solde_revenu'].replace([np.inf, -np.inf], 0).fillna(0)

    df['target_visa3x'] = (df['top_visa_3fois'].fillna(0) > 0).astype(int)
    return df
