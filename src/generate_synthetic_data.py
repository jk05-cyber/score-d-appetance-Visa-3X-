from pathlib import Path
import numpy as np
import pandas as pd
from config import DATA_RAW, RANDOM_STATE

rng = np.random.default_rng(RANDOM_STATE)

N = 6000
id_sab = np.arange(100000, 100000 + N)
ages = np.clip(rng.normal(39, 10, N).round(), 21, 75)
now = pd.Timestamp('2026-04-02')
date_naissance = now - pd.to_timedelta((ages * 365.25).round().astype(int), unit='D')
anciennete_mois = np.clip(rng.gamma(4, 18, N).round(), 1, 360)
date_entree_relation = now - pd.to_timedelta((anciennete_mois * 30.44).round().astype(int), unit='D')

marche_segment = rng.choice(['GP', 'PRO', 'PREMIUM'], size=N, p=[0.55, 0.15, 0.30])
libelle_court_segment = rng.choice(['Grand Public', 'Fort Potentiel', 'DEV', 'Patrimonial'], size=N, p=[0.45, 0.20, 0.20, 0.15])
segment = rng.choice(['mass market', 'mass affluent'], size=N, p=[0.68, 0.32])
code_sexe = rng.choice(['M', 'F'], size=N, p=[0.56, 0.44])

revenu = np.exp(rng.normal(np.log(8500), 0.55, N)).clip(2500, 50000)
domiciliation_salaire = (rng.random(N) < (0.42 + 0.20 * (revenu > 10000))).astype(int)

top_cav = np.ones(N, dtype=int)
top_epargne = (rng.random(N) < (0.30 + 0.25 * (revenu > 12000))).astype(int)
top_assurance = (rng.random(N) < (0.22 + 0.18 * (revenu > 15000))).astype(int)
top_packages = (rng.random(N) < (0.35 + 0.20 * domiciliation_salaire)).astype(int)
top_chab = (rng.random(N) < (0.10 + 0.18 * (ages > 30) + 0.10 * (revenu > 12000))).astype(int)
top_credit_conso = (rng.random(N) < (0.14 + 0.18 * (revenu > 7000))).astype(int)
top_facilite_caisse = (rng.random(N) < (0.16 + 0.18 * domiciliation_salaire + 0.08 * top_packages)).astype(int)

base_tx = 3 + 4 * domiciliation_salaire + 2 * top_packages + 3 * top_credit_conso + 3 * top_facilite_caisse + 2 * top_chab
nb_transactions_mois = rng.poisson(np.clip(base_tx, 1, 35)).clip(0, 45)
ratio_ecommerce = np.clip(rng.beta(2 + top_packages + top_credit_conso, 4), 0, 1)
montant_moyen_transaction = np.clip(rng.normal(220 + revenu * 0.015 + 70 * top_credit_conso, 90, N), 40, 4000)
montant_max_transaction = montant_moyen_transaction * rng.uniform(2.0, 5.0, N)
jours_depuis_derniere_transaction = np.clip(rng.exponential(35, N) - 8 * domiciliation_salaire - 5 * top_packages, 0, 365)

top_tiers_actifs = np.clip(rng.poisson(2 + nb_transactions_mois / 6), 0, 25)
top_tiers_inactifs = np.clip(rng.poisson(2.5 - np.minimum(nb_transactions_mois, 10) / 10), 0, 12)
client_actif = ((nb_transactions_mois >= 4) | (jours_depuis_derniere_transaction <= 45)).astype(int)

encours_moyen_comptable_credit = np.clip(revenu * rng.uniform(0.6, 1.5, N) + 2500 * domiciliation_salaire + 3000 * top_chab, 0, 90000)
encours_moyen_comptable_debit = np.clip(revenu * rng.uniform(0.25, 1.0, N) + 1200 * top_credit_conso + 800 * top_facilite_caisse, 0, 70000)
solde = np.clip(encours_moyen_comptable_credit - encours_moyen_comptable_debit + rng.normal(3000, 2500, N), -12000, 120000)

# Latent appetence score designed to be learnable but not perfectly deterministic
score = (
    -6.2
    + 0.75 * domiciliation_salaire
    + 0.65 * top_facilite_caisse
    + 0.55 * top_credit_conso
    + 0.45 * top_chab
    + 0.40 * top_packages
    + 0.08 * top_assurance
    + 0.065 * np.minimum(nb_transactions_mois, 30)
    + 0.0022 * np.minimum(montant_moyen_transaction, 1500)
    + 0.0010 * np.minimum(montant_max_transaction, 5000)
    + 1.4 * ratio_ecommerce
    - 0.018 * np.minimum(jours_depuis_derniere_transaction, 180)
    + 0.04 * np.minimum(top_tiers_actifs, 15)
    - 0.05 * np.minimum(top_tiers_inactifs, 10)
    + 0.000035 * np.minimum(np.clip(solde, 0, None), 40000)
    + 0.000020 * np.minimum(encours_moyen_comptable_credit, 60000)
    + 0.18 * (segment == 'mass affluent').astype(int)
    + 0.12 * (libelle_court_segment == 'Fort Potentiel').astype(int)
    + rng.normal(0, 0.30, N)
)
proba = 1 / (1 + np.exp(-score))
top_visa_3fois = (rng.random(N) < proba).astype(int)

df = pd.DataFrame({
    'id_sab': id_sab,
    'date_naissance': date_naissance.strftime('%Y-%m-%d'),
    'date_entree_relation': date_entree_relation.strftime('%Y-%m-%d'),
    'marche_segment': marche_segment,
    'solde': solde.round(2),
    'libelle_court_segment': libelle_court_segment,
    'segment': segment,
    'encours_moyen_comptable_credit': encours_moyen_comptable_credit.round(2),
    'encours_moyen_comptable_debit': encours_moyen_comptable_debit.round(2),
    'domiciliation_salaire': np.where(domiciliation_salaire == 1, 'Oui', 'Non'),
    'code_sexe': code_sexe,
    'top_cav': top_cav,
    'top_epargne': top_epargne,
    'top_assurance': top_assurance,
    'top_packages': top_packages,
    'top_chab': top_chab,
    'top_credit_conso': top_credit_conso,
    'top_facilite_caisse': top_facilite_caisse,
    'top_visa_3fois': top_visa_3fois,
    'nb_transactions_mois': nb_transactions_mois,
    'top_tiers_actifs': top_tiers_actifs,
    'top_tiers_inactifs': top_tiers_inactifs,
    'client_actif': client_actif,
    'montant_moyen_transaction': montant_moyen_transaction.round(2),
    'montant_max_transaction': montant_max_transaction.round(2),
    'ratio_ecommerce': ratio_ecommerce.round(4),
    'jours_depuis_derniere_transaction': jours_depuis_derniere_transaction.round(0),
    'revenu_estime_mensuel': revenu.round(2),
})

Path(DATA_RAW).parent.mkdir(parents=True, exist_ok=True)
df.to_csv(DATA_RAW, index=False)
print(f'[OK] synthetic data generated: {DATA_RAW}')
print(df['top_visa_3fois'].mean())
