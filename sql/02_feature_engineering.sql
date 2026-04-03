SELECT
    id_sab,
    DATE_PART('year', AGE(CURRENT_DATE, date_naissance)) AS age,
    (
        DATE_PART('year', AGE(CURRENT_DATE, date_entree_relation)) * 12
        + DATE_PART('month', AGE(CURRENT_DATE, date_entree_relation))
    ) AS anciennete_relation_mois,
    marche_segment,
    libelle_court_segment,
    segment,
    COALESCE(solde, 0) AS solde,
    COALESCE(encours_moyen_comptable_credit, 0) AS encours_credit,
    COALESCE(encours_moyen_comptable_debit, 0) AS encours_debit,
    COALESCE(encours_moyen_comptable_credit, 0) + COALESCE(encours_moyen_comptable_debit, 0) AS encours_total,
    CASE
        WHEN COALESCE(encours_moyen_comptable_credit, 0) = 0 THEN NULL
        ELSE COALESCE(encours_moyen_comptable_debit, 0) / NULLIF(encours_moyen_comptable_credit, 0)
    END AS ratio_debit_credit,
    CASE WHEN domiciliation_salaire IN ('O', 'Oui', '1', 1) THEN 1 ELSE 0 END AS has_salary_domiciliation,
    CASE WHEN code_sexe = 'M' THEN 1 ELSE 0 END AS is_male,
    CASE WHEN code_sexe = 'F' THEN 1 ELSE 0 END AS is_female,
    CASE WHEN COALESCE(top_cav, 0) > 0 THEN 1 ELSE 0 END AS has_cav,
    CASE WHEN COALESCE(top_epargne, 0) > 0 THEN 1 ELSE 0 END AS has_epargne,
    CASE WHEN COALESCE(top_assurance, 0) > 0 THEN 1 ELSE 0 END AS has_assurance,
    CASE WHEN COALESCE(top_packages, 0) > 0 THEN 1 ELSE 0 END AS has_package,
    CASE WHEN COALESCE(top_chab, 0) > 0 THEN 1 ELSE 0 END AS has_credit_habitat,
    CASE WHEN COALESCE(top_credit_conso, 0) > 0 THEN 1 ELSE 0 END AS has_credit_conso,
    CASE WHEN COALESCE(top_facilite_caisse, 0) > 0 THEN 1 ELSE 0 END AS has_facilite_caisse,
    COALESCE(nb_transactions_mois, 0) AS nb_transactions_mois,
    COALESCE(top_tiers_actifs, 0) AS top_tiers_actifs,
    COALESCE(top_tiers_inactifs, 0) AS top_tiers_inactifs,
    CASE
        WHEN COALESCE(client_actif, 0) = 1 OR COALESCE(nb_transactions_mois, 0) > 0 THEN 1
        ELSE 0
    END AS client_actif_flag,
    (
        CASE WHEN COALESCE(top_cav, 0) > 0 THEN 1 ELSE 0 END +
        CASE WHEN COALESCE(top_epargne, 0) > 0 THEN 1 ELSE 0 END +
        CASE WHEN COALESCE(top_assurance, 0) > 0 THEN 1 ELSE 0 END +
        CASE WHEN COALESCE(top_packages, 0) > 0 THEN 1 ELSE 0 END +
        CASE WHEN COALESCE(top_chab, 0) > 0 THEN 1 ELSE 0 END +
        CASE WHEN COALESCE(top_credit_conso, 0) > 0 THEN 1 ELSE 0 END +
        CASE WHEN COALESCE(top_facilite_caisse, 0) > 0 THEN 1 ELSE 0 END
    ) AS nb_produits,
    CASE WHEN COALESCE(top_visa_3fois, 0) > 0 THEN 1 ELSE 0 END AS target_visa3x
FROM bmci_clients_source;
