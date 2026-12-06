from obesity.presentation import message_egalite, nom_modele, tableau_portees

BLOC = {
    "n": 10,
    "poids": {"mae": 5.0, "rmse": 6.5, "r2": 0.8, "pct_5kg": 0.5, "pct_10kg": 0.9},
    "classe": {"accuracy": 0.8, "accuracy_pm1": 0.9, "f1_macro": 0.7},
    "coherence": 0.6,
}


def test_message_egalite():
    assert message_egalite({"egalite_avec": []}) is None
    texte = message_egalite({"egalite_avec": ["stacking_top3", "lightgbm"]})
    assert texte == "Égalité avec Empilement des 3 meilleurs modèles, LightGBM"


def test_nom_modele_inconnu_reste_lisible():
    assert nom_modele("modele_inconnu") == "modele_inconnu"


def test_tableau_portees_trois_colonnes():
    tab = tableau_portees({"global": BLOC, "synthetique": BLOC, "collecte": BLOC})
    assert list(tab.columns) == ["Toutes les lignes", "Synthétiques (proxy)", "Collectées (proxy)"]
    assert tab.loc["Poids : RMSE (kg)", "Toutes les lignes"] == "6.50"
    assert tab.loc["Poids : estimations à ±5 kg", "Collectées (proxy)"] == "50.0 %"


def test_tableau_portees_metriques_absentes():
    tab = tableau_portees({"global": {"n": 1, "coherence": 1.0}})
    assert tab.loc["Poids : RMSE (kg)", "Toutes les lignes"] == "—"
