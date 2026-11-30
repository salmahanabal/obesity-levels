import numpy as np
import pandas as pd
import pytest

from obesity.data import RACINE, charger_config, produire_clean
from obesity.preprocessing import colonnes_entree
from obesity.split import calculer_split
from obesity.weight import (
    LINEAIRES,
    ajuster_candidat,
    ajuster_ols,
    candidats_poids,
    evaluer_test,
    metriques_poids,
)

CONFIG = charger_config()


def test_sept_candidats():
    noms = set(candidats_poids(42))
    assert noms == {
        "regression_lineaire",
        "ridge",
        "lasso",
        "foret_aleatoire",
        "gradient_boosting",
        "svr",
        "mlp",
    }
    assert set(LINEAIRES) <= noms


def test_metriques_poids_valeurs_connues():
    vrai = [60.0, 70.0, 80.0, 100.0]
    pred = [62.0, 66.0, 95.0, 100.0]  # écarts : 2, 4, 15, 0
    m = metriques_poids(vrai, pred)
    assert m["mae"] == pytest.approx(5.25)
    assert m["rmse"] == pytest.approx(np.sqrt((4 + 16 + 225) / 4))
    assert m["pct_5kg"] == pytest.approx(0.75)
    assert m["pct_10kg"] == pytest.approx(0.75)


@pytest.fixture(scope="module")
def jeux():
    try:
        clean = produire_clean(CONFIG, hors_ligne=(RACINE / CONFIG["raw_csv"]).exists())
    except Exception:
        pytest.skip("données indisponibles (ni UCI ni CSV local)")
    split = calculer_split(clean, CONFIG)
    return clean.iloc[split["train"]], clean.iloc[split["test"]]


def test_modele_de_poids_voit_height_mais_jamais_weight(jeux):
    train, test = jeux
    cols = colonnes_entree("poids")
    estimateur, _ = candidats_poids(42)["ridge"]
    recherche = ajuster_candidat(
        estimateur, {"modele__alpha": [1]}, train[cols], train["Weight"], CONFIG
    )
    vues = recherche.best_estimator_.named_steps["prep"].feature_names_in_
    assert "Height" in vues
    assert "Weight" not in vues
    # Le poids d'origine n'est pas une colonne d'entrée de la matrice transformée
    sortie = recherche.best_estimator_.named_steps["prep"].transform(test[cols])
    assert not any("Weight" in c for c in sortie.columns)


def test_evaluation_separe_synthetique_et_collecte(jeux):
    train, test = jeux
    cols = colonnes_entree("poids")
    estimateur, _ = candidats_poids(42)["ridge"]
    modele = ajuster_candidat(
        estimateur, {"modele__alpha": [1]}, train[cols], train["Weight"], CONFIG
    )
    res = evaluer_test(modele, test[cols], test["Weight"], test["is_synthetic_proxy"].astype(bool))
    for portee in ("global", "synthetique", "collecte"):
        assert res[f"test_{portee}_rmse"] > 0
    assert isinstance(res, dict) and not pd.isna(res["test_global_r2"])


def test_ols_interpretation(jeux):
    train, test = jeux
    ols = ajuster_ols(train, test, CONFIG)
    assert "const" in ols["coefficients"].index
    assert "Height" in ols["coefficients"].index
    assert "Weight" not in ols["coefficients"].index
    assert (ols["vif"]["vif"] >= 1).all()
    assert 0 <= ols["resume"]["breusch_pagan_p"] <= 1
