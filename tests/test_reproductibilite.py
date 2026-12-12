"""Même graine, mêmes chiffres : la sélection est reproductible et ne regarde pas le test."""

import pytest

from obesity.classification import ajuster_candidat, candidats_classe
from obesity.data import RACINE, charger_config, produire_clean
from obesity.evaluation import choisir_champion_classe
from obesity.preprocessing import colonnes_entree
from obesity.split import calculer_split

CONFIG = charger_config()


@pytest.fixture(scope="module")
def train():
    try:
        clean = produire_clean(CONFIG, hors_ligne=(RACINE / CONFIG["raw_csv"]).exists())
    except Exception:
        pytest.skip("données indisponibles (ni UCI ni CSV local)")
    return clean.iloc[calculer_split(clean, CONFIG)["train"][:500]]


def test_deux_entrainements_donnent_les_memes_chiffres(train):
    cols = colonnes_entree("classe")
    estimateur, _ = candidats_classe(CONFIG["seed"])["foret_aleatoire"]
    grille = {"modele__n_estimators": [20, 40]}
    a = ajuster_candidat(
        "rf", estimateur, grille, train[cols], train["NObeyesdad"], "classe", CONFIG
    )
    b = ajuster_candidat(
        "rf", estimateur, grille, train[cols], train["NObeyesdad"], "classe", CONFIG
    )
    assert a.best_score_ == b.best_score_
    assert a.best_params_ == b.best_params_
    assert list(a.cv_results_["mean_test_score"]) == list(b.cv_results_["mean_test_score"])


def test_le_champion_enregistre_ne_depend_que_de_la_validation_croisee():
    import pandas as pd

    resultats = pd.read_csv(RACINE / "reports" / "resultats_classification.csv")
    attendu = choisir_champion_classe(resultats, CONFIG["tie_threshold"])["modele"]
    eligibles = resultats[
        ~resultats["leakage_reference"].astype(bool) & ~resultats["ensemble"].astype(bool)
    ]
    assert attendu == eligibles.sort_values("cv_f1_macro", ascending=False).iloc[0]["modele"]
