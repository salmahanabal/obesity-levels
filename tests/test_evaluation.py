import numpy as np
import pandas as pd

from obesity.data import ORDRE_CLASSES
from obesity.evaluation import (
    apprendre_coupure_surpoids,
    choisir_champion_classe,
    choisir_champion_poids,
    classe_depuis_imc,
    tableau_coherence,
)


def _resultats_classe():
    return pd.DataFrame(
        {
            "modele": ["a", "b", "c", "fuite"],
            "cv_f1_macro": [0.800, 0.797, 0.750, 0.950],
            "test_global_f1_macro": [0.10, 0.99, 0.50, 0.99],
            "leakage_reference": [False, False, False, True],
            "date_entrainement": ["2026-01-01T00:00:00"] * 4,
            "ensemble": [False] * 4,
        }
    )


def test_champion_classe_exclut_le_contraste_et_signale_l_egalite():
    champion = choisir_champion_classe(_resultats_classe(), seuil=0.005)
    assert champion["modele"] == "a"  # la fuite (0,95) n'est jamais retenue
    assert champion["egalite_avec"] == ["b"]  # à 0,003 de F1 ; « c » est trop loin


def test_un_ensemble_n_est_jamais_champion_mais_reste_signale_a_egalite():
    resultats = pd.DataFrame(
        {
            "modele": ["vote", "simple", "autre"],
            "cv_f1_macro": [0.804, 0.800, 0.700],
            "test_global_f1_macro": [0.5, 0.5, 0.5],
            "leakage_reference": [False, False, False],
            "date_entrainement": ["2026-01-01T00:00:00"] * 3,
            "ensemble": [True, False, False],
        }
    )
    champion = choisir_champion_classe(resultats, seuil=0.005)
    assert champion["modele"] == "simple"
    assert champion["ensemble"] is False
    assert champion["egalite_avec"] == ["vote"]


def test_champion_classe_choisi_sans_regarder_le_test():
    resultats = _resultats_classe()
    resultats["test_global_f1_macro"] = resultats["test_global_f1_macro"][::-1].to_numpy()
    assert choisir_champion_classe(resultats, 0.005)["modele"] == "a"


def test_champion_poids_plus_petit_rmse_de_validation_croisee():
    resultats = pd.DataFrame(
        {
            "modele": ["x", "y"],
            "cv_rmse": [9.0, 7.0],
            "test_global_rmse": [1.0, 20.0],  # le test ne doit pas peser
            "date_entrainement": ["2026-01-01T00:00:00"] * 2,
        }
    )
    assert choisir_champion_poids(resultats)["modele"] == "y"


def test_classe_depuis_imc_seuils():
    imc = [17.0, 22.0, 26.0, 28.0, 32.0, 37.0, 45.0]
    assert classe_depuis_imc(imc, 27.0).tolist() == ORDRE_CLASSES


def test_coupure_surpoids_apprise_sur_les_donnees_fournies():
    imc = pd.Series([25.5, 26.0, 26.5, 27.5, 28.0, 29.0])
    classes = pd.Series(["Overweight_Level_I"] * 3 + ["Overweight_Level_II"] * 3)
    coupure = apprendre_coupure_surpoids(imc, classes)
    assert 26.5 < coupure <= 27.5


def test_tableau_coherence_parfait():
    y = np.array(ORDRE_CLASSES * 2)
    synthetique = pd.Series([True, False] * 7)
    tab = tableau_coherence(y, y, y, y, synthetique)
    assert tab["part_coherence"].tolist() == [1.0, 1.0, 1.0]
    assert tab["n"].tolist() == [14, 7, 7]
    assert set(tab["portee"]) == {"global", "synthetique", "collecte"}
    assert tab["accuracy_directe"].eq(1.0).all()
