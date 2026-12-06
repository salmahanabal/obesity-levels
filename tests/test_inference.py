import io

import numpy as np
import pandas as pd
import pytest

from obesity.data import ORDRE_CLASSES, RACINE, charger_config, produire_clean
from obesity.inference import (
    Champions,
    ErreurJeu,
    charger_jeu_prepare,
    entrees_modeles,
    lire_televersement,
    metriques_vue_ensemble,
    personne_vers_jeu,
    plus_grands_ecarts,
    predire,
    restreindre_aux_collectees,
)
from obesity.preprocessing import COLONNES_REFERENCE, produire_preprocesse

CONFIG = charger_config()


class ClasseEspion:
    """Faux modèle de classe : enregistre les colonnes qu'on lui donne."""

    classes_ = np.array(sorted(ORDRE_CLASSES))

    def __init__(self):
        self.vu = []

    def predict_proba(self, x):
        self.vu.append(x.copy())
        proba = np.full((len(x), 7), 0.05)
        proba[:, 0] = 0.7
        return proba


class PoidsEspion:
    def __init__(self):
        self.vu = []

    def predict(self, x):
        self.vu.append(x.copy())
        return np.full(len(x), 80.0)


def _champions():
    infos = {"coupure_surpoids_apprise": 26.9}
    return Champions(infos, ClasseEspion(), PoidsEspion())


@pytest.fixture(scope="module")
def prets():
    try:
        produire_clean(CONFIG, hors_ligne=(RACINE / CONFIG["raw_csv"]).exists())
    except Exception:
        pytest.skip("données indisponibles (ni UCI ni CSV local)")
    produire_preprocesse(CONFIG)


@pytest.mark.parametrize(("nom", "n"), [("test", 627), ("train", 1460), ("tout", 2087)])
def test_jeux_prepares(prets, nom, n):
    jeu = charger_jeu_prepare(nom, CONFIG)
    assert len(jeu) == n
    assert {"Weight_original", "NObeyesdad", "is_synthetic_proxy"} <= set(jeu.columns)
    assert set(COLONNES_REFERENCE[:1]) <= set(jeu.columns)


def test_weight_original_jamais_donne_aux_modeles(prets):
    jeu = charger_jeu_prepare("test", CONFIG)
    champions = _champions()
    res = predire(jeu, champions)
    for x in champions.modele_classe.vu + champions.modele_poids.vu:
        assert not any(c == "Weight" or c.startswith("Weight_") for c in x.columns)
        assert "NObeyesdad" not in x.columns
    assert "Height" not in champions.modele_classe.vu[0].columns  # R1
    assert "Height" in champions.modele_poids.vu[0].columns  # R2
    # Le poids original sert seulement à l'écart
    assert np.allclose(res["ecart_kg"], res["poids_predit"] - jeu["Weight_original"])


def test_garde_fou_refuse_une_colonne_weight():
    jeu = personne_vers_jeu(
        {
            "Gender": "Male", "Age": 30, "Height": 1.8, "family_history_with_overweight": "yes",
            "FAVC": "no", "FCVC": 2, "NCP": 3, "CAEC": "no", "SMOKE": "no", "CH2O": 2,
            "SCC": "no", "FAF": 1, "TUE": 1, "CALC": "no", "MTRANS": "Walking",
        }
    )  # fmt: skip
    entrees_modeles(jeu)  # ne lève rien : Weight_original n'est pas une entrée
    assert "Weight_original" in jeu.columns


def test_restriction_aux_collectees(prets):
    jeu = restreindre_aux_collectees(charger_jeu_prepare("test", CONFIG))
    assert (jeu["is_synthetic_proxy"] == False).all()  # noqa: E712
    assert 0 < len(jeu) < 627


def test_vue_ensemble_globale_et_par_type(prets):
    res = predire(charger_jeu_prepare("test", CONFIG), _champions())
    vue = metriques_vue_ensemble(res)
    assert set(vue) == {"global", "synthetique", "collecte"}
    assert vue["synthetique"]["n"] + vue["collecte"]["n"] == vue["global"]["n"]
    assert {"rmse", "mae", "r2", "pct_5kg", "pct_10kg"} <= set(vue["global"]["poids"])
    pires = plus_grands_ecarts(res)
    assert pires["ecart_absolu_kg"].is_monotonic_decreasing


def _csv_valide(**changements) -> str:
    ligne = {
        "Gender": "Male", "Age": 30, "Height": 1.8, "family_history_with_overweight": "yes",
        "FAVC": "no", "FCVC": 2, "NCP": 3, "CAEC": "no", "SMOKE": "no", "CH2O": 2, "SCC": "no",
        "FAF": 1, "TUE": 1, "CALC": "no", "MTRANS": "Walking",
    }  # fmt: skip
    ligne.update(changements)
    return pd.DataFrame([ligne]).to_csv(index=False)


def test_televersement_valide_sans_poids():
    jeu = lire_televersement(io.StringIO(_csv_valide()))
    assert len(jeu) == 1
    assert np.isnan(jeu["Weight_original"]).all()  # Weight facultatif


def test_televersement_fichier_vide():
    with pytest.raises(ErreurJeu, match="vide"):
        lire_televersement(io.StringIO(""))
    with pytest.raises(ErreurJeu, match="aucune ligne"):
        lire_televersement(io.StringIO(",".join(["Gender", "Age"]) + "\n"))


def test_televersement_colonne_manquante():
    texte = _csv_valide().replace("Age", "Agee")
    with pytest.raises(ErreurJeu, match="Colonnes manquantes : Age"):
        lire_televersement(io.StringIO(texte))


def test_televersement_weight_non_numerique():
    df = pd.read_csv(io.StringIO(_csv_valide()))
    df["Weight"] = ["beaucoup"]
    with pytest.raises(ErreurJeu, match="Weight doit être numérique"):
        lire_televersement(io.StringIO(df.to_csv(index=False)))


def test_televersement_valeur_categorielle_inconnue():
    with pytest.raises(ErreurJeu, match="Valeurs inconnues dans MTRANS"):
        lire_televersement(io.StringIO(_csv_valide(MTRANS="Fusee")))


def test_televersement_taille_en_metres():
    with pytest.raises(ErreurJeu, match="mètres"):
        lire_televersement(io.StringIO(_csv_valide(Height=180)))
