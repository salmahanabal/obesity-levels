"""Tests de l'interface Streamlit (exécution sans navigateur)."""

import pytest
from streamlit.testing.v1 import AppTest

from obesity.data import RACINE

APP = str(RACINE / "src" / "obesity" / "app.py")

pytestmark = pytest.mark.skipif(
    not (RACINE / "reports" / "champions.json").exists()
    or not (RACINE / "models" / "classe").exists()
    or not (RACINE / "data" / "processed" / "preprocessed_test.csv").exists(),
    reason="modèles non entraînés (voir le README : make data, make train, make evaluate)",
)


def _textes(at: AppTest) -> str:
    morceaux = [e.value for e in at.markdown] + [e.value for e in at.caption]
    morceaux += [e.value for e in at.warning] + [e.value for e in at.error]
    morceaux += [e.value for e in at.info]
    return "\n".join(map(str, morceaux))


@pytest.fixture(scope="module")
def app_par_defaut():
    at = AppTest.from_file(APP, default_timeout=180).run()
    return at


def test_l_interface_demarre_sans_erreur(app_par_defaut):
    assert not app_par_defaut.exception


def test_champions_charges_automatiquement(app_par_defaut):
    texte = _textes(app_par_defaut)
    assert "Meilleurs modèles chargés automatiquement" in [
        s.value for s in app_par_defaut.subheader
    ]
    assert "Score de validation croisée" in texte
    assert "Date d'entraînement" in texte


def test_jeu_de_test_par_defaut_sans_avertissement_train(app_par_defaut):
    assert app_par_defaut.sidebar.radio[0].value == "test"
    assert "le modèle a déjà vu ces données" not in _textes(app_par_defaut)
    assert "627 personnes analysées" in [s.value for s in app_par_defaut.subheader]


def test_poids_original_et_ecart_affiches(app_par_defaut):
    jeux = [list(d.value.columns) for d in app_par_defaut.dataframe]
    assert any(
        {"Poids original (kg)", "Écart prédit − original (kg)", "Poids prédit (kg)"} <= set(c)
        for c in jeux
    )


def test_avertissement_pour_le_jeu_d_entrainement():
    at = AppTest.from_file(APP, default_timeout=180).run()
    at.sidebar.radio[0].set_value("train").run()
    assert not at.exception
    assert "le modèle a déjà vu ces données" in _textes(at)


def test_restriction_aux_lignes_collectees():
    at = AppTest.from_file(APP, default_timeout=180).run()
    at.sidebar.checkbox[0].check().run()
    assert not at.exception
    sous_titres = [s.value for s in at.subheader]
    assert "627 personnes analysées" not in sous_titres


def test_saisie_manuelle():
    at = AppTest.from_file(APP, default_timeout=180).run()
    at.number_input[1].set_value(1.80)  # taille
    bouton = [b for b in at.button if b.label == "Prédire"][0]
    bouton.click().run()
    assert not at.exception
    etiquettes = [m.label for m in at.metric]
    assert {"Classe prédite", "Poids prédit", "IMC prédit"} <= set(etiquettes)
    assert "Écart (prédit − vrai poids)" not in etiquettes  # poids inconnu par défaut
    imc = [m.value for m in at.metric if m.label == "IMC prédit"][0]
    assert len(imc.split(".")[1]) == 1  # une décimale
