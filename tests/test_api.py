import numpy as np
import pytest
from fastapi.testclient import TestClient

from obesity.api import app, obtenir_champions
from obesity.data import ORDRE_CLASSES
from obesity.inference import Champions

PERSONNE = {
    "Gender": "Male", "Age": 30.0, "family_history_with_overweight": "yes", "FAVC": "no",
    "FCVC": 2, "NCP": 3, "CAEC": "Sometimes", "SMOKE": "no", "CH2O": 2, "SCC": "no",
    "FAF": 1, "TUE": 1, "CALC": "no", "MTRANS": "Walking",
}  # fmt: skip


class ClasseEspion:
    classes_ = np.array(sorted(ORDRE_CLASSES))

    def __init__(self):
        self.vu = []

    def predict_proba(self, x):
        self.vu.append(x.copy())
        proba = np.full((len(x), 7), 0.05)
        proba[:, 3] = 0.7
        return proba


class PoidsEspion:
    def __init__(self):
        self.vu = []

    def predict(self, x):
        self.vu.append(x.copy())
        return np.full(len(x), 81.0)


@pytest.fixture
def client():
    champions = Champions(
        {"classe": {"modele": "faux_classe"}, "poids": {"modele": "faux_poids"},
         "coupure_surpoids_apprise": 26.9},
        ClasseEspion(),
        PoidsEspion(),
    )  # fmt: skip
    app.dependency_overrides[obtenir_champions] = lambda: champions
    yield TestClient(app), champions
    app.dependency_overrides.clear()


def test_health(client):
    reponse = client[0].get("/health")
    assert reponse.status_code == 200
    assert reponse.json()["statut"] in {"ok", "degrade"}


def test_predict_class(client):
    c, champions = client
    reponse = c.post("/predict/class", json=PERSONNE)
    assert reponse.status_code == 200
    corps = reponse.json()
    assert corps["classe_predite"] == sorted(ORDRE_CLASSES)[3]
    assert corps["confiance"] == pytest.approx(0.7)
    assert set(corps["probabilites"]) == set(ORDRE_CLASSES)
    colonnes = champions.modele_classe.vu[0].columns
    assert "Height" not in colonnes and "Weight" not in colonnes  # R1


def test_predict_weight(client):
    c, champions = client
    reponse = c.post("/predict/weight", json={**PERSONNE, "Height": 1.8})
    assert reponse.status_code == 200
    corps = reponse.json()
    assert corps["poids_predit_kg"] == pytest.approx(81.0)
    assert corps["imc_predit"] == pytest.approx(81.0 / 1.8**2)
    colonnes = champions.modele_poids.vu[0].columns
    assert "Height" in colonnes and "Weight" not in colonnes  # R2


@pytest.mark.parametrize("route", ["/predict/class", "/predict/weight"])
def test_weight_est_refuse(client, route):
    reponse = client[0].post(route, json={**PERSONNE, "Height": 1.8, "Weight": 70.0})
    assert reponse.status_code == 422


def test_class_refuse_height(client):
    assert client[0].post("/predict/class", json={**PERSONNE, "Height": 1.8}).status_code == 422


def test_weight_exige_height(client):
    assert client[0].post("/predict/weight", json=PERSONNE).status_code == 422


@pytest.mark.parametrize(
    ("champ", "valeur"),
    [
        ("Gender", "Autre"),
        ("FCVC", 7),
        ("Age", "vingt"),
        ("FAF", 2.5),
        ("MTRANS", "Fusee"),
        ("SMOKE", True),
    ],
)
def test_valeurs_invalides_refusees(client, champ, valeur):
    assert client[0].post("/predict/class", json={**PERSONNE, champ: valeur}).status_code == 422


def test_champ_manquant(client):
    incomplet = {k: v for k, v in PERSONNE.items() if k != "Age"}
    assert client[0].post("/predict/class", json=incomplet).status_code == 422
