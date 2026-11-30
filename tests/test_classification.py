import mlflow
import numpy as np
import pandas as pd
import pytest
from sklearn.tree import DecisionTreeClassifier

from obesity.classification import (
    NOM_FUITE,
    ajuster_candidat,
    candidats_classe,
    construire_ensembles,
    exactitude_a_un_pres,
    metriques_classe,
)
from obesity.data import ORDRE_CLASSES, RACINE, charger_config, produire_clean
from obesity.preprocessing import colonnes_entree
from obesity.split import calculer_split
from obesity.tracking import runs_existants, verifier_base_propre

CONFIG = charger_config()


def test_candidats_individuels():
    assert set(candidats_classe(42)) == {
        "arbre_decision",
        "knn",
        "svm",
        "foret_aleatoire",
        "gradient_boosting",
        "hist_gradient_boosting",
        "lightgbm",
        "mlp",
    }
    assert NOM_FUITE not in candidats_classe(42)  # le contraste n'est jamais un candidat


def test_exactitude_a_un_pres():
    vrai = ["Normal_Weight", "Normal_Weight", "Obesity_Type_III"]
    pred = ["Overweight_Level_I", "Obesity_Type_I", "Obesity_Type_II"]
    # écarts de 1, 3 et 1 classes -> 2 sur 3
    assert exactitude_a_un_pres(vrai, pred) == pytest.approx(2 / 3)


def test_metriques_predictions_parfaites():
    y = pd.Series(ORDRE_CLASSES * 3)
    proba = pd.DataFrame(np.eye(7)[[ORDRE_CLASSES.index(c) for c in y]], columns=ORDRE_CLASSES)
    m = metriques_classe(y, y, proba)
    assert m == {"accuracy": 1.0, "accuracy_pm1": 1.0, "f1_macro": 1.0, "auc_ovr": 1.0}


def test_auc_absente_si_une_classe_manque():
    y = pd.Series(ORDRE_CLASSES[:-1] * 2)
    proba = pd.DataFrame(np.full((len(y), 7), 1 / 7), columns=ORDRE_CLASSES)
    assert np.isnan(metriques_classe(y, y, proba)["auc_ovr"])


@pytest.fixture(scope="module")
def clean():
    try:
        return produire_clean(CONFIG, hors_ligne=(RACINE / CONFIG["raw_csv"]).exists())
    except Exception:
        pytest.skip("données indisponibles (ni UCI ni CSV local)")


def test_modele_de_classe_ne_voit_ni_weight_ni_height(clean):
    split = calculer_split(clean, CONFIG)
    train = clean.iloc[split["train"][:400]]
    cols = colonnes_entree("classe")
    estimateur, grille = candidats_classe(42)["arbre_decision"]
    recherche = ajuster_candidat(
        "arbre_decision",
        estimateur,
        {"modele__max_depth": [3]},
        train[cols],
        train["NObeyesdad"],
        "classe",
        CONFIG,
    )
    vues = recherche.best_estimator_.named_steps["prep"].feature_names_in_
    assert "Weight" not in vues
    assert "Height" not in vues
    # Seul le run de contraste reçoit Weight et Height
    assert {"Weight", "Height"} <= set(colonnes_entree("fuite"))


def test_base_mlflow_refuse_les_doublons(tmp_path):
    config = {**CONFIG, "mlflow": {**CONFIG["mlflow"]}}
    config["mlflow"]["tracking_uri"] = f"sqlite:///{(tmp_path / 'm.db').as_posix()}"
    assert runs_existants("classe", config) == []
    id_exp = mlflow.get_experiment_by_name(config["mlflow"]["experiment"]).experiment_id
    with mlflow.start_run(experiment_id=id_exp):
        mlflow.set_tag("task", "classe")
    with pytest.raises(RuntimeError, match="reinitialiser"):
        verifier_base_propre("classe", False, config)
    verifier_base_propre("classe", True, config)  # nettoie les runs existants
    assert runs_existants("classe", config) == []


def test_ensembles_construits_sur_les_membres_donnes():
    membres = {"a": DecisionTreeClassifier(), "b": DecisionTreeClassifier()}
    ensembles = construire_ensembles(membres, CONFIG)
    assert set(ensembles) == {"vote_top3", "stacking_top3"}
    assert [n for n, _ in ensembles["vote_top3"].estimators] == ["a", "b"]
