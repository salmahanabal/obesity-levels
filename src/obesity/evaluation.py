"""Évaluation : champions, tableaux comparatifs, cohérence IMC et synthétique / collecté.

Règle de choix du champion (écrite, aucune sélection à la main, jamais sur le test) :
- classification : plus grand F1 macro de validation croisée du train, run de contraste ET
  ensembles exclus (voir ci-dessous) ;
- poids : plus petit RMSE de validation croisée du train.
Si d'autres modèles sont à moins de `tie_threshold` (0,005) de F1 du champion, on le signale
comme ÉGALITÉ.

Pourquoi les ensembles ne sont pas éligibles (décision prise APRÈS avoir vu que `vote_top3`
arrivait en tête, avec 0,004 d'avance : ce n'est donc pas une règle pré-enregistrée) : leurs
membres sont choisis sur les mêmes plis de validation croisée que ceux qui les notent, donc
leur score est biaisé à la hausse ; à égalité statistique, on préfère le modèle simple. Les
ensembles restent entraînés, comparés et visibles dans les tableaux.
"""

from __future__ import annotations

import json

import joblib
import mlflow
import numpy as np
import pandas as pd
from mlflow.tracking import MlflowClient

from obesity.classification import metriques_classe
from obesity.data import ORDRE_CLASSES, RACINE, charger_config
from obesity.preprocessing import colonnes_entree
from obesity.split import charger_split
from obesity.tracking import ouvrir_experience

PORTEES = ("global", "synthetique", "collecte")


# --------------------------------------------------------------------------- champions
def choisir_champion_classe(resultats: pd.DataFrame, seuil: float) -> dict:
    """Meilleur F1 macro de validation croisée, hors contraste et ensembles ; signale les égalités.

    Les ensembles ne sont pas éligibles, mais ils comptent dans `egalite_avec` s'ils sont à
    moins du seuil du champion : on dit ainsi qu'ils sont à égalité sans les retenir.
    """
    sans_fuite = resultats[~resultats["leakage_reference"].astype(bool)]
    est_ensemble = sans_fuite.get("ensemble", pd.Series(False, index=sans_fuite.index))
    eligibles = sans_fuite[~est_ensemble.astype(bool)]
    meilleur = eligibles.sort_values("cv_f1_macro", ascending=False).iloc[0]
    proches = sans_fuite[
        (sans_fuite["modele"] != meilleur["modele"])
        & (meilleur["cv_f1_macro"] - sans_fuite["cv_f1_macro"] <= seuil)
    ]
    return {
        "modele": meilleur["modele"],
        "cv_f1_macro": float(meilleur["cv_f1_macro"]),
        "test_f1_macro": float(meilleur["test_global_f1_macro"]),
        "date_entrainement": meilleur["date_entrainement"],
        "egalite_avec": proches.sort_values("cv_f1_macro", ascending=False)["modele"].tolist(),
        "ensemble": bool(meilleur.get("ensemble", False)),
    }


def choisir_champion_poids(resultats: pd.DataFrame) -> dict:
    """Plus petit RMSE de validation croisée."""
    meilleur = resultats.sort_values("cv_rmse").iloc[0]
    return {
        "modele": meilleur["modele"],
        "cv_rmse": float(meilleur["cv_rmse"]),
        "test_rmse": float(meilleur["test_global_rmse"]),
        "date_entrainement": meilleur["date_entrainement"],
    }


# -------------------------------------------------------------------------- cohérence
def apprendre_coupure_surpoids(imc_train: pd.Series, classes_train: pd.Series) -> float:
    """Coupure IMC entre Overweight_Level_I et II, apprise sur le TRAIN uniquement.

    Les autres seuils sont ceux de l'OMS (18,5 ; 25 ; 30 ; 35 ; 40). L'OMS ne scinde pas le
    surpoids en deux niveaux : on choisit la coupure (entre 25 et 30) qui sépare au mieux les
    deux niveaux observés dans les données d'entraînement.
    """
    masque = classes_train.isin(["Overweight_Level_I", "Overweight_Level_II"])
    imc, haut = imc_train[masque].to_numpy(), (classes_train[masque] == "Overweight_Level_II")
    candidats = np.arange(25.0, 30.01, 0.05)
    precisions = [((imc >= c) == haut.to_numpy()).mean() for c in candidats]
    return float(candidats[int(np.argmax(precisions))])


def classe_depuis_imc(imc, coupure_surpoids: float) -> np.ndarray:
    """Convertit un IMC en classe (seuils OMS + coupure apprise entre les deux surpoids)."""
    seuils = [18.5, 25.0, coupure_surpoids, 30.0, 35.0, 40.0]
    indices = np.digitize(np.asarray(imc, dtype=float), seuils)
    return np.array(ORDRE_CLASSES)[indices]


def tableau_coherence(
    y_vrai, pred_directe, pred_depuis_imc, depuis_imc_vrai, synthetique: pd.Series
) -> pd.DataFrame:
    """Cohérence et exactitude des trois voies, globalement et par type de ligne (R8)."""
    y_vrai = np.asarray(y_vrai)
    lignes = []
    for portee, masque in {
        "global": np.ones(len(y_vrai), dtype=bool),
        "synthetique": synthetique.to_numpy(),
        "collecte": ~synthetique.to_numpy(),
    }.items():
        direct = metriques_classe(y_vrai[masque], pred_directe[masque])
        via_imc = metriques_classe(y_vrai[masque], pred_depuis_imc[masque])
        plafond = metriques_classe(y_vrai[masque], depuis_imc_vrai[masque])
        lignes.append(
            {
                "portee": portee,
                "n": int(masque.sum()),
                "part_coherence": float((pred_depuis_imc[masque] == pred_directe[masque]).mean()),
                "accuracy_directe": direct["accuracy"],
                "accuracy_via_imc_predit": via_imc["accuracy"],
                "accuracy_via_imc_vrai": plafond["accuracy"],
                "accuracy_pm1_directe": direct["accuracy_pm1"],
                "accuracy_pm1_via_imc_predit": via_imc["accuracy_pm1"],
                "f1_macro_directe": direct["f1_macro"],
                "f1_macro_via_imc_predit": via_imc["f1_macro"],
                "f1_macro_via_imc_vrai": plafond["f1_macro"],
            }
        )
    return pd.DataFrame(lignes)


# ----------------------------------------------------------------------- registre MLflow
def enregistrer_champion(tache: str, nom_modele: str, config: dict) -> str:
    """Enregistre le champion dans le registre MLflow et lui donne l'alias « champion »."""
    id_exp = ouvrir_experience(config)
    client = MlflowClient()
    runs = client.search_runs(
        [id_exp],
        filter_string=f"tags.task = '{tache}' and tags.model_name = '{nom_modele}'",
    )
    if not runs:
        raise RuntimeError(f"Run MLflow introuvable pour {tache}/{nom_modele}")
    run = runs[0]
    if run.data.tags.get("leakage_reference") == "true":
        raise RuntimeError("Un run de contraste (fuite) ne peut jamais être champion.")
    nom_registre = f"obesity-levels-{tache}"
    versions = (
        client.search_model_versions(f"name='{nom_registre}'")
        if _existe(client, nom_registre)
        else []
    )
    version = next((v for v in versions if v.run_id == run.info.run_id), None)
    if version is None:
        version = mlflow.register_model(f"runs:/{run.info.run_id}/model", nom_registre)
    client.set_registered_model_alias(nom_registre, "champion", version.version)
    return f"{nom_registre} v{version.version}"


def _existe(client: MlflowClient, nom: str) -> bool:
    try:
        client.get_registered_model(nom)
        return True
    except mlflow.exceptions.MlflowException:
        return False


# ------------------------------------------------------------------------------ principal
def evaluer(config: dict | None = None) -> dict:
    config = config or charger_config()
    reports = RACINE / "reports"
    classif = pd.read_csv(reports / "resultats_classification.csv")
    poids = pd.read_csv(reports / "resultats_poids.csv")

    champ_classe = choisir_champion_classe(classif, config["tie_threshold"])
    champ_poids = choisir_champion_poids(poids)

    # Tableaux comparatifs triés par validation croisée (le test n'intervient pas dans le tri)
    classif.sort_values("cv_f1_macro", ascending=False).to_csv(
        reports / "tableau_classification.csv", index=False
    )
    poids.sort_values("cv_rmse").to_csv(reports / "tableau_poids.csv", index=False)

    # Cohérence sur le test : IMC issu du poids prédit -> classe
    clean = pd.read_csv(RACINE / config["paths"]["clean"])
    split = charger_split(config)
    train, test = clean.iloc[split["train"]], clean.iloc[split["test"]]
    dossier = RACINE / "models"
    m_classe = joblib.load(dossier / "classe" / f"{champ_classe['modele']}.joblib")
    m_poids = joblib.load(dossier / "poids" / f"{champ_poids['modele']}.joblib")

    pred_directe = m_classe.predict(test[colonnes_entree("classe")])
    poids_predit = m_poids.predict(test[colonnes_entree("poids")])
    imc_predit = poids_predit / test["Height"].to_numpy() ** 2
    imc_vrai = (test["Weight"] / test["Height"] ** 2).to_numpy()
    imc_train = train["Weight"] / train["Height"] ** 2
    coupure = apprendre_coupure_surpoids(imc_train, train[config["target_class"]])
    coherence = tableau_coherence(
        test[config["target_class"]],
        pred_directe,
        classe_depuis_imc(imc_predit, coupure),
        classe_depuis_imc(imc_vrai, coupure),
        test["is_synthetic_proxy"].astype(bool),
    )
    coherence.to_csv(reports / "coherence.csv", index=False)

    # Synthétique contre collecté : champions, côte à côte
    def _portee(df, prefixe):
        ligne = df[df["modele"] == prefixe].iloc[0]
        return {k: ligne[k] for k in ligne.index if k.startswith("test_")}

    pd.DataFrame(
        [
            {"tache": "classe", "modele": champ_classe["modele"]}
            | _portee(classif, champ_classe["modele"]),
            {"tache": "poids", "modele": champ_poids["modele"]}
            | _portee(poids, champ_poids["modele"]),
        ]
    ).to_csv(reports / "champions_synthetique_vs_collecte.csv", index=False)

    # Matrice de confusion et rappels du champion de classe
    confusion = pd.crosstab(
        pd.Categorical(test[config["target_class"]], ORDRE_CLASSES),
        pd.Categorical(pred_directe, ORDRE_CLASSES),
        rownames=["vraie_classe"],
        colnames=["classe_predite"],
        dropna=False,
    )
    confusion.to_csv(reports / "champion_classe_confusion.csv")

    # Registre MLflow (alias champion)
    versions = {
        "classe": enregistrer_champion("classe", champ_classe["modele"], config),
        "poids": enregistrer_champion("poids", champ_poids["modele"], config),
    }
    synthese = {
        "classe": champ_classe,
        "poids": champ_poids,
        "coupure_surpoids_apprise": coupure,
        "registre_mlflow": versions,
    }
    (reports / "champions.json").write_text(
        json.dumps(synthese, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return synthese


if __name__ == "__main__":
    resultat = evaluer()
    print(json.dumps(resultat, indent=2, ensure_ascii=False))
    print(pd.read_csv(RACINE / "reports" / "coherence.csv").round(3).T.to_string())
