"""Classification du niveau d'obésité (cible NObeyesdad).

Le modèle de classe n'utilise ni Weight ni Height (R1). Le champion est choisi plus tard sur la
validation croisée du train (R7) ; le test ne sert qu'à rapporter les métriques.
"""

from __future__ import annotations

import argparse
from datetime import datetime

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
from mlflow.models import infer_signature
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

from obesity.data import ORDRE_CLASSES, RACINE, charger_config
from obesity.preprocessing import colonnes_entree, construire_preprocesseur
from obesity.split import charger_split
from obesity.tracking import (
    ouvrir_experience,
    tags_communs,
    verifier_base_propre,
)

TACHE = "classe"
NOM_FUITE = "random_forest_fuite_reference"


def candidats_classe(graine: int) -> dict[str, tuple[object, dict]]:
    """Les six candidats et leur grille (paramètres préfixés par « modele__ »)."""
    return {
        "arbre_decision": (
            DecisionTreeClassifier(random_state=graine),
            {"modele__max_depth": [5, 10, None], "modele__min_samples_leaf": [1, 5]},
        ),
        "knn": (
            KNeighborsClassifier(),
            {"modele__n_neighbors": [3, 5, 9], "modele__weights": ["uniform", "distance"]},
        ),
        "svm": (
            SVC(probability=True, random_state=graine),
            {"modele__C": [1, 10, 100], "modele__gamma": ["scale", 0.01]},
        ),
        "foret_aleatoire": (
            RandomForestClassifier(random_state=graine, n_jobs=1),
            {"modele__n_estimators": [200, 400], "modele__max_depth": [None, 15]},
        ),
        "gradient_boosting": (
            GradientBoostingClassifier(random_state=graine),
            {"modele__n_estimators": [100, 200], "modele__learning_rate": [0.05, 0.1]},
        ),
        "mlp": (
            MLPClassifier(max_iter=1500, random_state=graine),
            {"modele__hidden_layer_sizes": [(64,), (64, 32)], "modele__alpha": [1e-4, 1e-2]},
        ),
    }


def exactitude_a_un_pres(y_vrai, y_pred) -> float:
    """Part des prédictions à au plus UNE classe de la vraie (les classes sont ordonnées)."""
    rang = {c: i for i, c in enumerate(ORDRE_CLASSES)}
    ecarts = np.abs(np.array([rang[c] for c in y_vrai]) - np.array([rang[c] for c in y_pred]))
    return float((ecarts <= 1).mean())


def metriques_classe(y_vrai, y_pred, proba: pd.DataFrame | None = None) -> dict[str, float]:
    """accuracy, accuracy à ±1 classe, F1 macro, AUC OvR (proba colonnes = classes)."""
    resultat = {
        "accuracy": float(accuracy_score(y_vrai, y_pred)),
        "accuracy_pm1": exactitude_a_un_pres(y_vrai, y_pred),
        "f1_macro": float(f1_score(y_vrai, y_pred, average="macro", labels=ORDRE_CLASSES)),
    }
    auc = np.nan
    # L'AUC OvR exige toutes les classes présentes et des labels triés alphabétiquement.
    if proba is not None and set(y_vrai) == set(ORDRE_CLASSES):
        alphabetique = sorted(ORDRE_CLASSES)
        auc = float(
            roc_auc_score(y_vrai, proba[alphabetique], multi_class="ovr", labels=alphabetique)
        )
    resultat["auc_ovr"] = auc
    return resultat


def rappel_par_classe(y_vrai, y_pred) -> dict[str, float]:
    valeurs = recall_score(y_vrai, y_pred, labels=ORDRE_CLASSES, average=None, zero_division=0)
    return {f"rappel_{c}": float(v) for c, v in zip(ORDRE_CLASSES, valeurs, strict=True)}


def evaluer_test(modele, x_test, y_test, synthetique: pd.Series) -> dict[str, float]:
    """Métriques globales ET séparées synthétique / collecté (R8). Reporting seulement."""
    pred = modele.predict(x_test)
    proba = pd.DataFrame(modele.predict_proba(x_test), columns=modele.classes_, index=x_test.index)
    sorties = {}
    for portee, masque in {
        "global": np.ones(len(x_test), dtype=bool),
        "synthetique": synthetique.to_numpy(),
        "collecte": ~synthetique.to_numpy(),
    }.items():
        m = metriques_classe(y_test[masque], pred[masque], proba[masque])
        sorties.update({f"test_{portee}_{k}": v for k, v in m.items()})
    sorties.update({f"test_global_{k}": v for k, v in rappel_par_classe(y_test, pred).items()})
    return sorties


def ajuster_candidat(nom, estimateur, grille, x_train, y_train, tache, config) -> GridSearchCV:
    """Pipeline (préprocesseur + modèle) ajusté par GridSearchCV, F1 macro, 5 plis stratifiés."""
    pipeline = Pipeline([("prep", construire_preprocesseur(tache, config)), ("modele", estimateur)])
    cv = StratifiedKFold(config["cv_folds"], shuffle=True, random_state=config["seed"])
    recherche = GridSearchCV(pipeline, grille, scoring="f1_macro", cv=cv, n_jobs=-1, refit=True)
    return recherche.fit(x_train, y_train)


def _figure_confusion(y_vrai, y_pred, titre: str):
    mat = confusion_matrix(y_vrai, y_pred, labels=ORDRE_CLASSES, normalize="true")
    fig, ax = plt.subplots(figsize=(7, 6))
    im = ax.imshow(mat, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(7), ORDRE_CLASSES, rotation=60, ha="right")
    ax.set_yticks(range(7), ORDRE_CLASSES)
    ax.set_xlabel("Classe prédite")
    ax.set_ylabel("Vraie classe")
    ax.set_title(titre)
    for i in range(7):
        for j in range(7):
            ax.text(j, i, f"{mat[i, j]:.2f}", ha="center", va="center", fontsize=7)
    fig.colorbar(im, ax=ax)
    fig.tight_layout()
    return fig


def entrainer_classification(config: dict | None = None, reinitialiser: bool = False):
    config = config or charger_config()
    verifier_base_propre(TACHE, reinitialiser, config)
    id_exp = ouvrir_experience(config)

    clean = pd.read_csv(RACINE / config["paths"]["clean"])
    split = charger_split(config)
    cible = config["target_class"]
    train, test = clean.iloc[split["train"]], clean.iloc[split["test"]]
    y_train, y_test = train[cible], test[cible]
    synth_test = test["is_synthetic_proxy"].astype(bool)

    candidats = {
        nom: (est, grille, "classe", False)
        for nom, (est, grille) in candidats_classe(config["seed"]).items()
    }
    # Run de contraste : Weight + Height donnés au modèle (fuite). Jamais retenu.
    candidats[NOM_FUITE] = (
        RandomForestClassifier(n_estimators=300, random_state=config["seed"], n_jobs=1),
        {"modele__n_estimators": [300]},
        "fuite",
        True,
    )

    dossier_modeles = RACINE / "models" / TACHE
    dossier_modeles.mkdir(parents=True, exist_ok=True)
    lignes = []
    for nom, (estimateur, grille, tache_entree, fuite) in candidats.items():
        cols = colonnes_entree(tache_entree)
        recherche = ajuster_candidat(
            nom, estimateur, grille, train[cols], y_train, tache_entree, config
        )
        meilleur = recherche.best_estimator_
        i = recherche.best_index_
        cv_f1 = float(recherche.cv_results_["mean_test_score"][i])
        cv_std = float(recherche.cv_results_["std_test_score"][i])
        metriques = evaluer_test(meilleur, test[cols], y_test, synth_test)
        pred = meilleur.predict(test[cols])
        ligne = {
            "modele": nom,
            "leakage_reference": fuite,
            "cv_f1_macro": cv_f1,
            "cv_f1_std": cv_std,
            "meilleurs_parametres": str(recherche.best_params_),
            "date_entrainement": datetime.now().isoformat(timespec="seconds"),
            **metriques,
        }
        lignes.append(ligne)
        joblib.dump(meilleur, dossier_modeles / f"{nom}.joblib")

        with mlflow.start_run(experiment_id=id_exp, run_name=nom):
            mlflow.set_tags(tags_communs(TACHE, nom, fuite, config))
            mlflow.log_params({k: str(v) for k, v in recherche.best_params_.items()})
            mlflow.log_param("n_train", len(train))
            mlflow.log_metrics(
                {k: v for k, v in ligne.items() if isinstance(v, float) and not np.isnan(v)}
            )
            fig = _figure_confusion(y_test, pred, f"{nom} : matrice de confusion (test)")
            mlflow.log_figure(fig, "matrice_confusion.png")
            plt.close(fig)
            mlflow.sklearn.log_model(
                meilleur,
                name="model",
                serialization_format="cloudpickle",
                signature=infer_signature(test[cols].head(20), pred[:20]),
            )
        print(
            f"{nom:32s} CV F1={cv_f1:.4f} (±{cv_std:.4f})  "
            f"test F1={metriques['test_global_f1_macro']:.4f}"
        )

    resultats = pd.DataFrame(lignes)
    sortie = RACINE / "reports" / "resultats_classification.csv"
    sortie.parent.mkdir(parents=True, exist_ok=True)
    resultats.to_csv(sortie, index=False)
    return resultats


if __name__ == "__main__":
    parseur = argparse.ArgumentParser(description="Entraîne les modèles de classification.")
    parseur.add_argument(
        "--reinitialiser",
        action="store_true",
        help="supprime les runs MLflow existants de la tâche avant de réentraîner",
    )
    entrainer_classification(reinitialiser=parseur.parse_args().reinitialiser)
