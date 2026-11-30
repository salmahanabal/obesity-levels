"""Estimation du poids (cible Weight).

Le modèle de poids utilise Height mais jamais Weight (R2, sa cible). Le poids original reste
dans la colonne de référence et ne sert qu'à comparer (R3). Le meilleur modèle est celui qui a
le plus petit RMSE de validation croisée sur le train (R7), jamais sur le test.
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
import statsmodels.api as sm
from mlflow.models import infer_signature
from sklearn.compose import TransformedTargetRegressor
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Lasso, LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import GridSearchCV, KFold
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR
from statsmodels.stats.diagnostic import het_breuschpagan
from statsmodels.stats.outliers_influence import variance_inflation_factor

from obesity.data import RACINE, charger_config
from obesity.preprocessing import colonnes_entree, construire_preprocesseur
from obesity.split import charger_split
from obesity.tracking import ouvrir_experience, tags_communs, verifier_base_propre

TACHE = "poids"
LINEAIRES = ["regression_lineaire", "ridge", "lasso"]


def _cible_standardisee(regresseur):
    """SVR et MLP : la cible est standardisée puis remise à l'échelle des kg."""
    return TransformedTargetRegressor(regressor=regresseur, transformer=StandardScaler())


def candidats_poids(graine: int) -> dict[str, tuple[object, dict]]:
    """Les sept candidats et leur grille (paramètres préfixés par « modele__ »)."""
    return {
        "regression_lineaire": (LinearRegression(), {}),
        "ridge": (Ridge(), {"modele__alpha": [0.1, 1, 10, 100]}),
        "lasso": (Lasso(max_iter=20000), {"modele__alpha": [0.001, 0.01, 0.1, 1]}),
        "foret_aleatoire": (
            RandomForestRegressor(random_state=graine, n_jobs=1),
            {"modele__n_estimators": [200, 400], "modele__max_depth": [None, 15]},
        ),
        "gradient_boosting": (
            GradientBoostingRegressor(random_state=graine),
            {
                "modele__n_estimators": [100, 300],
                "modele__learning_rate": [0.05, 0.1],
                "modele__max_depth": [2, 3],
            },
        ),
        "svr": (
            _cible_standardisee(SVR()),
            {
                "modele__regressor__C": [1, 10, 100],
                "modele__regressor__gamma": ["scale", 0.01],
            },
        ),
        "mlp": (
            _cible_standardisee(MLPRegressor(max_iter=2000, random_state=graine)),
            {
                "modele__regressor__hidden_layer_sizes": [(64,), (64, 32)],
                "modele__regressor__alpha": [1e-4, 1e-2],
            },
        ),
    }


def metriques_poids(y_vrai, y_pred) -> dict[str, float]:
    """RMSE, MAE, R², et part des estimations à ±5 kg et ±10 kg."""
    y_vrai, y_pred = np.asarray(y_vrai, dtype=float), np.asarray(y_pred, dtype=float)
    ecart = np.abs(y_pred - y_vrai)
    return {
        "rmse": float(root_mean_squared_error(y_vrai, y_pred)),
        "mae": float(mean_absolute_error(y_vrai, y_pred)),
        "r2": float(r2_score(y_vrai, y_pred)),
        "pct_5kg": float((ecart <= 5).mean()),
        "pct_10kg": float((ecart <= 10).mean()),
    }


def evaluer_test(modele, x_test, y_test, synthetique: pd.Series) -> dict[str, float]:
    """Métriques globales ET séparées synthétique / collecté (R8). Reporting seulement."""
    pred = modele.predict(x_test)
    y = np.asarray(y_test, dtype=float)
    sorties = {}
    for portee, masque in {
        "global": np.ones(len(y), dtype=bool),
        "synthetique": synthetique.to_numpy(),
        "collecte": ~synthetique.to_numpy(),
    }.items():
        m = metriques_poids(y[masque], pred[masque])
        sorties.update({f"test_{portee}_{k}": v for k, v in m.items()})
    return sorties


def ajuster_candidat(estimateur, grille, x_train, y_train, config) -> GridSearchCV:
    """Pipeline (préprocesseur + modèle) ajusté par GridSearchCV sur le RMSE, 5 plis."""
    pipeline = Pipeline(
        [("prep", construire_preprocesseur("poids", config)), ("modele", estimateur)]
    )
    cv = KFold(config["cv_folds"], shuffle=True, random_state=config["seed"])
    recherche = GridSearchCV(
        pipeline, grille, scoring="neg_root_mean_squared_error", cv=cv, n_jobs=-1, refit=True
    )
    return recherche.fit(x_train, y_train)


def ajuster_ols(train: pd.DataFrame, test: pd.DataFrame, config: dict) -> dict:
    """OLS statsmodels pour l'interprétation : coefficients, VIF, test d'hétéroscédasticité.

    Le préprocesseur est ajusté sur le train. On retire une modalité de référence par variable
    one-hot (Gender_Female, MTRANS_Automobile) pour éviter la colinéarité parfaite.
    """
    cols = colonnes_entree("poids")
    prep = construire_preprocesseur("poids", config).fit(train[cols])
    retire = ["Gender_Female", "MTRANS_Automobile"]
    x_train = prep.transform(train[cols]).drop(columns=retire)
    x_test = prep.transform(test[cols]).drop(columns=retire)
    x_train.index, x_test.index = train.index, test.index
    exog = sm.add_constant(x_train)
    ols = sm.OLS(train[config["target_weight"]], exog).fit()
    pred_test = ols.predict(sm.add_constant(x_test, has_constant="add"))
    bp_stat, bp_p, _, _ = het_breuschpagan(ols.resid, exog)

    coefficients = pd.DataFrame(
        {
            "coefficient": ols.params,
            "ecart_type": ols.bse,
            "p_valeur": ols.pvalues,
            "ic95_bas": ols.conf_int()[0],
            "ic95_haut": ols.conf_int()[1],
        }
    )
    vif = pd.Series(
        [variance_inflation_factor(exog.values, i) for i in range(exog.shape[1])],
        index=exog.columns,
        name="vif",
    ).drop("const")
    return {
        "coefficients": coefficients,
        "vif": vif.to_frame(),
        "resume": {
            "r2_train": float(ols.rsquared),
            "r2_ajuste_train": float(ols.rsquared_adj),
            "rmse_test": float(root_mean_squared_error(test[config["target_weight"]], pred_test)),
            "breusch_pagan_stat": float(bp_stat),
            "breusch_pagan_p": float(bp_p),
            "heteroscedasticite_a_5pct": bool(bp_p < 0.05),
        },
        "texte": ols.summary().as_text(),
    }


def _figure_nuage(y_vrai, y_pred, synthetique, titre: str):
    fig, ax = plt.subplots(figsize=(6, 6))
    synthetique = np.asarray(synthetique)
    ax.scatter(
        np.asarray(y_vrai)[~synthetique],
        y_pred[~synthetique],
        s=14,
        c="#C44E52",
        label="collectées",
    )
    ax.scatter(
        np.asarray(y_vrai)[synthetique],
        y_pred[synthetique],
        s=14,
        c="#4C72B0",
        label="synthétiques",
    )
    bornes = [min(np.min(y_vrai), np.min(y_pred)), max(np.max(y_vrai), np.max(y_pred))]
    ax.plot(bornes, bornes, "k--", label="prédiction parfaite")
    ax.set_xlabel("Poids original (kg)")
    ax.set_ylabel("Poids prédit (kg)")
    ax.set_title(titre)
    ax.legend()
    fig.tight_layout()
    return fig


def entrainer_poids(config: dict | None = None, reinitialiser: bool = False):
    config = config or charger_config()
    verifier_base_propre(TACHE, reinitialiser, config)
    id_exp = ouvrir_experience(config)

    clean = pd.read_csv(RACINE / config["paths"]["clean"])
    split = charger_split(config)
    cible = config["target_weight"]
    train, test = clean.iloc[split["train"]], clean.iloc[split["test"]]
    cols = colonnes_entree("poids")
    y_train, y_test = train[cible], test[cible]
    synth_test = test["is_synthetic_proxy"].astype(bool)

    dossier_modeles = RACINE / "models" / TACHE
    dossier_modeles.mkdir(parents=True, exist_ok=True)
    lignes, ajustes = [], {}
    for nom, (estimateur, grille) in candidats_poids(config["seed"]).items():
        recherche = ajuster_candidat(estimateur, grille, train[cols], y_train, config)
        meilleur = recherche.best_estimator_
        i = recherche.best_index_
        cv_rmse = float(-recherche.cv_results_["mean_test_score"][i])
        cv_std = float(recherche.cv_results_["std_test_score"][i])
        metriques = evaluer_test(meilleur, test[cols], y_test, synth_test)
        pred = meilleur.predict(test[cols])
        ligne = {
            "modele": nom,
            "cv_rmse": cv_rmse,
            "cv_rmse_std": cv_std,
            "meilleurs_parametres": str(recherche.best_params_),
            "date_entrainement": datetime.now().isoformat(timespec="seconds"),
            **metriques,
        }
        lignes.append(ligne)
        ajustes[nom] = (meilleur, cv_rmse)
        joblib.dump(meilleur, dossier_modeles / f"{nom}.joblib")

        with mlflow.start_run(experiment_id=id_exp, run_name=nom):
            mlflow.set_tags(tags_communs(TACHE, nom, False, config))
            mlflow.log_param("parametres", str(recherche.best_params_)[:500])
            mlflow.log_param("n_train", len(train))
            mlflow.log_metrics(
                {k: v for k, v in ligne.items() if isinstance(v, float) and not np.isnan(v)}
            )
            fig = _figure_nuage(y_test, pred, synth_test, f"{nom} : poids prédit et original")
            mlflow.log_figure(fig, "nuage_predit_original.png")
            plt.close(fig)
            mlflow.sklearn.log_model(
                meilleur,
                name="model",
                serialization_format="cloudpickle",
                signature=infer_signature(test[cols].head(20), pred[:20]),
            )
        print(
            f"{nom:22s} CV RMSE={cv_rmse:6.2f} kg  test RMSE={metriques['test_global_rmse']:6.2f}  "
            f"synth={metriques['test_synthetique_rmse']:6.2f}  "
            f"collecte={metriques['test_collecte_rmse']:6.2f}"
        )

    reports = RACINE / "reports"
    reports.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(lignes).to_csv(reports / "resultats_poids.csv", index=False)

    # Meilleure régression linéaire (CV) : coefficients lisibles, exportés.
    meilleure_lin = min(LINEAIRES, key=lambda n: ajustes[n][1])
    modele_lin = ajustes[meilleure_lin][0]
    joblib.dump(modele_lin, dossier_modeles / "meilleure_regression_lineaire.joblib")
    noms = modele_lin.named_steps["prep"].get_feature_names_out()
    pd.DataFrame({"variable": noms, "coefficient": modele_lin.named_steps["modele"].coef_}).assign(
        modele=meilleure_lin
    ).to_csv(reports / "coefficients_lineaire.csv", index=False)

    # OLS statsmodels : interprétation.
    ols = ajuster_ols(train, test, config)
    ols["coefficients"].to_csv(reports / "ols_coefficients.csv")
    ols["vif"].to_csv(reports / "ols_vif.csv")
    pd.Series(ols["resume"]).to_csv(reports / "ols_resume.csv", header=["valeur"])
    (reports / "ols_resume.txt").write_text(ols["texte"], encoding="utf-8")
    print(f"meilleure régression linéaire (CV) : {meilleure_lin}")
    print(f"OLS : {ols['resume']}")
    return pd.DataFrame(lignes)


if __name__ == "__main__":
    parseur = argparse.ArgumentParser(description="Entraîne les modèles d'estimation du poids.")
    parseur.add_argument(
        "--reinitialiser",
        action="store_true",
        help="supprime les runs MLflow existants de la tâche avant de réentraîner",
    )
    entrainer_poids(reinitialiser=parseur.parse_args().reinitialiser)
