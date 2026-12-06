"""Textes et tableaux affichés dans l'interface (sans dépendance à Streamlit)."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from obesity.data import RACINE

NOMS_MODELES = {
    "arbre_decision": "Arbre de décision",
    "knn": "K plus proches voisins",
    "svm": "Machine à vecteurs de support (SVM)",
    "foret_aleatoire": "Forêt aléatoire",
    "gradient_boosting": "Gradient boosting",
    "hist_gradient_boosting": "Gradient boosting par histogrammes",
    "lightgbm": "LightGBM",
    "mlp": "Réseau de neurones (MLP)",
    "vote_top3": "Vote des 3 meilleurs modèles",
    "stacking_top3": "Empilement des 3 meilleurs modèles",
    "random_forest_fuite_reference": "Forêt aléatoire avec fuite (contraste, jamais retenue)",
    "regression_lineaire": "Régression linéaire",
    "ridge": "Ridge",
    "lasso": "Lasso",
    "svr": "Régression à vecteurs de support (SVR)",
}

NOMS_CLASSES = {
    "Insufficient_Weight": "Poids insuffisant",
    "Normal_Weight": "Poids normal",
    "Overweight_Level_I": "Surpoids niveau I",
    "Overweight_Level_II": "Surpoids niveau II",
    "Obesity_Type_I": "Obésité type I",
    "Obesity_Type_II": "Obésité type II",
    "Obesity_Type_III": "Obésité type III",
}


def nom_modele(code: str) -> str:
    return NOMS_MODELES.get(code, code)


def nom_classe(code) -> str:
    return NOMS_CLASSES.get(code, "—" if pd.isna(code) else str(code))


def message_egalite(champion_classe: dict) -> str | None:
    """« Égalité avec X » si d'autres modèles sont à moins de 0,005 de F1 du champion."""
    autres = champion_classe.get("egalite_avec") or []
    if not autres:
        return None
    return "Égalité avec " + ", ".join(nom_modele(a) for a in autres)


def date_lisible(iso: str) -> str:
    return pd.Timestamp(iso).strftime("%d/%m/%Y à %H:%M")


def tableau_portees(vue: dict[str, dict]) -> pd.DataFrame:
    """Toutes les métriques en colonnes : toutes les lignes / synthétiques / collectées (R8)."""
    titres = {
        "global": "Toutes les lignes",
        "synthetique": "Synthétiques (proxy)",
        "collecte": "Collectées (proxy)",
    }
    lignes = {
        "Nombre de personnes": lambda b: f"{b['n']}",
        "Poids : erreur moyenne (MAE, kg)": lambda b: _f(b, "poids", "mae", 2),
        "Poids : RMSE (kg)": lambda b: _f(b, "poids", "rmse", 2),
        "Poids : R²": lambda b: _f(b, "poids", "r2", 3),
        "Poids : estimations à ±5 kg": lambda b: _pct(b, "poids", "pct_5kg"),
        "Poids : estimations à ±10 kg": lambda b: _pct(b, "poids", "pct_10kg"),
        "Classe : accuracy": lambda b: _pct(b, "classe", "accuracy"),
        "Classe : accuracy à ±1 classe": lambda b: _pct(b, "classe", "accuracy_pm1"),
        "Classe : F1 macro": lambda b: _f(b, "classe", "f1_macro", 3),
        "Cohérence (classe via IMC prédit = classe prédite)": lambda b: _pct_simple(
            b.get("coherence")
        ),
    }
    colonnes = {titres[p]: [f(vue[p]) for f in lignes.values()] for p in titres if p in vue}
    return pd.DataFrame(colonnes, index=list(lignes))


def _f(bloc, groupe, cle, nd):
    valeur = bloc.get(groupe, {}).get(cle)
    return "—" if valeur is None or pd.isna(valeur) else f"{valeur:.{nd}f}"


def _pct(bloc, groupe, cle):
    valeur = bloc.get(groupe, {}).get(cle)
    return _pct_simple(valeur)


def _pct_simple(valeur):
    return "—" if valeur is None or pd.isna(valeur) else f"{100 * valeur:.1f} %"


def tableau_comparatif(tache: str, racine: Path = RACINE) -> pd.DataFrame:
    """Tableau de tous les modèles (volet repliable), lu dans les CSV de résultats."""
    if tache == "classe":
        df = pd.read_csv(racine / "reports" / "tableau_classification.csv")
        df = df[~df["leakage_reference"].astype(bool)]
        sortie = pd.DataFrame(
            {
                "Modèle": df["modele"].map(nom_modele),
                "F1 macro (validation croisée)": df["cv_f1_macro"].round(4),
                "F1 macro (test)": df["test_global_f1_macro"].round(4),
                "F1 macro test, synthétiques": df["test_synthetique_f1_macro"].round(4),
                "F1 macro test, collectées": df["test_collecte_f1_macro"].round(4),
            }
        )
    else:
        df = pd.read_csv(racine / "reports" / "tableau_poids.csv")
        sortie = pd.DataFrame(
            {
                "Modèle": df["modele"].map(nom_modele),
                "RMSE validation croisée (kg)": df["cv_rmse"].round(2),
                "RMSE test (kg)": df["test_global_rmse"].round(2),
                "RMSE test, synthétiques (kg)": df["test_synthetique_rmse"].round(2),
                "RMSE test, collectées (kg)": df["test_collecte_rmse"].round(2),
            }
        )
    return sortie.reset_index(drop=True)


def tableau_resultats(res: pd.DataFrame) -> pd.DataFrame:
    """Une ligne par personne, colonnes en français (poids original et écart inclus)."""
    return pd.DataFrame(
        {
            "Classe prédite": res["classe_predite"].map(nom_classe),
            "Confiance": (100 * res["confiance"]).round(1),
            "Poids prédit (kg)": res["poids_predit"].round(1),
            "IMC prédit": res["imc_predit"].round(1),
            "Poids original (kg)": res["poids_original"].round(1),
            "Écart prédit − original (kg)": res["ecart_kg"].round(1),
            "Vraie classe": res["vraie_classe"].map(nom_classe),
            "Type de ligne": res["synthetique_proxy"].map(
                {True: "synthétique (proxy)", False: "collectée (proxy)"}
            ),
        }
    )
