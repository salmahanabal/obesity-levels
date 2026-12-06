"""Figures de résultats (README, rapport, notebooks), lues dans les CSV et les modèles."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from obesity.figures import (
    COULEUR_COLLECTE,
    COULEUR_SYNTHETIQUE,
    histogramme_erreurs,
    matrice_confusion_normalisee,
    nuage_predit_original,
)
from obesity.inference import charger_champions, charger_jeu_prepare, predire
from obesity.presentation import nom_modele


def _sauver(fig, chemin):
    chemin.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(chemin, dpi=130)
    plt.close(fig)
    return chemin


def comparatif_classification(reports, dossier):
    df = pd.read_csv(reports / "tableau_classification.csv").sort_values("cv_f1_macro")
    fig, ax = plt.subplots(figsize=(8, 5))
    y = np.arange(len(df))
    ax.barh(y - 0.2, df["cv_f1_macro"], 0.4, label="Validation croisée (train)", color="#4C72B0")
    ax.barh(y + 0.2, df["test_global_f1_macro"], 0.4, label="Test", color="#DD8452")
    for i, (_, ligne) in enumerate(df.iterrows()):
        if bool(ligne["leakage_reference"]):
            ax.text(0.01, i, "fuite (contraste)", va="center", color="white", fontsize=8)
    ax.set_yticks(y, [nom_modele(m) for m in df["modele"]], fontsize=8)
    ax.set_xlabel("F1 macro")
    ax.set_title("Classification : comparaison des modèles")
    ax.legend(loc="upper center", bbox_to_anchor=(0.4, -0.12), ncol=2)
    fig.tight_layout()
    return _sauver(fig, dossier / "comparatif_classification.png")


def comparatif_poids(reports, dossier):
    df = pd.read_csv(reports / "tableau_poids.csv").sort_values("cv_rmse", ascending=False)
    fig, ax = plt.subplots(figsize=(8, 4.5))
    y = np.arange(len(df))
    ax.barh(y - 0.27, df["test_synthetique_rmse"], 0.27, label="Test, synthétiques (proxy)",
            color=COULEUR_SYNTHETIQUE)  # fmt: skip
    ax.barh(y, df["test_global_rmse"], 0.27, label="Test, toutes les lignes", color="#8C8C8C")
    ax.barh(y + 0.27, df["test_collecte_rmse"], 0.27, label="Test, collectées (proxy)",
            color=COULEUR_COLLECTE)  # fmt: skip
    ax.set_yticks(y, [nom_modele(m) for m in df["modele"]], fontsize=8)
    ax.set_xlabel("RMSE (kg), plus petit = meilleur")
    ax.set_title("Poids : erreur sur le test selon le type de ligne")
    ax.legend(fontsize=8)
    fig.tight_layout()
    return _sauver(fig, dossier / "comparatif_poids.png")


def synthetique_vs_collecte(reports, dossier):
    df = pd.read_csv(reports / "champions_synthetique_vs_collecte.csv").set_index("tache")
    fig, axes = plt.subplots(1, 2, figsize=(9, 4))
    portees = ["global", "synthetique", "collecte"]
    couleurs = ["#8C8C8C", COULEUR_SYNTHETIQUE, COULEUR_COLLECTE]
    noms = ["toutes", "synthétiques", "collectées"]
    for ax, (tache, cle, titre) in zip(
        axes,
        [("poids", "rmse", "Poids : RMSE (kg)"), ("classe", "f1_macro", "Classe : F1 macro")],
        strict=True,
    ):
        valeurs = [df.loc[tache, f"test_{p}_{cle}"] for p in portees]
        barres = ax.bar(noms, valeurs, color=couleurs)
        ax.bar_label(barres, fmt="%.2f")
        ax.set_title(titre)
    fig.suptitle("Champions : lignes synthétiques (proxy) contre collectées (proxy)")
    fig.tight_layout()
    return _sauver(fig, dossier / "synthetique_vs_collecte.png")


def figures_champions(dossier):
    champions = charger_champions()
    res = predire(charger_jeu_prepare("test"), champions)
    vraies = res.dropna(subset=["vraie_classe"])
    chemins = [
        _sauver(
            matrice_confusion_normalisee(
                vraies["vraie_classe"], vraies["classe_predite"], "Champion de classe : test"
            ),
            dossier / "confusion_champion.png",
        ),
        _sauver(
            nuage_predit_original(res, "Champion de poids : test"),
            dossier / "nuage_champion_poids.png",
        ),
        _sauver(
            histogramme_erreurs(res, "Champion de poids : erreurs sur le test"),
            dossier / "histogramme_erreurs_poids.png",
        ),
    ]
    return chemins


def generer(racine=None):
    from obesity.data import RACINE

    racine = racine or RACINE
    reports, dossier = racine / "reports", racine / "figures"
    return [
        comparatif_classification(reports, dossier),
        comparatif_poids(reports, dossier),
        synthetique_vs_collecte(reports, dossier),
        *figures_champions(dossier),
    ]


if __name__ == "__main__":
    for chemin in generer():
        print(chemin)
