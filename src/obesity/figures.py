"""Figures partagées (interface, notebooks, rapport, README)."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix

from obesity.data import ORDRE_CLASSES

COULEUR_SYNTHETIQUE = "#4C72B0"
COULEUR_COLLECTE = "#C44E52"


def nuage_predit_original(res: pd.DataFrame, titre: str = "Poids prédit et poids original"):
    """Nuage : un point par personne ; la droite pointillée est la prédiction parfaite."""
    d = res.dropna(subset=["poids_original"])
    fig, ax = plt.subplots(figsize=(6, 6))
    synth = d["synthetique_proxy"]
    if synth.notna().any():
        s = synth.astype(bool)
        ax.scatter(
            d.loc[~s, "poids_original"], d.loc[~s, "poids_predit"], s=14, c=COULEUR_COLLECTE,
            label="collectées (proxy)",
        )  # fmt: skip
        ax.scatter(
            d.loc[s, "poids_original"], d.loc[s, "poids_predit"], s=14, c=COULEUR_SYNTHETIQUE,
            label="synthétiques (proxy)",
        )  # fmt: skip
    else:
        ax.scatter(d["poids_original"], d["poids_predit"], s=14, c=COULEUR_SYNTHETIQUE)
    bas = float(min(d["poids_original"].min(), d["poids_predit"].min()))
    haut = float(max(d["poids_original"].max(), d["poids_predit"].max()))
    ax.plot([bas, haut], [bas, haut], "k--", label="prédiction parfaite")
    ax.set_xlabel("Poids original (kg)")
    ax.set_ylabel("Poids prédit (kg)")
    ax.set_title(titre)
    ax.legend()
    fig.tight_layout()
    return fig


def histogramme_erreurs(res: pd.DataFrame, titre: str = "Distribution des erreurs de poids"):
    """Histogramme des écarts (prédit − original), en kg."""
    d = res.dropna(subset=["ecart_kg"])
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.hist(d["ecart_kg"], bins=40, color=COULEUR_SYNTHETIQUE, edgecolor="white")
    ax.axvline(0, color="k", linestyle="--")
    ax.set_xlabel("Écart : poids prédit − poids original (kg)")
    ax.set_ylabel("Nombre de personnes")
    ax.set_title(titre)
    fig.tight_layout()
    return fig


def matrice_confusion_normalisee(y_vrai, y_pred, titre: str = "Matrice de confusion"):
    """Matrice de confusion normalisée par ligne (part de chaque vraie classe)."""
    mat = confusion_matrix(y_vrai, y_pred, labels=ORDRE_CLASSES, normalize="true")
    mat = np.nan_to_num(mat)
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


EXPLICATIONS = {
    "nuage": (
        "Comment lire ce graphique : chaque point est une personne. Plus un point est proche de "
        "la droite pointillée, plus l'estimation est juste. Un point au-dessus de la droite est un "
        "poids surestimé, un point en dessous un poids sous-estimé."
    ),
    "histogramme": (
        "Comment lire ce graphique : il compte les personnes selon l'écart entre le poids prédit "
        "et le poids original. Un pic étroit autour de 0 signifie des estimations précises ; une "
        "distribution large signifie des erreurs importantes."
    ),
    "confusion": (
        "Comment lire ce graphique : chaque ligne est une vraie classe ; la case la plus foncée "
        "de la ligne indique la classe que le modèle prédit le plus souvent. Une diagonale foncée "
        "signifie de bonnes prédictions ; les cases voisines de la diagonale sont des erreurs "
        "d'une seule classe."
    ),
}
