"""Exploration des données nettoyées : tableaux et figures."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
import seaborn as sns  # noqa: E402

from obesity.data import RACINE, charger_config  # noqa: E402

ORDRE_CLASSES = [
    "Insufficient_Weight",
    "Normal_Weight",
    "Overweight_Level_I",
    "Overweight_Level_II",
    "Obesity_Type_I",
    "Obesity_Type_II",
    "Obesity_Type_III",
]


def diagnostic(df: pd.DataFrame) -> pd.DataFrame:
    """Type, valeurs manquantes et nombre de modalités par colonne."""
    return pd.DataFrame(
        {
            "type": df.dtypes.astype(str),
            "manquants": df.isna().sum(),
            "modalites": df.nunique(),
        }
    )


def statistiques_par_classe(df: pd.DataFrame, cible: str = "NObeyesdad") -> pd.DataFrame:
    """Moyenne des variables numériques par classe."""
    numeriques = df.select_dtypes("number").columns
    return df.groupby(cible)[numeriques].mean().reindex(ORDRE_CLASSES).round(2)


def valeurs_extremes_iqr(df: pd.DataFrame) -> pd.DataFrame:
    """Nombre de valeurs hors de [Q1 - 1,5 IQR ; Q3 + 1,5 IQR] par variable numérique."""
    lignes = []
    for col in ["Age", "Height", "Weight"]:
        q1, q3 = df[col].quantile([0.25, 0.75])
        iqr = q3 - q1
        bas, haut = q1 - 1.5 * iqr, q3 + 1.5 * iqr
        lignes.append(
            {
                "variable": col,
                "borne_basse": round(bas, 2),
                "borne_haute": round(haut, 2),
                "nb_extremes": int(((df[col] < bas) | (df[col] > haut)).sum()),
            }
        )
    return pd.DataFrame(lignes).set_index("variable")


def imc_par_classe(df: pd.DataFrame, cible: str = "NObeyesdad") -> pd.DataFrame:
    """IMC min/max par classe : plages quasi disjointes (d'où la fuite avec Weight/Height)."""
    imc = df["Weight"] / df["Height"] ** 2
    return imc.groupby(df[cible]).agg(["min", "max"]).reindex(ORDRE_CLASSES).round(2)


def genre_par_classe(df: pd.DataFrame, cible: str = "NObeyesdad") -> pd.DataFrame:
    """Répartition genre × classe (met en évidence le biais de genre)."""
    return pd.crosstab(df[cible], df["Gender"]).reindex(ORDRE_CLASSES)


def figures(df: pd.DataFrame, dossier: Path) -> list[Path]:
    """Génère les figures d'exploration et retourne leurs chemins."""
    dossier.mkdir(parents=True, exist_ok=True)
    chemins = []

    fig, ax = plt.subplots(figsize=(8, 4))
    sns.countplot(data=df, y="NObeyesdad", order=ORDRE_CLASSES, ax=ax, color="#4C72B0")
    ax.set_title("Effectif par classe")
    chemins.append(dossier / "effectifs_classes.png")
    fig.tight_layout()
    fig.savefig(chemins[-1], dpi=130)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 4))
    imc = df["Weight"] / df["Height"] ** 2
    sns.boxplot(x=imc, y=df["NObeyesdad"], order=ORDRE_CLASSES, ax=ax, color="#55A868")
    ax.set_xlabel("IMC (kg/m²)")
    ax.set_title("IMC par classe")
    chemins.append(dossier / "imc_par_classe.png")
    fig.tight_layout()
    fig.savefig(chemins[-1], dpi=130)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 4))
    genre_par_classe(df).plot.barh(stacked=True, ax=ax, color=["#C44E52", "#4C72B0"])
    ax.set_title("Répartition genre × classe")
    chemins.append(dossier / "genre_par_classe.png")
    fig.tight_layout()
    fig.savefig(chemins[-1], dpi=130)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 4))
    sns.histplot(data=df, x="Weight", hue="is_synthetic_proxy", bins=40, ax=ax)
    ax.set_title("Poids : lignes synthétiques (proxy) et collectées (proxy)")
    chemins.append(dossier / "poids_synthetique_collecte.png")
    fig.tight_layout()
    fig.savefig(chemins[-1], dpi=130)
    plt.close(fig)
    return chemins


if __name__ == "__main__":
    config = charger_config()
    clean = pd.read_csv(RACINE / config["paths"]["clean"])
    print(diagnostic(clean), "\n")
    print(imc_par_classe(clean), "\n")
    print(genre_par_classe(clean), "\n")
    print(valeurs_extremes_iqr(clean), "\n")
    print(f"synthétiques (proxy) : {clean['is_synthetic_proxy'].mean():.1%}")
    print([p.name for p in figures(clean, RACINE / "figures")])
