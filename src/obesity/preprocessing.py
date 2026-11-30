"""Préprocessing : variables d'entrée, préprocesseur (ajusté sur le TRAIN) et colonnes de référence.

Règles de fond :
- R1 : le modèle de CLASSE n'utilise ni Weight ni Height (la classe est définie par l'IMC).
- R2 : le modèle de POIDS utilise Height mais jamais Weight (sa cible).
- R3 : Weight (et Height) d'origine sont CONSERVÉS comme colonnes « référence »
  (Weight_original, Height_original), hors des variables d'entrée.
- R6 : le préprocesseur n'est ajusté que sur le train.
"""

from __future__ import annotations

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler

from obesity.data import RACINE, charger_config
from obesity.split import calculer_split, charger_split, sauvegarder_split

BINAIRES = ["family_history_with_overweight", "FAVC", "SMOKE", "SCC"]
ORDINALES_TEXTE = ["CAEC", "CALC"]
ONE_HOT = ["Gender", "MTRANS"]
NOMBRES = ["Age", "FCVC", "NCP", "CH2O", "FAF", "TUE"]

# Variables d'entrée par tâche. Weight n'apparaît JAMAIS ; Height seulement pour le poids.
FEATURES_CLASSE = BINAIRES + ORDINALES_TEXTE + ONE_HOT + NOMBRES
FEATURES_POIDS = FEATURES_CLASSE + ["Height"]
# Run de contraste UNIQUEMENT (fuite volontaire) : jamais utilisé pour un modèle retenu.
FEATURES_FUITE = FEATURES_CLASSE + ["Weight", "Height"]

COLONNES_REFERENCE = [
    "row_id",
    "Weight_original",
    "Height_original",
    "NObeyesdad",
    "is_synthetic_proxy",
]


def colonnes_entree(tache: str) -> list[str]:
    """Colonnes brutes données au modèle : 'classe', 'poids' (ou 'fuite', contraste seul)."""
    if tache == "classe":
        return list(FEATURES_CLASSE)
    if tache == "poids":
        return list(FEATURES_POIDS)
    if tache == "fuite":
        return list(FEATURES_FUITE)
    raise ValueError(f"tâche inconnue : {tache!r} (attendu : 'classe', 'poids' ou 'fuite')")


def construire_preprocesseur(tache: str, config: dict | None = None) -> ColumnTransformer:
    """Préprocesseur non ajusté, à placer dans un Pipeline avec le modèle."""
    config = config or charger_config()
    ordre = [list(config["caec_calc_order"])] * len(ORDINALES_TEXTE)
    colonnes_entree(tache)  # valide le nom de la tâche
    nombres = NOMBRES + {"classe": [], "poids": ["Height"], "fuite": ["Weight", "Height"]}[tache]
    transfo = ColumnTransformer(
        [
            (
                "binaires",
                OrdinalEncoder(categories=[["no", "yes"]] * len(BINAIRES)),
                BINAIRES,
            ),
            (
                "ordinales",
                Pipeline(
                    [
                        ("codage", OrdinalEncoder(categories=ordre)),
                        ("echelle", StandardScaler()),
                    ]
                ),
                ORDINALES_TEXTE,
            ),
            (
                "one_hot",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                ONE_HOT,
            ),
            ("nombres", StandardScaler(), nombres),
        ],
        verbose_feature_names_out=False,
    )
    transfo.set_output(transform="pandas")
    return transfo


def ajouter_references(
    clean: pd.DataFrame, transformees: pd.DataFrame, positions: list[int]
) -> pd.DataFrame:
    """Colle les colonnes de référence (poids/taille d'origine, vraie classe, proxy)."""
    ref = clean.iloc[positions]
    sortie = transformees.reset_index(drop=True).copy()
    sortie.insert(0, "row_id", positions)
    sortie["Weight_original"] = ref["Weight"].to_numpy()
    sortie["Height_original"] = ref["Height"].to_numpy()
    sortie["NObeyesdad"] = ref["NObeyesdad"].to_numpy()
    sortie["is_synthetic_proxy"] = ref["is_synthetic_proxy"].to_numpy()
    return sortie


def produire_preprocesse(config: dict | None = None) -> dict[str, pd.DataFrame]:
    """Découpe (une fois), ajuste le préprocesseur sur le train, écrit train et test."""
    config = config or charger_config()
    clean = pd.read_csv(RACINE / config["paths"]["clean"])
    sauvegarder_split(calculer_split(clean, config), config)
    split = charger_split(config)

    prep = construire_preprocesseur("classe", config)
    x_train = prep.fit(clean.iloc[split["train"]][colonnes_entree("classe")]).transform(
        clean.iloc[split["train"]][colonnes_entree("classe")]
    )
    x_test = prep.transform(clean.iloc[split["test"]][colonnes_entree("classe")])

    sorties = {
        "train": ajouter_references(clean, x_train, split["train"]),
        "test": ajouter_references(clean, x_test, split["test"]),
    }
    for nom, df in sorties.items():
        chemin = RACINE / config["paths"][nom]
        chemin.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(chemin, index=False)
    return sorties


if __name__ == "__main__":
    res = produire_preprocesse()
    for nom, df in res.items():
        print(f"{nom} : {df.shape[0]} lignes, {df.shape[1]} colonnes")
