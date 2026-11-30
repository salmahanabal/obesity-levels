"""Chargement et nettoyage des données UCI « Estimation of Obesity Levels » (id 544)."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import yaml

RACINE = Path(__file__).resolve().parents[2]

# Classes ordonnées de la plus légère à la plus lourde (sert à l'exactitude à ±1 classe)
ORDRE_CLASSES = [
    "Insufficient_Weight",
    "Normal_Weight",
    "Overweight_Level_I",
    "Overweight_Level_II",
    "Obesity_Type_I",
    "Obesity_Type_II",
    "Obesity_Type_III",
]


def charger_config(chemin: Path | None = None) -> dict:
    """Lit config.yaml à la racine du projet."""
    chemin = chemin or RACINE / "config.yaml"
    with open(chemin, encoding="utf-8") as f:
        return yaml.safe_load(f)


def charger_brut(config: dict | None = None, hors_ligne: bool = False) -> pd.DataFrame:
    """Charge les données brutes (2 111 lignes, 17 colonnes).

    Essaie d'abord ucimlrepo ; sans réseau (ou si hors_ligne=True), se replie sur le CSV local.
    En cas de succès réseau, le CSV local est (ré)écrit pour permettre un usage hors ligne.
    """
    config = config or charger_config()
    csv = RACINE / config["raw_csv"]
    if not hors_ligne:
        try:
            from ucimlrepo import fetch_ucirepo

            jeu = fetch_ucirepo(id=config["uci_id"])
            df = pd.concat([jeu.data.features, jeu.data.targets], axis=1)
            csv.parent.mkdir(parents=True, exist_ok=True)
            df.to_csv(csv, index=False)
            return df
        except Exception as erreur:  # noqa: BLE001 - tout échec réseau/bibliothèque -> repli
            print(f"UCI indisponible ({type(erreur).__name__}) : repli sur {csv}")
    if not csv.exists():
        raise FileNotFoundError(
            f"Aucune source de données : {csv} est absent et UCI est inaccessible."
        )
    return pd.read_csv(csv)


def marquer_synthetique(df: pd.DataFrame, echelles: list[str]) -> pd.Series:
    """Indicateur « synthétique (proxy) » : au moins une échelle ordinale non entière.

    Heuristique : SMOTE produit des valeurs décimales sur ces échelles, alors que les
    réponses collectées sont des entiers. Une ligne synthétique peut donc, par hasard,
    avoir des valeurs entières et être classée « collectée » : c'est une approximation.
    """
    non_entier = (df[echelles] % 1 != 0).any(axis=1)
    return non_entier.rename("is_synthetic_proxy")


def nettoyer(brut: pd.DataFrame, config: dict | None = None) -> pd.DataFrame:
    """Nettoyage déterministe. Conserve Weight et Height.

    1. calcul de l'indicateur synthétique (avant arrondi) ;
    2. suppression des doublons exacts (avant tout découpage) ;
    3. arrondi à l'entier des échelles ordinales ;
    4. fusion de CALC = Always (1 ligne) dans Frequently.
    """
    config = config or charger_config()
    echelles = config["ordinal_scales"]
    df = brut.copy()
    df["is_synthetic_proxy"] = marquer_synthetique(df, echelles)
    colonnes_donnees = [c for c in df.columns if c != "is_synthetic_proxy"]
    df = df.drop_duplicates(subset=colonnes_donnees, keep="first").reset_index(drop=True)
    df[echelles] = df[echelles].round().astype(int)
    df["CALC"] = df["CALC"].replace({"Always": "Frequently"})
    return df


def produire_clean(config: dict | None = None, hors_ligne: bool = False) -> pd.DataFrame:
    """Charge, nettoie et écrit le fichier clean (regénérable, non versionné)."""
    config = config or charger_config()
    clean = nettoyer(charger_brut(config, hors_ligne), config)
    sortie = RACINE / config["paths"]["clean"]
    sortie.parent.mkdir(parents=True, exist_ok=True)
    clean.to_csv(sortie, index=False)
    return clean


if __name__ == "__main__":
    resultat = produire_clean()
    print(f"clean : {resultat.shape[0]} lignes, {resultat.shape[1]} colonnes")
