"""Inférence pour l'interface : champions, jeux de données, prédictions et métriques.

Le poids original est lu dans la colonne de référence (Weight_original) et ne sert qu'à
comparer : `entrees_modeles` fabrique les matrices données aux modèles et refuse toute colonne
Weight (R3, R1, R2).
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from obesity.classification import metriques_classe
from obesity.data import ORDRE_CLASSES, RACINE, charger_config
from obesity.evaluation import classe_depuis_imc
from obesity.preprocessing import BINAIRES, FEATURES_CLASSE, colonnes_entree
from obesity.weight import metriques_poids

CHOIX_JEUX = {
    "test": "Jeu de test prétraité (évaluation honnête)",
    "train": "Jeu d'entraînement prétraité",
    "tout": "Toutes les données prétraitées",
    "televerse": "Téléverser un CSV",
}
COLONNES_REFERENCE_FACULTATIVES = ["Weight", "NObeyesdad", "is_synthetic_proxy"]
VALEURS_CATEGORIELLES = {
    "Gender": ["Female", "Male"],
    "family_history_with_overweight": ["no", "yes"],
    "FAVC": ["no", "yes"],
    "SMOKE": ["no", "yes"],
    "SCC": ["no", "yes"],
    "CAEC": ["no", "Sometimes", "Frequently", "Always"],
    "CALC": ["no", "Sometimes", "Frequently", "Always"],
    "MTRANS": ["Automobile", "Bike", "Motorbike", "Public_Transportation", "Walking"],
}
COLONNES_ATTENDUES = colonnes_entree("poids")  # variables d'entrée (Height incluse, Weight non)


class ErreurJeu(ValueError):
    """Problème de format du jeu de données choisi (message destiné à l'utilisatrice)."""


@dataclass
class Champions:
    infos: dict
    modele_classe: object
    modele_poids: object

    @property
    def coupure_surpoids(self) -> float:
        return float(self.infos["coupure_surpoids_apprise"])


def charger_champions(config: dict | None = None, racine: Path = RACINE) -> Champions:
    """Charge AUTOMATIQUEMENT les champions (hors ligne : fichiers locaux, sans MLflow)."""
    infos = json.loads((racine / "reports" / "champions.json").read_text(encoding="utf-8"))
    dossier = racine / "models"
    return Champions(
        infos=infos,
        modele_classe=joblib.load(dossier / "classe" / f"{infos['classe']['modele']}.joblib"),
        modele_poids=joblib.load(dossier / "poids" / f"{infos['poids']['modele']}.joblib"),
    )


# ------------------------------------------------------------------------------- jeux
def _jeu_depuis_references(references: pd.DataFrame, clean: pd.DataFrame) -> pd.DataFrame:
    """Reconstruit les variables brutes (via row_id) et attache les colonnes de référence."""
    brut = clean.loc[references["row_id"].to_numpy(), FEATURES_CLASSE].reset_index(drop=True)
    jeu = brut.copy()
    jeu["Height"] = references["Height_original"].to_numpy()
    jeu["Weight_original"] = references["Weight_original"].to_numpy()
    jeu["NObeyesdad"] = references["NObeyesdad"].to_numpy()
    jeu["is_synthetic_proxy"] = references["is_synthetic_proxy"].astype(bool).to_numpy()
    jeu["row_id"] = references["row_id"].to_numpy()
    jeu["origine"] = references["origine"].to_numpy()
    return jeu


def charger_jeu_prepare(nom: str, config: dict | None = None, racine: Path = RACINE):
    """'test', 'train' ou 'tout' : jeux prétraités du projet."""
    config = config or charger_config()
    clean = pd.read_csv(racine / config["paths"]["clean"])
    morceaux = []
    for partie in ("train", "test"):
        if nom in (partie, "tout"):
            ref = pd.read_csv(racine / config["paths"][partie])
            ref["origine"] = partie
            morceaux.append(ref)
    if not morceaux:
        raise ErreurJeu(f"Jeu inconnu : {nom!r}")
    references = pd.concat(morceaux).sort_values("row_id").reset_index(drop=True)
    return _jeu_depuis_references(references, clean)


def lire_televersement(source) -> pd.DataFrame:
    """Lit et valide un CSV téléversé. Weight, NObeyesdad et is_synthetic_proxy sont facultatifs."""
    try:
        df = pd.read_csv(source)
    except pd.errors.EmptyDataError as erreur:
        raise ErreurJeu("Le fichier est vide.") from erreur
    except Exception as erreur:  # noqa: BLE001
        raise ErreurJeu(f"Fichier illisible comme CSV : {erreur}") from erreur
    if df.empty:
        raise ErreurJeu("Le fichier ne contient aucune ligne de données.")
    manquantes = [c for c in COLONNES_ATTENDUES if c not in df.columns]
    if manquantes:
        raise ErreurJeu(
            "Colonnes manquantes : " + ", ".join(manquantes) + ". "
            "Colonnes attendues : " + ", ".join(COLONNES_ATTENDUES) + "."
        )
    if "Weight" not in df.columns and "Weight_original" in df.columns:
        df = df.rename(columns={"Weight_original": "Weight"})
    jeu = df[COLONNES_ATTENDUES].copy()
    for col in ["Age", "Height", "FCVC", "NCP", "CH2O", "FAF", "TUE"]:
        converti = pd.to_numeric(jeu[col], errors="coerce")
        if converti.isna().any():
            raise ErreurJeu(f"La colonne {col} doit contenir uniquement des nombres.")
        jeu[col] = converti
    if (jeu["Height"] < 0.5).any() or (jeu["Height"] > 2.5).any():
        raise ErreurJeu("La colonne Height doit être exprimée en mètres (entre 0,5 et 2,5).")
    for col, valeurs in VALEURS_CATEGORIELLES.items():
        inconnues = sorted(set(jeu[col].astype(str)) - set(valeurs))
        if inconnues:
            raise ErreurJeu(
                f"Valeurs inconnues dans {col} : {', '.join(inconnues)}. "
                f"Valeurs admises : {', '.join(valeurs)}."
            )
    if "Weight" in df.columns:
        poids = pd.to_numeric(df["Weight"], errors="coerce")
        if poids.isna().any() and not df["Weight"].isna().all():
            raise ErreurJeu("La colonne Weight doit être numérique (kg).")
        jeu["Weight_original"] = poids.to_numpy()
    else:
        jeu["Weight_original"] = np.nan
    if "NObeyesdad" in df.columns:
        inconnues = sorted(set(df["NObeyesdad"].dropna()) - set(ORDRE_CLASSES))
        if inconnues:
            raise ErreurJeu("Classes inconnues dans NObeyesdad : " + ", ".join(inconnues))
        jeu["NObeyesdad"] = df["NObeyesdad"].to_numpy()
    else:
        jeu["NObeyesdad"] = np.nan
    if "is_synthetic_proxy" in df.columns:
        jeu["is_synthetic_proxy"] = df["is_synthetic_proxy"].astype(bool).to_numpy()
    else:
        jeu["is_synthetic_proxy"] = np.nan
    jeu["row_id"] = np.nan
    jeu["origine"] = "televerse"
    return jeu.reset_index(drop=True)


def restreindre_aux_collectees(jeu: pd.DataFrame) -> pd.DataFrame:
    """Garde les lignes « collectées (proxy) » (sans échelle non entière avant arrondi)."""
    if jeu["is_synthetic_proxy"].isna().all():
        raise ErreurJeu(
            "Impossible de restreindre aux lignes collectées : la colonne is_synthetic_proxy "
            "est absente du fichier."
        )
    return jeu[jeu["is_synthetic_proxy"] == False].reset_index(drop=True)  # noqa: E712


# ------------------------------------------------------------------------ prédictions
def entrees_modeles(jeu: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Matrices d'entrée (classe, poids). Weight n'y figure JAMAIS (garde-fou explicite)."""
    x_classe, x_poids = jeu[colonnes_entree("classe")], jeu[colonnes_entree("poids")]
    for x in (x_classe, x_poids):
        if any(c == "Weight" or c.startswith("Weight_") for c in x.columns):
            raise AssertionError("Weight ne doit jamais être une entrée des modèles.")
    return x_classe, x_poids


def predire(jeu: pd.DataFrame, champions: Champions) -> pd.DataFrame:
    """Une ligne par personne : classe, confiance, poids, IMC, poids original et écart."""
    x_classe, x_poids = entrees_modeles(jeu)
    proba = champions.modele_classe.predict_proba(x_classe)
    classes = champions.modele_classe.classes_
    poids_predit = champions.modele_poids.predict(x_poids)
    imc_predit = poids_predit / jeu["Height"].to_numpy() ** 2
    res = pd.DataFrame(
        {
            "classe_predite": classes[proba.argmax(axis=1)],
            "confiance": proba.max(axis=1),
            "poids_predit": poids_predit,
            "imc_predit": imc_predit,
            "classe_via_imc": classe_depuis_imc(imc_predit, champions.coupure_surpoids),
            "poids_original": jeu["Weight_original"].to_numpy(dtype=float),
            "vraie_classe": jeu["NObeyesdad"].to_numpy(),
            "synthetique_proxy": jeu["is_synthetic_proxy"].to_numpy(),
            "origine": jeu["origine"].to_numpy(),
        },
        index=jeu.index,
    )
    res["ecart_kg"] = res["poids_predit"] - res["poids_original"]
    return res


def personne_vers_jeu(valeurs: dict, poids_connu: float | None = None) -> pd.DataFrame:
    """Une saisie manuelle devient un jeu d'une ligne (poids connu = facultatif)."""
    manquantes = [c for c in COLONNES_ATTENDUES if c not in valeurs]
    if manquantes:
        raise ErreurJeu("Variables manquantes : " + ", ".join(manquantes))
    jeu = pd.DataFrame([{c: valeurs[c] for c in COLONNES_ATTENDUES}])
    jeu["Weight_original"] = np.nan if poids_connu is None else float(poids_connu)
    jeu["NObeyesdad"] = np.nan
    jeu["is_synthetic_proxy"] = np.nan
    jeu["row_id"] = np.nan
    jeu["origine"] = "saisie"
    return jeu


# ----------------------------------------------------------------------------- métriques
def metriques_vue_ensemble(res: pd.DataFrame) -> dict[str, dict]:
    """Métriques globales ET séparées synthétique / collecté (R8). None si non calculable."""
    sortie = {}
    synth = res["synthetique_proxy"]
    portees = {"global": pd.Series(True, index=res.index)}
    if synth.notna().any():
        portees["synthetique"] = synth.fillna(False).astype(bool)
        portees["collecte"] = ~synth.fillna(True).astype(bool)
    for nom, masque in portees.items():
        sous = res[masque.to_numpy()]
        bloc: dict = {"n": len(sous)}
        avec_poids = sous.dropna(subset=["poids_original"])
        if len(avec_poids) >= 2:
            bloc["poids"] = metriques_poids(
                avec_poids["poids_original"], avec_poids["poids_predit"]
            )
        avec_classe = sous.dropna(subset=["vraie_classe"])
        if len(avec_classe) >= 2:
            bloc["classe"] = metriques_classe(
                avec_classe["vraie_classe"].to_numpy(), avec_classe["classe_predite"].to_numpy()
            )
        if len(sous):
            bloc["coherence"] = float((sous["classe_via_imc"] == sous["classe_predite"]).mean())
        sortie[nom] = bloc
    return sortie


def plus_grands_ecarts(res: pd.DataFrame) -> pd.DataFrame:
    """Tableau trié par plus grand écart absolu (les pires erreurs d'abord)."""
    avec_poids = res.dropna(subset=["poids_original"]).copy()
    avec_poids["ecart_absolu_kg"] = avec_poids["ecart_kg"].abs()
    return avec_poids.sort_values("ecart_absolu_kg", ascending=False)


__all__ = [
    "BINAIRES",
    "CHOIX_JEUX",
    "Champions",
    "ErreurJeu",
    "charger_champions",
    "charger_jeu_prepare",
    "entrees_modeles",
    "lire_televersement",
    "metriques_vue_ensemble",
    "personne_vers_jeu",
    "plus_grands_ecarts",
    "predire",
    "restreindre_aux_collectees",
]
