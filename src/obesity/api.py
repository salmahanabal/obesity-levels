"""API FastAPI : /health, /predict/class, /predict/weight (schémas Pydantic stricts).

Lancer :  uvicorn obesity.api:app --port 8000

R1 : l'entrée de /predict/class n'a PAS de taille (Height) ni de poids ; R2 : /predict/weight
reçoit la taille mais jamais le poids. Toute clé en trop (par exemple Weight) est refusée (422).
"""

from __future__ import annotations

from functools import lru_cache
from typing import Annotated, Literal

import pandas as pd
from fastapi import Depends, FastAPI, HTTPException
from pydantic import BaseModel, ConfigDict, Field

from obesity.inference import Champions, charger_champions
from obesity.preprocessing import FEATURES_CLASSE, FEATURES_POIDS

Oui_Non = Literal["no", "yes"]
Frequence = Literal["no", "Sometimes", "Frequently", "Always"]


class PersonneClasse(BaseModel):
    """Variables du modèle de CLASSE : ni Weight ni Height."""

    model_config = ConfigDict(extra="forbid", strict=True)

    Gender: Literal["Female", "Male"]
    Age: Annotated[float, Field(ge=10, le=100)]
    family_history_with_overweight: Oui_Non
    FAVC: Oui_Non
    FCVC: Annotated[int, Field(ge=1, le=3)]
    NCP: Annotated[int, Field(ge=1, le=4)]
    CAEC: Frequence
    SMOKE: Oui_Non
    CH2O: Annotated[int, Field(ge=1, le=3)]
    SCC: Oui_Non
    FAF: Annotated[int, Field(ge=0, le=3)]
    TUE: Annotated[int, Field(ge=0, le=2)]
    CALC: Frequence
    MTRANS: Literal["Automobile", "Bike", "Motorbike", "Public_Transportation", "Walking"]


class PersonnePoids(PersonneClasse):
    """Variables du modèle de POIDS : les mêmes, plus la taille en mètres (jamais le poids)."""

    Height: Annotated[float, Field(gt=0.5, lt=2.5, description="Taille en mètres")]


class ReponseClasse(BaseModel):
    classe_predite: str
    confiance: float
    probabilites: dict[str, float]
    modele: str


class ReponsePoids(BaseModel):
    poids_predit_kg: float
    imc_predit: float
    modele: str


class ReponseSante(BaseModel):
    statut: Literal["ok", "degrade"]
    modeles_charges: bool
    champion_classe: str | None = None
    champion_poids: str | None = None


app = FastAPI(
    title="obesity-levels",
    description="Prédit la classe d'obésité et le poids avec les meilleurs modèles entraînés.",
    version="0.1.0",
)


@lru_cache(maxsize=1)
def _charger() -> Champions:
    return charger_champions()


def obtenir_champions() -> Champions:
    try:
        return _charger()
    except FileNotFoundError as erreur:
        raise HTTPException(503, "Modèles non entraînés : voir le README.") from erreur


ChampionsDep = Annotated[Champions, Depends(obtenir_champions)]


@app.get("/health", response_model=ReponseSante)
def sante() -> ReponseSante:
    try:
        champions = _charger()
    except FileNotFoundError:
        return ReponseSante(statut="degrade", modeles_charges=False)
    return ReponseSante(
        statut="ok",
        modeles_charges=True,
        champion_classe=champions.infos["classe"]["modele"],
        champion_poids=champions.infos["poids"]["modele"],
    )


@app.post("/predict/class", response_model=ReponseClasse)
def predire_classe(personne: PersonneClasse, champions: ChampionsDep) -> ReponseClasse:
    x = pd.DataFrame([personne.model_dump()])[FEATURES_CLASSE]
    modele = champions.modele_classe
    proba = modele.predict_proba(x)[0]
    classes = list(modele.classes_)
    meilleur = int(proba.argmax())
    return ReponseClasse(
        classe_predite=str(classes[meilleur]),
        confiance=float(proba[meilleur]),
        probabilites={str(c): float(p) for c, p in zip(classes, proba, strict=True)},
        modele=champions.infos["classe"]["modele"],
    )


@app.post("/predict/weight", response_model=ReponsePoids)
def predire_poids(personne: PersonnePoids, champions: ChampionsDep) -> ReponsePoids:
    x = pd.DataFrame([personne.model_dump()])[FEATURES_POIDS]
    poids = float(champions.modele_poids.predict(x)[0])
    return ReponsePoids(
        poids_predit_kg=poids,
        imc_predit=poids / personne.Height**2,
        modele=champions.infos["poids"]["modele"],
    )
