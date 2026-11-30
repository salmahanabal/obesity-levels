"""Découpage train/test UNIQUE (70/30, stratifié sur la classe, graine 42).

Les indices sont ceux (positions 0..n-1) des lignes du fichier clean. Ils sont sauvegardés
dans split_indices.json puis réutilisés partout : aucun autre découpage n'est autorisé.
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from obesity.data import RACINE, charger_config


def calculer_split(clean: pd.DataFrame, config: dict | None = None) -> dict:
    """Calcule le découpage stratifié (déterministe pour une graine donnée)."""
    config = config or charger_config()
    positions = np.arange(len(clean))
    train, test = train_test_split(
        positions,
        test_size=config["test_size"],
        stratify=clean[config["target_class"]],
        random_state=config["seed"],
    )
    return {
        "seed": config["seed"],
        "test_size": config["test_size"],
        "stratifie_sur": config["target_class"],
        "n_lignes": len(clean),
        "train": sorted(int(i) for i in train),
        "test": sorted(int(i) for i in test),
    }


def sauvegarder_split(split: dict, config: dict | None = None) -> None:
    config = config or charger_config()
    chemin = RACINE / config["paths"]["split_indices"]
    chemin.parent.mkdir(parents=True, exist_ok=True)
    chemin.write_text(json.dumps(split), encoding="utf-8")


def charger_split(config: dict | None = None) -> dict:
    """Relit le découpage sauvegardé (source de vérité unique)."""
    config = config or charger_config()
    chemin = RACINE / config["paths"]["split_indices"]
    return json.loads(chemin.read_text(encoding="utf-8"))
