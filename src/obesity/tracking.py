"""Suivi MLflow léger : base SQLite, un run par modèle, tags de reproductibilité."""

from __future__ import annotations

import hashlib
import subprocess

import mlflow
from mlflow.tracking import MlflowClient

from obesity.data import RACINE, charger_config


def uri_suivi(config: dict | None = None) -> str:
    """URI SQLite absolue (indépendante du dossier courant)."""
    config = config or charger_config()
    relatif = config["mlflow"]["tracking_uri"].removeprefix("sqlite:///")
    return f"sqlite:///{(RACINE / relatif).as_posix()}"


def ouvrir_experience(config: dict | None = None) -> str:
    """Configure MLflow et retourne l'identifiant de l'expérience (créée si besoin)."""
    config = config or charger_config()
    mlflow.set_tracking_uri(uri_suivi(config))
    nom = config["mlflow"]["experiment"]
    experience = mlflow.get_experiment_by_name(nom)
    if experience is not None:
        return experience.experiment_id
    return mlflow.create_experiment(nom, artifact_location=(RACINE / "mlruns").as_uri())


def runs_existants(tache: str, config: dict | None = None) -> list:
    """Runs actifs déjà enregistrés pour une tâche ('classe' ou 'poids')."""
    config = config or charger_config()
    id_exp = ouvrir_experience(config)
    return MlflowClient().search_runs([id_exp], filter_string=f"tags.task = '{tache}'")


def verifier_base_propre(tache: str, reinitialiser: bool, config: dict | None = None) -> None:
    """Évite les runs en double : refuse de relancer sur une base remplie sans nettoyage."""
    anciens = runs_existants(tache, config)
    if not anciens:
        return
    if not reinitialiser:
        raise RuntimeError(
            f"{len(anciens)} run(s) MLflow existent déjà pour la tâche '{tache}'. "
            "Relancez avec --reinitialiser pour les supprimer avant de réentraîner."
        )
    client = MlflowClient()
    for run in anciens:
        client.delete_run(run.info.run_id)


def _git_commit() -> str:
    try:
        sortie = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=RACINE, capture_output=True, text=True, check=True
        )
        return sortie.stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "inconnu"


def empreinte_donnees(config: dict | None = None) -> str:
    """Empreinte SHA-256 du fichier clean (identifie la version des données)."""
    config = config or charger_config()
    return hashlib.sha256((RACINE / config["paths"]["clean"]).read_bytes()).hexdigest()[:16]


def tags_communs(tache: str, nom_modele: str, fuite: bool, config: dict | None = None) -> dict:
    config = config or charger_config()
    return {
        "task": tache,
        "model_name": nom_modele,
        "git_commit": _git_commit(),
        "dataset_hash": empreinte_donnees(config),
        "split_seed": str(config["seed"]),
        "leakage_reference": str(fuite).lower(),
    }
