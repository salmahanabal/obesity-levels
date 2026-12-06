"""Les notebooks doivent s'exécuter de bout en bout (sur une copie, sans les modifier)."""

import nbformat
import pytest
from nbclient import NotebookClient

from obesity.data import RACINE

NOTEBOOKS = sorted((RACINE / "notebooks").glob("*.ipynb"))

pytestmark = pytest.mark.skipif(
    not (RACINE / "reports" / "champions.json").exists(),
    reason="modèles non entraînés (voir le README)",
)


def test_quatre_notebooks_presents():
    assert [n.name for n in NOTEBOOKS] == [
        "01_exploration.ipynb",
        "02_preprocessing.ipynb",
        "03_modelisation_evaluation.ipynb",
        "04_analyse_critique.ipynb",
    ]


@pytest.mark.parametrize("chemin", NOTEBOOKS, ids=lambda c: c.name)
def test_notebook_s_execute(chemin):
    nb = nbformat.read(chemin, 4)
    NotebookClient(
        nb, timeout=900, kernel_name="python3", resources={"metadata": {"path": str(RACINE)}}
    ).execute()


@pytest.mark.parametrize("chemin", NOTEBOOKS, ids=lambda c: c.name)
def test_notebook_livre_avec_ses_sorties(chemin):
    nb = nbformat.read(chemin, 4)
    cellules = [c for c in nb.cells if c.cell_type == "code"]
    assert cellules
    assert all(c.outputs or not c.source.strip() for c in cellules[:1])
    assert any(c.outputs for c in cellules)
    assert not any(o.output_type == "error" for c in cellules for o in c.outputs)
