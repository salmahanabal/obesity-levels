import re
import subprocess

import pandas as pd
import pytest
from pypdf import PdfReader

from obesity.data import RACINE
from obesity.rapport import AUTEURE, construire_rapport

pytestmark = pytest.mark.skipif(
    not (RACINE / "reports" / "champions.json").exists(),
    reason="résultats absents (voir le README)",
)

# Termes interdits (écrits en morceaux pour que ce fichier ne se détecte pas lui-même)
INTERDITS = [r"data" + r"\s+" + r"mining", r"\bM" + r"1\b", r"cahier" + r"\s+des\s+" + r"charges"]


@pytest.fixture(scope="module")
def pdf(tmp_path_factory):
    chemin = construire_rapport(tmp_path_factory.mktemp("rapport") / "rapport.pdf")
    lecteur = PdfReader(chemin)
    return lecteur, "\n".join(page.extract_text() for page in lecteur.pages)


def test_entre_5_et_10_pages(pdf):
    assert 5 <= len(pdf[0].pages) <= 10


def test_signature_de_l_auteure(pdf):
    assert AUTEURE == "HANABAL Salma"
    assert "HANABAL Salma" in pdf[1]
    assert pdf[0].metadata.author == "HANABAL Salma"


def test_les_chiffres_viennent_des_csv(pdf):
    tableau = pd.read_csv(RACINE / "reports" / "tableau_poids.csv")
    meilleur = tableau.sort_values("cv_rmse").iloc[0]
    assert f"{meilleur['cv_rmse']:.2f}" in pdf[1]
    assert f"{meilleur['test_collecte_rmse']:.2f}" in pdf[1]


def test_aucun_terme_interdit_dans_le_rapport(pdf):
    for motif in INTERDITS:
        assert not re.search(motif, pdf[1], re.IGNORECASE), motif


def test_aucun_terme_interdit_ni_prd_dans_le_depot():
    try:
        fichiers = subprocess.run(
            ["git", "ls-files"], cwd=RACINE, capture_output=True, text=True, check=True
        ).stdout.split()
    except (OSError, subprocess.CalledProcessError):
        pytest.skip("pas de dépôt git")
    assert not [f for f in fichiers if re.search(r"(^|/)PRD[^/]*$", f, re.IGNORECASE)]
    for f in fichiers:
        if f.endswith((".png", ".pdf", ".joblib", ".db")):
            continue
        try:
            texte = (RACINE / f).read_text(encoding="utf-8")
        except (UnicodeDecodeError, FileNotFoundError):
            continue
        for motif in INTERDITS:
            assert not re.search(motif, texte, re.IGNORECASE), (f, motif)
