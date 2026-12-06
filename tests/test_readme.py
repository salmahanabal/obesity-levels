"""Les chiffres des README viennent des CSV (générés par scripts/generer_readme.py)."""

import json
import re

import pytest

from obesity.data import RACINE

pytestmark = pytest.mark.skipif(
    not (RACINE / "reports" / "champions.json").exists(), reason="résultats absents"
)


@pytest.mark.parametrize("fichier", ["README.md", "README.fr.md"])
def test_chiffres_des_champions_dans_le_readme(fichier):
    texte = (RACINE / fichier).read_text(encoding="utf-8")
    champions = json.loads((RACINE / "reports" / "champions.json").read_text(encoding="utf-8"))
    assert f"{champions['classe']['cv_f1_macro']:.3f}" in texte
    assert f"{champions['poids']['cv_rmse']:.2f}" in texte


@pytest.mark.parametrize("fichier", ["README.md", "README.fr.md"])
def test_readme_badges_cliquables_et_images_existantes(fichier):
    texte = (RACINE / fichier).read_text(encoding="utf-8")
    for techno in ["scikit-learn", "MLflow", "Streamlit", "FastAPI", "Docker"]:
        assert re.search(rf'<a href="https://[^"]+"><img alt="{techno}"', texte), techno
    for modele in ["Random forest", "LightGBM", "SVM / SVR", "MLP"]:
        assert re.search(rf'<a href="https://[^"]+"><img alt="{modele}"', texte), modele
    for image in re.findall(
        r"\]\(((?:figures|docs)/[^)]+)\)|src=\"((?:figures|docs)/[^\"]+)\"", texte
    ):
        chemin = image[0] or image[1]
        assert (RACINE / chemin).exists(), chemin
    assert "Salma Hanabal" in texte and "@salmahanabal" in texte
