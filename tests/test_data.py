import pandas as pd
import pytest

from obesity.data import RACINE, charger_brut, charger_config, nettoyer

CONFIG = charger_config()


def _ligne(**kw):
    base = {
        "Gender": "Female", "Age": 21.0, "Height": 1.62, "Weight": 64.0,
        "family_history_with_overweight": "yes", "FAVC": "no", "FCVC": 2.0, "NCP": 3.0,
        "CAEC": "Sometimes", "SMOKE": "no", "CH2O": 2.0, "SCC": "no", "FAF": 0.0,
        "TUE": 1.0, "CALC": "no", "MTRANS": "Public_Transportation",
        "NObeyesdad": "Normal_Weight",
    }  # fmt: skip
    base.update(kw)
    return base


def test_nettoyage_synthetique():
    brut = pd.DataFrame(
        [
            _ligne(),
            _ligne(),  # doublon exact
            _ligne(FCVC=2.4, Weight=70.0),  # échelle non entière -> synthétique (proxy)
            _ligne(CALC="Always", Weight=80.0),
        ]
    )
    clean = nettoyer(brut, CONFIG)
    assert len(clean) == 3  # un doublon supprimé
    assert clean["FCVC"].tolist() == [2, 2, 2]  # arrondi à l'entier
    assert clean["is_synthetic_proxy"].tolist() == [False, True, False]
    assert "Always" not in set(clean["CALC"])
    assert {"Weight", "Height"} <= set(clean.columns)  # conservées


@pytest.fixture(scope="module")
def clean_reel():
    try:
        brut = charger_brut(CONFIG, hors_ligne=(RACINE / CONFIG["raw_csv"]).exists())
    except Exception:
        pytest.skip("données indisponibles (ni UCI ni CSV local)")
    return brut, nettoyer(brut, CONFIG)


def test_dimensions_attendues(clean_reel):
    brut, clean = clean_reel
    assert brut.shape == (2111, 17)
    assert len(clean) == 2087  # 24 doublons supprimés
    assert clean["CALC"].nunique() == 3
