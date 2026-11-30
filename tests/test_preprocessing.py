import numpy as np
import pandas as pd
import pytest

from obesity.data import RACINE, charger_config, produire_clean
from obesity.preprocessing import (
    COLONNES_REFERENCE,
    FEATURES_CLASSE,
    FEATURES_POIDS,
    colonnes_entree,
    construire_preprocesseur,
    produire_preprocesse,
)
from obesity.split import calculer_split

CONFIG = charger_config()


@pytest.fixture(scope="module")
def clean():
    csv_brut = RACINE / CONFIG["raw_csv"]
    try:
        return produire_clean(CONFIG, hors_ligne=csv_brut.exists())
    except Exception:
        pytest.skip("données indisponibles (ni UCI ni CSV local)")


@pytest.fixture(scope="module")
def split(clean):
    return calculer_split(clean, CONFIG)


def test_yaml_no_est_une_chaine():
    assert CONFIG["caec_calc_order"][0] == "no"
    assert isinstance(CONFIG["caec_calc_order"][0], str)


def test_effectifs_attendus(split):
    assert len(split["train"]) == 1460
    assert len(split["test"]) == 627


def test_train_et_test_ne_se_chevauchent_pas(clean, split):
    train, test = set(split["train"]), set(split["test"])
    assert train.isdisjoint(test)
    assert train | test == set(range(len(clean)))


def test_split_stratifie(clean, split):
    classe = clean[CONFIG["target_class"]]
    global_ = classe.value_counts(normalize=True)
    test = classe.iloc[split["test"]].value_counts(normalize=True)
    ecart = (global_ - test.reindex(global_.index)).abs().max()
    assert ecart < 0.005


def test_split_reproductible(clean, split):
    assert calculer_split(clean, CONFIG) == split


def test_preprocesseur_ajuste_sur_le_train_uniquement(clean, split):
    prep = construire_preprocesseur("classe", CONFIG)
    train = clean.iloc[split["train"]][colonnes_entree("classe")]
    prep.fit(train)
    scaler = prep.named_transformers_["nombres"]
    age = scaler.mean_[scaler.feature_names_in_.tolist().index("Age")]
    assert age == pytest.approx(train["Age"].mean())
    assert age != pytest.approx(clean["Age"].mean())  # pas ajusté sur toutes les données


def test_weight_jamais_dans_les_entrees():
    assert "Weight" not in FEATURES_CLASSE
    assert "Weight" not in FEATURES_POIDS
    assert "Height" not in FEATURES_CLASSE  # R1 : pas de fuite pour la classe
    assert "Height" in FEATURES_POIDS  # R2 : Height autorisé pour le poids


@pytest.mark.parametrize("tache", ["classe", "poids"])
def test_matrice_d_entree_sans_weight(clean, split, tache):
    prep = construire_preprocesseur(tache, CONFIG)
    x = clean.iloc[split["train"]][colonnes_entree(tache)]
    matrice = prep.fit_transform(x)
    assert not any("Weight" in c for c in matrice.columns)
    assert ("Height" in matrice.columns) == (tache == "poids")


def test_fichiers_prepros_et_references(clean):
    res = produire_preprocesse(CONFIG)
    for df in res.values():
        assert set(COLONNES_REFERENCE) <= set(df.columns)
        attendues = [c for c in df.columns if c not in COLONNES_REFERENCE]
        entrees = [c for c in attendues if c not in ("Weight_original", "Height_original")]
        assert not any(c in ("Weight", "Height") for c in entrees)
        assert df[entrees].isna().sum().sum() == 0
    train, test = res["train"], res["test"]
    assert set(train["row_id"]).isdisjoint(test["row_id"])
    # Weight_original est bien le poids d'origine de la ligne correspondante
    ref = clean.loc[train["row_id"], "Weight"].to_numpy()
    assert np.array_equal(train["Weight_original"].to_numpy(), ref)
    for col in ("family_history_with_overweight", "FAVC", "SMOKE", "SCC"):
        assert set(pd.concat([train[col], test[col]]).unique()) <= {0.0, 1.0}
