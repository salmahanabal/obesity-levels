"""Génère README.md (anglais) et README.fr.md (français) : python scripts/generer_readme.py

Les chiffres des sections « résultats » sont lus dans reports/*.csv et champions.json.
"""

import json
import re
from pathlib import Path

import pandas as pd

RACINE = Path(__file__).resolve().parents[1]
R = RACINE / "reports"
DEPOT = "https://github.com/salmahanabal/obesity-levels"

NOMS = {
    "en": {
        "arbre_decision": "Decision tree", "knn": "K-nearest neighbours", "svm": "SVM",
        "foret_aleatoire": "Random forest", "gradient_boosting": "Gradient boosting",
        "hist_gradient_boosting": "Histogram gradient boosting", "lightgbm": "LightGBM",
        "mlp": "MLP neural network", "vote_top3": "Soft vote of the top 3",
        "stacking_top3": "Stacking of the top 3",
        "random_forest_fuite_reference": "Random forest WITH leakage (contrast, never kept)",
        "regression_lineaire": "Linear regression", "ridge": "Ridge", "lasso": "Lasso",
        "svr": "SVR",
    },
    "fr": {
        "arbre_decision": "Arbre de décision", "knn": "K plus proches voisins", "svm": "SVM",
        "foret_aleatoire": "Forêt aléatoire", "gradient_boosting": "Gradient boosting",
        "hist_gradient_boosting": "Gradient boosting par histogrammes", "lightgbm": "LightGBM",
        "mlp": "Réseau de neurones MLP", "vote_top3": "Vote des 3 meilleurs",
        "stacking_top3": "Empilement des 3 meilleurs",
        "random_forest_fuite_reference": "Forêt aléatoire AVEC fuite (contraste, jamais retenue)",
        "regression_lineaire": "Régression linéaire", "ridge": "Ridge", "lasso": "Lasso",
        "svr": "SVR",
    },
}  # fmt: skip


def badge(nom, couleur, lien, logo=None):
    img = f"https://img.shields.io/badge/{nom.replace('-', '--').replace(' ', '_')}-{couleur}"
    img += f"?logo={logo}&logoColor=white" if logo else ""
    return f'<a href="{lien}"><img alt="{nom}" src="{img}"></a>'


TECHNOLOGIES = [
    ("Python", "3776AB", "https://www.python.org/", "python"),
    ("pandas", "150458", "https://pandas.pydata.org/", "pandas"),
    ("NumPy", "013243", "https://numpy.org/", "numpy"),
    ("scikit-learn", "F7931E", "https://scikit-learn.org/", "scikit-learn"),
    ("statsmodels", "4C72B0", "https://www.statsmodels.org/", None),
    ("MLflow", "0194E2", "https://mlflow.org/", "mlflow"),
    ("Streamlit", "FF4B4B", "https://streamlit.io/", "streamlit"),
    ("FastAPI", "009688", "https://fastapi.tiangolo.com/", "fastapi"),
    ("Docker", "2496ED", "https://www.docker.com/", "docker"),
    ("pytest", "0A9EDC", "https://pytest.org/", "pytest"),
    ("Ruff", "D7FF64", "https://docs.astral.sh/ruff/", "ruff"),
    ("Jupyter", "F37626", "https://jupyter.org/", "jupyter"),
    ("ReportLab", "B22222", "https://www.reportlab.com/", None),
    ("GitHub Actions", "2088FF", "https://github.com/features/actions", "githubactions"),
]
SK = "https://scikit-learn.org/stable/modules/"
MODELES = [
    ("Decision tree", "2E8B57", SK + "tree.html"),
    ("KNN", "2E8B57", SK + "neighbors.html"),
    ("SVM / SVR", "2E8B57", SK + "svm.html"),
    ("Random forest", "2E8B57", SK + "ensemble.html#random-forests"),
    ("Gradient boosting", "2E8B57", SK + "ensemble.html#gradient-boosting"),
    ("HistGradientBoosting", "2E8B57", SK + "ensemble.html#histogram-based-gradient-boosting"),
    ("LightGBM", "2E8B57", "https://lightgbm.readthedocs.io/"),
    ("MLP", "2E8B57", SK + "neural_networks_supervised.html"),
    ("Linear / Ridge / Lasso", "2E8B57", SK + "linear_model.html"),
    ("Voting / Stacking", "2E8B57", SK + "ensemble.html#voting-classifier"),
]


def entete(lang):
    ci = f"{DEPOT}/actions/workflows/ci.yml"
    ligne1 = (
        f'<a href="{ci}"><img alt="CI" src="{ci}/badge.svg"></a> '
        '<a href="https://www.python.org/"><img alt="Python 3.10+" '
        'src="https://img.shields.io/badge/python-3.10%2B-3776AB?logo=python&logoColor=white"></a> '
        '<a href="https://docs.astral.sh/ruff/"><img alt="Ruff" '
        'src="https://img.shields.io/badge/lint-ruff-D7FF64"></a> '
        '<a href="README.fr.md"><img alt="Français" src="https://img.shields.io/badge/lang-FR-blue"></a> '
        '<a href="README.md"><img alt="English" src="https://img.shields.io/badge/lang-EN-red"></a>'
    )
    tag = {
        "en": "Obesity-level classification, weight estimation and a verification interface.",
        "fr": "Classification des niveaux d'obésité, estimation du poids et interface de vérification.",
    }[lang]
    tech = " ".join(badge(*t) for t in TECHNOLOGIES)
    mod = " ".join(badge(n, c, lien) for n, c, lien in MODELES)
    libelle = {"en": ("Technologies", "Models"), "fr": ("Technologies", "Modèles")}[lang]
    return f"""<div align="center">

# obesity-levels

**{tag}**

{ligne1}

<sub>{libelle[0]}</sub><br>
{tech}

<sub>{libelle[1]}</sub><br>
{mod}

</div>
"""


def slug(titre):
    s = re.sub(r"[^\w\s-]", "", titre.lower()).strip()
    return re.sub(r"\s+", "-", s)


def tableau_md(df):
    lignes = ["| " + " | ".join(map(str, df.columns)) + " |"]
    lignes.append("|" + "|".join("---" for _ in df.columns) + "|")
    lignes += ["| " + " | ".join(map(str, ligne)) + " |" for ligne in df.values]
    return "\n".join(lignes)


def charger():
    d = {}
    d["classif"] = pd.read_csv(R / "tableau_classification.csv")
    d["poids"] = pd.read_csv(R / "tableau_poids.csv")
    d["coh"] = pd.read_csv(R / "coherence.csv").set_index("portee")
    d["champ"] = json.loads((R / "champions.json").read_text(encoding="utf-8"))
    d["sc"] = pd.read_csv(R / "champions_synthetique_vs_collecte.csv").set_index("tache")
    clean = pd.read_csv(RACINE / "data" / "processed" / "clean.csv")
    d["n_clean"] = len(clean)
    d["part_synth"] = clean["is_synthetic_proxy"].mean()
    split = json.loads((RACINE / "data" / "processed" / "split_indices.json").read_text("utf-8"))
    d["n_train"], d["n_test"] = len(split["train"]), len(split["test"])
    return d


def tables(d, lang):
    nom = NOMS[lang]
    c = d["classif"]
    ordonne = pd.concat([c[~c["leakage_reference"]], c[c["leakage_reference"]]])
    t_classe = pd.DataFrame(
        {
            {"en": "Model", "fr": "Modèle"}[lang]: ordonne["modele"].map(nom),
            "F1 CV": ordonne["cv_f1_macro"].map("{:.3f}".format),
            "F1 test": ordonne["test_global_f1_macro"].map("{:.3f}".format),
            {"en": "F1 test synthetic", "fr": "F1 test synthétiques"}[lang]: ordonne[
                "test_synthetique_f1_macro"
            ].map("{:.3f}".format),
            {"en": "F1 test collected", "fr": "F1 test collectées"}[lang]: ordonne[
                "test_collecte_f1_macro"
            ].map("{:.3f}".format),
        }
    )
    p = d["poids"]
    t_poids = pd.DataFrame(
        {
            {"en": "Model", "fr": "Modèle"}[lang]: p["modele"].map(nom),
            "RMSE CV (kg)": p["cv_rmse"].map("{:.2f}".format),
            "RMSE test (kg)": p["test_global_rmse"].map("{:.2f}".format),
            {"en": "RMSE synthetic (kg)", "fr": "RMSE synthétiques (kg)"}[lang]: p[
                "test_synthetique_rmse"
            ].map("{:.2f}".format),
            {"en": "RMSE collected (kg)", "fr": "RMSE collectées (kg)"}[lang]: p[
                "test_collecte_rmse"
            ].map("{:.2f}".format),
        }
    )
    g = d["coh"]
    pct = "{:.1%}".format
    lignes = {
        "en": ["People", "Consistency (class via predicted BMI = predicted class)",
               "Accuracy, direct class", "Accuracy, class via predicted BMI",
               "Accuracy, class via true BMI (ceiling)"],
        "fr": ["Personnes", "Cohérence (classe via IMC prédit = classe prédite)",
               "Accuracy, classe directe", "Accuracy, classe via IMC prédit",
               "Accuracy, classe via IMC vrai (plafond)"],
    }[lang]  # fmt: skip
    cols = {"global": {"en": "All", "fr": "Toutes"}[lang],
            "synthetique": {"en": "Synthetic (proxy)", "fr": "Synthétiques (proxy)"}[lang],
            "collecte": {"en": "Collected (proxy)", "fr": "Collectées (proxy)"}[lang]}  # fmt: skip
    t_coh = pd.DataFrame(
        {
            cols[k]: [
                f"{int(g.loc[k, 'n'])}",
                pct(g.loc[k, "part_coherence"]),
                pct(g.loc[k, "accuracy_directe"]),
                pct(g.loc[k, "accuracy_via_imc_predit"]),
                pct(g.loc[k, "accuracy_via_imc_vrai"]),
            ]
            for k in cols
        },
        index=lignes,
    ).reset_index(names="")
    return tableau_md(t_classe), tableau_md(t_poids), tableau_md(t_coh)


TEXTE = {
    "en": {
        "toc": "Table of contents",
        "sections": ["Overview", "Highlights", "Data", "Results", "Interface", "MLflow",
                     "Project structure", "Getting started", "Quality", "Limitations",
                     "Future work", "Author"],
    },
    "fr": {
        "toc": "Sommaire",
        "sections": ["Présentation", "Points forts", "Données", "Résultats", "Interface",
                     "MLflow", "Structure du projet", "Démarrage", "Qualité", "Limites",
                     "Pistes d'amélioration", "Auteure"],
    },
}  # fmt: skip

STRUCTURE = """\
```text
obesity-levels/
├── config.yaml              # central configuration (seed 42, 70/30 split, paths, MLflow)
├── pyproject.toml           # package, dependencies, ruff and pytest settings
├── Makefile                 # data, train, evaluate, app, report, notebooks, lint, test
├── Dockerfile               # API/interface image (non-root, health check)
├── src/obesity/
│   ├── data.py              # UCI loading (offline CSV fallback) and cleaning
│   ├── exploration.py       # tables and figures for the exploration
│   ├── split.py             # the single stratified 70/30 split (indices saved)
│   ├── preprocessing.py     # inputs per task, preprocessor, reference columns
│   ├── classification.py    # classifiers, ensembles, leakage contrast run
│   ├── weight.py            # weight regressors, OLS (statsmodels)
│   ├── evaluation.py        # champions, ties, consistency, MLflow registry alias
│   ├── inference.py         # champions, datasets, predictions, metrics
│   ├── app.py               # Streamlit interface
│   ├── api.py               # FastAPI (/health, /predict/class, /predict/weight)
│   ├── rapport.py           # PDF report
│   └── tracking.py          # lightweight MLflow helpers
├── notebooks/               # 4 executed notebooks (French)
├── reports/                 # result tables (CSV), champions.json, rapport.pdf
├── figures/ · docs/images/  # figures and screenshots
├── tests/                   # pytest suite
└── .github/workflows/ci.yml # continuous integration
```
"""


def structure_fr(texte):
    traductions = {
        "central configuration (seed 42, 70/30 split, paths, MLflow)": "configuration centrale (graine 42, découpage 70/30, chemins, MLflow)",
        "package, dependencies, ruff and pytest settings": "paquet, dépendances, réglages ruff et pytest",
        "data, train, evaluate, app, report, notebooks, lint, test": "data, train, evaluate, app, report, notebooks, lint, test",
        "API/interface image (non-root, health check)": "image API/interface (non-root, contrôle de santé)",
        "UCI loading (offline CSV fallback) and cleaning": "chargement UCI (repli CSV hors ligne) et nettoyage",
        "tables and figures for the exploration": "tableaux et figures d'exploration",
        "the single stratified 70/30 split (indices saved)": "le découpage unique 70/30 stratifié (indices sauvegardés)",
        "inputs per task, preprocessor, reference columns": "entrées par tâche, préprocesseur, colonnes de référence",
        "classifiers, ensembles, leakage contrast run": "classifieurs, ensembles, run de contraste (fuite)",
        "weight regressors, OLS (statsmodels)": "régresseurs de poids, OLS (statsmodels)",
        "champions, ties, consistency, MLflow registry alias": "champions, égalités, cohérence, alias du registre MLflow",
        "champions, datasets, predictions, metrics": "champions, jeux de données, prédictions, métriques",
        "Streamlit interface": "interface Streamlit",
        "PDF report": "rapport PDF",
        "lightweight MLflow helpers": "outils MLflow légers",
        "4 executed notebooks (French)": "4 notebooks exécutés (en français)",
        "result tables (CSV), champions.json, rapport.pdf": "tableaux de résultats (CSV), champions.json, rapport.pdf",
        "figures and screenshots": "figures et captures d'écran",
        "pytest suite": "tests pytest",
        "continuous integration": "intégration continue",
    }
    for en, fr in traductions.items():
        texte = texte.replace(en, fr)
    return texte


def construire(lang):
    d = charger()
    t_classe, t_poids, t_coh = tables(d, lang)
    cc, cp, sc, g = d["champ"]["classe"], d["champ"]["poids"], d["sc"], d["coh"].loc["global"]
    nom = NOMS[lang]
    egal = ", ".join(nom[m] for m in cc["egalite_avec"]) or ("none" if lang == "en" else "aucune")
    pc = sc.loc["poids"]
    T = TEXTE[lang]
    sections = T["sections"]
    toc = "\n".join(f"{i + 1}. [{s}](#{slug(s)})" for i, s in enumerate(sections))
    fr = lang == "fr"
    autre = "README.md" if fr else "README.fr.md"
    commande_api = """curl -X POST http://localhost:8000/predict/weight -H "Content-Type: application/json" \\
  -d '{"Gender":"Male","Age":30,"Height":1.8,"family_history_with_overweight":"yes","FAVC":"no","FCVC":2,"NCP":3,"CAEC":"Sometimes","SMOKE":"no","CH2O":2,"SCC":"no","FAF":1,"TUE":1,"CALC":"no","MTRANS":"Walking"}'"""

    if fr:
        corps = f"""
## {sections[0]}

Ce projet part des données UCI « Estimation of Obesity Levels Based on Eating Habits and Physical Condition » (id 544) et va de bout en bout : préparation des données, comparaison de modèles, choix du meilleur selon une règle écrite à l'avance, puis une **interface** qui applique ce meilleur modèle à des personnes, prédit leur **classe** et leur **poids**, et **compare chaque poids prédit au poids original** pour juger la précision.

Le poids original n'est jamais supprimé, mais il n'est jamais donné au modèle de classe : la classe est définie par l'IMC (poids / taille²), donc lui donner le poids et la taille serait une fuite de données.

## {sections[1]}

- **Règles anti-fuite testées** : le modèle de classe n'utilise ni Weight ni Height ; le modèle de poids utilise Height mais jamais Weight ; le poids original est une colonne de référence qu'aucun code ne passe aux modèles (tests automatisés).
- **Un seul découpage** 70/30 stratifié (graine 42, {d["n_train"]} / {d["n_test"]} lignes), doublons supprimés avant, préprocesseur ajusté sur le train dans le même Pipeline que le modèle.
- **Champion choisi sur la validation croisée**, jamais sur le test ; les égalités (moins de 0,005 de F1) sont signalées. Les ensembles (vote, empilement) restent comparés mais ne peuvent pas être champion : leur score est biaisé à la hausse (décision prise après avoir vu les résultats).
- **Honnêteté sur les lignes synthétiques** : environ {d["part_synth"]:.0%} des lignes sont « synthétiques (proxy) ». Toute métrique est donnée globalement **et** séparément pour les lignes synthétiques et collectées.
- **Run de contraste** avec fuite pour mesurer l'effet de la triche (jamais retenu).
- Interface en français, API, image Docker, CI, rapport PDF généré par commande.

## {sections[2]}

- Source : UCI 544 via `ucimlrepo`, avec repli sur `data/raw/ObesityDataSet_raw_and_data_sinthetic.csv` sans réseau.
- Nettoyage : suppression des doublons (2 111 → {d["n_clean"]:,} lignes), arrondi à l'entier des échelles ordinales (FCVC, NCP, CH2O, FAF, TUE), fusion de `CALC = Always` dans `Frequently`.
- L'indicateur « synthétique (proxy) » est une **heuristique** : au moins une échelle ordinale non entière avant arrondi. Il sous-estime la part de lignes synthétiques et il est lié à la classe.
- Biais connu : `Obesity_Type_II` est presque exclusivement masculin et `Obesity_Type_III` presque exclusivement féminin. Il est mesuré et discuté, pas corrigé.

## {sections[3]}

**Champion de classe : {nom[cc["modele"]]}**, F1 macro de validation croisée **{cc["cv_f1_macro"]:.3f}**, test {cc["test_f1_macro"]:.3f}. Égalité avec : {egal}.
**Champion de poids : {nom[cp["modele"]]}**, RMSE de validation croisée **{cp["cv_rmse"]:.2f} kg**, test {cp["test_rmse"]:.2f} kg.

### Classification

{t_classe}

![Comparaison des modèles de classification](figures/comparatif_classification.png)

### Estimation du poids

{t_poids}

![Erreur de poids selon le type de ligne](figures/comparatif_poids.png)

### Le score global est trompeur

Le champion de poids fait **{pc["test_synthetique_rmse"]:.2f} kg** d'erreur (RMSE) sur les lignes synthétiques mais **{pc["test_collecte_rmse"]:.2f} kg** sur les lignes collectées ; le score global est de {pc["test_global_rmse"]:.2f} kg.

![Synthétique contre collecté](figures/synthetique_vs_collecte.png)

### Cohérence entre poids prédit et classe

{t_coh}

Passer par l'IMC prédit ({g["accuracy_via_imc_predit"]:.1%} d'accuracy) fait moins bien que la classification directe ({g["accuracy_directe"]:.1%}) : une erreur de quelques kilos suffit à changer de classe.

<p align="center">
<img src="figures/confusion_champion.png" alt="Matrice de confusion du champion" width="48%">
<img src="figures/nuage_champion_poids.png" alt="Poids prédit contre poids original" width="48%">
</p>

## {sections[4]}

Application Streamlit en français qui **charge automatiquement** les deux champions et permet de choisir le jeu prétraité (test par défaut, entraînement avec avertissement, toutes les données, ou CSV téléversé), éventuellement restreint aux lignes collectées (proxy). Pour chaque personne : classe prédite et confiance, poids prédit, IMC, **poids original** et **écart** ; vue d'ensemble avec explication de chaque figure ; métriques en colonnes toutes/synthétiques/collectées ; plus grands écarts ; saisie manuelle d'une personne. Pas de bouton de téléchargement.

![Accueil de l'interface](docs/images/interface_accueil.jpg)
![Vue d'ensemble de l'interface](docs/images/interface_vue_ensemble.jpg)

```powershell
streamlit run src/obesity/app.py
```

## {sections[5]}

Chaque modèle est un run MLflow (SQLite local) avec ses paramètres, ses métriques (globales, synthétiques, collectées), sa matrice de confusion et le modèle signé ; tags `git_commit`, `dataset_hash`, `split_seed`, `leakage_reference`. Les champions sont enregistrés dans le registre (`obesity-levels-classe` et `obesity-levels-poids`) avec l'alias `champion`. Relancer l'entraînement sur une base déjà remplie est refusé sans `--reinitialiser`.

![Runs MLflow](docs/images/mlflow_runs.png)

```powershell
mlflow ui --backend-store-uri sqlite:///mlflow.db
```

## {sections[6]}

{structure_fr(STRUCTURE)}
## {sections[7]}

Windows (PowerShell) ; Python 3.10 ou plus.

```powershell
git clone {DEPOT}.git
cd obesity-levels
python -m venv .venv
.venv\\Scripts\\Activate.ps1
pip install -e ".[dev]"
```

Pipeline complet (`make` ou les commandes équivalentes) :

```powershell
python -m obesity.data
python -m obesity.preprocessing
python -m obesity.classification --reinitialiser
python -m obesity.weight --reinitialiser
python -m obesity.evaluation
python -m obesity.resultats_figures
python -m obesity.rapport          # reports/rapport.pdf
python scripts/construire_notebooks.py
```

API et Docker (les modèles doivent être entraînés avant la construction de l'image) :

```powershell
uvicorn obesity.api:app --port 8000
docker build -t obesity-levels .
docker run -p 8000:8000 obesity-levels
```

```bash
{commande_api}
```

`/predict/class` n'accepte ni `Height` ni `Weight` ; `/predict/weight` exige `Height` et refuse `Weight` (réponse 422).

## {sections[8]}

- `ruff check .` et `ruff format --check .` ; `pytest` (fuite, découpage, préprocesseur ajusté sur le train, champion, interface, API, notebooks, rapport).
- Intégration continue GitHub Actions : lint, données, entraînement, tests, rapport, puis construction et contrôle de l'image Docker.
- Docker ne fonctionne pas sur la machine de développement : l'image est validée par la CI et, en plus, lors d'un test manuel dans un GitHub Codespace (Docker 29.9.2, modèles entraînés dans un conteneur `python:3.11`, mêmes chiffres qu'en local) :

| Vérification | Résultat |
|---|---|
| `GET /health` | `statut: ok`, champions chargés (à ce moment-là `vote_top3` en classe, remplacé depuis par `hist_gradient_boosting` ; `foret_aleatoire` en poids) |
| `POST /predict/weight` (homme, 30 ans, 1,80 m) | poids prédit 91,9 kg, IMC 28,4 |
| Utilisateur dans le conteneur | UID 10001 (pas root) |
| Healthcheck Docker | `healthy` |

## {sections[9]}

- Le proxy « synthétique » est une heuristique ; les métriques sur les lignes collectées reposent sur peu de personnes et sont bruitées.
- Les lignes synthétiques du test ressemblent à des lignes vues à l'entraînement (voisins SMOTE) : leur score est probablement flatteur (hypothèse non testée).
- Les scores de validation croisée des ensembles sont un peu optimistes (hyperparamètres des membres choisis sur les mêmes plis) : c'est pourquoi ils sont exclus du titre de champion, une décision prise après avoir vu les résultats.
- Biais de genre mesuré, pas corrigé ; grilles d'hyperparamètres petites ; pas de choix libre du modèle dans l'interface.
- Outil pédagogique, non validé médicalement.

## {sections[10]}

Évaluer sur de nouvelles données réellement collectées, découper par groupes pour éviter les voisins SMOTE de part et d'autre, corriger le biais de genre, tester une régression ordinale, permettre le choix du modèle dans l'interface.

## {sections[11]}

**Salma Hanabal** ([@salmahanabal](https://github.com/salmahanabal)). Rapport signé HANABAL Salma.

<p align="right"><a href="{autre}">English version</a></p>
"""
    else:
        corps = f"""
## {sections[0]}

This project starts from the UCI dataset "Estimation of Obesity Levels Based on Eating Habits and Physical Condition" (id 544) and goes end to end: data preparation, model comparison, choice of the best model with a rule written in advance, then an **interface** that applies the best model to people, predicts their **class** and **weight**, and **compares each predicted weight with the original weight** to judge accuracy.

The original weight is never deleted, but it is never given to the class model: the class is defined by BMI (weight / height²), so giving it weight and height would be data leakage.

## {sections[1]}

- **Tested anti-leakage rules**: the class model uses neither Weight nor Height; the weight model uses Height but never Weight; the original weight is a reference column that no code passes to the models (automated tests).
- **A single** stratified 70/30 split (seed 42, {d["n_train"]} / {d["n_test"]} rows), duplicates removed before, preprocessor fitted on the train set inside the same Pipeline as the model.
- **Champion chosen on cross-validation**, never on the test set; ties (less than 0.005 F1) are flagged. Ensembles (vote, stacking) are still compared but cannot be champion: their score is biased upward (decision taken after seeing the results).
- **Honesty about synthetic rows**: about {d["part_synth"]:.0%} of rows are "synthetic (proxy)". Every metric is given overall **and** separately for synthetic and collected rows.
- A **contrast run** with leakage measures the effect of cheating (never kept).
- French interface, API, Docker image, CI, PDF report generated by a command.

## {sections[2]}

- Source: UCI 544 through `ucimlrepo`, falling back to `data/raw/ObesityDataSet_raw_and_data_sinthetic.csv` offline.
- Cleaning: duplicates removed (2,111 → {d["n_clean"]:,} rows), ordinal scales (FCVC, NCP, CH2O, FAF, TUE) rounded to integers, `CALC = Always` merged into `Frequently`.
- The "synthetic (proxy)" flag is a **heuristic**: at least one non-integer ordinal scale before rounding. It under-estimates the share of synthetic rows and is related to the class.
- Known bias: `Obesity_Type_II` is almost only male and `Obesity_Type_III` almost only female. It is measured and discussed, not corrected.

## {sections[3]}

**Class champion: {nom[cc["modele"]]}**, cross-validated macro F1 **{cc["cv_f1_macro"]:.3f}**, test {cc["test_f1_macro"]:.3f}. Tie with: {egal}.
**Weight champion: {nom[cp["modele"]]}**, cross-validated RMSE **{cp["cv_rmse"]:.2f} kg**, test {cp["test_rmse"]:.2f} kg.

### Classification

{t_classe}

![Classification model comparison](figures/comparatif_classification.png)

### Weight estimation

{t_poids}

![Weight error by row type](figures/comparatif_poids.png)

### The overall score is misleading

The weight champion makes **{pc["test_synthetique_rmse"]:.2f} kg** of error (RMSE) on synthetic rows but **{pc["test_collecte_rmse"]:.2f} kg** on collected rows; the overall score is {pc["test_global_rmse"]:.2f} kg.

![Synthetic versus collected](figures/synthetique_vs_collecte.png)

### Consistency between predicted weight and class

{t_coh}

Going through the predicted BMI ({g["accuracy_via_imc_predit"]:.1%} accuracy) does worse than direct classification ({g["accuracy_directe"]:.1%}): an error of a few kilos is enough to change class.

<p align="center">
<img src="figures/confusion_champion.png" alt="Champion confusion matrix" width="48%">
<img src="figures/nuage_champion_poids.png" alt="Predicted versus original weight" width="48%">
</p>

## {sections[4]}

A French Streamlit app that **automatically loads** the two champions and lets you pick the preprocessed dataset (test by default, training with a warning, all data, or an uploaded CSV), optionally restricted to collected (proxy) rows. For each person: predicted class and confidence, predicted weight, BMI, **original weight** and **gap**; an overview with an explanation for each figure; metrics in all/synthetic/collected columns; largest gaps; manual entry of one person. No download button.

![Interface home](docs/images/interface_accueil.jpg)
![Interface overview](docs/images/interface_vue_ensemble.jpg)

```powershell
streamlit run src/obesity/app.py
```

## {sections[5]}

Each model is an MLflow run (local SQLite) with its parameters, metrics (overall, synthetic, collected), confusion matrix and signed model; tags `git_commit`, `dataset_hash`, `split_seed`, `leakage_reference`. Champions are registered (`obesity-levels-classe` and `obesity-levels-poids`) with the `champion` alias. Re-running training on a populated database is refused without `--reinitialiser`.

![MLflow runs](docs/images/mlflow_runs.png)

```powershell
mlflow ui --backend-store-uri sqlite:///mlflow.db
```

## {sections[6]}

{STRUCTURE}
## {sections[7]}

Windows (PowerShell); Python 3.10 or later.

```powershell
git clone {DEPOT}.git
cd obesity-levels
python -m venv .venv
.venv\\Scripts\\Activate.ps1
pip install -e ".[dev]"
```

Full pipeline (`make` or the equivalent commands):

```powershell
python -m obesity.data
python -m obesity.preprocessing
python -m obesity.classification --reinitialiser
python -m obesity.weight --reinitialiser
python -m obesity.evaluation
python -m obesity.resultats_figures
python -m obesity.rapport          # reports/rapport.pdf
python scripts/construire_notebooks.py
```

API and Docker (models must be trained before building the image):

```powershell
uvicorn obesity.api:app --port 8000
docker build -t obesity-levels .
docker run -p 8000:8000 obesity-levels
```

```bash
{commande_api}
```

`/predict/class` accepts neither `Height` nor `Weight`; `/predict/weight` requires `Height` and rejects `Weight` (422 response).

## {sections[8]}

- `ruff check .` and `ruff format --check .`; `pytest` (leakage, split, preprocessor fitted on train, champion, interface, API, notebooks, report).
- GitHub Actions continuous integration: lint, data, training, tests, report, then Docker image build and health check.
- Docker does not run on the development machine: the image is validated by CI and, in addition, by a manual test in a GitHub Codespace (Docker 29.9.2, models trained in a `python:3.11` container, same numbers as locally):

| Check | Result |
|---|---|
| `GET /health` | `statut: ok`, champions loaded (at that time `vote_top3` for class, since replaced by `hist_gradient_boosting`; `foret_aleatoire` for weight) |
| `POST /predict/weight` (male, 30 years old, 1.80 m) | predicted weight 91.9 kg, BMI 28.4 |
| User inside the container | UID 10001 (not root) |
| Docker healthcheck | `healthy` |

## {sections[9]}

- The "synthetic" proxy is a heuristic; metrics on collected rows rest on few people and are noisy.
- Synthetic test rows resemble rows seen during training (SMOTE neighbours): their score is probably flattering (untested hypothesis).
- Cross-validation scores of the ensembles are slightly optimistic (member hyperparameters chosen on the same folds): this is why they are excluded from the champion title, a decision taken after seeing the results.
- Gender bias measured, not corrected; small hyperparameter grids; no free model choice in the interface.
- Educational tool, not medically validated.

## {sections[10]}

Evaluate on newly collected data, split by groups to avoid SMOTE neighbours on both sides, correct the gender bias, try an ordinal regression, allow model choice in the interface.

## {sections[11]}

**Salma Hanabal** ([@salmahanabal](https://github.com/salmahanabal)). Report signed HANABAL Salma.

<p align="right"><a href="{autre}">Version française</a></p>
"""
    return f"""{entete(lang)}
## {T["toc"]}

{toc}
{corps}"""


if __name__ == "__main__":
    (RACINE / "README.md").write_text(construire("en"), encoding="utf-8", newline="\n")
    (RACINE / "README.fr.md").write_text(construire("fr"), encoding="utf-8", newline="\n")
    print("README.md et README.fr.md générés")
