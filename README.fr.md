<div align="center">

# obesity-levels

**Classification des niveaux d'obésité, estimation du poids et interface de vérification.**

<a href="https://github.com/salmahanabal/obesity-levels/actions/workflows/ci.yml"><img alt="CI" src="https://github.com/salmahanabal/obesity-levels/actions/workflows/ci.yml/badge.svg"></a> <a href="https://www.python.org/"><img alt="Python 3.10+" src="https://img.shields.io/badge/python-3.10%2B-3776AB?logo=python&logoColor=white"></a> <a href="https://docs.astral.sh/ruff/"><img alt="Ruff" src="https://img.shields.io/badge/lint-ruff-D7FF64"></a> <a href="README.fr.md"><img alt="Français" src="https://img.shields.io/badge/lang-FR-blue"></a> <a href="README.md"><img alt="English" src="https://img.shields.io/badge/lang-EN-red"></a>

<sub>Technologies</sub><br>
<a href="https://www.python.org/"><img alt="Python" src="https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white"></a> <a href="https://pandas.pydata.org/"><img alt="pandas" src="https://img.shields.io/badge/pandas-150458?logo=pandas&logoColor=white"></a> <a href="https://numpy.org/"><img alt="NumPy" src="https://img.shields.io/badge/NumPy-013243?logo=numpy&logoColor=white"></a> <a href="https://scikit-learn.org/"><img alt="scikit-learn" src="https://img.shields.io/badge/scikit--learn-F7931E?logo=scikit-learn&logoColor=white"></a> <a href="https://www.statsmodels.org/"><img alt="statsmodels" src="https://img.shields.io/badge/statsmodels-4C72B0"></a> <a href="https://mlflow.org/"><img alt="MLflow" src="https://img.shields.io/badge/MLflow-0194E2?logo=mlflow&logoColor=white"></a> <a href="https://streamlit.io/"><img alt="Streamlit" src="https://img.shields.io/badge/Streamlit-FF4B4B?logo=streamlit&logoColor=white"></a> <a href="https://fastapi.tiangolo.com/"><img alt="FastAPI" src="https://img.shields.io/badge/FastAPI-009688?logo=fastapi&logoColor=white"></a> <a href="https://www.docker.com/"><img alt="Docker" src="https://img.shields.io/badge/Docker-2496ED?logo=docker&logoColor=white"></a> <a href="https://pytest.org/"><img alt="pytest" src="https://img.shields.io/badge/pytest-0A9EDC?logo=pytest&logoColor=white"></a> <a href="https://docs.astral.sh/ruff/"><img alt="Ruff" src="https://img.shields.io/badge/Ruff-D7FF64?logo=ruff&logoColor=white"></a> <a href="https://jupyter.org/"><img alt="Jupyter" src="https://img.shields.io/badge/Jupyter-F37626?logo=jupyter&logoColor=white"></a> <a href="https://www.reportlab.com/"><img alt="ReportLab" src="https://img.shields.io/badge/ReportLab-B22222"></a> <a href="https://github.com/features/actions"><img alt="GitHub Actions" src="https://img.shields.io/badge/GitHub_Actions-2088FF?logo=githubactions&logoColor=white"></a>

<sub>Modèles</sub><br>
<a href="https://scikit-learn.org/stable/modules/tree.html"><img alt="Decision tree" src="https://img.shields.io/badge/Decision_tree-2E8B57"></a> <a href="https://scikit-learn.org/stable/modules/neighbors.html"><img alt="KNN" src="https://img.shields.io/badge/KNN-2E8B57"></a> <a href="https://scikit-learn.org/stable/modules/svm.html"><img alt="SVM / SVR" src="https://img.shields.io/badge/SVM_/_SVR-2E8B57"></a> <a href="https://scikit-learn.org/stable/modules/ensemble.html#random-forests"><img alt="Random forest" src="https://img.shields.io/badge/Random_forest-2E8B57"></a> <a href="https://scikit-learn.org/stable/modules/ensemble.html#gradient-boosting"><img alt="Gradient boosting" src="https://img.shields.io/badge/Gradient_boosting-2E8B57"></a> <a href="https://scikit-learn.org/stable/modules/ensemble.html#histogram-based-gradient-boosting"><img alt="HistGradientBoosting" src="https://img.shields.io/badge/HistGradientBoosting-2E8B57"></a> <a href="https://lightgbm.readthedocs.io/"><img alt="LightGBM" src="https://img.shields.io/badge/LightGBM-2E8B57"></a> <a href="https://scikit-learn.org/stable/modules/neural_networks_supervised.html"><img alt="MLP" src="https://img.shields.io/badge/MLP-2E8B57"></a> <a href="https://scikit-learn.org/stable/modules/linear_model.html"><img alt="Linear / Ridge / Lasso" src="https://img.shields.io/badge/Linear_/_Ridge_/_Lasso-2E8B57"></a> <a href="https://scikit-learn.org/stable/modules/ensemble.html#voting-classifier"><img alt="Voting / Stacking" src="https://img.shields.io/badge/Voting_/_Stacking-2E8B57"></a>

</div>

## Sommaire

1. [Présentation](#présentation)
2. [Points forts](#points-forts)
3. [Données](#données)
4. [Résultats](#résultats)
5. [Interface](#interface)
6. [MLflow](#mlflow)
7. [Structure du projet](#structure-du-projet)
8. [Démarrage](#démarrage)
9. [Qualité](#qualité)
10. [Limites](#limites)
11. [Pistes d'amélioration](#pistes-damélioration)
12. [Auteure](#auteure)

## Présentation

Ce projet part des données UCI « Estimation of Obesity Levels Based on Eating Habits and Physical Condition » (id 544) et va de bout en bout : préparation des données, comparaison de modèles, choix du meilleur selon une règle écrite à l'avance, puis une **interface** qui applique ce meilleur modèle à des personnes, prédit leur **classe** et leur **poids**, et **compare chaque poids prédit au poids original** pour juger la précision.

Le poids original n'est jamais supprimé, mais il n'est jamais donné au modèle de classe : la classe est définie par l'IMC (poids / taille²), donc lui donner le poids et la taille serait une fuite de données.

## Points forts

- **Règles anti-fuite testées** : le modèle de classe n'utilise ni Weight ni Height ; le modèle de poids utilise Height mais jamais Weight ; le poids original est une colonne de référence qu'aucun code ne passe aux modèles (tests automatisés).
- **Un seul découpage** 70/30 stratifié (graine 42, 1460 / 627 lignes), doublons supprimés avant, préprocesseur ajusté sur le train dans le même Pipeline que le modèle.
- **Champion choisi sur la validation croisée**, jamais sur le test ; les égalités (moins de 0,005 de F1) sont signalées. Les ensembles (vote, empilement) restent comparés mais ne peuvent pas être champion : leur score est biaisé à la hausse (décision prise après avoir vu les résultats).
- **Honnêteté sur les lignes synthétiques** : environ 76% des lignes sont « synthétiques (proxy) ». Toute métrique est donnée globalement **et** séparément pour les lignes synthétiques et collectées.
- **Run de contraste** avec fuite pour mesurer l'effet de la triche (jamais retenu).
- Interface en français, API, image Docker, CI, rapport PDF généré par commande.

## Données

- Source : UCI 544 via `ucimlrepo`, avec repli sur `data/raw/ObesityDataSet_raw_and_data_sinthetic.csv` sans réseau.
- Nettoyage : suppression des doublons (2 111 → 2,087 lignes), arrondi à l'entier des échelles ordinales (FCVC, NCP, CH2O, FAF, TUE), fusion de `CALC = Always` dans `Frequently`.
- L'indicateur « synthétique (proxy) » est une **heuristique** : au moins une échelle ordinale non entière avant arrondi. Il sous-estime la part de lignes synthétiques et il est lié à la classe.
- Biais connu : `Obesity_Type_II` est presque exclusivement masculin et `Obesity_Type_III` presque exclusivement féminin. Il est mesuré et discuté, pas corrigé.

## Résultats

**Champion de classe : Gradient boosting par histogrammes**, F1 macro de validation croisée **0.796**, test 0.784. Égalité avec : Vote des 3 meilleurs, Empilement des 3 meilleurs.
**Champion de poids : Forêt aléatoire**, RMSE de validation croisée **9.08 kg**, test 9.58 kg.

### Classification

| Modèle | F1 CV | F1 test | F1 test synthétiques | F1 test collectées |
|---|---|---|---|---|
| Vote des 3 meilleurs | 0.800 | 0.789 | 0.747 | 0.420 |
| Empilement des 3 meilleurs | 0.799 | 0.801 | 0.756 | 0.416 |
| Gradient boosting par histogrammes | 0.796 | 0.784 | 0.744 | 0.398 |
| LightGBM | 0.787 | 0.776 | 0.730 | 0.389 |
| Forêt aléatoire | 0.784 | 0.777 | 0.745 | 0.386 |
| Gradient boosting | 0.760 | 0.760 | 0.701 | 0.412 |
| SVM | 0.756 | 0.744 | 0.719 | 0.336 |
| Réseau de neurones MLP | 0.736 | 0.732 | 0.724 | 0.295 |
| Arbre de décision | 0.705 | 0.682 | 0.678 | 0.301 |
| K plus proches voisins | 0.704 | 0.688 | 0.683 | 0.315 |
| Forêt aléatoire AVEC fuite (contraste, jamais retenue) | 0.932 | 0.937 | 0.850 | 0.628 |

![Comparaison des modèles de classification](figures/comparatif_classification.png)

### Estimation du poids

| Modèle | RMSE CV (kg) | RMSE test (kg) | RMSE synthétiques (kg) | RMSE collectées (kg) |
|---|---|---|---|---|
| Forêt aléatoire | 9.08 | 9.58 | 6.81 | 15.09 |
| Réseau de neurones MLP | 10.09 | 11.01 | 7.88 | 17.28 |
| SVR | 10.17 | 11.90 | 9.55 | 17.09 |
| Gradient boosting | 11.63 | 12.12 | 10.53 | 15.95 |
| Ridge | 17.68 | 17.98 | 17.91 | 18.21 |
| Lasso | 17.69 | 17.99 | 17.94 | 18.15 |
| Régression linéaire | 17.70 | 18.02 | 17.87 | 18.44 |

![Erreur de poids selon le type de ligne](figures/comparatif_poids.png)

### Le score global est trompeur

Le champion de poids fait **6.81 kg** d'erreur (RMSE) sur les lignes synthétiques mais **15.09 kg** sur les lignes collectées ; le score global est de 9.58 kg.

![Synthétique contre collecté](figures/synthetique_vs_collecte.png)

### Cohérence entre poids prédit et classe

|  | Toutes | Synthétiques (proxy) | Collectées (proxy) |
|---|---|---|---|
| Personnes | 627 | 470 | 157 |
| Cohérence (classe via IMC prédit = classe prédite) | 62.0% | 66.0% | 50.3% |
| Accuracy, classe directe | 78.8% | 87.0% | 54.1% |
| Accuracy, classe via IMC prédit | 61.6% | 67.2% | 44.6% |
| Accuracy, classe via IMC vrai (plafond) | 93.8% | 91.9% | 99.4% |

Passer par l'IMC prédit (61.6% d'accuracy) fait moins bien que la classification directe (78.8%) : une erreur de quelques kilos suffit à changer de classe.

<p align="center">
<img src="figures/confusion_champion.png" alt="Matrice de confusion du champion" width="48%">
<img src="figures/nuage_champion_poids.png" alt="Poids prédit contre poids original" width="48%">
</p>

## Interface

Application Streamlit en français qui **charge automatiquement** les deux champions et permet de choisir le jeu prétraité (test par défaut, entraînement avec avertissement, toutes les données, ou CSV téléversé), éventuellement restreint aux lignes collectées (proxy). Pour chaque personne : classe prédite et confiance, poids prédit, IMC, **poids original** et **écart** ; vue d'ensemble avec explication de chaque figure ; métriques en colonnes toutes/synthétiques/collectées ; plus grands écarts ; saisie manuelle d'une personne. Pas de bouton de téléchargement.

![Accueil de l'interface](docs/images/interface_accueil.jpg)
![Vue d'ensemble de l'interface](docs/images/interface_vue_ensemble.jpg)

```powershell
streamlit run src/obesity/app.py
```

## MLflow

Chaque modèle est un run MLflow (SQLite local) avec ses paramètres, ses métriques (globales, synthétiques, collectées), sa matrice de confusion et le modèle signé ; tags `git_commit`, `dataset_hash`, `split_seed`, `leakage_reference`. Les champions sont enregistrés dans le registre (`obesity-levels-classe` et `obesity-levels-poids`) avec l'alias `champion`. Relancer l'entraînement sur une base déjà remplie est refusé sans `--reinitialiser`.

![Runs MLflow](docs/images/mlflow_runs.png)

```powershell
mlflow ui --backend-store-uri sqlite:///mlflow.db
```

## Structure du projet

```text
obesity-levels/
├── config.yaml              # configuration centrale (graine 42, découpage 70/30, chemins, MLflow)
├── pyproject.toml           # paquet, dépendances, réglages ruff et pytest
├── Makefile                 # data, train, evaluate, app, report, notebooks, lint, test
├── Dockerfile               # image API/interface (non-root, contrôle de santé)
├── src/obesity/
│   ├── data.py              # chargement UCI (repli CSV hors ligne) et nettoyage
│   ├── exploration.py       # tableaux et figures d'exploration
│   ├── split.py             # le découpage unique 70/30 stratifié (indices sauvegardés)
│   ├── preprocessing.py     # entrées par tâche, préprocesseur, colonnes de référence
│   ├── classification.py    # classifieurs, ensembles, run de contraste (fuite)
│   ├── weight.py            # régresseurs de poids, OLS (statsmodels)
│   ├── evaluation.py        # champions, égalités, cohérence, alias du registre MLflow
│   ├── inference.py         # champions, jeux de données, prédictions, métriques
│   ├── app.py               # interface Streamlit
│   ├── api.py               # FastAPI (/health, /predict/class, /predict/weight)
│   ├── rapport.py           # rapport PDF
│   └── tracking.py          # outils MLflow légers
├── notebooks/               # 4 notebooks exécutés (en français)
├── reports/                 # tableaux de résultats (CSV), champions.json, rapport.pdf
├── figures/ · docs/images/  # figures et captures d'écran
├── tests/                   # tests pytest
└── .github/workflows/ci.yml # intégration continue
```

## Démarrage

Windows (PowerShell) ; Python 3.10 ou plus.

```powershell
git clone https://github.com/salmahanabal/obesity-levels.git
cd obesity-levels
python -m venv .venv
.venv\Scripts\Activate.ps1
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
curl -X POST http://localhost:8000/predict/weight -H "Content-Type: application/json" \
  -d '{"Gender":"Male","Age":30,"Height":1.8,"family_history_with_overweight":"yes","FAVC":"no","FCVC":2,"NCP":3,"CAEC":"Sometimes","SMOKE":"no","CH2O":2,"SCC":"no","FAF":1,"TUE":1,"CALC":"no","MTRANS":"Walking"}'
```

`/predict/class` n'accepte ni `Height` ni `Weight` ; `/predict/weight` exige `Height` et refuse `Weight` (réponse 422).

## Qualité

- `ruff check .` et `ruff format --check .` ; `pytest` (fuite, découpage, préprocesseur ajusté sur le train, champion, interface, API, notebooks, rapport).
- Intégration continue GitHub Actions : lint, données, entraînement, tests, rapport, puis construction et contrôle de l'image Docker.
- Docker ne fonctionne pas sur la machine de développement : l'image est validée par la CI et, en plus, lors d'un test manuel dans un GitHub Codespace (Docker 29.9.2, modèles entraînés dans un conteneur `python:3.11`, mêmes chiffres qu'en local) :

| Vérification | Résultat |
|---|---|
| `GET /health` | `statut: ok`, champions chargés (à ce moment-là `vote_top3` en classe, remplacé depuis par `hist_gradient_boosting` ; `foret_aleatoire` en poids) |
| `POST /predict/weight` (homme, 30 ans, 1,80 m) | poids prédit 91,9 kg, IMC 28,4 |
| Utilisateur dans le conteneur | UID 10001 (pas root) |
| Healthcheck Docker | `healthy` |

## Limites

- Le proxy « synthétique » est une heuristique ; les métriques sur les lignes collectées reposent sur peu de personnes et sont bruitées.
- Les lignes synthétiques du test ressemblent à des lignes vues à l'entraînement (voisins SMOTE) : leur score est probablement flatteur (hypothèse non testée).
- Les scores de validation croisée des ensembles sont un peu optimistes (hyperparamètres des membres choisis sur les mêmes plis) : c'est pourquoi ils sont exclus du titre de champion, une décision prise après avoir vu les résultats.
- Biais de genre mesuré, pas corrigé ; grilles d'hyperparamètres petites ; pas de choix libre du modèle dans l'interface.
- Outil pédagogique, non validé médicalement.

## Pistes d'amélioration

Évaluer sur de nouvelles données réellement collectées, découper par groupes pour éviter les voisins SMOTE de part et d'autre, corriger le biais de genre, tester une régression ordinale, permettre le choix du modèle dans l'interface.

## Auteure

**Salma Hanabal** ([@salmahanabal](https://github.com/salmahanabal)). Rapport signé HANABAL Salma.

<p align="right"><a href="README.md">English version</a></p>
