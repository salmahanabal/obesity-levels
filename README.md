<div align="center">

# obesity-levels

**Obesity-level classification, weight estimation and a verification interface.**

<a href="https://github.com/salmahanabal/obesity-levels/actions/workflows/ci.yml"><img alt="CI" src="https://github.com/salmahanabal/obesity-levels/actions/workflows/ci.yml/badge.svg"></a> <a href="https://www.python.org/"><img alt="Python 3.10+" src="https://img.shields.io/badge/python-3.10%2B-3776AB?logo=python&logoColor=white"></a> <a href="https://docs.astral.sh/ruff/"><img alt="Ruff" src="https://img.shields.io/badge/lint-ruff-D7FF64"></a> <a href="README.fr.md"><img alt="Français" src="https://img.shields.io/badge/lang-FR-blue"></a> <a href="README.md"><img alt="English" src="https://img.shields.io/badge/lang-EN-red"></a>

<sub>Technologies</sub><br>
<a href="https://www.python.org/"><img alt="Python" src="https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white"></a> <a href="https://pandas.pydata.org/"><img alt="pandas" src="https://img.shields.io/badge/pandas-150458?logo=pandas&logoColor=white"></a> <a href="https://numpy.org/"><img alt="NumPy" src="https://img.shields.io/badge/NumPy-013243?logo=numpy&logoColor=white"></a> <a href="https://scikit-learn.org/"><img alt="scikit-learn" src="https://img.shields.io/badge/scikit--learn-F7931E?logo=scikit-learn&logoColor=white"></a> <a href="https://www.statsmodels.org/"><img alt="statsmodels" src="https://img.shields.io/badge/statsmodels-4C72B0"></a> <a href="https://mlflow.org/"><img alt="MLflow" src="https://img.shields.io/badge/MLflow-0194E2?logo=mlflow&logoColor=white"></a> <a href="https://streamlit.io/"><img alt="Streamlit" src="https://img.shields.io/badge/Streamlit-FF4B4B?logo=streamlit&logoColor=white"></a> <a href="https://fastapi.tiangolo.com/"><img alt="FastAPI" src="https://img.shields.io/badge/FastAPI-009688?logo=fastapi&logoColor=white"></a> <a href="https://www.docker.com/"><img alt="Docker" src="https://img.shields.io/badge/Docker-2496ED?logo=docker&logoColor=white"></a> <a href="https://pytest.org/"><img alt="pytest" src="https://img.shields.io/badge/pytest-0A9EDC?logo=pytest&logoColor=white"></a> <a href="https://docs.astral.sh/ruff/"><img alt="Ruff" src="https://img.shields.io/badge/Ruff-D7FF64?logo=ruff&logoColor=white"></a> <a href="https://jupyter.org/"><img alt="Jupyter" src="https://img.shields.io/badge/Jupyter-F37626?logo=jupyter&logoColor=white"></a> <a href="https://www.reportlab.com/"><img alt="ReportLab" src="https://img.shields.io/badge/ReportLab-B22222"></a> <a href="https://github.com/features/actions"><img alt="GitHub Actions" src="https://img.shields.io/badge/GitHub_Actions-2088FF?logo=githubactions&logoColor=white"></a>

<sub>Models</sub><br>
<a href="https://scikit-learn.org/stable/modules/tree.html"><img alt="Decision tree" src="https://img.shields.io/badge/Decision_tree-2E8B57"></a> <a href="https://scikit-learn.org/stable/modules/neighbors.html"><img alt="KNN" src="https://img.shields.io/badge/KNN-2E8B57"></a> <a href="https://scikit-learn.org/stable/modules/svm.html"><img alt="SVM / SVR" src="https://img.shields.io/badge/SVM_/_SVR-2E8B57"></a> <a href="https://scikit-learn.org/stable/modules/ensemble.html#random-forests"><img alt="Random forest" src="https://img.shields.io/badge/Random_forest-2E8B57"></a> <a href="https://scikit-learn.org/stable/modules/ensemble.html#gradient-boosting"><img alt="Gradient boosting" src="https://img.shields.io/badge/Gradient_boosting-2E8B57"></a> <a href="https://scikit-learn.org/stable/modules/ensemble.html#histogram-based-gradient-boosting"><img alt="HistGradientBoosting" src="https://img.shields.io/badge/HistGradientBoosting-2E8B57"></a> <a href="https://lightgbm.readthedocs.io/"><img alt="LightGBM" src="https://img.shields.io/badge/LightGBM-2E8B57"></a> <a href="https://scikit-learn.org/stable/modules/neural_networks_supervised.html"><img alt="MLP" src="https://img.shields.io/badge/MLP-2E8B57"></a> <a href="https://scikit-learn.org/stable/modules/linear_model.html"><img alt="Linear / Ridge / Lasso" src="https://img.shields.io/badge/Linear_/_Ridge_/_Lasso-2E8B57"></a> <a href="https://scikit-learn.org/stable/modules/ensemble.html#voting-classifier"><img alt="Voting / Stacking" src="https://img.shields.io/badge/Voting_/_Stacking-2E8B57"></a>

</div>

## Table of contents

1. [Overview](#overview)
2. [Highlights](#highlights)
3. [Data](#data)
4. [Results](#results)
5. [Interface](#interface)
6. [MLflow](#mlflow)
7. [Project structure](#project-structure)
8. [Getting started](#getting-started)
9. [Quality](#quality)
10. [Limitations](#limitations)
11. [Future work](#future-work)
12. [Author](#author)

## Overview

This project starts from the UCI dataset "Estimation of Obesity Levels Based on Eating Habits and Physical Condition" (id 544) and goes end to end: data preparation, model comparison, choice of the best model with a rule written in advance, then an **interface** that applies the best model to people, predicts their **class** and **weight**, and **compares each predicted weight with the original weight** to judge accuracy.

The original weight is never deleted, but it is never given to the class model: the class is defined by BMI (weight / height²), so giving it weight and height would be data leakage.

## Highlights

- **Tested anti-leakage rules**: the class model uses neither Weight nor Height; the weight model uses Height but never Weight; the original weight is a reference column that no code passes to the models (automated tests).
- **A single** stratified 70/30 split (seed 42, 1460 / 627 rows), duplicates removed before, preprocessor fitted on the train set inside the same Pipeline as the model.
- **Champion chosen on cross-validation**, never on the test set; ties (less than 0.005 F1) are flagged. Ensembles (vote, stacking) are still compared but cannot be champion: their score is biased upward (decision taken after seeing the results).
- **Honesty about synthetic rows**: about 76% of rows are "synthetic (proxy)". Every metric is given overall **and** separately for synthetic and collected rows.
- A **contrast run** with leakage measures the effect of cheating (never kept).
- French interface, API, Docker image, CI, PDF report generated by a command.

## Data

- Source: UCI 544 through `ucimlrepo`, falling back to `data/raw/ObesityDataSet_raw_and_data_sinthetic.csv` offline.
- Cleaning: duplicates removed (2,111 → 2,087 rows), ordinal scales (FCVC, NCP, CH2O, FAF, TUE) rounded to integers, `CALC = Always` merged into `Frequently`.
- The "synthetic (proxy)" flag is a **heuristic**: at least one non-integer ordinal scale before rounding. It under-estimates the share of synthetic rows and is related to the class.
- Known bias: `Obesity_Type_II` is almost only male and `Obesity_Type_III` almost only female. It is measured and discussed, not corrected.

## Results

**Class champion: Histogram gradient boosting**, cross-validated macro F1 **0.796**, test 0.784. Tie with: Soft vote of the top 3, Stacking of the top 3.
**Weight champion: Random forest**, cross-validated RMSE **9.08 kg**, test 9.58 kg.

### Classification

| Model | F1 CV | F1 test | F1 test synthetic | F1 test collected |
|---|---|---|---|---|
| Soft vote of the top 3 | 0.800 | 0.789 | 0.747 | 0.420 |
| Stacking of the top 3 | 0.799 | 0.801 | 0.756 | 0.416 |
| Histogram gradient boosting | 0.796 | 0.784 | 0.744 | 0.398 |
| LightGBM | 0.787 | 0.776 | 0.730 | 0.389 |
| Random forest | 0.784 | 0.777 | 0.745 | 0.386 |
| Gradient boosting | 0.760 | 0.760 | 0.701 | 0.412 |
| SVM | 0.756 | 0.744 | 0.719 | 0.336 |
| MLP neural network | 0.736 | 0.732 | 0.724 | 0.295 |
| Decision tree | 0.705 | 0.682 | 0.678 | 0.301 |
| K-nearest neighbours | 0.704 | 0.688 | 0.683 | 0.315 |
| Random forest WITH leakage (contrast, never kept) | 0.932 | 0.937 | 0.850 | 0.628 |

![Classification model comparison](figures/comparatif_classification.png)

### Weight estimation

| Model | RMSE CV (kg) | RMSE test (kg) | RMSE synthetic (kg) | RMSE collected (kg) |
|---|---|---|---|---|
| Random forest | 9.08 | 9.58 | 6.81 | 15.09 |
| MLP neural network | 10.09 | 11.01 | 7.88 | 17.28 |
| SVR | 10.17 | 11.90 | 9.55 | 17.09 |
| Gradient boosting | 11.63 | 12.12 | 10.53 | 15.95 |
| Ridge | 17.68 | 17.98 | 17.91 | 18.21 |
| Lasso | 17.69 | 17.99 | 17.94 | 18.15 |
| Linear regression | 17.70 | 18.02 | 17.87 | 18.44 |

![Weight error by row type](figures/comparatif_poids.png)

### The overall score is misleading

The weight champion makes **6.81 kg** of error (RMSE) on synthetic rows but **15.09 kg** on collected rows; the overall score is 9.58 kg.

![Synthetic versus collected](figures/synthetique_vs_collecte.png)

### Consistency between predicted weight and class

|  | All | Synthetic (proxy) | Collected (proxy) |
|---|---|---|---|
| People | 627 | 470 | 157 |
| Consistency (class via predicted BMI = predicted class) | 62.0% | 66.0% | 50.3% |
| Accuracy, direct class | 78.8% | 87.0% | 54.1% |
| Accuracy, class via predicted BMI | 61.6% | 67.2% | 44.6% |
| Accuracy, class via true BMI (ceiling) | 93.8% | 91.9% | 99.4% |

Going through the predicted BMI (61.6% accuracy) does worse than direct classification (78.8%): an error of a few kilos is enough to change class.

<p align="center">
<img src="figures/confusion_champion.png" alt="Champion confusion matrix" width="48%">
<img src="figures/nuage_champion_poids.png" alt="Predicted versus original weight" width="48%">
</p>

## Interface

A French Streamlit app that **automatically loads** the two champions and lets you pick the preprocessed dataset (test by default, training with a warning, all data, or an uploaded CSV), optionally restricted to collected (proxy) rows. For each person: predicted class and confidence, predicted weight, BMI, **original weight** and **gap**; an overview with an explanation for each figure; metrics in all/synthetic/collected columns; largest gaps; manual entry of one person. No download button.

![Interface home](docs/images/interface_accueil.jpg)
![Interface overview](docs/images/interface_vue_ensemble.jpg)

```powershell
streamlit run src/obesity/app.py
```

## MLflow

Each model is an MLflow run (local SQLite) with its parameters, metrics (overall, synthetic, collected), confusion matrix and signed model; tags `git_commit`, `dataset_hash`, `split_seed`, `leakage_reference`. Champions are registered (`obesity-levels-classe` and `obesity-levels-poids`) with the `champion` alias. Re-running training on a populated database is refused without `--reinitialiser`.

![MLflow runs](docs/images/mlflow_runs.png)

```powershell
mlflow ui --backend-store-uri sqlite:///mlflow.db
```

## Project structure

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

## Getting started

Windows (PowerShell); Python 3.10 or later.

```powershell
git clone https://github.com/salmahanabal/obesity-levels.git
cd obesity-levels
python -m venv .venv
.venv\Scripts\Activate.ps1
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
curl -X POST http://localhost:8000/predict/weight -H "Content-Type: application/json" \
  -d '{"Gender":"Male","Age":30,"Height":1.8,"family_history_with_overweight":"yes","FAVC":"no","FCVC":2,"NCP":3,"CAEC":"Sometimes","SMOKE":"no","CH2O":2,"SCC":"no","FAF":1,"TUE":1,"CALC":"no","MTRANS":"Walking"}'
```

`/predict/class` accepts neither `Height` nor `Weight`; `/predict/weight` requires `Height` and rejects `Weight` (422 response).

## Quality

- `ruff check .` and `ruff format --check .`; `pytest` (leakage, split, preprocessor fitted on train, champion, interface, API, notebooks, report).
- GitHub Actions continuous integration: lint, data, training, tests, report, then Docker image build and health check.
- Docker does not run on the development machine: the image is validated by CI and, in addition, by a manual test in a GitHub Codespace (Docker 29.9.2, models trained in a `python:3.11` container, same numbers as locally):

| Check | Result |
|---|---|
| `GET /health` | `statut: ok`, champions loaded (at that time `vote_top3` for class, since replaced by `hist_gradient_boosting`; `foret_aleatoire` for weight) |
| `POST /predict/weight` (male, 30 years old, 1.80 m) | predicted weight 91.9 kg, BMI 28.4 |
| User inside the container | UID 10001 (not root) |
| Docker healthcheck | `healthy` |

## Limitations

- The "synthetic" proxy is a heuristic; metrics on collected rows rest on few people and are noisy.
- Synthetic test rows resemble rows seen during training (SMOTE neighbours): their score is probably flattering (untested hypothesis).
- Cross-validation scores of the ensembles are slightly optimistic (member hyperparameters chosen on the same folds): this is why they are excluded from the champion title, a decision taken after seeing the results.
- Gender bias measured, not corrected; small hyperparameter grids; no free model choice in the interface.
- Educational tool, not medically validated.

## Future work

Evaluate on newly collected data, split by groups to avoid SMOTE neighbours on both sides, correct the gender bias, try an ordinal regression, allow model choice in the interface.

## Author

**Salma Hanabal** ([@salmahanabal](https://github.com/salmahanabal)). Report signed HANABAL Salma.

<p align="right"><a href="README.fr.md">Version française</a></p>
