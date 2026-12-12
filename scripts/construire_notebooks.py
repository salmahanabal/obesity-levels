"""Construit et exécute les 4 notebooks (avec leurs sorties) : python scripts/construire_notebooks.py"""

from pathlib import Path

import nbformat
from nbclient import NotebookClient
from nbformat.v4 import new_code_cell as code
from nbformat.v4 import new_markdown_cell as md
from nbformat.v4 import new_notebook

RACINE = Path(__file__).resolve().parents[1]
DOSSIER = RACINE / "notebooks"

IMPORTS = """\
import warnings

warnings.filterwarnings("ignore")
import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from IPython.display import Image, Markdown, display

from obesity.data import ORDRE_CLASSES, RACINE, charger_config

pd.set_option("display.width", 160)
pd.set_option("display.max_columns", 30)
CONFIG = charger_config()
"""


def nb_exploration():
    return [
        md(
            "# 1. Exploration des données\n\nDonnées UCI « Estimation of Obesity Levels Based on "
            "Eating Habits and Physical Condition » (id 544). Ce notebook décrit les données "
            "**nettoyées** et met en évidence trois pièges : la fuite par l'IMC, les lignes "
            "synthétiques et le déséquilibre entre les genres."
        ),
        code(
            IMPORTS
            + """\
from obesity.data import charger_brut
from obesity.exploration import (
    diagnostic, figures, genre_par_classe, imc_par_classe,
    statistiques_par_classe, valeurs_extremes_iqr,
)

brut = charger_brut(CONFIG, hors_ligne=True)
clean = pd.read_csv(RACINE / CONFIG["paths"]["clean"])
display(Markdown(
    f"- Données brutes : **{brut.shape[0]} lignes**, {brut.shape[1]} colonnes.\\n"
    f"- Doublons exacts supprimés avant tout découpage : **{brut.duplicated().sum()}**.\\n"
    f"- Données nettoyées : **{clean.shape[0]} lignes**."
))"""
        ),
        md(
            "## Diagnostic des colonnes\n\nType, valeurs manquantes et nombre de modalités. Le "
            "nettoyage arrondit les échelles ordinales (FCVC, NCP, CH2O, FAF, TUE), dont les "
            "décimales sont des artefacts de SMOTE, et fusionne la modalité quasi absente "
            "`CALC = Always` dans `Frequently`."
        ),
        code("diagnostic(clean)"),
        md("## Statistiques par classe"),
        code("statistiques_par_classe(clean)"),
        md(
            "## Valeurs extrêmes (règle de l'IQR)\n\nUne valeur est extrême si elle sort de "
            "`[Q1 − 1,5·IQR ; Q3 + 1,5·IQR]`. Elles sont conservées : ce sont des personnes réelles "
            "ou plausibles, pas des erreurs de saisie."
        ),
        code("valeurs_extremes_iqr(clean)"),
        md(
            "## La fuite : l'IMC définit la classe\n\nLa classe est définie par "
            "l'IMC = Weight / Height². Les plages d'IMC de classes voisines se touchent à peine : "
            "donner Weight et Height au modèle de classe reviendrait à lui donner la réponse."
        ),
        code("imc_par_classe(clean)"),
        md(
            "## Répartition genre × classe\n\nLe déséquilibre est un biais du jeu de données, "
            "mesuré ici (et discuté dans le notebook 4), pas corrigé."
        ),
        code("genre_par_classe(clean)"),
        code("""\
for chemin in figures(clean, RACINE / "figures"):
    display(Image(filename=str(chemin), width=520))"""),
        md(
            "## Lignes synthétiques (proxy)\n\nUne grande partie du jeu a été générée par SMOTE. "
            "L'indicateur utilisé ici est une **heuristique** : une ligne est « synthétique "
            "(proxy) » si au moins une échelle ordinale n'était pas entière avant arrondi. Une "
            "ligne synthétique aux valeurs toutes entières est classée « collectée » à tort."
        ),
        code("""\
part = clean["is_synthetic_proxy"].mean()
display(Markdown(f"Part de lignes synthétiques (proxy) : **{part:.1%}**."))
pd.crosstab(clean["NObeyesdad"], clean["is_synthetic_proxy"]).reindex(ORDRE_CLASSES)"""),
        code("""\
normal = pd.crosstab(clean["NObeyesdad"], clean["is_synthetic_proxy"]).loc["Normal_Weight"]
display(Markdown(
    f"Lecture : parmi les {normal.sum()} lignes `Normal_Weight`, "
    f"**{normal.get(True, 0)}** sont marquées synthétiques (proxy). Le proxy est donc lié à la "
    "classe : il faut le garder en tête pour toute comparaison entre lignes synthétiques et "
    "collectées."
))"""),
    ]


def nb_preprocessing():
    return [
        md(
            "# 2. Préprocessing et découpage\n\nCe notebook montre les règles de fond appliquées "
            "avant tout entraînement."
        ),
        code(
            IMPORTS
            + """\
from obesity.preprocessing import (
    COLONNES_REFERENCE, FEATURES_CLASSE, FEATURES_POIDS, colonnes_entree,
    construire_preprocesseur,
)
from obesity.split import charger_split

clean = pd.read_csv(RACINE / CONFIG["paths"]["clean"])
split = charger_split(CONFIG)
train, test = clean.iloc[split["train"]], clean.iloc[split["test"]]
"""
        ),
        md(
            "## Un seul découpage 70/30, stratifié sur la classe\n\nGraine 42 ; les indices sont "
            "sauvegardés dans `split_indices.json` et réutilisés partout. Les doublons ont été "
            "supprimés **avant** le découpage."
        ),
        code("""\
display(Markdown(
    f"- Train : **{len(train)}** lignes ; test : **{len(test)}** lignes.\\n"
    f"- Intersection train ∩ test : **{len(set(split['train']) & set(split['test']))}** ligne(s).\\n"
    f"- Graine : {split['seed']}."
))
proportions = pd.DataFrame({
    "ensemble": clean["NObeyesdad"].value_counts(normalize=True),
    "train": train["NObeyesdad"].value_counts(normalize=True),
    "test": test["NObeyesdad"].value_counts(normalize=True),
}).reindex(ORDRE_CLASSES)
display(proportions.round(4))
display(Markdown(f"Écart maximal de proportion (stratification) : "
                 f"**{(proportions['ensemble'] - proportions['test']).abs().max():.4f}**."))"""),
        md(
            "## Variables d'entrée\n\n- **Classe** : ni `Weight` ni `Height` (sinon la réponse est "
            "donnée : fuite).\n- **Poids** : `Height` oui, `Weight` jamais (c'est la cible)."
        ),
        code("""\
display(Markdown("**Variables du modèle de classe** : " + ", ".join(FEATURES_CLASSE)))
display(Markdown("**Variables du modèle de poids** : " + ", ".join(FEATURES_POIDS)))
assert "Weight" not in FEATURES_CLASSE + FEATURES_POIDS and "Height" not in FEATURES_CLASSE
display(Markdown("Vérification : `Weight` est absent des deux listes, `Height` est absent de la "
                 "liste de classe."))"""),
        md(
            "## Préprocesseur ajusté sur le train uniquement\n\nBinaires en 0/1, `CAEC` et `CALC` "
            "ordonnées (`no` < `Sometimes` < `Frequently` < `Always`), one-hot pour `Gender` et "
            "`MTRANS`, nombres standardisés. Le préprocesseur est placé dans le même `Pipeline` "
            "que le modèle."
        ),
        code("""\
prep = construire_preprocesseur("classe", CONFIG).fit(train[colonnes_entree("classe")])
echelle = prep.named_transformers_["nombres"]
age_train = echelle.mean_[list(echelle.feature_names_in_).index("Age")]
display(Markdown(
    f"Moyenne d'âge apprise par le préprocesseur : **{age_train:.3f}** ; "
    f"moyenne du train : {train['Age'].mean():.3f} ; moyenne de toutes les données : "
    f"{clean['Age'].mean():.3f}. Le préprocesseur a bien vu le train, et lui seul."
))"""),
        md(
            "## Fichiers prétraités et colonnes de référence\n\nLe poids original est **conservé** à "
            "côté des variables (colonne `Weight_original`), hors des entrées du modèle : il sert "
            "uniquement à comparer."
        ),
        code("""\
pre_train = pd.read_csv(RACINE / CONFIG["paths"]["train"])
display(pre_train.head(3))
display(Markdown("Colonnes de référence : " + ", ".join(COLONNES_REFERENCE)
                 + " (+ `Height_original`, utilisée comme entrée du seul modèle de poids)."))"""),
    ]


def nb_modelisation():
    return [
        md(
            "# 3. Modélisation et évaluation\n\nCe notebook lit les résultats produits par "
            "`python -m obesity.classification`, `python -m obesity.weight` et "
            "`python -m obesity.evaluation`."
        ),
        code(
            IMPORTS
            + """\
from obesity.presentation import nom_modele, tableau_comparatif

reports = RACINE / "reports"
champions = json.loads((reports / "champions.json").read_text(encoding="utf-8"))
"""
        ),
        md(
            "## Règle de choix du champion\n\nLe meilleur modèle est celui qui a le meilleur score "
            "de **validation croisée du train** (F1 macro pour la classe, RMSE pour le poids). Le "
            "test sert seulement à rapporter les scores. Si des modèles sont à moins de 0,005 de F1 "
            "du champion, c'est une **égalité**. Le run de contraste (avec fuite) n'est jamais "
            "éligible."
        ),
        code("""\
c, p = champions["classe"], champions["poids"]
egalite = ", ".join(nom_modele(m) for m in c["egalite_avec"]) or "aucune"
display(Markdown(
    f"- **Classe** : {nom_modele(c['modele'])}, F1 macro de validation croisée "
    f"**{c['cv_f1_macro']:.4f}**, test {c['test_f1_macro']:.4f}. Égalité avec : {egalite}.\\n"
    f"- **Poids** : {nom_modele(p['modele'])}, RMSE de validation croisée "
    f"**{p['cv_rmse']:.2f} kg**, test {p['test_rmse']:.2f} kg."
))"""),
        md("## Classification : tous les modèles"),
        code("tableau_comparatif('classe')"),
        code('Image(filename=str(RACINE / "figures" / "comparatif_classification.png"))'),
        md("## Estimation du poids : tous les modèles"),
        code("tableau_comparatif('poids')"),
        code('Image(filename=str(RACINE / "figures" / "comparatif_poids.png"))'),
        md(
            "## Synthétique contre collecté\n\nToute métrique est donnée globalement **et** "
            "séparément pour les lignes synthétiques (proxy) et collectées (proxy)."
        ),
        code("""\
sc = pd.read_csv(reports / "champions_synthetique_vs_collecte.csv").set_index("tache")
tab = pd.DataFrame({
    "toutes": sc.loc["poids", ["test_global_rmse", "test_global_mae", "test_global_r2"]].values,
    "synthétiques": sc.loc["poids", ["test_synthetique_rmse", "test_synthetique_mae",
                                      "test_synthetique_r2"]].values,
    "collectées": sc.loc["poids", ["test_collecte_rmse", "test_collecte_mae",
                                    "test_collecte_r2"]].values,
}, index=["RMSE (kg)", "MAE (kg)", "R²"])
display(tab.round(3))
display(Image(filename=str(RACINE / "figures" / "synthetique_vs_collecte.png")))"""),
        code("""\
display(Markdown(
    f"Lecture : le champion de poids fait **{sc.loc['poids', 'test_synthetique_rmse']:.2f} kg** "
    f"d'erreur (RMSE) sur les lignes synthétiques et "
    f"**{sc.loc['poids', 'test_collecte_rmse']:.2f} kg** sur les lignes collectées ; le score "
    f"global ({sc.loc['poids', 'test_global_rmse']:.2f} kg) masque cet écart."
))"""),
        md("## Champions sur le jeu de test"),
        code("""\
for nom in ["confusion_champion", "nuage_champion_poids", "histogramme_erreurs_poids"]:
    display(Image(filename=str(RACINE / "figures" / f"{nom}.png"), width=480))"""),
        md(
            "## Cohérence : IMC issu du poids prédit\n\nOn calcule l'IMC avec le poids prédit, "
            "on le convertit en classe (seuils de l'OMS, plus une coupure entre les deux niveaux de "
            "surpoids apprise sur le train), puis on compare à la classe prédite directement et à "
            "la vraie classe."
        ),
        code("""\
coh = pd.read_csv(reports / "coherence.csv").set_index("portee")
display(coh.round(3).T)
g = coh.loc["global"]
display(Markdown(
    f"Part où la classe issue de l'IMC prédit égale la classe prédite directement : "
    f"**{g['part_coherence']:.1%}**. Exactitude : **{g['accuracy_directe']:.1%}** en direct, "
    f"**{g['accuracy_via_imc_predit']:.1%}** via l'IMC prédit, et "
    f"**{g['accuracy_via_imc_vrai']:.1%}** si l'on part du vrai IMC (plafond de la méthode)."
))"""),
        md(
            "## Interprétation de la régression linéaire (OLS)\n\nUn OLS `statsmodels` est conservé "
            "pour lire les coefficients, les VIF et le test d'hétéroscédasticité."
        ),
        code("""\
display(pd.read_csv(reports / "ols_coefficients.csv", index_col=0).round(3))
display(pd.read_csv(reports / "ols_vif.csv", index_col=0).round(2).T)
resume = pd.read_csv(reports / "ols_resume.csv", index_col=0)["valeur"]
r2, rmse_t, bp = (float(resume[k]) for k in ("r2_train", "rmse_test", "breusch_pagan_p"))
display(Markdown(
    f"R² du train : **{r2:.3f}** ; RMSE sur le test : **{rmse_t:.2f} kg** ; test de "
    f"Breusch-Pagan : p = **{bp:.2e}** (hétéroscédasticité à 5 % : "
    f"{'oui' if bp < 0.05 else 'non'})."
))"""),
    ]


def nb_critique():
    return [
        md(
            "# 4. Analyse critique\n\nCe notebook cherche ce qui pourrait rendre les résultats "
            "trompeurs. Les chiffres cités sont calculés dans les cellules, pas écrits à la main."
        ),
        code(
            IMPORTS
            + """\
from obesity.inference import charger_champions, charger_jeu_prepare, predire
from obesity.presentation import nom_modele

reports = RACINE / "reports"
res_classe = pd.read_csv(reports / "resultats_classification.csv")
champions = charger_champions()
jeu = charger_jeu_prepare("test", CONFIG)
pred = predire(jeu, champions)
jeu = jeu.join(pred[["classe_predite", "poids_predit", "ecart_kg"]])
clean = pd.read_csv(RACINE / CONFIG["paths"]["clean"])
jeu["Gender"] = clean.loc[jeu["row_id"].astype(int), "Gender"].to_numpy()
"""
        ),
        md(
            "## 1. La fuite de données : effet mesuré\n\nLe run de contraste donne `Weight` et "
            "`Height` au modèle de classe. Il n'est jamais retenu : il sert à mesurer ce que "
            "vaudrait un « bon score » obtenu par triche."
        ),
        code("""\
fuite = res_classe[res_classe["leakage_reference"]].iloc[0]
champ = res_classe[res_classe["modele"] == champions.infos["classe"]["modele"]].iloc[0]
display(Markdown(
    f"F1 macro de validation croisée : **{fuite['cv_f1_macro']:.3f}** avec fuite contre "
    f"**{champ['cv_f1_macro']:.3f}** pour le champion honnête. Un score très élevé obtenu avec "
    "Weight et Height s'explique par cette fuite, pas par la qualité du modèle."
))"""),
        md(
            "## 2. Lignes synthétiques (SMOTE)\n\nSMOTE crée des points proches de points existants. "
            "Un découpage aléatoire place des voisins de part et d'autre du train et du test : les "
            "lignes synthétiques du test ressemblent à des lignes vues à l'entraînement. Leur "
            "score est donc probablement plus flatteur que celui qu'on aurait sur de nouvelles "
            "personnes (hypothèse non testée ici)."
        ),
        code("""\
tab = pd.crosstab(jeu["NObeyesdad"], jeu["is_synthetic_proxy"]).reindex(ORDRE_CLASSES)
tab.columns = ["collectées (proxy)", "synthétiques (proxy)"]
display(tab)
display(Markdown(
    f"Dans le test, `Normal_Weight` compte **{tab.loc['Normal_Weight', 'synthétiques (proxy)']}** "
    f"ligne(s) synthétique(s) et `Obesity_Type_III` **{tab.loc['Obesity_Type_III', 'collectées (proxy)']}** "
    "ligne(s) collectée(s) : les métriques « collectées » reposent sur très peu de personnes "
    "pour les classes rares, et l'AUC « synthétique » n'existe pas (il manque une classe)."
))"""),
        md(
            "## 3. Biais de genre\n\nCertaines classes sont presque exclusivement masculines ou "
            "féminines. Le modèle peut apprendre « genre → classe » plutôt qu'un lien physiologique."
        ),
        code("""\
croise = pd.crosstab(jeu["NObeyesdad"], jeu["Gender"]).reindex(ORDRE_CLASSES)
display(croise)
exact = (jeu["classe_predite"] == jeu["NObeyesdad"]).groupby(jeu["Gender"]).mean()
rmse = jeu.groupby("Gender")["ecart_kg"].apply(lambda e: float(np.sqrt((e**2).mean())))
display(pd.DataFrame({"accuracy classe": exact, "RMSE poids (kg)": rmse}).round(3))"""),
        code("""\
rare = croise.loc[["Obesity_Type_II", "Obesity_Type_III"]]
display(Markdown(
    "Dans le test, `Obesity_Type_II` compte " + f"{rare.loc['Obesity_Type_II'].to_dict()} et "
    f"`Obesity_Type_III` {rare.loc['Obesity_Type_III'].to_dict()} (femmes/hommes). Un modèle "
    "peut atteindre un bon score sur ces classes en devinant le genre. Ce biais est **mesuré et "
    "discuté, pas corrigé** (hors périmètre de la version 1)."
))"""),
        md(
            "## 4. Égalités et ensembles\n\nPlusieurs modèles sont statistiquement indiscernables "
            "en validation croisée. Les ensembles (vote, empilement) reçoivent des membres dont les "
            "hyperparamètres ont été choisis sur les mêmes plis : leur score de validation croisée "
            "est un peu optimiste. Ils ne sont donc **pas éligibles** au titre de champion (ils "
            "restent entraînés et comparés). Cette exclusion a été décidée **après** avoir vu les "
            "résultats : ce n'est pas une règle pré-enregistrée."
        ),
        code("""\
c = champions.infos["classe"]
eg = ", ".join(nom_modele(m) for m in c["egalite_avec"]) or "aucune"
ecart = res_classe[res_classe["modele"] == c["modele"]]["cv_f1_std"].iloc[0]
display(Markdown(
    f"Champion : **{nom_modele(c['modele'])}** (F1 {c['cv_f1_macro']:.3f}). Égalité avec : {eg}. "
    f"Écart-type entre plis du champion : **{ecart:.3f}**, bien supérieur à l'avantage du "
    "champion sur ses voisins : le classement fin entre ces modèles n'est pas significatif."
))"""),
        md("## 5. Poids : erreur et hétéroscédasticité"),
        code("""\
sc = pd.read_csv(reports / "champions_synthetique_vs_collecte.csv").set_index("tache")
display(Markdown(
    f"Erreur du champion de poids (RMSE) : **{sc.loc['poids', 'test_synthetique_rmse']:.2f} kg** "
    f"sur les lignes synthétiques, **{sc.loc['poids', 'test_collecte_rmse']:.2f} kg** sur les "
    f"collectées. La part de poids estimés à ±10 kg est de "
    f"**{sc.loc['poids', 'test_global_pct_10kg']:.1%}** globalement et de "
    f"**{sc.loc['poids', 'test_collecte_pct_10kg']:.1%}** sur les collectées."
))
plt.figure(figsize=(6, 4))
plt.scatter(jeu["Weight_original"], jeu["ecart_kg"].abs(), s=8)
plt.xlabel("Poids original (kg)"); plt.ylabel("Erreur absolue (kg)")
plt.title("L'erreur dépend-elle du poids ?"); plt.show()"""),
        md(
            "## 6. Limites à retenir\n\n- Le proxy « synthétique » est une heuristique ; il est lié à "
            "la classe.\n- Le test ne compte que quelques centaines de lignes, dont peu de "
            "« collectées » : les métriques sur ce sous-groupe sont bruitées.\n- Aucun modèle n'est "
            "validé médicalement : l'outil est pédagogique.\n- La coupure entre les deux niveaux de "
            "surpoids (utilisée pour la cohérence) est apprise sur le train, car l'OMS ne les "
            "distingue pas.\n- Le biais de genre n'est pas corrigé."
        ),
    ]


NOTEBOOKS = {
    "01_exploration.ipynb": nb_exploration,
    "02_preprocessing.ipynb": nb_preprocessing,
    "03_modelisation_evaluation.ipynb": nb_modelisation,
    "04_analyse_critique.ipynb": nb_critique,
}


def construire(executer: bool = True) -> list[Path]:
    DOSSIER.mkdir(exist_ok=True)
    chemins = []
    for nom, fabrique in NOTEBOOKS.items():
        nb = new_notebook(cells=fabrique())
        nb.metadata["kernelspec"] = {
            "display_name": "Python 3",
            "language": "python",
            "name": "python3",
        }
        nb.metadata["language_info"] = {"name": "python"}
        if executer:
            NotebookClient(
                nb,
                timeout=900,
                kernel_name="python3",
                resources={"metadata": {"path": str(RACINE)}},
            ).execute()
        chemin = DOSSIER / nom
        nbformat.write(nb, chemin)
        chemins.append(chemin)
        print("OK", chemin.name)
    return chemins


if __name__ == "__main__":
    construire()
