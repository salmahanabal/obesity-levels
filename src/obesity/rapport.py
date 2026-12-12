"""Rapport PDF (5 à 10 pages) généré par une commande : python -m obesity.rapport

Polices DejaVu (fournies avec matplotlib). Les tableaux sont lus dans les CSV de résultats ;
tous les chiffres du texte sont calculés à partir de ces CSV, aucun n'est écrit à la main.
"""

from __future__ import annotations

import json
from datetime import date
from pathlib import Path

import matplotlib
import pandas as pd
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import cm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (
    Image,
    KeepTogether,
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

from obesity.data import ORDRE_CLASSES, RACINE, charger_brut, charger_config
from obesity.presentation import nom_classe, nom_modele

AUTEURE = "HANABAL Salma"


def _polices() -> None:
    dossier = Path(matplotlib.get_data_path()) / "fonts" / "ttf"
    pdfmetrics.registerFont(TTFont("DejaVu", str(dossier / "DejaVuSans.ttf")))
    pdfmetrics.registerFont(TTFont("DejaVu-Bold", str(dossier / "DejaVuSans-Bold.ttf")))
    pdfmetrics.registerFont(TTFont("DejaVu-Italic", str(dossier / "DejaVuSans-Oblique.ttf")))
    pdfmetrics.registerFontFamily(
        "DejaVu",
        normal="DejaVu",
        bold="DejaVu-Bold",
        italic="DejaVu-Italic",
        boldItalic="DejaVu-Bold",
    )


def _styles() -> dict[str, ParagraphStyle]:
    base = ParagraphStyle(
        "base", fontName="DejaVu", fontSize=9.5, leading=13.5, alignment=TA_JUSTIFY
    )
    return {
        "texte": base,
        "titre": ParagraphStyle(
            "titre",
            parent=base,
            fontName="DejaVu-Bold",
            fontSize=22,
            leading=28,
            alignment=TA_CENTER,
            spaceAfter=10,
        ),
        "sous_titre": ParagraphStyle(
            "sous_titre",
            parent=base,
            fontSize=12,
            leading=16,
            alignment=TA_CENTER,
            textColor=colors.HexColor("#444444"),
        ),
        "h1": ParagraphStyle(
            "h1",
            parent=base,
            fontName="DejaVu-Bold",
            fontSize=14,
            leading=18,
            spaceBefore=12,
            spaceAfter=6,
            textColor=colors.HexColor("#1F3A5F"),
            alignment=0,
        ),
        "h2": ParagraphStyle(
            "h2",
            parent=base,
            fontName="DejaVu-Bold",
            fontSize=11,
            leading=15,
            spaceBefore=8,
            spaceAfter=4,
            alignment=0,
        ),
        "legende": ParagraphStyle(
            "legende",
            parent=base,
            fontName="DejaVu-Italic",
            fontSize=8,
            leading=11,
            textColor=colors.HexColor("#555555"),
            alignment=TA_CENTER,
            spaceAfter=8,
        ),
        "cellule": ParagraphStyle("cellule", parent=base, fontSize=7.5, leading=9.5, alignment=0),
        "cellule_gras": ParagraphStyle(
            "cellule_gras",
            parent=base,
            fontName="DejaVu-Bold",
            fontSize=7.5,
            leading=9.5,
            alignment=0,
        ),
    }


def _tableau(df: pd.DataFrame, st, largeurs=None) -> Table:
    en_tete = [Paragraph(str(c), st["cellule_gras"]) for c in df.columns]
    lignes = [en_tete] + [[Paragraph(str(v), st["cellule"]) for v in ligne] for ligne in df.values]
    t = Table(lignes, colWidths=largeurs, repeatRows=1)
    t.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#DCE6F2")),
                ("GRID", (0, 0), (-1, -1), 0.3, colors.HexColor("#999999")),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F6F8FB")]),
            ]
        )
    )
    return t


def _figure(chemin: Path, largeur_cm: float, legende: str, st) -> KeepTogether:
    from PIL import Image as PilImage

    with PilImage.open(chemin) as im:
        w, h = im.size
    largeur = largeur_cm * cm
    return KeepTogether(
        [
            Image(str(chemin), width=largeur, height=largeur * h / w),
            Paragraph(legende, st["legende"]),
        ]
    )


def _pied(canvas, doc):
    canvas.saveState()
    canvas.setFont("DejaVu", 8)
    canvas.setFillColor(colors.HexColor("#666666"))
    canvas.drawString(2 * cm, 1.2 * cm, f"{AUTEURE} — Niveaux d'obésité")
    canvas.drawRightString(A4[0] - 2 * cm, 1.2 * cm, f"Page {doc.page}")
    canvas.restoreState()


def _pct(x: float) -> str:
    return f"{100 * x:.1f} %"


def construire_rapport(sortie: Path | None = None, racine: Path = RACINE) -> Path:
    _polices()
    st = _styles()
    config = charger_config()
    reports, figures = racine / "reports", racine / "figures"
    sortie = sortie or reports / "rapport.pdf"

    clean = pd.read_csv(racine / config["paths"]["clean"])
    brut = charger_brut(config, hors_ligne=True)
    classif = pd.read_csv(reports / "tableau_classification.csv")
    poids = pd.read_csv(reports / "tableau_poids.csv")
    coherence = pd.read_csv(reports / "coherence.csv").set_index("portee")
    champions = json.loads((reports / "champions.json").read_text(encoding="utf-8"))
    ols_res = pd.read_csv(reports / "ols_resume.csv", index_col=0)["valeur"]
    ols_coef = pd.read_csv(reports / "ols_coefficients.csv", index_col=0)
    vif = pd.read_csv(reports / "ols_vif.csv", index_col=0)["vif"]
    sc = pd.read_csv(reports / "champions_synthetique_vs_collecte.csv").set_index("tache")
    split = json.loads((racine / config["paths"]["split_indices"]).read_text(encoding="utf-8"))

    cc, cp = champions["classe"], champions["poids"]
    honnetes = classif[~classif["leakage_reference"].astype(bool)]
    fuite = classif[classif["leakage_reference"].astype(bool)].iloc[0]
    p_c = sc.loc["poids"]
    g = coherence.loc["global"]
    part_synth = clean["is_synthetic_proxy"].mean()
    n_doublons = int(brut.duplicated().sum())
    egalite = ", ".join(nom_modele(m) for m in cc["egalite_avec"]) or "aucune"
    meilleure_lin = pd.read_csv(reports / "coefficients_lineaire.csv")["modele"].iloc[0]
    r2_ols, rmse_ols, bp_p = (
        float(ols_res[k]) for k in ("r2_train", "rmse_test", "breusch_pagan_p")
    )
    normal_synth = int(
        clean[(clean["NObeyesdad"] == "Normal_Weight") & clean["is_synthetic_proxy"]].shape[0]
    )
    n_train, n_test = len(split["train"]), len(split["test"])
    elements: list = []
    P = lambda texte, style="texte": elements.append(Paragraph(texte, st[style]))  # noqa: E731

    # ------------------------------------------------------------------ titre + résumé
    elements += [Spacer(1, 3 * cm), Paragraph("Niveaux d'obésité", st["titre"])]
    P("Classification, estimation du poids et vérification des modèles", "sous_titre")
    elements += [Spacer(1, 0.6 * cm)]
    P(f"<b>{AUTEURE}</b>", "sous_titre")
    P(date.today().strftime("%d/%m/%Y"), "sous_titre")
    elements += [Spacer(1, 1.5 * cm)]
    P("Résumé", "h1")
    P(
        f"Ce rapport présente un projet complet sur le jeu de données UCI « Estimation of Obesity "
        f"Levels Based on Eating Habits and Physical Condition » ({len(brut)} lignes). Après "
        f"nettoyage ({n_doublons} doublons supprimés), on entraîne et compare des modèles de "
        f"classification du niveau d'obésité et d'estimation du poids, puis on retient le meilleur "
        f"de chaque tâche selon une règle écrite à l'avance. Le champion de classe est <b>"
        f"{nom_modele(cc['modele'])}</b> (F1 macro de validation croisée {cc['cv_f1_macro']:.3f}, "
        f"test {cc['test_f1_macro']:.3f}) ; le champion de poids est <b>{nom_modele(cp['modele'])}"
        f"</b> (RMSE de validation croisée {cp['cv_rmse']:.2f} kg, test {cp['test_rmse']:.2f} kg)."
    )
    P(
        f"Le point central est que le score global est trompeur : l'erreur de poids du champion est "
        f"de {p_c['test_synthetique_rmse']:.2f} kg sur les lignes synthétiques (proxy) mais de "
        f"{p_c['test_collecte_rmse']:.2f} kg sur les lignes collectées (proxy). Toutes les "
        f"métriques sont donc rapportées globalement et séparément pour ces deux types de lignes."
    )
    elements.append(PageBreak())

    # ------------------------------------------------------------------------- 1. données
    P("1. Données et nettoyage", "h1")
    P(
        f"Le jeu contient {len(brut)} personnes décrites par 16 variables (habitudes alimentaires, "
        f"activité, transport, âge, genre, taille, poids) et la classe d'obésité (7 niveaux). "
        f"Le nettoyage est déterministe : suppression des {n_doublons} doublons exacts "
        f"({len(brut)} → {len(clean)} lignes) <i>avant</i> tout découpage ; arrondi à l'entier des "
        f"échelles ordinales (FCVC, NCP, CH2O, FAF, TUE), dont les décimales sont des artefacts "
        f"de la génération synthétique ; fusion de la modalité quasi absente CALC = Always dans "
        f"Frequently. Le poids et la taille d'origine sont conservés."
    )
    P(
        f"Environ {_pct(part_synth)} des lignes sont « synthétiques (proxy) » : l'indicateur est "
        f"une heuristique (au moins une échelle ordinale non entière avant arrondi). Une ligne "
        f"synthétique aux valeurs toutes entières est classée « collectée » à tort, donc "
        f"l'indicateur sous-estime la part réelle de lignes synthétiques. Il est aussi lié à la "
        f"classe : le nombre de lignes <i>Normal_Weight</i> marquées synthétiques est de {normal_synth}."
    )
    imc = (clean["Weight"] / clean["Height"] ** 2).groupby(clean["NObeyesdad"]).agg(["min", "max"])
    imc = imc.reindex(ORDRE_CLASSES).round(1).reset_index()
    imc.columns = ["Classe", "IMC min", "IMC max"]
    imc["Classe"] = imc["Classe"].map(nom_classe)
    P("Fuite par l'IMC", "h2")
    P(
        "La classe est définie par l'IMC = Weight / Height². Les plages d'IMC des classes voisines "
        "se touchent à peine (tableau 1) : donner Weight et Height au modèle de classe lui "
        "donnerait la réponse. Le modèle de classe n'utilise donc ni l'un ni l'autre ; le modèle "
        "de poids utilise Height mais jamais Weight (sa cible)."
    )
    elements.append(_tableau(imc, st, [6 * cm, 3 * cm, 3 * cm]))
    P("Tableau 1 — IMC minimal et maximal par classe.", "legende")
    genre = pd.crosstab(clean["NObeyesdad"], clean["Gender"]).reindex(ORDRE_CLASSES).reset_index()
    genre["NObeyesdad"] = genre["NObeyesdad"].map(nom_classe)
    genre.columns = ["Classe", "Femmes", "Hommes"]
    P("Biais de genre", "h2")
    P(
        "Certaines classes sont presque exclusivement masculines ou féminines (tableau 2). Un "
        "modèle peut donc exploiter le genre plutôt qu'un lien physiologique. Ce biais est "
        "mesuré et discuté, mais pas corrigé dans cette version."
    )
    elements.append(_tableau(genre, st, [6 * cm, 3 * cm, 3 * cm]))
    P("Tableau 2 — Répartition genre × classe.", "legende")

    # --------------------------------------------------------------------------- 2. méthode
    P("2. Méthode", "h1")
    P(
        f"<b>Un seul découpage</b> 70/30, stratifié sur la classe, graine 42 : {n_train} lignes "
        f"d'entraînement et {n_test} de test ; les indices sont sauvegardés et réutilisés partout. "
        f"<b>Le préprocesseur</b> (binaires 0/1, CAEC et CALC ordonnées, one-hot pour le genre et "
        f"le transport, nombres standardisés) est ajusté sur le train uniquement, dans le même "
        f"Pipeline que le modèle. <b>Les hyperparamètres</b> sont choisis par GridSearchCV, "
        f"5 plis (stratifiés pour la classe, F1 macro ; RMSE pour le poids)."
    )
    P(
        "<b>Règle du meilleur modèle</b> (écrite avant les résultats, sans choix à la main) : "
        "le meilleur score de validation croisée du train. Le test ne sert qu'à rapporter les "
        "scores. Si des modèles sont à moins de 0,005 de F1 du champion, c'est une égalité, "
        "signalée. Un run de contraste avec fuite (Weight et Height donnés au modèle de classe) "
        "est entraîné pour mesurer l'effet de la fuite ; il n'est jamais retenu."
    )

    # --------------------------------------------------------------------- 3. classification
    P("3. Classification du niveau d'obésité", "h1")
    ordonne = pd.concat([honnetes, classif[classif["leakage_reference"].astype(bool)]])
    t = pd.DataFrame(
        {
            "Modèle": ordonne["modele"].map(nom_modele),
            "F1 val. croisée": ordonne["cv_f1_macro"].map("{:.3f}".format),
            "F1 test": ordonne["test_global_f1_macro"].map("{:.3f}".format),
            "F1 test synth.": ordonne["test_synthetique_f1_macro"].map("{:.3f}".format),
            "F1 test coll.": ordonne["test_collecte_f1_macro"].map("{:.3f}".format),
            "Acc. ±1 classe": ordonne["test_global_accuracy_pm1"].map("{:.3f}".format),
        }
    )
    elements.append(_tableau(t, st, [6 * cm, 2.2 * cm, 1.8 * cm, 2.2 * cm, 2.2 * cm, 2.2 * cm]))
    P(
        "Tableau 3 — Classification (tri par validation croisée ; la dernière ligne est le run de "
        "contraste avec fuite, jamais retenu). synth. = synthétiques (proxy) ; coll. = collectées "
        "(proxy).",
        "legende",
    )
    ligne_champion = honnetes[honnetes["modele"] == cc["modele"]].iloc[0]
    meilleur_ensemble = honnetes[honnetes["ensemble"].astype(bool)].iloc[0]
    P(
        f"Le champion est {nom_modele(cc['modele'])} (F1 macro de validation croisée "
        f"{cc['cv_f1_macro']:.3f}). Égalité avec : {egalite}. {len(cc['egalite_avec']) + 1} modèles sont à "
        f"moins de 0,005 de F1 les uns des autres, un écart bien inférieur à l'écart-type entre "
        f"plis ({ligne_champion['cv_f1_std']:.3f}) : le classement fin ne doit pas être "
        f"sur-interprété. Les ensembles ne sont pas éligibles au titre de champion : leurs "
        f"membres sont choisis sur les mêmes plis qui les notent, donc leur score est un peu "
        f"optimiste (le meilleur, {nom_modele(meilleur_ensemble['modele'])}, affiche "
        f"{meilleur_ensemble['cv_f1_macro']:.3f}). Cette exclusion a été décidée après avoir "
        f"vu les résultats : ce n'est pas une règle pré-enregistrée."
    )
    P(
        f"<b>Effet de la fuite.</b> Avec Weight et Height, le modèle de contraste atteint un F1 de "
        f"validation croisée de {fuite['cv_f1_macro']:.3f}, contre {cc['cv_f1_macro']:.3f} pour "
        f"le champion honnête : un score très élevé obtenu ainsi ne mesure pas la qualité du "
        f"modèle."
    )
    elements.append(
        _figure(
            figures / "confusion_champion.png",
            10,
            "Figure 1 — Matrice de "
            "confusion normalisée du champion de classe (test). Lecture : chaque ligne est une vraie "
            "classe ; une diagonale foncée signifie de bonnes prédictions.",
            st,
        )
    )

    # ------------------------------------------------------------------------- 4. poids
    P("4. Estimation du poids", "h1")
    t = pd.DataFrame(
        {
            "Modèle": poids["modele"].map(nom_modele),
            "RMSE val. croisée (kg)": poids["cv_rmse"].map("{:.2f}".format),
            "RMSE test (kg)": poids["test_global_rmse"].map("{:.2f}".format),
            "RMSE synth. (kg)": poids["test_synthetique_rmse"].map("{:.2f}".format),
            "RMSE coll. (kg)": poids["test_collecte_rmse"].map("{:.2f}".format),
            "R² test": poids["test_global_r2"].map("{:.3f}".format),
        }
    )
    elements.append(_tableau(t, st, [5.2 * cm, 2.6 * cm, 2.2 * cm, 2.4 * cm, 2.4 * cm, 1.8 * cm]))
    P("Tableau 4 — Estimation du poids (tri par validation croisée).", "legende")
    P(
        f"Le champion est {nom_modele(cp['modele'])} (RMSE de validation croisée "
        f"{cp['cv_rmse']:.2f} kg). Son erreur sur le test est de {p_c['test_global_rmse']:.2f} kg "
        f"globalement, {p_c['test_synthetique_rmse']:.2f} kg sur les lignes synthétiques et "
        f"{p_c['test_collecte_rmse']:.2f} kg sur les lignes collectées ; "
        f"{_pct(p_c['test_global_pct_5kg'])} des estimations sont à ±5 kg et "
        f"{_pct(p_c['test_global_pct_10kg'])} à ±10 kg (sur les collectées : "
        f"{_pct(p_c['test_collecte_pct_5kg'])} et {_pct(p_c['test_collecte_pct_10kg'])})."
    )
    lin = poids[poids["modele"].isin(["regression_lineaire", "ridge", "lasso"])]
    P(
        f"Les modèles linéaires restent autour de {lin['test_global_rmse'].mean():.0f} kg "
        f"d'erreur sur le test ({lin['test_global_rmse'].min():.2f} à "
        f"{lin['test_global_rmse'].max():.2f} kg) : la relation entre ces variables et le "
        f"poids n'est pas linéaire. La meilleure régression linéaire (validation croisée) est "
        f"{nom_modele(meilleure_lin)} ; ses coefficients sont exportés."
    )
    P("Interprétation (OLS)", "h2")
    maxi = ols_coef.drop(index="const")["coefficient"].abs().sort_values(ascending=False).head(5)
    cites = ", ".join(f"{i} ({ols_coef.loc[i, 'coefficient']:+.1f} kg)" for i in maxi.index)
    P(
        f"Un OLS (statsmodels) est ajusté pour lire les effets : R² du train {r2_ols:.3f}, RMSE "
        f"sur le test {rmse_ols:.2f} kg. Plus forts coefficients : {cites} (variables "
        f"standardisées ; effet d'une variation d'un écart-type, sauf pour les variables "
        f"binaires et catégorielles). Le VIF maximal est {vif.max():.1f}, donc pas de "
        f"colinéarité inquiétante. Le test de Breusch-Pagan donne p = {bp_p:.1e} : "
        f"{'hétéroscédasticité' if bp_p < 0.05 else 'pas d’hétéroscédasticité'} à 5 %, "
        f"{'les écarts-types et p-valeurs de l’OLS sont donc peu fiables.' if bp_p < 0.05 else ''}"
    )
    elements.append(
        _figure(
            figures / "nuage_champion_poids.png",
            8.5,
            "Figure 2 — Poids prédit "
            "contre poids original (test). Lecture : plus un point est proche de la droite pointillée, "
            "plus l'estimation est juste.",
            st,
        )
    )
    elements.append(
        _figure(
            figures / "synthetique_vs_collecte.png",
            14,
            "Figure 3 — Champions : "
            "erreur de poids et F1 de classe selon le type de ligne (test). Lecture : le score global "
            "(gris) masque l'écart entre lignes synthétiques et collectées.",
            st,
        )
    )

    # --------------------------------------------------------------------- 5. cohérence
    P("5. Cohérence entre poids prédit et classe", "h1")
    P(
        "On calcule l'IMC avec le poids prédit puis on le convertit en classe (seuils de l'OMS ; "
        "l'OMS ne scinde pas le surpoids en deux niveaux, la coupure entre les deux niveaux est "
        f"donc apprise sur le train : {champions['coupure_surpoids_apprise']:.1f}). On compare à la "
        "classe prédite directement et à la vraie classe."
    )
    tc = pd.DataFrame(
        {
            "Mesure": [
                "Nombre de personnes",
                "Cohérence (classe via IMC prédit = classe prédite)",
                "Accuracy, classe directe",
                "Accuracy, classe via IMC prédit",
                "Accuracy, classe via IMC vrai (plafond)",
            ],
            "Toutes": [
                f"{int(g['n'])}",
                _pct(g["part_coherence"]),
                _pct(g["accuracy_directe"]),
                _pct(g["accuracy_via_imc_predit"]),
                _pct(g["accuracy_via_imc_vrai"]),
            ],
            "Synthétiques": [
                f"{int(coherence.loc['synthetique', 'n'])}",
                _pct(coherence.loc["synthetique", "part_coherence"]),
                _pct(coherence.loc["synthetique", "accuracy_directe"]),
                _pct(coherence.loc["synthetique", "accuracy_via_imc_predit"]),
                _pct(coherence.loc["synthetique", "accuracy_via_imc_vrai"]),
            ],
            "Collectées": [
                f"{int(coherence.loc['collecte', 'n'])}",
                _pct(coherence.loc["collecte", "part_coherence"]),
                _pct(coherence.loc["collecte", "accuracy_directe"]),
                _pct(coherence.loc["collecte", "accuracy_via_imc_predit"]),
                _pct(coherence.loc["collecte", "accuracy_via_imc_vrai"]),
            ],
        }
    )
    elements.append(_tableau(tc, st, [7 * cm, 2.6 * cm, 2.8 * cm, 2.6 * cm]))
    P("Tableau 5 — Cohérence sur le jeu de test.", "legende")
    P(
        f"Les deux estimations s'accordent dans {_pct(g['part_coherence'])} des cas. Passer par "
        f"l'IMC prédit donne une accuracy de {_pct(g['accuracy_via_imc_predit'])}, contre "
        f"{_pct(g['accuracy_directe'])} pour la classification directe : une erreur de quelques "
        f"kilos suffit à changer de classe. Même avec le vrai IMC l'accuracy plafonne à "
        f"{_pct(g['accuracy_via_imc_vrai'])} : les étiquettes ne se déduisent pas exactement de "
        f"l'IMC, surtout près des seuils."
    )

    # ------------------------------------------------------------------ 6. interface / limites
    P("6. Interface de vérification", "h1")
    P(
        "Une application Streamlit en français charge automatiquement les deux champions et "
        "affiche, pour chaque personne du jeu choisi (test par défaut, entraînement avec un "
        "avertissement, toutes les données, ou un CSV téléversé), la classe prédite avec sa "
        "confiance, le poids prédit, l'IMC prédit, le poids original lu dans la colonne de "
        "référence et l'écart prédit − original. Les métriques sont données globalement et en "
        "deux colonnes (synthétique, collecté), avec une phrase d'explication par figure. Un test "
        "automatisé vérifie que le poids original n'est jamais donné aux modèles."
    )
    P("7. Limites et pistes", "h1")
    P(
        "• Le proxy « synthétique » est une heuristique, liée à la classe ; les métriques sur les "
        f"lignes collectées reposent sur peu de personnes ({int(coherence.loc['collecte', 'n'])} "
        "dans le test) et sont bruitées.<br/>"
        "• Les lignes synthétiques du test ressemblent à des lignes vues à l'entraînement "
        "(voisins SMOTE) : leur score est probablement flatteur (hypothèse non testée).<br/>"
        "• Le biais de genre est mesuré mais pas corrigé.<br/>"
        "• Les grilles d'hyperparamètres sont petites ; l'optimisation au-delà est hors périmètre.<br/>"
        "• Aucun modèle n'est validé médicalement : l'outil est pédagogique.<br/>"
        "• Pistes : évaluer sur de nouvelles données réellement collectées, découper en groupes "
        "pour éviter que des voisins SMOTE se retrouvent de part et d'autre, corriger le biais "
        "de genre, comparer une régression ordinale."
    )

    doc = SimpleDocTemplate(
        str(sortie), pagesize=A4, leftMargin=2 * cm, rightMargin=2 * cm, topMargin=2 * cm,
        bottomMargin=2 * cm, title="Niveaux d'obésité", author=AUTEURE,
    )  # fmt: skip
    sortie.parent.mkdir(parents=True, exist_ok=True)
    doc.build(elements, onFirstPage=_pied, onLaterPages=_pied)
    return sortie


if __name__ == "__main__":
    print(construire_rapport())
