"""Interface Streamlit (en français) : vérifier les modèles champions.

Lancer :  streamlit run src/obesity/app.py
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

from obesity.figures import (
    EXPLICATIONS,
    histogramme_erreurs,
    matrice_confusion_normalisee,
    nuage_predit_original,
)
from obesity.inference import (
    CHOIX_JEUX,
    ErreurJeu,
    charger_champions,
    charger_jeu_prepare,
    lire_televersement,
    metriques_vue_ensemble,
    personne_vers_jeu,
    plus_grands_ecarts,
    predire,
    restreindre_aux_collectees,
)
from obesity.presentation import (
    date_lisible,
    message_egalite,
    nom_classe,
    nom_modele,
    tableau_comparatif,
    tableau_portees,
    tableau_resultats,
)

st.set_page_config(page_title="Niveaux d'obésité", page_icon="📊", layout="wide")


@st.cache_resource(show_spinner="Chargement des meilleurs modèles…")
def champions():
    return charger_champions()


@st.cache_data(show_spinner=False)
def jeu_prepare(nom: str) -> pd.DataFrame:
    return charger_jeu_prepare(nom)


@st.cache_data(show_spinner="Calcul des prédictions…")
def calculer(nom: str, restreint: bool) -> pd.DataFrame:
    jeu = jeu_prepare(nom)
    if restreint:
        jeu = restreindre_aux_collectees(jeu)
    return predire(jeu, champions())


def montrer_figure(fig, legende: str) -> None:
    st.pyplot(fig)
    plt.close(fig)
    st.caption(legende)


# ----------------------------------------------------------------------- en-tête
st.title("Niveaux d'obésité : le meilleur modèle est-il fiable ?")
st.write(
    "Cette page applique automatiquement les **meilleurs modèles** (choisis sur la validation "
    "croisée des données d'entraînement) à des personnes : elle prédit leur **classe** "
    "d'obésité et leur **poids**, puis compare chaque poids prédit au **poids original** pour "
    "juger la précision. Outil pédagogique : ce n'est pas un avis médical."
)

try:
    champ = champions()
except FileNotFoundError:
    st.error(
        "Modèles introuvables. Entraînez-les d'abord avec les commandes du README "
        "(`make data`, `make train`, `make evaluate`)."
    )
    st.stop()

# ------------------------------------------------------------- meilleurs modèles
infos = champ.infos
with st.container(border=True):
    st.subheader("Meilleurs modèles chargés automatiquement")
    col_classe, col_poids = st.columns(2)
    with col_classe:
        c = infos["classe"]
        st.markdown(f"**Classe : {nom_modele(c['modele'])}**")
        st.write(f"Score de validation croisée (F1 macro) : **{c['cv_f1_macro']:.3f}**")
        st.write(f"Score sur le test (F1 macro) : **{c['test_f1_macro']:.3f}**")
        st.write(f"Date d'entraînement : {date_lisible(c['date_entrainement'])}")
        egalite = message_egalite(c)
        if egalite:
            st.warning(
                f"{egalite} : l'écart de F1 en validation croisée est inférieur à 0,005, "
                "ces modèles sont statistiquement indiscernables."
            )
    with col_poids:
        p = infos["poids"]
        st.markdown(f"**Poids : {nom_modele(p['modele'])}**")
        st.write(f"Score de validation croisée (RMSE) : **{p['cv_rmse']:.2f} kg**")
        st.write(f"Score sur le test (RMSE) : **{p['test_rmse']:.2f} kg**")
        st.write(f"Date d'entraînement : {date_lisible(p['date_entrainement'])}")

with st.expander("Comparer tous les modèles"):
    st.markdown("**Classification** (triée par validation croisée)")
    st.dataframe(tableau_comparatif("classe"), hide_index=True)
    st.markdown("**Estimation du poids** (triée par validation croisée)")
    st.dataframe(tableau_comparatif("poids"), hide_index=True)
    st.caption(
        "Le choix du meilleur modèle se fait uniquement sur la validation croisée du train ; "
        "le test sert seulement à rapporter les scores."
    )

onglet_jeu, onglet_personne = st.tabs(["Résultats sur un jeu de données", "Saisir une personne"])


# ----------------------------------------------------------------------- jeu de données
def afficher_jeu() -> None:
    st.sidebar.header("Jeu de données")
    choix = st.sidebar.radio(
        "Quel jeu prétraité utiliser ?",
        list(CHOIX_JEUX),
        format_func=CHOIX_JEUX.get,
        index=0,
    )
    restreint = st.sidebar.checkbox(
        "Restreindre aux lignes collectées (proxy)",
        help=(
            "Garde seulement les lignes dont les échelles ordinales sont des entiers avant "
            "arrondi. Heuristique : environ trois quarts des lignes du jeu sont synthétiques "
            "(SMOTE), et quelques lignes synthétiques peuvent passer pour collectées."
        ),
    )
    try:
        if choix == "televerse":
            fichier = st.sidebar.file_uploader("CSV à analyser", type="csv")
            if fichier is None:
                st.info(
                    "Téléversez un CSV avec les colonnes du jeu nettoyé : Gender, Age, Height "
                    "(en mètres), family_history_with_overweight, FAVC, FCVC, NCP, CAEC, SMOKE, "
                    "CH2O, SCC, FAF, TUE, CALC, MTRANS. Facultatif : Weight (kg) et NObeyesdad "
                    "pour la comparaison, is_synthetic_proxy pour la séparation."
                )
                return
            jeu = lire_televersement(fichier)
            if restreint:
                jeu = restreindre_aux_collectees(jeu)
            res = predire(jeu, champ)
        else:
            res = calculer(choix, restreint)
    except ErreurJeu as erreur:
        st.error(str(erreur))
        return

    if choix in ("train", "tout"):
        st.warning(
            "Attention : le modèle a déjà vu ces données (jeu d'entraînement). Les résultats "
            "sont trop optimistes : utilisez le jeu de test pour une évaluation honnête."
        )
    if choix == "tout":
        st.caption("La colonne « origine » (dans le tableau détaillé) distingue train et test.")
    if res.empty:
        st.error("Aucune ligne à analyser avec ces choix.")
        return

    st.subheader(f"{len(res)} personnes analysées")
    detail = tableau_resultats(res)
    if choix == "tout":
        detail["Origine"] = res["origine"].map({"train": "entraînement", "test": "test"})
    st.dataframe(detail, hide_index=True)
    st.caption(
        "Écart = poids prédit − poids original (kg). Positif : poids surestimé ; négatif : "
        "sous-estimé. Le poids original vient de la colonne de référence et n'est jamais "
        "donné aux modèles."
    )

    vue = metriques_vue_ensemble(res)
    st.header("Vue d'ensemble")
    g = vue["global"]
    if "poids" in g:
        st.subheader("Poids")
        cols = st.columns(5)
        cols[0].metric("Erreur moyenne (MAE)", f"{g['poids']['mae']:.2f} kg")
        cols[1].metric("RMSE", f"{g['poids']['rmse']:.2f} kg")
        cols[2].metric("R²", f"{g['poids']['r2']:.3f}")
        cols[3].metric("À ±5 kg", f"{100 * g['poids']['pct_5kg']:.1f} %")
        cols[4].metric("À ±10 kg", f"{100 * g['poids']['pct_10kg']:.1f} %")
        gauche, droite = st.columns(2)
        with gauche:
            montrer_figure(nuage_predit_original(res), EXPLICATIONS["nuage"])
        with droite:
            montrer_figure(histogramme_erreurs(res), EXPLICATIONS["histogramme"])
    else:
        st.info("Poids original absent : impossible de comparer les poids prédits.")

    if "classe" in g:
        st.subheader("Classe")
        cols = st.columns(3)
        cols[0].metric("Accuracy", f"{100 * g['classe']['accuracy']:.1f} %")
        cols[1].metric("Accuracy à ±1 classe", f"{100 * g['classe']['accuracy_pm1']:.1f} %")
        cols[2].metric("F1 macro", f"{g['classe']['f1_macro']:.3f}")
        vraies = res.dropna(subset=["vraie_classe"])
        montrer_figure(
            matrice_confusion_normalisee(vraies["vraie_classe"], vraies["classe_predite"]),
            EXPLICATIONS["confusion"],
        )
    else:
        st.info("Vraie classe absente : impossible de calculer les métriques de classe.")

    st.subheader("Cohérence")
    st.metric(
        "Classe issue de l'IMC prédit = classe prédite directement",
        f"{100 * g['coherence']:.1f} %",
    )
    st.caption(
        "Comment lire : on calcule l'IMC avec le poids prédit, on le convertit en classe, et on "
        "regarde si c'est la même classe que celle prédite directement. Plus la part est "
        "élevée, plus les deux estimations se confirment."
    )

    st.header("Synthétique contre collecté")
    if len(vue) > 1:
        st.table(tableau_portees(vue))
        st.caption(
            "Une grande partie des lignes est synthétique (SMOTE) : le modèle y a souvent des "
            "voisins très proches dans ses données d'entraînement, et le score global peut "
            "être trompeur. Comparez les colonnes : la colonne « collectées » est plus proche "
            "d'un usage réel, mais elle compte peu de personnes (voir la première ligne)."
        )
    else:
        st.table(tableau_portees(vue))
        st.info(
            "La colonne is_synthetic_proxy est absente : seules les métriques globales sont "
            "affichées."
        )

    st.header("Les plus grands écarts de poids")
    pires = plus_grands_ecarts(res)
    if pires.empty:
        st.info("Pas de poids original : aucun écart à trier.")
    else:
        tri = tableau_resultats(pires)
        tri["Écart absolu (kg)"] = pires["ecart_absolu_kg"].round(1)
        st.dataframe(tri, hide_index=True)
        st.caption("Les pires erreurs en premier : utile pour repérer où le modèle se trompe.")


with onglet_jeu:
    afficher_jeu()

# ------------------------------------------------------------------ saisie manuelle
with onglet_personne:
    st.subheader("Saisir une personne")
    st.write(
        "Renseignez les variables ci-dessous (survolez le point d'interrogation pour un guide)."
    )
    oui_non = {"Non": "no", "Oui": "yes"}
    freq = {"Non": "no", "Parfois": "Sometimes", "Souvent": "Frequently", "Toujours": "Always"}
    with st.form("saisie"):
        a, b, c = st.columns(3)
        genre = a.selectbox(
            "Genre",
            ["Female", "Male"],
            format_func={"Female": "Femme", "Male": "Homme"}.get,
            help="Genre déclaré de la personne.",
        )
        age = b.number_input(
            "Âge (ans)", 14, 61, 25, help="Âge en années (14 à 61 dans les données)."
        )
        taille = c.number_input(
            "Taille (m)",
            1.40,
            2.10,
            1.70,
            0.01,
            help="Taille en mètres. Utilisée seulement par le modèle de poids.",
        )
        a, b, c = st.columns(3)
        antecedents = a.selectbox(
            "Antécédents familiaux de surpoids", list(oui_non),
            help="Un membre de la famille a-t-il déjà été en surpoids ?",
        )  # fmt: skip
        favc = b.selectbox(
            "Aliments très caloriques fréquents", list(oui_non),
            help="Consommez-vous souvent des aliments riches en calories ?",
        )  # fmt: skip
        fcvc = c.select_slider(
            "Légumes dans les repas", [1, 2, 3], 2,
            help="1 : jamais, 2 : parfois, 3 : toujours (description du jeu de données).",
        )  # fmt: skip
        a, b, c = st.columns(3)
        ncp = a.select_slider(
            "Repas principaux par jour", [1, 2, 3, 4], 3,
            help="Échelle de 1 à 4 : 1 = peu de repas, 3 et 4 = trois repas ou plus.",
        )  # fmt: skip
        caec = b.selectbox(
            "Grignotage entre les repas", list(freq), 1,
            help="Fréquence à laquelle vous mangez entre les repas.",
        )  # fmt: skip
        smoke = c.selectbox("Fumeur", list(oui_non), help="La personne fume-t-elle ?")
        a, b, c = st.columns(3)
        ch2o = a.select_slider(
            "Eau par jour", [1, 2, 3], 2,
            help="1 : moins d'un litre, 2 : entre 1 et 2 litres, 3 : plus de 2 litres.",
        )  # fmt: skip
        scc = b.selectbox(
            "Surveille ses calories",
            list(oui_non),
            help="Contrôlez-vous les calories que vous consommez ?",
        )
        faf = c.select_slider(
            "Activité physique par semaine", [0, 1, 2, 3], 1,
            help="0 : aucune, 1 : 1 à 2 jours, 2 : 2 à 4 jours, 3 : 4 à 5 jours.",
        )  # fmt: skip
        a, b, c = st.columns(3)
        tue = a.select_slider(
            "Temps passé devant les écrans", [0, 1, 2], 1,
            help="0 : 0 à 2 heures par jour, 1 : 3 à 5 heures, 2 : plus de 5 heures.",
        )  # fmt: skip
        calc = b.selectbox(
            "Consommation d'alcool", ["Non", "Parfois", "Souvent"], 1,
            help="Fréquence de consommation d'alcool.",
        )  # fmt: skip
        transport = c.selectbox(
            "Moyen de transport habituel",
            ["Public_Transportation", "Walking", "Automobile", "Motorbike", "Bike"],
            format_func={
                "Public_Transportation": "Transports en commun",
                "Walking": "Marche",
                "Automobile": "Voiture",
                "Motorbike": "Moto",
                "Bike": "Vélo",
            }.get,
            help="Moyen de transport le plus utilisé.",
        )
        connait = st.checkbox(
            "Je connais le vrai poids",
            help="Cochez pour afficher l'écart entre le poids prédit et le vrai poids.",
        )
        vrai_poids = st.number_input("Vrai poids (kg)", 30.0, 250.0, 70.0, 0.1)
        envoyer = st.form_submit_button("Prédire")

    if envoyer:
        valeurs = {
            "Gender": genre,
            "Age": float(age),
            "Height": float(taille),
            "family_history_with_overweight": oui_non[antecedents],
            "FAVC": oui_non[favc],
            "FCVC": int(fcvc),
            "NCP": int(ncp),
            "CAEC": freq[caec],
            "SMOKE": oui_non[smoke],
            "CH2O": int(ch2o),
            "SCC": oui_non[scc],
            "FAF": int(faf),
            "TUE": int(tue),
            "CALC": {"Non": "no", "Parfois": "Sometimes", "Souvent": "Frequently"}[calc],
            "MTRANS": transport,
        }
        resultat = predire(
            personne_vers_jeu(valeurs, float(vrai_poids) if connait else None), champ
        ).iloc[0]
        cols = st.columns(4)
        cols[0].metric("Classe prédite", nom_classe(resultat["classe_predite"]))
        cols[1].metric("Confiance", f"{100 * resultat['confiance']:.1f} %")
        cols[2].metric("Poids prédit", f"{resultat['poids_predit']:.1f} kg")
        cols[3].metric("IMC prédit", f"{resultat['imc_predit']:.1f}")
        st.write(f"Classe issue de l'IMC prédit : **{nom_classe(resultat['classe_via_imc'])}**.")
        if connait:
            st.metric(
                "Écart (prédit − vrai poids)",
                f"{resultat['ecart_kg']:+.1f} kg",
                help="Positif : le modèle surestime le poids ; négatif : il le sous-estime.",
            )
