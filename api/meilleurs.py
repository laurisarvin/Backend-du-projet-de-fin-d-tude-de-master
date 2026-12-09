# -*- coding: utf-8 -*-
"""Les meilleurs modèles enregistrés par le notebook (section 7.18).

À chaque échelle, le notebook enregistre la meilleure version de chacun des quatre
algorithmes — régression logistique, forêt aléatoire, XGBoost, LSTM — avec le même
protocole : hyperparamètres choisis par validation croisée temporelle sur 1994-2012,
pondération des classes, seuil de décision choisi sur la validation 2013-2016,
apprentissage final sur 1994-2016, mesure unique sur 2017-2024. Il écrit aussi, par échelle, un récapitulatif `meilleurs_<echelle>.json`
qui désigne le modèle recommandé. Le F1 ne décide pas seul : sur la validation, les
quatre algorithmes sont classés sur la précision, le rappel, le F1 et l'AUC PR, et le
meilleur rang moyen l'emporte ; à égalité, le modèle le plus simple.

L'application ne réentraîne rien. Elle relit ces fichiers, et les prédictions de
chaque modèle sur la période de test (`<modele>_test.joblib`), de sorte que les
pages affichent exactement les chiffres du notebook — et du mémoire.
"""
import json
import warnings
from pathlib import Path

import joblib

# le dossier du mémoire, quatre niveaux au-dessus de ce fichier
RACINE = Path(__file__).resolve().parent.parent.parent.parent
DOSSIER_MODELES = RACINE / "modeles"

# Ce que fait chaque algorithme, et comment il traite la classe rare. Les réglages
# eux-mêmes ne sont pas écrits ici : le notebook les choisit par validation croisée
# temporelle, échelle par échelle, et les enregistre avec le modèle.
DESCRIPTIONS = {
    "regression_logistique": {
        "famille": "linéaire",
        "principe": "Combine les variables par une somme pondérée, après mise à la même "
                    "échelle, et en tire une probabilité ; la force de la régularisation "
                    "est réglée par validation croisée.",
        "desequilibre": "class_weight=\"balanced\"",
    },
    "foret_aleatoire": {
        "famille": "arbres en parallèle",
        "principe": "Trois cents arbres construits sur des tirages différents, dont on "
                    "moyenne les votes ; profondeur, taille des feuilles et part des "
                    "variables réglées par validation croisée.",
        "desequilibre": "class_weight=\"balanced\"",
    },
    "xgboost": {
        "famille": "arbres en série",
        "principe": "Des arbres construits l'un après l'autre, chacun corrigeant les "
                    "erreurs des précédents ; nombre d'arbres, profondeur, pas "
                    "d'apprentissage et régularisation réglés par validation croisée.",
        "desequilibre": "scale_pos_weight = négatifs / positifs",
    },
    "lstm": {
        "famille": "réseau récurrent",
        "principe": "Lit la séquence des périodes précédentes au lieu de recevoir des "
                    "résumés déjà calculés ; taille du réseau, abandon et pas "
                    "d'apprentissage réglés par validation croisée.",
        "desequilibre": "class_weight sur la classe rare",
    },
}


# Les noms lisibles des hyperparamètres enregistrés par le notebook.
LIBELLES_DES_REGLAGES = {
    "C": "C (inverse de la régularisation)", "penalite": "pénalité",
    "profondeur": "profondeur", "feuille": "observations par feuille",
    "variables": "variables par nœud", "arbres": "arbres", "taux": "pas d'apprentissage",
    "poids_min_feuille": "poids minimal par feuille", "echantillon": "part des lignes",
    "colonnes": "part des colonnes", "lambda": "régularisation L2",
    "memoire": "mémoire du LSTM", "cachee": "couche cachée", "abandon": "abandon",
}
VALEURS_LISIBLES = {"sqrt": "racine du nombre", "l1": "L1", "l2": "L2"}


def reglages_lisibles(hyperparametres):
    """Les hyperparamètres retenus, en une ligne ; la pondération est décrite à part."""
    if not hyperparametres:
        return None
    morceaux = []
    for nom, valeur in hyperparametres.items():
        if nom == "ponderation":
            continue
        if valeur is None:
            valeur = "sans limite"
        elif isinstance(valeur, str):
            valeur = VALEURS_LISIBLES.get(valeur, valeur)
        morceaux.append("%s : %s" % (LIBELLES_DES_REGLAGES.get(nom, nom), valeur))
    return " · ".join(morceaux)


def desequilibre(cle, hyperparametres):
    """Le traitement de la classe rare, précisé par la pondération retenue le cas échéant."""
    ponderation = (hyperparametres or {}).get("ponderation")
    if cle == "xgboost" and ponderation == "racine":
        return "scale_pos_weight = racine de (négatifs / positifs)"
    if cle == "foret_aleatoire" and ponderation == "balanced_subsample":
        return "class_weight=\"balanced_subsample\""
    return DESCRIPTIONS[cle]["desequilibre"]


class MeilleursIndisponibles(Exception):
    """Le notebook n'a pas encore enregistré les meilleurs modèles de cette échelle."""


def _lire_json(chemin):
    return json.loads(Path(chemin).read_text(encoding="utf-8"))


def recapitulatif(echelle):
    """Le fichier `meilleurs_<echelle>.json` : les quatre modèles et le recommandé."""
    chemin = DOSSIER_MODELES / ("meilleurs_%s.json" % echelle)
    if not chemin.exists():
        raise MeilleursIndisponibles(
            "le fichier %s est absent : exécutez la section 7.18 du notebook" % chemin.name)
    return _lire_json(chemin)


def entrees(echelle):
    """Les quatre modèles de l'échelle, dans l'ordre du notebook."""
    return recapitulatif(echelle)["algorithmes"]


def entree(echelle, cle):
    """La ligne du récapitulatif pour un algorithme donné."""
    for une in entrees(echelle):
        if une["cle"] == cle:
            return une
    raise KeyError(cle)


def cle_recommandee(echelle):
    return recapitulatif(echelle)["recommande"]


def infos(echelle, cle):
    """Les métadonnées complètes d'un modèle : seuil, mesures, périodes, variables."""
    return _lire_json(DOSSIER_MODELES / (entree(echelle, cle)["fichier"] + ".json"))


def validation(echelle, cle):
    """Ce qui a servi à choisir le modèle recommandé : les quatre mesures de décision
    sur la validation 2013-2016, au seuil retenu, et le rang moyen qu'elles donnent
    parmi les quatre algorithmes de l'échelle (1 = premier partout)."""
    return {
        "mesures": infos(echelle, cle)["mesures_sur_la_validation_au_seuil_retenu"],
        "rang_moyen": entree(echelle, cle)["rang_moyen_validation"],
    }


_SEUILS = {}


def seuil_exact(echelle, cle):
    """Le seuil de décision non arrondi, tel que le notebook l'a appliqué.

    Le JSON l'arrondit à trois décimales pour la lecture ; mesurer à ce seuil
    arrondi déplacerait parfois une période d'une classe à l'autre, et un F1 du
    tableau différerait d'un millième de celui du notebook. Le seuil exact voyage
    dans le fichier du modèle.
    """
    if (echelle, cle) not in _SEUILS:
        une = entree(echelle, cle)
        suffixe = "_preparation.joblib" if une["type"] == "lstm" else ".joblib"
        _SEUILS[(echelle, cle)] = float(
            joblib.load(DOSSIER_MODELES / (une["fichier"] + suffixe))["seuil"])
    return _SEUILS[(echelle, cle)]


def predictions_du_test(echelle, cle):
    """Les classes réelles et les probabilités du modèle sur la période de test."""
    enregistre = joblib.load(DOSSIER_MODELES / (entree(echelle, cle)["fichier"] + "_test.joblib"))
    return enregistre["y"], enregistre["probabilite"]


def charger_classique(echelle, cle):
    """Relit un modèle scikit-learn ou XGBoost, avec les désaccords de version éventuels."""
    base = DOSSIER_MODELES / entree(echelle, cle)["fichier"]
    with warnings.catch_warnings(record=True) as alertes:
        warnings.simplefilter("always")
        enregistre = joblib.load(base.with_suffix(".joblib"))
    return {
        "modele": enregistre["modele"],
        "colonnes": enregistre["colonnes"],
        "seuil": enregistre["seuil"],
        "desaccords_de_version": [str(alerte.message) for alerte in alertes
                                  if "InconsistentVersion" in alerte.category.__name__],
    }


def fichiers(echelle):
    """Tous les fichiers dont dépendent les pages : sert d'empreinte au besoin."""
    noms = [DOSSIER_MODELES / ("meilleurs_%s.json" % echelle)]
    for une in entrees(echelle):
        base = DOSSIER_MODELES / une["fichier"]
        noms += [base.with_suffix(".json"), Path(str(base) + "_test.joblib")]
    return noms
