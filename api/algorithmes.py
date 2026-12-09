# -*- coding: utf-8 -*-
"""La comparaison des quatre algorithmes, échelle par échelle (section 7.18).

Chaque ligne est le meilleur modèle enregistré par le notebook pour un algorithme,
mesuré sur la période de test 2017-2024 **au seuil qu'il porte** — celui qui
maximise le F1 sur la validation. Les mesures sont recalculées ici à partir des
prédictions enregistrées, avec la fonction de mesure du notebook : elles ne sont
pas recopiées, et ne peuvent donc pas diverger de ce que le modèle a fait.

Chaque ligne porte aussi ce qui a désigné le modèle recommandé, et qui ne se lit pas
sur le test : ses quatre mesures de décision sur la validation 2013-2016 et son rang
moyen parmi les quatre algorithmes.

La référence — répondre « pas extrême » à toute période — sert d'étalon : un modèle
qui ne fait pas mieux n'a rien appris.
"""
import numpy as np

from . import meilleurs
from .apprentissage import mesurer
from .modele import ECHELLES, verifier

REFERENCE = "Référence (répond toujours non)"


def _ligne(echelle, une, recommande):
    infos = meilleurs.infos(echelle, une["cle"])
    y, probabilite = meilleurs.predictions_du_test(echelle, une["cle"])
    seuil = meilleurs.seuil_exact(echelle, une["cle"])
    resultat = mesurer(y, (probabilite >= seuil).astype(int), probabilite)
    description = meilleurs.DESCRIPTIONS[une["cle"]]
    hyperparametres = infos.get("hyperparametres")

    return {
        "nom": infos["algorithme"],
        "cle": une["cle"],
        "retenu": une["cle"] == recommande,
        "famille": description["famille"],
        "principe": description["principe"],
        "desequilibre": meilleurs.desequilibre(une["cle"], hyperparametres),
        "hyperparametres": hyperparametres,
        "reglages_retenus": meilleurs.reglages_lisibles(hyperparametres),
        "reglage_des_hyperparametres": infos.get("reglage_des_hyperparametres"),
        "seuil": infos["seuil_retenu"],
        "choix_du_seuil": infos["choix_du_seuil"],
        "validation": meilleurs.validation(echelle, une["cle"]),
        "observations_test": int(len(y)),
        "ecart_entrainement_test_AUC_PR": infos["ecart_entrainement_test_AUC_PR"],
        "mesures": resultat["mesures"],
        "matrice": resultat["matrice"],
    }


def comparaison(echelle):
    """Les quatre meilleurs modèles de l'échelle et la référence, sur la période de test."""
    charge = verifier(echelle)
    recommande = charge["recommande"]
    lignes = [_ligne(echelle, une, recommande) for une in meilleurs.entrees(echelle)]

    # la référence se mesure sur le test des modèles classiques, le plus complet
    classique = [une for une in meilleurs.entrees(echelle) if une["type"] == "classique"][0]
    infos_classique = meilleurs.infos(echelle, classique["cle"])
    y, _ = meilleurs.predictions_du_test(echelle, classique["cle"])
    reference = mesurer(y, np.zeros(len(y), dtype=int), np.zeros(len(y)))
    lignes.insert(0, {
        "nom": REFERENCE, "cle": "reference", "retenu": False, "famille": "aucune",
        "principe": "Répond « pas extrême » à toutes les périodes. Ne prédit rien : sert "
                    "d'étalon. Un modèle qui ne fait pas mieux n'a rien appris.",
        "desequilibre": "aucun traitement — c'est justement ce qu'on veut montrer",
        "hyperparametres": None, "reglages_retenus": None, "reglage_des_hyperparametres": None,
        "seuil": None, "choix_du_seuil": None, "validation": None,
        "observations_test": int(len(y)), "ecart_entrainement_test_AUC_PR": None,
        "mesures": reference["mesures"], "matrice": reference["matrice"],
    })

    apprentissage = infos_classique["observations_apprentissage"]
    extremes = infos_classique["extremes_apprentissage"]

    return {
        "echelle": echelle,
        "titre": ECHELLES[echelle]["titre"],
        "libelle": ECHELLES[echelle]["libelle"],
        "recommande": charge["infos"]["algorithme"],
        "regle_de_recommandation": meilleurs.recapitulatif(echelle)["regle"],
        "mesures_de_decision": meilleurs.recapitulatif(echelle)["mesures_de_decision"],
        "reglages": {
            "poids_de_la_classe_rare": round((apprentissage - extremes) / max(extremes, 1), 1),
            "annee_de_coupure": infos_classique["annee_de_coupure"],
            "periode_apprentissage": infos_classique["periode_apprentissage"],
            "periode_test": infos_classique["periode_test"],
        },
        "jeu": {
            "observations_entrainement": apprentissage,
            "extremes_entrainement": extremes,
            "observations_test": infos_classique["observations_test"],
            "extremes_test": infos_classique["extremes_test"],
            # l'AUC PR d'un modèle qui n'apprend rien : c'est face à elle que l'AUC PR se lit
            "taux_de_base": infos_classique["taux_de_base_test"],
        },
        "algorithmes": lignes,
    }
