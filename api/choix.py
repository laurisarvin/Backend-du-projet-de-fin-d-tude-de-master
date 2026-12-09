# -*- coding: utf-8 -*-
"""Le modèle qui répond : un seul par échelle, le recommandé.

L'application ne sert que le modèle **recommandé** par la section 7.18 du notebook :
parmi les quatre meilleurs modèles de l'échelle, celui qui obtient le meilleur rang
moyen sur la validation 2013-2016, sur quatre mesures — précision, rappel, F1 et
AUC PR —, le plus simple l'emportant à égalité. C'est lui qui répond aux analyses, à son
propre seuil de décision.

Les trois autres meilleurs modèles de l'échelle ne répondent pas. Ils restent
présentés, avec leurs mesures, dans la page des algorithmes (module `algorithmes`) :
ils justifient le choix du recommandé, ils ne sont pas une offre de modèles.

Rien n'est réentraîné ici. Le modèle arrive avec son seuil de décision et ses
mesures sur le test, lues dans son fichier de métadonnées : la page d'analyse et
celle des algorithmes ne peuvent pas afficher deux chiffres différents pour lui.
"""
from . import meilleurs, reseau
from .modele import ECHELLES, interrogeable, verifier


class ModeleNonServi(Exception):
    """Le modèle demandé n'est pas le recommandé, ou le recommandé ne peut pas répondre."""


def modele_servi(echelle):
    """Le modèle qui répond à cette échelle, avec son seuil, ses mesures et sa disponibilité."""
    charge = verifier(echelle)
    cle = charge["recommande"]
    infos = charge["infos"]
    description = meilleurs.DESCRIPTIONS[cle]
    sequence = meilleurs.entree(echelle, cle)["type"] == "lstm"
    disponible = not sequence or reseau.disponible(echelle)

    return {
        "echelle": echelle,
        "titre": ECHELLES[echelle]["titre"],
        "nom": infos["algorithme"],
        "cle": cle,
        "famille": description["famille"],
        "principe": description["principe"],
        "desequilibre": meilleurs.desequilibre(cle, infos.get("hyperparametres")),
        "hyperparametres": infos.get("hyperparametres"),
        "reglages_retenus": meilleurs.reglages_lisibles(infos.get("hyperparametres")),
        "seuil_conseille": meilleurs.seuil_exact(echelle, cle),
        "choix_du_seuil": infos["choix_du_seuil"],
        "validation": meilleurs.validation(echelle, cle),
        "regle_de_recommandation": meilleurs.recapitulatif(echelle)["regle"],
        "observations_test": infos["observations_test"],
        "mesures": infos["mesures_sur_le_test"],
        "sequence": sequence,
        "disponible": disponible,
        "raison": None if disponible else reseau.raison_indisponible(echelle),
        "exploitable": infos["exploitable"],
        "taux_de_base": infos["taux_de_base_test"],
    }


def modele_qui_repond(echelle, nom=None):
    """Le modèle recommandé, prêt à prédire.

    Une demande qui nomme un autre modèle est refusée, et le refus dit pourquoi :
    mieux vaut une erreur claire qu'une réponse donnée en silence par un autre
    modèle que celui qui a été demandé.
    """
    charge = verifier(echelle)
    recommande = charge["infos"]["algorithme"]

    if nom and nom != recommande:
        raise ModeleNonServi(
            "L'application ne sert que le modèle recommandé à l'échelle « %s » : %s. "
            "Les autres algorithmes sont comparés dans la page des algorithmes, mais "
            "ne répondent pas." % (echelle, recommande))

    interroge = interrogeable(echelle)
    if interroge.get("sequence") and not reseau.disponible(echelle):
        raise ModeleNonServi(reseau.raison_indisponible(echelle))
    return interroge
