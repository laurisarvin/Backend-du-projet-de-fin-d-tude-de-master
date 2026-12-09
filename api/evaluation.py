# -*- coding: utf-8 -*-
"""Performances du modèle recommandé de chaque échelle, sur la période de test.

Le modèle recommandé est, parmi les quatre meilleurs modèles de la section 7.18,
celui qui obtient le meilleur rang moyen sur la validation, sur la précision, le
rappel, le F1 et l'AUC PR. Ses mesures sont recalculées ici à partir
de ses prédictions enregistrées sur 2017-2024, avec la fonction de mesure du
notebook : aucun chiffre n'est écrit en dur, et aucun ne peut diverger du mémoire.
"""
from . import meilleurs
from .apprentissage import mesurer
from .modele import ECHELLES, verifier


def seuil_du_modele(echelle):
    """Le seuil exact que porte le modèle recommandé, choisi sur la validation."""
    charge = verifier(echelle)
    return meilleurs.seuil_exact(echelle, charge["recommande"])


def performances(echelle, seuil=None):
    """Les performances du modèle recommandé d'une échelle. Sans seuil : le sien."""
    charge = verifier(echelle)
    infos = charge["infos"]
    if seuil is None:
        seuil = seuil_du_modele(echelle)

    y, probabilite = meilleurs.predictions_du_test(echelle, charge["recommande"])
    resultat = mesurer(y, (probabilite >= seuil).astype(int), probabilite)

    resultat["periode"] = {
        "entrainement": infos["periode_apprentissage"],
        "test": infos["periode_test"],
        "observations_entrainement": infos["observations_apprentissage"],
        "extremes_entrainement": infos["extremes_apprentissage"],
        "observations_test": int(len(y)),
        "extremes_reels": int(y.sum()),
        "taux_de_base": round(float(y.mean()), 3),
    }

    resultat["modele"] = {
        "nom": infos["algorithme"],
        "echelle": echelle,
        "libelle": ECHELLES[echelle]["libelle"],
        "titre": ECHELLES[echelle]["titre"],
        "question": ECHELLES[echelle]["question"],
        "definition": ECHELLES[echelle]["definition"],
        "exploitable": infos["exploitable"],
        "commentaire": infos["commentaire"],
        "ecart_entrainement_test_AUC_PR": infos["ecart_entrainement_test_AUC_PR"],
        "seuil_de_decision": round(seuil, 3),
        "choix_du_seuil": infos["choix_du_seuil"],
        "validation": meilleurs.validation(echelle, charge["recommande"]),
    }

    return resultat


def deplacements_du_seuil(echelle, seuils=(0.3, 0.4, 0.5, 0.6, 0.7)):
    """Ce que devient la décision quand on déplace le seuil (section 7.11 du mémoire).

    Le seuil retenu sur la validation est ajouté à la liste, pour que la page
    puisse le situer parmi les autres.
    """
    charge = verifier(echelle)
    y, probabilite = meilleurs.predictions_du_test(echelle, charge["recommande"])
    retenu = seuil_du_modele(echelle)

    lignes = []
    for seuil in sorted(set(seuils) | {retenu}):
        resultat = mesurer(y, (probabilite >= seuil).astype(int), probabilite)
        lignes.append({
            "seuil": round(seuil, 3),
            "retenu": seuil == retenu,
            "detectes": resultat["matrice"]["detectes"],
            "manques": resultat["matrice"]["manques"],
            "fausses_alertes": resultat["matrice"]["fausses_alertes"],
            "Rappel": resultat["mesures"]["Rappel"],
            "Precision": resultat["mesures"]["Precision"],
            "F1": resultat["mesures"]["F1"],
            # L'accuracy est affichée ici pour ce qu'elle démontre : elle monte
            # quand le seuil monte, c'est-à-dire quand le modèle détecte de moins
            # en moins d'extrêmes. La suivre reviendrait à choisir le pire réglage.
            "Accuracy": resultat["mesures"]["Accuracy"],
        })

    return lignes
