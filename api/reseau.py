# -*- coding: utf-8 -*-
"""Les reseaux LSTM enregistres par le notebook (section 7.18, meilleur_<echelle>_lstm).

L'application ne sert un reseau qu'a l'echelle ou il est le modele recommande.
Il ne se sert pas comme les autres modeles : un modele classique attend une
ligne d'indices decrivant la periode precedente ; un LSTM attend
une **sequence** : les douze mois qui precedent au mois, les trente jours au
jour, les trois annees a l'annee. Le serveur doit donc relire davantage du
releve depose, et pas seulement la periode d'avant.

Rien n'est reentraine ici. Le notebook enregistre trois fichiers par reseau :
le modele Keras, les deux normalisations, et les metadonnees qui disent quelle
sequence lui donner. Sans TensorFlow, ou sans ces fichiers, l'echelle repond
simplement que le reseau n'est pas disponible — les autres modeles continuent
de fonctionner.

Les temperatures sont le piege habituel : au mois et a l'annee le notebook les
a apprises en Kelvin, au jour en degres. La conversion suit donc l'echelle, et
non une regle generale qui serait fausse une fois sur trois.
"""
import json
import sys
import zipfile
from pathlib import Path

import numpy as np

from .importation import sequence_pour_reseau
from .modele import (DOSSIER_MODELES, ECHELLES_AVEC_MOIS, MOIS_EN_LETTRES,
                     PYTHON_DU_SERVEUR, ZERO_CELSIUS_EN_KELVIN)

try:
    import joblib
    import keras
    KERAS_DISPONIBLE = True
    RAISON_ABSENCE = None
except ImportError as probleme:                       # pragma: no cover
    KERAS_DISPONIBLE = False
    RAISON_ABSENCE = "%s : %s" % (type(probleme).__name__, probleme)

# Le nom par defaut, quand les metadonnees ne sont pas lisibles.
NOM = "LSTM (reseau recurrent)"

FICHIERS = {"jour": "meilleur_jour_lstm", "mois": "meilleur_mois_lstm",
            "annee": "meilleur_annee_lstm"}

# Les temperatures de la sequence et du contexte, echelle par echelle. Au jour,
# le reseau a appris les degres du releve ; au mois et a l'annee, les moyennes
# passees par xclim, donc des Kelvin.
EN_KELVIN = {"jour": False, "mois": True, "annee": True}

_CHARGES = {}


def _version_qui_a_enregistre(base):
    """La version de Keras inscrite dans le fichier, sans avoir a l'ouvrir avec Keras.

    Un `.keras` est une archive zip qui porte ses metadonnees en clair : on peut
    donc savoir qui l'a ecrit meme quand on ne sait pas le relire.
    """
    try:
        with zipfile.ZipFile(base.with_suffix(".keras")) as archive:
            return json.loads(archive.read("metadata.json"))["keras_version"]
    except Exception:
        return None


def _expliquer_l_echec(base, probleme):
    """Dit pourquoi le reseau ne se lit pas, en une phrase utilisable.

    Keras, quand il bute sur une couche ecrite par une version plus recente, repond
    par plusieurs milliers de caracteres de configuration. Le lecteur y perd la
    seule chose qui compte : ce n'est pas le modele qui est casse, c'est
    l'interpreteur qui n'est pas le bon.
    """
    enregistree = _version_qui_a_enregistre(base)

    if enregistree and enregistree != keras.__version__:
        venv = PYTHON_DU_SERVEUR
        return ("ce reseau a ete enregistre par Keras %s, or le serveur tourne avec "
                "Keras %s (%s). Les deux versions n'ecrivent pas les couches de la "
                "meme facon. Lancez le serveur dans son environnement virtuel : "
                "%s manage.py runserver"
                % (enregistree, keras.__version__, sys.executable, venv))

    return ("le reseau de cette echelle n'a pas pu etre lu — %s : %s"
            % (type(probleme).__name__, str(probleme)[:300]))


def _charger(echelle):
    """Lit le reseau d'une echelle. Une seule fois, puis garde en memoire."""
    if echelle in _CHARGES:
        return _CHARGES[echelle]

    if not KERAS_DISPONIBLE:
        return {"disponible": False,
                "raison": "TensorFlow n'est pas installe sur le serveur. %s" % RAISON_ABSENCE}

    base = DOSSIER_MODELES / FICHIERS[echelle]
    try:
        modele = keras.models.load_model(base.with_suffix(".keras"))
        preparation = joblib.load(str(base) + "_preparation.joblib")
        infos = json.loads(base.with_suffix(".json").read_text(encoding="utf-8"))
    except Exception as probleme:
        # On ne garde pas l'echec en memoire : un fichier encore en cours
        # d'ecriture par le notebook condamnerait sinon le reseau jusqu'au
        # prochain redemarrage du serveur.
        return {"disponible": False,
                "raison": _expliquer_l_echec(base, probleme)}

    _CHARGES[echelle] = {"disponible": True, "raison": None, "modele": modele,
                         "preparation": preparation, "infos": infos}
    return _CHARGES[echelle]


def disponible(echelle):
    """Vrai si le reseau de cette echelle peut repondre."""
    return _charger(echelle)["disponible"]


def raison_indisponible(echelle):
    """Pourquoi il ne peut pas, en une phrase destinee a la page."""
    return _charger(echelle)["raison"]


def infos(echelle):
    """Les metadonnees enregistrees : longueur de sequence, variables, mesures."""
    charge = _charger(echelle)
    return charge["infos"] if charge["disponible"] else None


def predire(echelle, sequence, contexte):
    """La probabilite donnee par le reseau, a partir d'une sequence deja construite.

    `sequence` et `contexte` sont bruts : la normalisation enregistree par le
    notebook leur est appliquee ici, pour que l'appelant n'ait pas a la connaitre.
    """
    charge = _charger(echelle)
    if not charge["disponible"]:
        raise ReseauIndisponible(charge["raison"])

    preparation = charge["preparation"]
    sequence = np.asarray(sequence, dtype="float32")[np.newaxis, :, :]
    contexte = np.asarray(contexte, dtype="float32")[np.newaxis, :]

    forme = sequence.shape
    sequence = preparation["normalisation_sequence"].transform(
        sequence.reshape(-1, forme[2])).reshape(forme)
    contexte = preparation["normalisation_contexte"].transform(contexte)

    return float(charge["modele"].predict([sequence, contexte], verbose=0).ravel()[0])


def contexte_de(echelle, tmax, tmin, mois, station, stations):
    """Le vecteur de contexte, dans l'ordre exact ou le notebook l'a construit.

    Temperatures de la periode evaluee, puis la saison quand elle a un sens, puis
    la station en colonnes 0/1.
    """
    decalage = ZERO_CELSIUS_EN_KELVIN if EN_KELVIN[echelle] else 0.0
    valeurs = [tmax + decalage, tmin + decalage]

    if infos(echelle)["contexte_avec_saison"]:
        valeurs += [np.sin(2 * np.pi * mois / 12), np.cos(2 * np.pi * mois / 12)]

    valeurs += list(np.eye(len(stations))[stations.index(station)])
    return np.array(valeurs, dtype="float32")


def predire_un_releve(echelle, donnees, station, periode, tmax, tmin, seuil):
    """La reponse du reseau pour une periode d'un releve depose.

    Elle a exactement la forme de celle de `modele.predire` : la page ne doit pas
    avoir a distinguer un reseau d'un modele classique une fois la reponse rendue.
    """
    donnees_reseau = infos(echelle)
    if donnees_reseau is None:
        raise ReseauIndisponible(raison_indisponible(echelle))

    sequence = sequence_pour_reseau(donnees, station, echelle, periode,
                                    donnees_reseau["longueur_sequence"],
                                    donnees_reseau["variables_sequence"],
                                    EN_KELVIN[echelle])
    contexte = contexte_de(echelle, tmax, tmin, periode.get("mois", 1), station,
                           donnees_reseau["stations"])
    probabilite = predire(echelle, sequence, contexte)

    reponse = {
        "echelle": echelle,
        "modele": donnees_reseau.get("algorithme", NOM),
        "mesures_du_modele": donnees_reseau["mesures_sur_le_test"],
        "probabilite": round(probabilite, 3),
        "seuil_de_decision": seuil,
        "alerte": probabilite >= seuil,
        "station": station,
        "exploitable": donnees_reseau["exploitable"],
    }

    if echelle in ECHELLES_AVEC_MOIS:
        reponse["mois"] = MOIS_EN_LETTRES[int(periode["mois"]) - 1]

    return reponse


class ReseauIndisponible(Exception):
    """Le reseau de cette echelle ne peut pas etre interroge."""
