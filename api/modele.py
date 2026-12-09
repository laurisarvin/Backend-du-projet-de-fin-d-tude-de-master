# -*- coding: utf-8 -*-
"""Chargement des modèles recommandés et préparation d'une entrée.

Le notebook enregistre, à chaque échelle — le jour, le mois et l'année —, le
meilleur modèle de chacun des quatre algorithmes (section 7.18), et désigne le
recommandé : celui qui obtient le meilleur rang moyen sur la validation, sur la
précision, le rappel, le F1 et l'AUC PR, le plus simple l'emportant à égalité.
L'application ne charge et ne sert que ce modèle recommandé, un par échelle. Rien
n'est réentraîné : l'application se contente de s'en servir.

Les trois échelles ne se valent pas, et le fichier JSON de chacune le dit elle-même
par son champ « exploitable ». L'application les propose toutes les trois — c'est ce
que le mémoire compare — mais elle affiche l'avertissement qui va avec.

Tout ce qui distingue une échelle d'une autre est décrit dans ECHELLES : la cible et
la liste des champs attendus. Le reste du code ne connaît que cette table, et n'a
donc pas de cas particulier par échelle.
"""
import sys
import zipfile
import json
from pathlib import Path

import pandas as pd

from . import meilleurs
from .meilleurs import DOSSIER_MODELES, RACINE  # noqa: F401  (réexportés)

# l'environnement virtuel du serveur, cité dans les messages d'erreur. Le dossier
# s'appelle « venv » ici et « .venv » sur d'autres postes : on cite celui qui existe,
# sinon le message d'erreur envoie l'utilisateur vers un chemin qui n'existe pas.
_BACKEND = Path(__file__).resolve().parent.parent
PYTHON_DU_SERVEUR = next(
    (_BACKEND / nom / "Scripts" / "python.exe" for nom in ("venv", ".venv")
     if (_BACKEND / nom / "Scripts" / "python.exe").exists()),
    _BACKEND / "venv" / "Scripts" / "python.exe",
)

# Les températures ne sont pas dans la même unité selon l'échelle, et il faut le
# savoir sous peine de donner 33 à un modèle qui attend 306. Le jeu du jour sort
# directement du tableau nettoyé, en degrés Celsius. Ceux du mois et de l'année
# passent par xclim, qui ramène tout au Kelvin — c'est sa convention. Chaque champ
# porte donc la conversion qui le concerne, plutôt qu'une règle générale fausse
# une fois sur trois.
ZERO_CELSIUS_EN_KELVIN = 273.15

STATIONS = ["ATAKPAME", "DAPAONG", "KARA", "KOUMA_KONDA", "LOME",
            "MANGO", "NIAMTOUGOU", "SOKODE", "TABLIGBO"]

MOIS_EN_LETTRES = ["janvier", "février", "mars", "avril", "mai", "juin",
                   "juillet", "août", "septembre", "octobre", "novembre", "décembre"]


def champ(nom, colonne, libelle, unite, minimum, maximum, en_kelvin=False):
    """Décrit une valeur attendue par un modèle.

    `nom` est le nom employé par la page web, `colonne` celui de la variable telle
    que le modèle l'a apprise. Les bornes servent à la vérification des saisies :
    elles viennent des valeurs observées sur 1994-2024, élargies pour ne rejeter
    que l'absurde et non l'inhabituel.
    """
    return {"nom": nom, "colonne": colonne, "libelle": libelle, "unite": unite,
            "minimum": minimum, "maximum": maximum, "en_kelvin": en_kelvin}


# ---------------------------------------------------------------------------
# Les trois échelles du mémoire
# ---------------------------------------------------------------------------

ECHELLES = {

    "jour": {
        "libelle": "jour",
        "titre": "Échelle du jour",
        "cible": "EXTREME_JOUR",
        "question": "Cette journée dépassera-t-elle le seuil d'extrême de sa station ?",
        "definition": "pluie du jour > p95 des jours humides de la station",
        # ce que le modèle regarde : l'état des jours qui précèdent, jamais la pluie du jour
        "champs": [
            champ("pluie_veille", "PLUIE_J1", "Pluie de la veille", "mm", 0, 400),
            champ("pluie_avant_veille", "PLUIE_J2", "Pluie de l'avant-veille", "mm", 0, 400),
            champ("pluie_trois_jours_avant", "PLUIE_J3", "Pluie trois jours avant", "mm", 0, 400),
            champ("cumul_cinq_jours_avant", "CUMUL_5J_AVANT",
                  "Cumul des cinq jours précédents", "mm", 0, 900),
            champ("cumul_trente_jours_avant", "CUMUL_30J_AVANT",
                  "Cumul des trente jours précédents", "mm", 0, 1500),
            champ("jours_humides_trente_jours_avant", "HUMIDES_30J_AVANT",
                  "Jours de pluie sur les trente jours précédents", "jours", 0, 30),
            # au jour, le modèle a appris des degrés Celsius : pas de conversion
            champ("temperature_max_celsius", "Tmax",
                  "Température maximale du jour", "°C", 10, 50),
            champ("temperature_min_celsius", "Tmin",
                  "Température minimale du jour", "°C", 5, 40),
            champ("temperature_max_veille_celsius", "Tmax_J1",
                  "Température maximale de la veille", "°C", 10, 50),
        ],
    },

    "mois": {
        "libelle": "mois",
        "titre": "Échelle du mois",
        "cible": "EXTREME_MOIS",
        "question": "Ce mois connaîtra-t-il au moins une journée extrême ?",
        "definition": "le mois contient au moins un jour dépassant le p95 de la station",
        "champs": [
            champ("pluie_mois_precedent", "PRCPTOT_PRECEDENT",
                  "Pluie totale du mois précédent", "mm", 0, 600),
            champ("pluie_max_jour_precedent", "Rx1day_PRECEDENT",
                  "Jour le plus arrosé du mois précédent", "mm", 0, 300),
            champ("jours_humides_precedent", "JOURS_HUMIDES_PRECEDENT",
                  "Jours de pluie du mois précédent", "jours", 0, 31),
            champ("jours_secs_consecutifs_precedent", "CDD_PRECEDENT",
                  "Plus longue série sèche du mois précédent", "jours", 0, 31),
            champ("jours_extremes_precedent", "JOURS_EXTREMES_PRECEDENT",
                  "Jours extrêmes du mois précédent", "jours", 0, 31),
            champ("temperature_max_celsius", "Tmax_moyenne",
                  "Température maximale moyenne du mois", "°C", 10, 50, en_kelvin=True),
            champ("temperature_min_celsius", "Tmin_moyenne",
                  "Température minimale moyenne du mois", "°C", 5, 40, en_kelvin=True),
        ],
    },

    "annee": {
        "libelle": "année",
        "titre": "Échelle de l'année",
        "cible": "EXTREME_ANNEE",
        "question": "Cette année sera-t-elle plus arrosée que le p90 de sa station ?",
        "definition": "cumul annuel > p90 de la station",
        "champs": [
            champ("pluie_annee_precedente", "PRCPTOT_PRECEDENT",
                  "Pluie totale de l'année précédente", "mm", 0, 4000),
            champ("pluie_max_jour_precedent", "Rx1day_PRECEDENT",
                  "Jour le plus arrosé de l'année précédente", "mm", 0, 400),
            champ("pluie_max_cinq_jours_precedent", "Rx5day_PRECEDENT",
                  "Cinq jours les plus arrosés de l'année précédente", "mm", 0, 800),
            champ("intensite_moyenne_precedente", "SDII_PRECEDENT",
                  "Pluie moyenne d'un jour humide (SDII)", "mm/jour", 0, 60),
            champ("jours_secs_consecutifs_precedent", "CDD_PRECEDENT",
                  "Plus longue série sèche de l'année précédente", "jours", 0, 365),
            champ("jours_humides_consecutifs_precedent", "CWD_PRECEDENT",
                  "Plus longue série humide de l'année précédente", "jours", 0, 200),
            champ("jours_humides_precedent", "JOURS_HUMIDES_PRECEDENT",
                  "Jours de pluie de l'année précédente", "jours", 0, 366),
            champ("pluie_des_jours_extremes_precedent", "R95pTOT_PRECEDENT",
                  "Pluie apportée par les jours extrêmes (R95pTOT)", "mm", 0, 3000),
            champ("temperature_max_celsius", "Tmax_moyenne",
                  "Température maximale moyenne de l'année", "°C", 10, 50, en_kelvin=True),
            champ("temperature_min_celsius", "Tmin_moyenne",
                  "Température minimale moyenne de l'année", "°C", 5, 40, en_kelvin=True),
        ],
    },
}

# Le mois est une variable du modèle au jour et au mois, mais pas à l'année :
# une année n'a pas de saison. On le traite à part car il ne se saisit pas comme
# une mesure — c'est une date, choisie et non mesurée.
ECHELLES_AVEC_MOIS = ["jour", "mois"]

NOMS_DES_ECHELLES = list(ECHELLES)


def variables(echelle):
    """Les variables d'entrée du modèle, hors station, dans l'ordre de l'entraînement.

    C'est la liste VARIABLES_JOUR / VARIABLES_MOIS / VARIABLES_ANNEE du notebook,
    reconstruite depuis la table ci-dessus pour qu'elle ne puisse pas en diverger.
    """
    noms = [description["colonne"] for description in ECHELLES[echelle]["champs"]]
    return noms + (["MOIS"] if echelle in ECHELLES_AVEC_MOIS else [])


def charger(echelle):
    """Lit le modèle recommandé d'une échelle. Appelé une seule fois au démarrage.

    L'application ne sert qu'un modèle par échelle : les autres meilleurs modèles ne
    sont pas chargés. Un modèle classique est relu tout de suite ; un LSTM l'est par
    le module `reseau`, à la première demande, parce qu'il réclame TensorFlow.

    Une échelle qui ne se charge pas ne doit pas empêcher les autres de fonctionner.
    On garde alors la raison de l'échec pour la dire à l'utilisateur plutôt que de
    tomber en panne.
    """
    try:
        recommande = meilleurs.cle_recommandee(echelle)
        infos = meilleurs.infos(echelle, recommande)
        classique = (meilleurs.charger_classique(echelle, recommande)
                     if meilleurs.entree(echelle, recommande)["type"] == "classique" else None)
    except Exception as probleme:
        return {"disponible": False, "raison": "%s : %s" % (type(probleme).__name__, probleme)}

    return {
        "disponible": True,
        "raison": None,
        "recommande": recommande,
        "infos": infos,
        # None quand le recommandé est un réseau récurrent
        "classique": classique,
        "desaccords_de_version": sorted(set(classique["desaccords_de_version"])) if classique else [],
    }


MODELES = {echelle: charger(echelle) for echelle in ECHELLES}


def _desaccord_de_keras():
    """La version de Keras qui a écrit les réseaux, si elle diffère de celle-ci.

    On lit la version dans l'archive `.keras` elle-même, sans passer par Keras :
    c'est précisément quand Keras ne sait pas relire le fichier qu'on a besoin de
    savoir qui l'a écrit.
    """
    try:
        import keras
    except ImportError:
        return None

    # seuls comptent les réseaux que l'application sert, c'est-à-dire recommandés
    for echelle, charge in MODELES.items():
        if not charge["disponible"] or charge["classique"] is not None:
            continue
        fichier = DOSSIER_MODELES / (meilleurs.entree(echelle, charge["recommande"])["fichier"] + ".keras")
        if not fichier.exists():
            continue
        try:
            with zipfile.ZipFile(fichier) as archive:
                ecrite_par = json.loads(archive.read("metadata.json"))["keras_version"]
        except Exception:
            continue

        if ecrite_par != keras.__version__:
            return ("les reseaux LSTM ont ete ecrits par Keras %s, or celui-ci est "
                    "Keras %s : ils ne se reliront pas" % (ecrite_par, keras.__version__))

    return None


def _avertir_si_mauvais_interpreteur():
    """Prévient, au démarrage, quand les modèles ont été écrits par une autre version.

    C'est presque toujours le même accident : le serveur a été lancé avec le Python
    général au lieu de son environnement virtuel. Les modèles se relisent quand même,
    mais scikit-learn prévient que les résultats peuvent être faux, et les réseaux
    LSTM, eux, ne se chargent pas du tout. Autant le dire franchement plutôt que de
    laisser l'avertissement se perdre au milieu des messages de démarrage.
    """
    # Keras en tete : son desaccord empeche tout chargement, la ou scikit-learn
    # se contente d'avertir. On garde ensuite un seul exemple cote scikit-learn,
    # les autres repetant le meme message pour chaque objet du fichier.
    desaccords = []

    sur_keras = _desaccord_de_keras()
    if sur_keras:
        desaccords.append(sur_keras)

    desaccords += sorted({message
                          for charge in MODELES.values() if charge["disponible"]
                          for message in charge.get("desaccords_de_version", [])})[:1]

    if not desaccords:
        return

    venv = PYTHON_DU_SERVEUR
    print("\n" + "=" * 78, file=sys.stderr)
    print("  LES MODELES N'ONT PAS ETE ECRITS PAR CETTE VERSION DES BIBLIOTHEQUES",
          file=sys.stderr)
    print("=" * 78, file=sys.stderr)
    print("  interpreteur utilise : %s" % sys.executable, file=sys.stderr)
    for message in desaccords[:2]:
        print("  %s" % message.replace("\n", " ")[:200], file=sys.stderr)
    print("\n  Le serveur doit tourner dans son environnement virtuel :", file=sys.stderr)
    print("      %s manage.py runserver" % venv, file=sys.stderr)
    print("=" * 78 + "\n", file=sys.stderr)


_avertir_si_mauvais_interpreteur()


def verifier(echelle):
    """Renvoie le modèle chargé, ou lève une erreur claire s'il manque."""
    if echelle not in ECHELLES:
        raise EchelleInconnue(
            "Échelle inconnue : « %s ». Échelles possibles : %s."
            % (echelle, ", ".join(NOMS_DES_ECHELLES)))

    charge = MODELES[echelle]
    if not charge["disponible"]:
        raise ModeleIndisponible(
            "Le modèle de l'échelle « %s » n'a pas pu être chargé. %s"
            % (echelle, charge["raison"]))

    return charge


class EchelleInconnue(Exception):
    """L'échelle demandée n'est pas l'une des trois du mémoire."""


class ModeleIndisponible(Exception):
    """Le modèle de cette échelle n'a pas pu être lu au démarrage."""


def interrogeable(echelle):
    """Le modèle recommandé, sous la forme que `predire` sait interroger.

    Le seuil de décision voyage avec le modèle : il a été choisi sur la validation,
    et le lire à 0,5 reviendrait à publier un chiffre obtenu dans d'autres conditions.

    Un LSTM ne se prépare pas comme les autres : il lui faut une séquence, que
    seule la vue peut construire depuis le relevé déposé. Il est donc renvoyé
    marqué `sequence`, sans objet à interroger.
    """
    charge = verifier(echelle)
    cle = charge["recommande"]

    reponse = {
        "nom": charge["infos"]["algorithme"],
        "cle": cle,
        "echelle": echelle,
        # le seuil exact : c'est lui que le notebook applique, l'arrondi sert à l'affichage
        "seuil_conseille": meilleurs.seuil_exact(echelle, cle),
    }

    if charge["classique"] is None:
        return {**reponse, "sequence": True}

    return {**reponse,
            "modele": charge["classique"]["modele"],
            "colonnes": charge["classique"]["colonnes"]}


def preparer_une_entree(echelle, saisie, colonnes):
    """Transforme la saisie de la page web en une ligne que le modèle sait lire.

    La table ECHELLES dit quel champ de la page correspond à quelle variable du
    modèle : il n'y a donc rien à changer ici pour ajouter une échelle. `colonnes`
    est la liste enregistrée avec le modèle, dans l'ordre où il l'a apprise.
    """
    verifier(echelle)
    ligne = {}

    for description in ECHELLES[echelle]["champs"]:
        valeur = float(saisie[description["nom"]])
        if description["en_kelvin"]:
            valeur = valeur + ZERO_CELSIUS_EN_KELVIN
        ligne[description["colonne"]] = valeur

    if echelle in ECHELLES_AVEC_MOIS:
        ligne["MOIS"] = int(saisie["mois"])

    # la station est codée en colonnes 0/1, comme à l'entraînement
    for station in STATIONS:
        ligne["ST_" + station] = (station == saisie["station"])

    # on remet les colonnes dans l'ordre exact attendu par le modèle
    return pd.DataFrame([ligne])[colonnes]


def predire(echelle, saisie, seuil=0.5):
    """Renvoie la probabilité qu'une période soit extrême, et la décision associée.

    C'est toujours le modèle recommandé de l'échelle qui répond. Le seuil de
    décision, lui, est un argument et non une constante : la section 7.11 du
    mémoire montre qu'il relève de l'usage — un service d'alerte le baisse, une
    décision coûteuse le monte — et non de l'algorithme.
    """
    charge = verifier(echelle)
    interroge = interrogeable(echelle)
    if interroge.get("sequence"):
        raise ModeleIndisponible(
            "Le modèle recommandé à l'échelle « %s » est un réseau récurrent : il lui faut "
            "la séquence des périodes précédentes, et il ne répond que sur un relevé déposé."
            % echelle)

    entree = preparer_une_entree(echelle, saisie, interroge["colonnes"])
    probabilite = float(interroge["modele"].predict_proba(entree)[0, 1])

    reponse = {
        "echelle": echelle,
        "modele": interroge["nom"],
        "mesures_du_modele": charge["infos"]["mesures_sur_le_test"],
        "probabilite": round(probabilite, 3),
        "seuil_de_decision": seuil,
        "alerte": probabilite >= seuil,
        "station": saisie["station"],
        "exploitable": charge["infos"]["exploitable"],
    }

    if echelle in ECHELLES_AVEC_MOIS:
        reponse["mois"] = MOIS_EN_LETTRES[int(saisie["mois"]) - 1]

    return reponse


def resume_des_echelles():
    """Ce que la page web a besoin de savoir sur les trois échelles, sans rien prédire."""
    resume = []

    for nom, description in ECHELLES.items():
        charge = MODELES[nom]
        infos = charge["infos"] if charge["disponible"] else {}

        resume.append({
            "echelle": nom,
            "libelle": description["libelle"],
            "titre": description["titre"],
            "question": description["question"],
            "definition": description["definition"],
            "disponible": charge["disponible"],
            "raison_indisponible": charge["raison"],
            "modele_retenu": infos.get("algorithme"),
            "seuil_retenu": infos.get("seuil_retenu"),
            "exploitable": infos.get("exploitable"),
            "commentaire": infos.get("commentaire"),
            "annee_de_coupure": infos.get("annee_de_coupure"),
            "ecart_entrainement_test_AUC_PR": infos.get("ecart_entrainement_test_AUC_PR"),
            "mesures_du_notebook": infos.get("mesures_sur_le_test"),
            # la page affiche les champs sans les connaître : elle lit cette liste
            "champs": description["champs"],
            "demande_le_mois": nom in ECHELLES_AVEC_MOIS,
        })

    return resume
