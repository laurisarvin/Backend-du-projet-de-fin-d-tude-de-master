# -*- coding: utf-8 -*-
"""Les adresses que la page web appelle.

Elles sont écrites avec Django REST Framework : le décorateur @api_view s'occupe
du format des réponses et des codes d'erreur, le sérialiseur s'occupe de vérifier
les saisies. Ouvertes dans un navigateur, ces adresses affichent une page
d'exploration fournie par DRF.

Chaque adresse qui dépend d'une échelle la reçoit dans son chemin — /api/mois/,
/api/jour/, /api/annee/ — plutôt que dans un paramètre : les trois échelles sont
trois objets d'étude du mémoire, pas une option d'affichage.
"""
from rest_framework import status
from rest_framework.decorators import api_view
from rest_framework.response import Response

from .algorithmes import comparaison
from .choix import ModeleNonServi, modele_qui_repond, modele_servi
from .evaluation import deplacements_du_seuil, performances
from .importation import (EXIGENCES, FichierInvalide, calculer, lire,
                          periodes_evaluables, station_du_fichier,
                          station_du_nom_de_fichier)
from .modele import (ECHELLES, EchelleInconnue, ModeleIndisponible,
                     MOIS_EN_LETTRES, STATIONS, predire, resume_des_echelles,
                     verifier)
from . import reseau
from .observations import seuils
from .serializers import SERIALISEURS

SEUIL_PAR_DEFAUT = 0.5


def erreur(messages, code=status.HTTP_400_BAD_REQUEST):
    """Une réponse d'erreur, dans la forme que la page sait déjà lire."""
    return Response({"erreurs": messages}, status=code)


def controler_l_echelle(echelle):
    """Vérifie que l'échelle existe et que son modèle est chargé, sinon renvoie l'erreur."""
    try:
        verifier(echelle)
    except EchelleInconnue as probleme:
        return erreur({"echelle": [str(probleme)]})
    except ModeleIndisponible as probleme:
        return erreur({"echelle": [str(probleme)]}, status.HTTP_503_SERVICE_UNAVAILABLE)

    return None


def seuil_demande(requete, interroge=None):
    """Le seuil de décision, que l'utilisateur peut déplacer (section 7.11).

    Sans demande explicite, c'est le modèle qui décide : certains arrivent avec
    le leur, choisi sur la validation en même temps que leur façon d'apprendre
    (section 7.12 ter). Lire un modèle calibré pour 0,72 à 0,50 reviendrait à
    publier un chiffre obtenu dans d'autres conditions. Les autres retombent sur
    le 0,5 conventionnel.
    """
    brut = requete.data.get("seuil") if hasattr(requete, "data") else None

    if brut in (None, ""):
        propre_au_modele = (interroge or {}).get("seuil_conseille")
        return propre_au_modele if propre_au_modele is not None else SEUIL_PAR_DEFAUT

    try:
        seuil = float(brut)
    except (TypeError, ValueError):
        return SEUIL_PAR_DEFAUT

    return min(max(seuil, 0.05), 0.95)


def modele_demande(requete, echelle):
    """Le modèle recommandé de l'échelle, et le refus à renvoyer s'il ne peut pas répondre.

    Le champ facultatif « modele » n'est accepté que s'il nomme le recommandé :
    l'application ne sert qu'un modèle par échelle.
    """
    nom = requete.data.get("modele") if hasattr(requete, "data") else None

    try:
        return modele_qui_repond(echelle, nom), None
    except ModeleNonServi as probleme:
        return None, erreur({"modele": [str(probleme)]})


# ---------------------------------------------------------------------------
# Ce que l'application propose
# ---------------------------------------------------------------------------

@api_view(["GET"])
def echelles(requete):
    """Les trois échelles, les stations et les seuils : tout ce qui ne dépend d'aucune saisie."""
    return Response({
        "echelles": resume_des_echelles(),
        "stations": STATIONS,
        "mois": [{"numero": i + 1, "nom": nom} for i, nom in enumerate(MOIS_EN_LETTRES)],
        "seuils": seuils(),
    })


# ---------------------------------------------------------------------------
# Les mesures
# ---------------------------------------------------------------------------

@api_view(["GET"])
def performances_de_l_echelle(requete, echelle):
    """Les performances du modèle enregistré pour cette échelle, remesurées."""
    refus = controler_l_echelle(echelle)
    if refus:
        return refus

    return Response({
        **performances(echelle),
        "deplacements_du_seuil": deplacements_du_seuil(echelle),
    })


@api_view(["GET"])
def algorithmes_de_l_echelle(requete, echelle):
    """La comparaison des algorithmes à cette échelle, rejouée par le serveur."""
    refus = controler_l_echelle(echelle)
    if refus:
        return refus

    return Response(comparaison(echelle))


@api_view(["GET"])
def modele_de_l_echelle(requete, echelle):
    """Le modèle qui répond à cette échelle : le recommandé, son seuil et ses mesures."""
    refus = controler_l_echelle(echelle)
    if refus:
        return refus

    return Response(modele_servi(echelle))


@api_view(["GET"])
def toutes_les_performances(requete):
    """Les trois échelles côte à côte : c'est la comparaison qui a tranché le mémoire."""
    resume = []

    for echelle in ECHELLES:
        try:
            verifier(echelle)
        except (EchelleInconnue, ModeleIndisponible):
            continue

        mesure = performances(echelle)
        resume.append({
            "echelle": echelle,
            "titre": mesure["modele"]["titre"],
            "modele": mesure["modele"]["nom"],
            "exploitable": mesure["modele"]["exploitable"],
            "observations_test": mesure["periode"]["observations_test"],
            "taux_de_base": mesure["periode"]["taux_de_base"],
            "mesures": mesure["mesures"],
        })

    return Response({"echelles": resume})


# ---------------------------------------------------------------------------
# La prédiction
# ---------------------------------------------------------------------------

@api_view(["POST"])
def prediction(requete, echelle):
    """Reçoit une saisie déjà calculée et renvoie la probabilité d'extrême."""
    refus = controler_l_echelle(echelle)
    if refus:
        return refus

    saisie = SERIALISEURS[echelle](data=requete.data)
    if not saisie.is_valid():
        return erreur(saisie.errors)

    interroge, refus = modele_demande(requete, echelle)
    if refus:
        return refus

    # Cette adresse reçoit une saisie déjà résumée, sans le passé qui l'entoure :
    # un réseau récurrent n'y trouverait pas la séquence dont il a besoin.
    if interroge.get("sequence"):
        return erreur({"modele": [
            "Le réseau récurrent a besoin de la séquence des périodes précédentes. "
            "Il ne peut répondre que sur un relevé déposé, par « analyser-releve »."]})

    return Response(predire(echelle, saisie.validated_data, seuil_demande(requete, interroge)))


def station_demandee(requete, donnees, fichier):
    """La station vient du fichier, de son nom, ou à défaut du choix de l'utilisateur."""
    return (station_du_fichier(donnees)
            or station_du_nom_de_fichier(fichier.name)
            or requete.data.get("station"))


def echelle_demandee(requete):
    """L'échelle choisie dans la page ; le mois par défaut, seule échelle exploitable."""
    demandee = requete.data.get("echelle") or "mois"
    return demandee if demandee in ECHELLES else "mois"


@api_view(["POST"])
def inspecter_releve(requete):
    """Regarde ce que contient le fichier, sans encore rien prédire.

    C'est ce qui permet à la page de se remplir toute seule : elle affiche la station
    reconnue et la liste des périodes réellement évaluables, parmi lesquelles
    l'utilisateur choisit. Le fichier n'est pas conservé sur le serveur — la page le
    renverra au moment de l'analyse.
    """
    fichier = requete.FILES.get("fichier")
    if fichier is None:
        return erreur({"fichier": ["Aucun fichier reçu."]})

    echelle = echelle_demandee(requete)

    try:
        donnees = lire(fichier)
        evaluables = periodes_evaluables(donnees, echelle)
    except FichierInvalide as probleme:
        return erreur({"fichier": [str(probleme)]})

    if not evaluables:
        return erreur({"fichier": [
            "Aucune période de ce fichier n'est évaluable à l'échelle du %s. %s"
            % (ECHELLES[echelle]["libelle"], EXIGENCES[echelle])]})

    station = station_du_fichier(donnees) or station_du_nom_de_fichier(fichier.name)

    return Response({
        "echelle": echelle,
        "station_reconnue": station,
        "station_certaine": station in STATIONS,
        "nom_du_fichier": fichier.name,
        "jours_lus": int(len(donnees)),
        "periodes_evaluables": evaluables,
    })


@api_view(["POST"])
def analyser_releve(requete):
    """Va du relevé journalier jusqu'à la réponse.

    Attend le fichier et la période à évaluer, choisie par l'utilisateur. Si la
    période n'est pas précisée, on prend la plus récente qui soit évaluable.
    """
    fichier = requete.FILES.get("fichier")
    if fichier is None:
        return erreur({"fichier": ["Aucun fichier reçu."]})

    echelle = echelle_demandee(requete)
    refus = controler_l_echelle(echelle)
    if refus:
        return refus

    try:
        donnees = lire(fichier)

        station = station_demandee(requete, donnees, fichier)
        if station not in STATIONS:
            return erreur({"station": [
                "Station inconnue : « %s ». Le nom du fichier doit contenir celui "
                "de la station, ou le fichier une colonne STATION." % station]})

        evaluables = periodes_evaluables(donnees, echelle)
        if not evaluables:
            return erreur({"fichier": [
                "Aucune période évaluable à l'échelle du %s. %s"
                % (ECHELLES[echelle]["libelle"], EXIGENCES[echelle])]})

        demandee = requete.data.get("cle")
        if demandee:
            choisies = [p for p in evaluables if p["cle"] == demandee]
            if not choisies:
                return erreur({"periode": [
                    "La période « %s » n'est pas évaluable dans ce fichier." % demandee]})
            periode = choisies[0]
        else:
            periode = evaluables[0]

        calcule = calculer(donnees, station, echelle, periode)

    except FichierInvalide as probleme:
        return erreur({"fichier": [str(probleme)]})

    # Les indices calculés passent par le même contrôle que n'importe quelle saisie :
    # un fichier peut contenir des valeurs absurdes autant qu'un formulaire.
    saisie = SERIALISEURS[echelle](data=calcule["saisie"])
    if not saisie.is_valid():
        return erreur(saisie.errors)

    interroge, refus = modele_demande(requete, echelle)
    if refus:
        return refus

    # Un réseau récurrent ne se contente pas de la période précédente : il lui
    # faut la séquence des périodes qui précèdent, reconstruite depuis le fichier.
    if interroge.get("sequence"):
        try:
            reponse = reseau.predire_un_releve(
                echelle, donnees, station, periode,
                calcule["saisie"]["temperature_max_celsius"],
                calcule["saisie"]["temperature_min_celsius"],
                seuil_demande(requete, interroge))
        except (FichierInvalide, reseau.ReseauIndisponible) as probleme:
            return erreur({"modele": [str(probleme)]})
    else:
        reponse = predire(echelle, saisie.validated_data, seuil_demande(requete, interroge))

    return Response({
        **reponse,
        "periode": periode,
        "indices_calcules": calcule["saisie"],
        "lecture": calcule["lecture"],
    })
