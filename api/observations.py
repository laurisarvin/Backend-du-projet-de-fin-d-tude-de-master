# -*- coding: utf-8 -*-
"""Les trois jeux de données produits par le notebook, relus tels quels.

Le notebook enregistre en partie 6 un fichier par échelle. On les relit ici, et on
y ajoute les mêmes variables décalées qu'en section 7.4 : la pluie des jours
précédents pour le jour, les indices du mois précédent pour le mois, ceux de l'année
précédente pour l'année. Sans ce décalage, le modèle recevrait la réponse en même
temps que la question — c'est la fuite de données annoncée en 6.9.

Ces jeux ne servent pas à prédire : ils servent à re-mesurer les performances et à
rejouer la comparaison des algorithmes. Ils sont donc chargés seulement quand une
page les demande, car le fichier du jour pèse cent mille lignes.
"""
import pandas as pd

from .modele import RACINE, ZERO_CELSIUS_EN_KELVIN

DOSSIER_SORTIES = RACINE / "sorties"

FICHIERS = {
    "jour":  DOSSIER_SORTIES / "extremes_echelle_jour.xlsx",
    "mois":  DOSSIER_SORTIES / "extremes_echelle_mois.xlsx",
    "annee": DOSSIER_SORTIES / "extremes_echelle_annee.xlsx",
}

FICHIER_SEUILS = DOSSIER_SORTIES / "seuils_percentiles.xlsx"

# Les indices que l'on regarde sur la période précédente, échelle par échelle.
# Ce sont exactement les listes `indices_a_decaler` et `indices_annuels` du notebook.
INDICES_DECALES = {
    "mois":  ["PRCPTOT", "Rx1day", "JOURS_HUMIDES", "CDD", "JOURS_EXTREMES"],
    "annee": ["PRCPTOT", "Rx1day", "Rx5day", "SDII", "CDD", "CWD",
              "JOURS_HUMIDES", "R95pTOT"],
}

# les jeux déjà lus, pour ne pas relire les fichiers à chaque appel
_DEJA_LUS = {}


def _decaler_le_jour(donnees):
    """Ajoute l'état des jours précédents, station par station (section 7.4).

    Reprend mot pour mot le calcul du notebook : les cumuls sont décalés d'un jour
    avant d'être sommés, de sorte qu'aucune valeur du jour évalué n'y entre.
    """
    donnees = donnees.sort_values(["STATION", "DATE"]).reset_index(drop=True)

    for station in sorted(donnees["STATION"].unique()):
        lignes = donnees["STATION"] == station
        pluie = donnees.loc[lignes, "PLUIE"]

        donnees.loc[lignes, "PLUIE_J1"] = pluie.shift(1)
        donnees.loc[lignes, "PLUIE_J2"] = pluie.shift(2)
        donnees.loc[lignes, "PLUIE_J3"] = pluie.shift(3)

        donnees.loc[lignes, "CUMUL_5J_AVANT"] = pluie.shift(1).rolling(5).sum()
        donnees.loc[lignes, "CUMUL_30J_AVANT"] = pluie.shift(1).rolling(30).sum()
        # un jour non mesuré ne compte pas comme sec : la fenêtre qui le contient reste vide
        donnees.loc[lignes, "HUMIDES_30J_AVANT"] = (
            (pluie >= 1).astype(float).where(pluie.notna()).shift(1).rolling(30).sum())

        donnees.loc[lignes, "Tmax_J1"] = donnees.loc[lignes, "Tmax"].shift(1)

    return donnees


def _decaler_les_indices(donnees, echelle, tri):
    """Ajoute les indices de la période précédente, station par station."""
    donnees = donnees.sort_values(tri).reset_index(drop=True)

    for station in sorted(donnees["STATION"].unique()):
        lignes = donnees["STATION"] == station
        for indice in INDICES_DECALES[echelle]:
            donnees.loc[lignes, indice + "_PRECEDENT"] = donnees.loc[lignes, indice].shift(1)

    return donnees


def jeu(echelle):
    """Le jeu de données d'une échelle, prêt pour la mesure. Lu une seule fois."""
    if echelle in _DEJA_LUS:
        return _DEJA_LUS[echelle]

    donnees = pd.read_excel(FICHIERS[echelle])

    if echelle == "jour":
        donnees["DATE"] = pd.to_datetime(donnees["DATE"])
        donnees = _decaler_le_jour(donnees)
    elif echelle == "mois":
        donnees = _decaler_les_indices(donnees, "mois", ["STATION", "ANNEES", "MOIS"])
    else:
        donnees = _decaler_les_indices(donnees, "annee", ["STATION", "ANNEES"])

    _DEJA_LUS[echelle] = donnees
    return donnees


SEUILS = pd.read_excel(FICHIER_SEUILS)


def en_celsius(kelvin):
    """Les températures sont stockées en Kelvin ; la page attend des degrés."""
    return round(float(kelvin) - ZERO_CELSIUS_EN_KELVIN, 1)


def seuils():
    """Le seuil au-delà duquel une journée est dite extrême, pour chaque station."""
    return [
        {
            "station": ligne["STATION"],
            "p95": round(float(ligne["SEUIL_P95"]), 1),
            "p99": round(float(ligne["SEUIL_P99"]), 1),
        }
        for _, ligne in SEUILS.iterrows()
    ]
