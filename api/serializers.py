# -*- coding: utf-8 -*-
"""Vérification de ce que la page envoie, avant toute prédiction.

Sans ce contrôle, un modèle répond à n'importe quoi : une pluie négative, un mois
numéro 99 ou une station inexistante donnent une probabilité d'apparence sérieuse.
Un modèle ne sait pas dire « cette question n'a pas de sens » — c'est au sérialiseur
de le dire.

Les champs et leurs bornes ne sont pas recopiés ici : ils sont construits depuis la
table ECHELLES, la même qui sert à préparer l'entrée du modèle. Un champ ne peut
donc pas être accepté d'un côté et ignoré de l'autre.

S'y ajoutent les cohérences que l'on ne peut vérifier qu'en regardant plusieurs
champs ensemble : un jour ne peut pas être plus arrosé que le mois qui le contient,
une série humide ne peut pas être plus longue que le nombre de jours de pluie.
"""
from rest_framework import serializers

from .modele import ECHELLES, ECHELLES_AVEC_MOIS, STATIONS


def _entre(valeurs, plus_grand, plus_petit):
    """Vrai quand deux champs présents sont dans le mauvais ordre."""
    return (plus_grand in valeurs and plus_petit in valeurs
            and valeurs[plus_grand] < valeurs[plus_petit])


# Les incohérences signalées, échelle par échelle. Chaque règle dit à quelle
# condition la saisie est refusée, et pourquoi.
COHERENCES = {

    "jour": [
        (lambda v: _entre(v, "cumul_cinq_jours_avant", "pluie_veille"),
         "Le cumul des cinq jours précédents ne peut pas être inférieur à la pluie "
         "de la veille."),
        (lambda v: _entre(v, "cumul_trente_jours_avant", "cumul_cinq_jours_avant"),
         "Le cumul des trente jours précédents ne peut pas être inférieur à celui "
         "des cinq derniers."),
    ],

    "mois": [
        # PRCPTOT ne compte que les journées ayant reçu au moins 1 mm — c'est la
        # définition ETCCDI — alors que le maximum journalier porte sur toutes les
        # journées. Un mois n'ayant reçu que des traces de pluie a donc légitimement
        # un total nul et un maximum non nul : décembre 2022 à Lomé, avec 0,2 mm pour
        # seule pluie, est dans ce cas. On ne signale l'incohérence que si le jour le
        # plus arrosé est vraiment un jour de pluie.
        (lambda v: (_entre(v, "pluie_mois_precedent", "pluie_max_jour_precedent")
                    and v.get("pluie_max_jour_precedent", 0) >= 1.0),
         "La pluie du jour le plus arrosé ne peut pas dépasser le total du mois."),
        (lambda v: _entre(v, "jours_humides_precedent", "jours_extremes_precedent"),
         "Il ne peut pas y avoir plus de jours extrêmes que de jours de pluie."),
    ],

    "annee": [
        (lambda v: (_entre(v, "pluie_annee_precedente", "pluie_max_jour_precedent")
                    and v.get("pluie_max_jour_precedent", 0) >= 1.0),
         "La pluie du jour le plus arrosé ne peut pas dépasser le total de l'année."),
        (lambda v: _entre(v, "pluie_max_cinq_jours_precedent", "pluie_max_jour_precedent"),
         "Le cumul des cinq jours les plus arrosés ne peut pas être inférieur au "
         "jour le plus arrosé."),
        (lambda v: _entre(v, "jours_humides_precedent", "jours_humides_consecutifs_precedent"),
         "La plus longue série humide ne peut pas dépasser le nombre de jours de pluie."),
        (lambda v: _entre(v, "pluie_annee_precedente", "pluie_des_jours_extremes_precedent"),
         "La pluie apportée par les jours extrêmes ne peut pas dépasser le total "
         "de l'année."),
    ],
}

# Cette cohérence-là vaut pour les trois échelles.
TEMPERATURES = (
    lambda v: _entre(v, "temperature_max_celsius", "temperature_min_celsius"),
    "La température minimale ne peut pas dépasser la maximale.",
)


def construire(echelle):
    """Fabrique le sérialiseur d'une échelle depuis la table ECHELLES."""
    champs = {
        "station": serializers.ChoiceField(
            choices=STATIONS,
            error_messages={"invalid_choice": "Station inconnue : « {input} »."},
        ),
    }

    if echelle in ECHELLES_AVEC_MOIS:
        champs["mois"] = serializers.IntegerField(min_value=1, max_value=12)

    for description in ECHELLES[echelle]["champs"]:
        champs[description["nom"]] = serializers.FloatField(
            min_value=description["minimum"], max_value=description["maximum"])

    regles = COHERENCES[echelle] + [TEMPERATURES]

    def validate(self, valeurs):
        """Cohérences que l'on ne peut vérifier qu'en regardant plusieurs champs ensemble."""
        for incoherente, message in regles:
            if incoherente(valeurs):
                raise serializers.ValidationError(message)
        return valeurs

    champs["validate"] = validate

    return type("Entree" + echelle.capitalize(), (serializers.Serializer,), champs)


SERIALISEURS = {echelle: construire(echelle) for echelle in ECHELLES}
