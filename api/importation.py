# -*- coding: utf-8 -*-
"""Calcul des indices à partir d'un relevé journalier, pour les trois échelles.

Un service météo dispose de pluies et de températures jour par jour, pas des
indices que les modèles attendent. Ce module fait le calcul à sa place, avec les
mêmes définitions que la partie 6 du notebook.

Le fichier attendu a la forme des relevés de l'ANAMET :

    ANNEES | MOIS | JOURS | PLUIE | Tmax | Tmin

Ce qu'il doit couvrir dépend de l'échelle demandée, et toujours pour la même
raison : les variables de pluie décrivent la période PRÉCÉDENTE, les températures
la période évaluée. Donner la pluie de la période évaluée reviendrait à donner la
réponse au modèle — c'est la fuite de données de la section 6.9.

    jour   : les trente jours qui précèdent la journée évaluée
    mois   : le mois qui précède le mois évalué
    année  : l'année qui précède l'année évaluée

Les définitions des indices sont celles de l'ETCCDI, telles que xclim les calcule
dans le notebook : une journée est humide au-delà de 1 mm, PRCPTOT ne somme que
les journées humides, CDD et CWD sont les plus longues séries sèche et humide.
"""
import numpy as np
import pandas as pd

from .modele import MOIS_EN_LETTRES
from .observations import SEUILS

COLONNES_ATTENDUES = ["ANNEES", "MOIS", "JOURS", "PLUIE", "Tmax", "Tmin"]

# Une journée est dite humide au-delà de 1 mm : c'est la convention de l'ETCCDI,
# reprise telle quelle du notebook.
SEUIL_JOUR_HUMIDE = 1.0

# Les codes que l'ANAMET utilise pour signaler une mesure absente.
CODES_MANQUANTS_BAS = -90
CODES_MANQUANTS_HAUT = 999

# Jours manquants admis avant de refuser une période, règle ETCCDI de la
# section 6.3 : trois jours sur un mois, quinze sur une année.
TOLERANCE = {"mois": 3, "annee": 15}

# Limites physiques des températures, partie 3 du notebook : au-delà, la valeur
# n'est pas inhabituelle, elle est impossible.
TEMPERATURE_MINIMALE = 5
TEMPERATURE_MAXIMALE = 50

# Écart à partir duquel une maximale sous une minimale s'explique par une
# inversion des deux colonnes plutôt que par une valeur fausse : c'est l'ordre
# de grandeur de l'amplitude entre le jour et la nuit sous les tropiques.
AMPLITUDE_D_INVERSION = 5


class FichierInvalide(Exception):
    """Le fichier fourni ne permet pas de calculer les indices."""


# ---------------------------------------------------------------------------
# Lecture du fichier
# ---------------------------------------------------------------------------

def lire(fichier):
    """Ouvre un fichier Excel ou CSV et vérifie qu'il a la forme attendue."""
    nom = (fichier.name or "").lower()

    try:
        if nom.endswith(".csv"):
            donnees = pd.read_csv(fichier)
        else:
            donnees = pd.read_excel(fichier)
    except Exception:
        raise FichierInvalide(
            "Le fichier n'a pas pu être ouvert. Formats acceptés : .xlsx, .xls, .csv."
        )

    manquantes = [c for c in COLONNES_ATTENDUES if c not in donnees.columns]
    if manquantes:
        raise FichierInvalide(
            "Colonnes absentes : %s. Le fichier doit contenir %s."
            % (", ".join(manquantes), ", ".join(COLONNES_ATTENDUES))
        )

    return nettoyer(donnees)


def nettoyer(donnees):
    """Applique au fichier reçu les corrections de la partie 3 du notebook.

    Un relevé brut de l'ANAMET contient des codes de valeur manquante, des
    températures écrites multipliées par dix et des pluies dans le même cas. Les
    corriger n'est pas un détail de confort : une seule valeur restée à 221 °C
    suffit à fausser la moyenne d'un mois entier, et donc la réponse du modèle.

    La règle du notebook est reprise telle quelle : on ne supprime jamais une
    valeur parce qu'elle est grande, seulement si elle est impossible. Une forte
    pluie n'est pas une erreur, c'est l'événement que l'on cherche.
    """
    donnees = donnees.copy()

    for colonne in ["PLUIE", "Tmax", "Tmin"]:
        donnees[colonne] = pd.to_numeric(donnees[colonne], errors="coerce")

        # 1. les codes de valeur manquante
        donnees.loc[donnees[colonne] <= CODES_MANQUANTS_BAS, colonne] = None
        donnees.loc[donnees[colonne] >= CODES_MANQUANTS_HAUT, colonne] = None

    # 2. les valeurs saisies multipliées par dix, réparées avant tout contrôle
    for colonne in ["Tmax", "Tmin"]:
        multipliee = (donnees[colonne] > 100) & (donnees[colonne] < 600)
        donnees.loc[multipliee, colonne] = (donnees.loc[multipliee, colonne] / 10).round(1)

    pluie_multipliee = donnees["PLUIE"] > 300
    donnees.loc[pluie_multipliee, "PLUIE"] = (donnees.loc[pluie_multipliee, "PLUIE"] / 10).round(1)

    # 3. ce qui reste hors des limites physiques
    for colonne in ["Tmax", "Tmin"]:
        impossible = ((donnees[colonne] < TEMPERATURE_MINIMALE)
                      | (donnees[colonne] > TEMPERATURE_MAXIMALE))
        donnees.loc[impossible, colonne] = None

    # 4. une maximale sous la minimale : on cherche l'explication avant de jeter.
    #    Quand l'écart entre les deux atteint l'ordre de grandeur d'une amplitude
    #    diurne, c'est que les deux colonnes ont été saisies à l'envers — c'est ce
    #    qui est arrivé à Dapaong pendant deux mois en 2017, et le notebook le
    #    corrige de la même façon en section 3.6. Le notebook y ajoute un contrôle
    #    climatologique que le fichier déposé ne permet pas toujours : il peut ne
    #    couvrir que deux mois, ce qui ne fait pas une climatologie.
    incoherent = donnees["Tmax"] <= donnees["Tmin"]
    inversion = incoherent & ((donnees["Tmin"] - donnees["Tmax"]) >= AMPLITUDE_D_INVERSION)

    donnees.loc[inversion, ["Tmax", "Tmin"]] = donnees.loc[inversion, ["Tmin", "Tmax"]].to_numpy()

    # le reste garde l'ancien traitement : on ignore laquelle des deux est fausse
    donnees.loc[incoherent & ~inversion, ["Tmax", "Tmin"]] = None

    return donnees


def calendrier(donnees):
    """Le relevé rangé par date, un jour par ligne, sans trou dans le calendrier.

    Les dates impossibles — le notebook en trouve, des 29 février d'années non
    bissextiles — disparaissent d'elles-mêmes à la conversion. Les jours absents
    du fichier réapparaissent ensuite comme des lignes vides, ce qui permet de les
    compter au lieu de les ignorer sans le dire.
    """
    dates = pd.to_datetime(
        dict(year=donnees["ANNEES"], month=donnees["MOIS"], day=donnees["JOURS"]),
        errors="coerce")

    releve = donnees[["PLUIE", "Tmax", "Tmin"]].copy()
    releve["DATE"] = dates
    releve = releve.dropna(subset=["DATE"]).drop_duplicates(subset=["DATE"], keep="first")
    releve = releve.set_index("DATE").sort_index()

    if releve.empty:
        raise FichierInvalide(
            "Le fichier ne contient aucune date lisible dans les colonnes "
            "ANNEES, MOIS et JOURS.")

    complet = pd.date_range(releve.index.min(), releve.index.max(), freq="D")
    return releve.reindex(complet)


# ---------------------------------------------------------------------------
# La station
# ---------------------------------------------------------------------------

def station_du_nom_de_fichier(nom):
    """Devine la station à partir du nom du fichier, sinon renvoie None.

    Les relevés de l'ANAMET s'appellent PLUVIOMETRIE_TEMPERATURE_KARA.xlsx : le nom
    de la station y est déjà, il serait absurde de la redemander. On cherche le nom
    le plus long qui apparaisse, pour que KOUMA_KONDA ne soit pas confondu avec une
    correspondance partielle.
    """
    from .modele import STATIONS

    en_majuscules = (nom or "").upper()
    trouvees = [s for s in STATIONS if s in en_majuscules]
    return max(trouvees, key=len) if trouvees else None


def station_du_fichier(donnees):
    """Lit la station dans le fichier s'il la contient, sinon renvoie None.

    Les relevés de l'ANAMET n'ont pas de colonne STATION — le nom est dans le nom
    du fichier. On accepte la colonne si elle est là, pour éviter une question
    inutile, mais on ne l'exige pas.
    """
    if "STATION" not in donnees.columns:
        return None

    noms = donnees["STATION"].dropna().astype(str).str.strip().str.upper().unique()
    return noms[0] if len(noms) == 1 else None


def seuil_de_la_station(station):
    """Le 95e percentile des jours de pluie de cette station, calculé sur 1994-2024."""
    ligne = SEUILS[SEUILS["STATION"] == station]
    if ligne.empty:
        raise FichierInvalide("Aucun seuil connu pour la station %s." % station)
    return float(ligne.iloc[0]["SEUIL_P95"])


# ---------------------------------------------------------------------------
# Les indices de l'ETCCDI, calculés à la main comme xclim les définit
# ---------------------------------------------------------------------------

def plus_longue_serie(valeurs, humide):
    """Nombre maximal de jours consécutifs humides (CWD) ou secs (CDD).

    Un jour sans mesure interrompt la série : on ne suppose pas qu'il pleuvait.
    """
    record, courante = 0, 0

    for valeur in valeurs:
        if pd.notna(valeur) and ((valeur >= SEUIL_JOUR_HUMIDE) == humide):
            courante = courante + 1
            record = max(record, courante)
        else:
            courante = 0

    return record


def indices_de_pluie(pluies, seuil_extreme):
    """Les indices ETCCDI d'une période, calculés sur ses pluies journalières."""
    mesurees = pluies.dropna()
    humides = mesurees[mesurees >= SEUIL_JOUR_HUMIDE]
    extremes = humides[humides > seuil_extreme]

    total = float(humides.sum())
    cumul_cinq_jours = pluies.rolling(5, min_periods=5).sum().max()

    return {
        # PRCPTOT ne compte que les journées humides, comme dans le notebook
        "PRCPTOT": round(total, 1),
        "Rx1day": round(float(mesurees.max()), 1),
        "Rx5day": round(float(cumul_cinq_jours), 1) if pd.notna(cumul_cinq_jours) else 0.0,
        "SDII": round(total / len(humides), 1) if len(humides) else 0.0,
        "CDD": plus_longue_serie(pluies, humide=False),
        "CWD": plus_longue_serie(pluies, humide=True),
        "JOURS_HUMIDES": int(len(humides)),
        "JOURS_EXTREMES": int(len(extremes)),
        # R95pTOT : le cumul apporté par les seuls jours dépassant le p95. Le
        # notebook l'obtient autrement — xclim donne une PART, qu'il multiplie par
        # le total — et sort des valeurs supérieures de moins d'un millimètre sur
        # plusieurs centaines. La somme directe est la définition même de l'indice.
        "R95pTOT": round(float(extremes.sum()), 1),
    }


def moyennes_de_temperature(tranche):
    """Les températures moyennes d'une période, en degrés Celsius.

    Le relevé de l'ANAMET est en degrés : c'est aussi l'unité que la page affiche
    et que le sérialiseur vérifie. La conversion vers le Kelvin, quand le modèle
    l'attend, est faite au dernier moment par `modele.preparer_une_entree`.
    """
    tmax = tranche["Tmax"].dropna()
    tmin = tranche["Tmin"].dropna()

    if tmax.empty or tmin.empty:
        raise FichierInvalide("Aucune température exploitable sur la période évaluée.")

    return round(float(tmax.mean()), 1), round(float(tmin.mean()), 1)


# ---------------------------------------------------------------------------
# Les périodes évaluables, échelle par échelle
# ---------------------------------------------------------------------------

def _tranche(releve, debut, fin):
    """Les lignes du relevé comprises entre deux dates, bornes incluses."""
    return releve.loc[debut:fin]


def _manquants(releve, debut, fin, colonne):
    """Combien de jours du calendrier n'ont pas de mesure sur cette colonne."""
    attendus = (fin - debut).days + 1
    return attendus - int(_tranche(releve, debut, fin)[colonne].notna().sum())


def _periodes_du_jour(releve):
    """Les journées dont les trente jours précédents sont entièrement mesurés.

    C'est la condition du notebook : les cumuls glissants sur trente jours exigent
    trente valeurs, sans quoi la variable sort vide.
    """
    pluie = releve["PLUIE"]
    trente_avant_completes = pluie.shift(1).rolling(30, min_periods=30).count() == 30

    evaluables = (trente_avant_completes
                  & releve["Tmax"].notna()
                  & releve["Tmin"].notna()
                  & releve["Tmax"].shift(1).notna())

    return [
        {"cle": date.strftime("%Y-%m-%d"),
         "annee": int(date.year), "mois": int(date.month), "jour": int(date.day),
         "libelle": "%d %s %d" % (date.day, MOIS_EN_LETTRES[date.month - 1], date.year)}
        for date in releve.index[evaluables][::-1]
    ]


def _periodes_du_mois(releve):
    """Les mois précédés d'un mois de pluies mesurées, et pourvus de températures."""
    evaluables = []

    for debut in pd.date_range(releve.index.min(), releve.index.max(), freq="MS"):
        fin = debut + pd.offsets.MonthEnd(0)
        debut_avant = debut - pd.offsets.MonthBegin(1)
        fin_avant = debut - pd.Timedelta(days=1)

        if debut_avant < releve.index.min() or fin > releve.index.max():
            continue
        if _manquants(releve, debut_avant, fin_avant, "PLUIE") > TOLERANCE["mois"]:
            continue
        if _manquants(releve, debut, fin, "Tmax") > TOLERANCE["mois"]:
            continue
        if _manquants(releve, debut, fin, "Tmin") > TOLERANCE["mois"]:
            continue

        evaluables.append({
            "cle": debut.strftime("%Y-%m"),
            "annee": int(debut.year), "mois": int(debut.month), "jour": None,
            "libelle": "%s %d" % (MOIS_EN_LETTRES[debut.month - 1], debut.year),
        })

    return evaluables[::-1]


def _periodes_de_l_annee(releve):
    """Les années précédées d'une année de pluies mesurées, et pourvues de températures."""
    evaluables = []

    for debut in pd.date_range(releve.index.min(), releve.index.max(), freq="YS"):
        fin = pd.Timestamp(year=debut.year, month=12, day=31)
        debut_avant = pd.Timestamp(year=debut.year - 1, month=1, day=1)
        fin_avant = pd.Timestamp(year=debut.year - 1, month=12, day=31)

        if debut_avant < releve.index.min() or fin > releve.index.max():
            continue
        if _manquants(releve, debut_avant, fin_avant, "PLUIE") > TOLERANCE["annee"]:
            continue
        if _manquants(releve, debut, fin, "Tmax") > TOLERANCE["annee"]:
            continue
        if _manquants(releve, debut, fin, "Tmin") > TOLERANCE["annee"]:
            continue

        evaluables.append({
            "cle": str(debut.year),
            "annee": int(debut.year), "mois": None, "jour": None,
            "libelle": "année %d" % debut.year,
        })

    return evaluables[::-1]


LISTES = {
    "jour": _periodes_du_jour,
    "mois": _periodes_du_mois,
    "annee": _periodes_de_l_annee,
}

# Ce qu'il faut fournir quand aucune période n'est évaluable : on le dit à
# l'utilisateur plutôt que de lui renvoyer une liste vide sans explication.
EXIGENCES = {
    "jour": "Il faut trente jours de pluies mesurées avant la journée évaluée, "
            "et les températures de cette journée et de la veille.",
    "mois": "Il faut deux mois consécutifs, le premier avec des pluies mesurées "
            "et le second avec des températures (trois jours manquants tolérés).",
    "annee": "Il faut deux années consécutives, la première avec des pluies "
             "mesurées et la seconde avec des températures (quinze jours "
             "manquants tolérés).",
}


def periodes_evaluables(donnees, echelle):
    """Liste les périodes du fichier réellement évaluables, de la plus récente à la plus ancienne."""
    return LISTES[echelle](calendrier(donnees))


# ---------------------------------------------------------------------------
# Le calcul d'une période
# ---------------------------------------------------------------------------

def _bornes(echelle, periode):
    """Les deux intervalles d'une période : celui des pluies, puis celui des températures.

    Les pluies décrivent toujours la période précédente, les températures la
    période évaluée. C'est ce décalage qui empêche la fuite de données.
    """
    if echelle == "jour":
        jour = pd.Timestamp(year=periode["annee"], month=periode["mois"], day=periode["jour"])
        return (jour - pd.Timedelta(days=30), jour - pd.Timedelta(days=1)), (jour, jour)

    if echelle == "mois":
        debut = pd.Timestamp(year=periode["annee"], month=periode["mois"], day=1)
        return ((debut - pd.offsets.MonthBegin(1), debut - pd.Timedelta(days=1)),
                (debut, debut + pd.offsets.MonthEnd(0)))

    debut = pd.Timestamp(year=periode["annee"], month=1, day=1)
    return ((pd.Timestamp(year=periode["annee"] - 1, month=1, day=1),
             pd.Timestamp(year=periode["annee"] - 1, month=12, day=31)),
            (debut, pd.Timestamp(year=periode["annee"], month=12, day=31)))


def _saisie_du_jour(indices, avant, tmax, tmin, periode):
    """Les variables de l'échelle du jour : l'état des jours qui précèdent."""
    pluies = avant["PLUIE"]

    return {
        "mois": periode["mois"],
        "pluie_veille": round(float(pluies.iloc[-1]), 1),
        "pluie_avant_veille": round(float(pluies.iloc[-2]), 1),
        "pluie_trois_jours_avant": round(float(pluies.iloc[-3]), 1),
        "cumul_cinq_jours_avant": round(float(pluies.iloc[-5:].sum()), 1),
        "cumul_trente_jours_avant": round(float(pluies.sum()), 1),
        "jours_humides_trente_jours_avant": int((pluies >= SEUIL_JOUR_HUMIDE).sum()),
        "temperature_max_celsius": tmax,
        "temperature_min_celsius": tmin,
        "temperature_max_veille_celsius": round(float(avant["Tmax"].iloc[-1]), 1),
    }


def _saisie_du_mois(indices, avant, tmax, tmin, periode):
    """Les variables de l'échelle du mois : les cinq indices du mois précédent."""
    return {
        "mois": periode["mois"],
        "pluie_mois_precedent": indices["PRCPTOT"],
        "pluie_max_jour_precedent": indices["Rx1day"],
        "jours_humides_precedent": indices["JOURS_HUMIDES"],
        "jours_secs_consecutifs_precedent": indices["CDD"],
        "jours_extremes_precedent": indices["JOURS_EXTREMES"],
        "temperature_max_celsius": tmax,
        "temperature_min_celsius": tmin,
    }


def _saisie_de_l_annee(indices, avant, tmax, tmin, periode):
    """Les variables de l'échelle de l'année : les huit indices de l'année précédente."""
    return {
        "pluie_annee_precedente": indices["PRCPTOT"],
        "pluie_max_jour_precedent": indices["Rx1day"],
        "pluie_max_cinq_jours_precedent": indices["Rx5day"],
        "intensite_moyenne_precedente": indices["SDII"],
        "jours_secs_consecutifs_precedent": indices["CDD"],
        "jours_humides_consecutifs_precedent": indices["CWD"],
        "jours_humides_precedent": indices["JOURS_HUMIDES"],
        "pluie_des_jours_extremes_precedent": indices["R95pTOT"],
        "temperature_max_celsius": tmax,
        "temperature_min_celsius": tmin,
    }


SAISIES = {
    "jour": _saisie_du_jour,
    "mois": _saisie_du_mois,
    "annee": _saisie_de_l_annee,
}


def calculer(donnees, station, echelle, periode):
    """Construit la saisie attendue par le modèle à partir du relevé journalier."""
    releve = calendrier(donnees)
    (debut_avant, fin_avant), (debut, fin) = _bornes(echelle, periode)

    avant = _tranche(releve, debut_avant, fin_avant)
    evalue = _tranche(releve, debut, fin)

    if avant["PLUIE"].dropna().empty:
        raise FichierInvalide(
            "Aucune pluie mesurée sur la période précédente (%s à %s), "
            "sur laquelle se calculent les indices."
            % (debut_avant.date(), fin_avant.date()))

    if evalue.empty:
        raise FichierInvalide(
            "Le fichier ne contient aucune journée sur la période évaluée (%s à %s)."
            % (debut.date(), fin.date()))

    seuil_extreme = seuil_de_la_station(station)
    indices = indices_de_pluie(avant["PLUIE"], seuil_extreme)
    tmax, tmin = moyennes_de_temperature(evalue)

    saisie = SAISIES[echelle](indices, avant, tmax, tmin, periode)
    saisie["station"] = station

    return {
        "saisie": saisie,
        "lecture": {
            "periode_precedente": "%s → %s" % (debut_avant.date(), fin_avant.date()),
            "periode_evaluee": "%s → %s" % (debut.date(), fin.date()),
            "jours_lus_avant": int(avant["PLUIE"].notna().sum()),
            "jours_lus_evalue": int(evalue["Tmax"].notna().sum()),
            "pluies_manquantes_avant": int(avant["PLUIE"].isna().sum()),
            "seuil_extreme_utilise": round(seuil_extreme, 1),
            # les indices ETCCDI de la période précédente, affichés tels quels
            "indices_etccdi": indices,
        },
    }


# ---------------------------------------------------------------------------
# La sequence attendue par un reseau recurrent
# ---------------------------------------------------------------------------

def _periodes_precedentes(echelle, periode, longueur):
    """Les intervalles des `longueur` periodes qui precedent celle a evaluer.

    Rendus du plus ancien au plus recent, comme le notebook les empile.
    """
    intervalles = []

    if echelle == "mois":
        debut = pd.Timestamp(year=periode["annee"], month=periode["mois"], day=1)
        for recul in range(longueur, 0, -1):
            premier = debut - pd.offsets.MonthBegin(recul)
            intervalles.append((premier, premier + pd.offsets.MonthEnd(0)))
        return intervalles

    for recul in range(longueur, 0, -1):
        annee = periode["annee"] - recul
        intervalles.append((pd.Timestamp(year=annee, month=1, day=1),
                            pd.Timestamp(year=annee, month=12, day=31)))
    return intervalles


def sequence_pour_reseau(donnees, station, echelle, periode, longueur, variables, en_kelvin):
    """Reconstruit la sequence que le reseau a apprise, depuis le releve journalier.

    Au jour, c'est le releve brut des `longueur` journees precedentes. Au mois et a
    l'annee, c'est une ligne d'indices ETCCDI par periode precedente : les memes
    indices, calcules de la meme facon qu'en partie 6.

    Les temperatures suivent l'echelle : le reseau du jour a appris des degres,
    ceux du mois et de l'annee des Kelvin.
    """
    releve = calendrier(donnees)
    decalage = 273.15 if en_kelvin else 0.0

    if echelle == "jour":
        jour = pd.Timestamp(year=periode["annee"], month=periode["mois"], day=periode["jour"])
        tranche = _tranche(releve, jour - pd.Timedelta(days=longueur),
                           jour - pd.Timedelta(days=1))

        if len(tranche) < longueur or tranche[list(variables)].isna().to_numpy().any():
            raise FichierInvalide(
                "Le reseau a besoin des %d journees qui precedent le %s, toutes mesurees "
                "en pluie et en temperature. Le fichier n'en fournit pas autant."
                % (longueur, jour.date()))

        return tranche[list(variables)].to_numpy(dtype="float64")

    seuil_extreme = seuil_de_la_station(station)
    lignes = []

    for debut, fin in _periodes_precedentes(echelle, periode, longueur):
        tranche = _tranche(releve, debut, fin)

        if tranche["PLUIE"].dropna().empty or tranche["Tmax"].dropna().empty:
            raise FichierInvalide(
                "Le reseau a besoin des %d %s qui precedent la periode evaluee. "
                "Celle du %s au %s n'a ni pluie ni temperature mesuree dans ce fichier."
                % (longueur, "mois" if echelle == "mois" else "annees",
                   debut.date(), fin.date()))

        indices = indices_de_pluie(tranche["PLUIE"], seuil_extreme)
        tmax, tmin = moyennes_de_temperature(tranche)
        indices["Tmax_moyenne"] = tmax + decalage
        indices["Tmin_moyenne"] = tmin + decalage

        lignes.append([float(indices[nom]) for nom in variables])

    return np.array(lignes, dtype="float64")
