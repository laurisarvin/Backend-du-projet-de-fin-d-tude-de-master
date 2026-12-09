# -*- coding: utf-8 -*-
"""Le découpage et la mesure, repris à l'identique du notebook (section 7.5).

Ces deux fonctions sont celles qui ont produit les chiffres du mémoire. Elles sont
recopiées ici plutôt que réécrites : si l'application mesurait autrement, ses
chiffres ne seraient plus comparables à ceux du mémoire, et c'est précisément ce
que la page des performances promet.

Le découpage est temporel et non aléatoire : on entraîne sur 1994-2016 et on mesure
sur 2017-2024. Tirer les lignes au hasard laisserait le modèle apprendre l'avenir.
"""
import pandas as pd
from sklearn.metrics import (accuracy_score, average_precision_score,
                             confusion_matrix, f1_score, precision_score,
                             recall_score)


def preparer(tableau, variables, cible, annee_de_coupure):
    """Découpe un jeu en entraînement (avant la coupure) et test (à partir d'elle)."""
    # on retire les lignes sans valeur (les décalages en créent au début de chaque station)
    complet = tableau.dropna(subset=variables + [cible]).copy()

    # la station est un texte : on la transforme en colonnes 0/1
    complet = pd.get_dummies(complet, columns=["STATION"], prefix="ST")
    colonnes = variables + [c for c in complet.columns if c.startswith("ST_")]

    entrainement = complet[complet["ANNEES"] < annee_de_coupure]
    test = complet[complet["ANNEES"] >= annee_de_coupure]

    return (entrainement[colonnes], entrainement[cible],
            test[colonnes], test[cible], colonnes)


def mesurer(reel, prediction, probabilite):
    """Les six mesures de la section 7.3, plus le détail de la matrice de confusion.

    Le Threat Score ignore volontairement les bonnes réponses négatives : c'est ce
    qui le rend lisible quand la classe rare l'est vraiment.
    """
    bien_ignores, fausses_alertes, manques, detectes = confusion_matrix(
        reel, prediction, labels=[0, 1]).ravel()

    denominateur = detectes + manques + fausses_alertes
    threat_score = detectes / denominateur if denominateur else 0.0

    return {
        "matrice": {
            "detectes": int(detectes),
            "manques": int(manques),
            "fausses_alertes": int(fausses_alertes),
            "bien_ignores": int(bien_ignores),
        },
        "mesures": {
            "F1": round(float(f1_score(reel, prediction, zero_division=0)), 3),
            "Precision": round(float(precision_score(reel, prediction, zero_division=0)), 3),
            "Rappel": round(float(recall_score(reel, prediction, zero_division=0)), 3),
            "TS": round(float(threat_score), 3),
            # l'aire sous la courbe précision-rappel, estimée par la précision moyenne
            "AUC PR": round(float(average_precision_score(reel, probabilite)), 3),
            "Accuracy": round(float(accuracy_score(reel, prediction)), 3),
        },
    }


def evaluer(modele, X_train, y_train, X_test, y_test, seuil=0.5):
    """Entraîne un modèle et renvoie ses mesures sur le jeu de test."""
    modele.fit(X_train, y_train)
    probabilite = modele.predict_proba(X_test)[:, 1]
    prediction = (probabilite >= seuil).astype(int)

    return mesurer(y_test, prediction, probabilite)
