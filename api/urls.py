# -*- coding: utf-8 -*-
from django.urls import path

from . import views

# <str:echelle> vaut « jour », « mois » ou « annee ». Une valeur inconnue est
# refusée par la vue elle-même, avec la liste des échelles possibles.
urlpatterns = [
    path("echelles/", views.echelles),
    path("performances/", views.toutes_les_performances),
    path("performances/<str:echelle>/", views.performances_de_l_echelle),
    path("algorithmes/<str:echelle>/", views.algorithmes_de_l_echelle),
    path("modele/<str:echelle>/", views.modele_de_l_echelle),
    path("prediction/<str:echelle>/", views.prediction),
    path("inspecter-releve/", views.inspecter_releve),
    path("analyser-releve/", views.analyser_releve),
]
