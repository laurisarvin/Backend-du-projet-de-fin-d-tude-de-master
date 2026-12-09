# -*- coding: utf-8 -*-
"""Réglages Django, réduits au strict nécessaire.

Cette application ne stocke rien : elle charge un modèle et répond à des questions.
Il n'y a donc ni base de données, ni comptes utilisateurs, ni migrations à lancer.
"""
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent

# À remplacer par une vraie clé si l'application est un jour mise en ligne.
SECRET_KEY = "cle-de-developpement-a-changer-avant-toute-mise-en-ligne"

DEBUG = True
ALLOWED_HOSTS = ["localhost", "127.0.0.1"]

INSTALLED_APPS = [
    "django.contrib.staticfiles",   # sert les styles de la page d'exploration de DRF
    "rest_framework",
    "corsheaders",
    "api",
]

MIDDLEWARE = [
    "corsheaders.middleware.CorsMiddleware",
    "django.middleware.common.CommonMiddleware",
]

# La page React tourne sur un autre port que Django pendant le développement.
# Sans cette autorisation, le navigateur bloquerait les appels.
CORS_ALLOWED_ORIGINS = [
    "http://localhost:5173",
    "http://127.0.0.1:5173",
]

ROOT_URLCONF = "config.urls"
WSGI_APPLICATION = "config.wsgi.application"

# Nécessaire à la page d'exploration que DRF affiche dans un navigateur.
TEMPLATES = [
    {
        "BACKEND": "django.template.backends.django.DjangoTemplates",
        "APP_DIRS": True,
        "OPTIONS": {
            "context_processors": ["django.template.context_processors.request"],
        },
    },
]

STATIC_URL = "static/"

# Aucune authentification : l'application est publique et ne modifie rien.
REST_FRAMEWORK = {
    "DEFAULT_AUTHENTICATION_CLASSES": [],
    "DEFAULT_PERMISSION_CLASSES": [],
    "UNAUTHENTICATED_USER": None,
}

LANGUAGE_CODE = "fr-fr"      # les messages d'erreur de DRF sortent en français
TIME_ZONE = "Africa/Lome"
USE_TZ = True

DEFAULT_AUTO_FIELD = "django.db.models.BigAutoField"
