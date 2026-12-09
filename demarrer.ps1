# Lance le serveur Django dans SON environnement virtuel, quel que soit le
# terminal depuis lequel on appelle ce script.
#
# Pourquoi ce script existe : taper « python manage.py runserver » lance le
# Python general, qui n'a pas les memes versions. Les consequences ne sont pas
# theoriques — avec Keras 3.13 au lieu de 3.15, les reseaux LSTM enregistres par
# le notebook ne se relisent pas du tout, et scikit-learn 1.8 au lieu de 1.9
# previent que les modeles relus peuvent donner de mauvais resultats.
#
# Usage :
#     .\demarrer.ps1              lance sur le port 8000
#     .\demarrer.ps1 8001         lance sur un autre port

param([string]$Port = "8000")

$ErrorActionPreference = "Stop"
$racine = Split-Path -Parent $MyInvocation.MyCommand.Path

# Le dossier s'appelle « venv » sur ce poste et « .venv » ailleurs : on prend celui
# qui existe. Sans ce test, le script croyait l'environnement absent et en creait un
# second, vide, a cote de celui qui contient deja les bonnes versions.
$python = Join-Path $racine "venv\Scripts\python.exe"
if (-not (Test-Path $python)) { $python = Join-Path $racine ".venv\Scripts\python.exe" }

if (-not (Test-Path $python)) {
    Write-Host "Environnement virtuel absent. Creation..." -ForegroundColor Yellow
    $python = Join-Path $racine "venv\Scripts\python.exe"

    $base = (Get-Command py -ErrorAction SilentlyContinue)
    if ($base) { & py -3 -m venv (Join-Path $racine "venv") }
    else       { & python -m venv (Join-Path $racine "venv") }

    & $python -m pip install --upgrade pip
    & $python -m pip install -r (Join-Path $racine "requirements.txt")
}

# On verifie que les versions sont celles qui ont ecrit les modeles : mieux vaut
# le dire ici que de laisser une page afficher « reseau indisponible ».
& $python -c @"
import importlib, sys
attendus = {'keras': '3.15.1', 'sklearn': '1.9.0'}
for module, version in attendus.items():
    try:
        presente = importlib.import_module(module).__version__
    except ImportError:
        continue
    if presente != version:
        print('  ATTENTION : %s %s installe, %s attendu par les modeles du notebook'
              % (module, presente, version), file=sys.stderr)
"@

Write-Host "Serveur lance avec $python" -ForegroundColor Green
Set-Location $racine
& $python manage.py runserver $Port
