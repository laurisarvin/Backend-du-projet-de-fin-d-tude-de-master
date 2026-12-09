# Application web — détection des pluies extrêmes au Togo

Interface web du mémoire. Elle fait trois choses :

1. **évaluer une période** — une journée, un mois ou une année — avec le modèle recommandé
   de l'échelle, **le seul que l'application sert** ;
2. **présenter les performances mesurées** du modèle recommandé à chaque échelle ;
3. **comparer les quatre algorithmes** à chaque échelle, pour montrer *pourquoi* c'est ce
   modèle-là qui est recommandé.

L'application ne réentraîne aucun modèle. À chaque échelle, le notebook enregistre en
section 7.18 le meilleur modèle de chacun des quatre algorithmes — régression logistique,
forêt aléatoire, XGBoost, LSTM —, tous pondérés, avec les hyperparamètres choisis par validation
croisée temporelle sur 1994-2012 et le seuil de décision choisi sur la validation 2013-2016 :

```
modeles/meilleurs_<echelle>.json                     le récapitulatif et le modèle recommandé
modeles/meilleur_<echelle>_<algorithme>.joblib       le modèle (ou .keras + _preparation.joblib)
modeles/meilleur_<echelle>_<algorithme>.json         seuil, variables, mesures sur le test
modeles/meilleur_<echelle>_<algorithme>_test.joblib  ses prédictions sur 2017-2024
```

Le serveur relit ces fichiers. Les mesures affichées sont recalculées à partir des prédictions
enregistrées, au seuil exact du modèle : ce sont celles du notebook et du mémoire.

---

## Les trois échelles

Le modèle recommandé est choisi sur la **validation** 2013-2016, et le F1 n'y décide pas
seul : les quatre algorithmes sont classés sur la **précision**, le **rappel**, le **F1** et
l'**AUC PR** (aire sous la courbe précision-rappel, estimée par la précision moyenne), et le
meilleur rang moyen l'emporte. Les hyperparamètres de chaque algorithme sont choisis en amont,
par validation croisée temporelle à l'intérieur de 1994-2012, pour que la validation reste
réservée au choix entre algorithmes. Les
mesures sont comparées à trois décimales ; à rang moyen égal, le modèle le plus simple est
retenu. Le test ne sert qu'à mesurer. La page des algorithmes affiche ce classement.

**Un seul modèle répond à chaque échelle : le recommandé.** Le serveur ne charge que lui ;
les trois autres meilleurs modèles de l'échelle ne servent qu'à la comparaison de la page des
algorithmes, à partir de leurs mesures et de leurs prédictions de test enregistrées.

| Échelle | Question posée | Modèle recommandé | Test 2017-2024 | Verdict du mémoire |
|---|---|---|---|---|
| **Jour** | cette journée dépassera-t-elle le seuil d'extrême de sa station ? | LSTM réglé, séquences de 30 jours (seuil 0,702), rang moyen 1,88 | précision 0,041, rappel 0,352, F1 0,074, AUC PR 0,044 | signal réel mais précision de 4,1 % |
| **Mois** | ce mois connaîtra-t-il au moins une journée extrême ? | Régression logistique réglée (seuil 0,470), à égalité avec la forêt réglée (rang moyen 2,25, LSTM 2,38, XGBoost 3,12), retenue comme la plus simple | précision 0,454, rappel 0,822, F1 0,585, AUC PR 0,576 | **exploitable** — c'est l'échelle retenue |
| **Année** | cette année dépassera-t-elle le p90 de sa station ? | Régression logistique réglée (seuil 0,5), dont la recherche annule tous les coefficients : elle répond la même probabilité partout | précision 0,100, rappel 1,000, F1 0,182, AUC PR 0,100 (le taux de base) | inexploitable, une seule année extrême en validation |

Les trois sont proposées dans l'interface : c'est la comparaison elle-même qui est le résultat
du mémoire. Les deux échelles non exploitables sont signalées comme telles dans le bandeau
latéral, sur la page d'analyse et sur la page des performances — avec le commentaire écrit par
le notebook dans le fichier JSON du modèle.

Le choix de l'échelle est **commun à toute l'application** : il se fait une fois dans le
panneau de gauche, et les trois pages parlent alors de la même.

---

## Démarrer l'application

Il faut **deux terminaux**, un par serveur.

### Terminal 1 — le serveur Django

```powershell
cd webapp/backend
./demarrer.ps1
```

Le script crée l'environnement virtuel s'il manque, installe les dépendances la première fois,
et lance le serveur **avec le Python de cet environnement**. Il écoute sur
`http://127.0.0.1:8000`.

> **Ne lancez pas `python manage.py runserver` directement.** Sur une machine où Python est
> installé par ailleurs, `python` désigne l'interpréteur général, qui n'a pas les mêmes
> versions. Les conséquences ne sont pas théoriques : avec Keras 3.13 au lieu de 3.15, **les
> réseaux LSTM enregistrés par le notebook ne se relisent pas du tout**, et la page affiche
> « LSTM non proposé ». Avec scikit-learn 1.8 au lieu de 1.9, les modèles se relisent mais la
> bibliothèque prévient que les résultats peuvent être faux.
>
> Si vous tenez à la commande longue, c'est celle-ci — et c'est ce que fait le script :
>
> ```powershell
> venv\Scripts\python.exe manage.py runserver
> ```

> `xgboost` et `tensorflow` font partie des dépendances : les modèles XGBoost et LSTM en ont
> besoin pour se charger. Sans TensorFlow, le LSTM est retiré de la liste des modèles
> interrogeables, avec la raison, et les trois autres continuent de fonctionner.

### Terminal 2 — la page React

```bash
cd webapp/frontend
npm install                          # la première fois seulement
npm run dev
```

Ouvrez ensuite **http://localhost:5173**.

---

## Organisation des fichiers

```
webapp/
├── backend/                   le serveur Django + Django REST Framework
│   ├── manage.py              point d'entrée
│   ├── demarrer.ps1           lance le serveur dans son environnement virtuel venv
│   ├── config/
│   │   ├── settings.py        réglages, réduits au nécessaire
│   │   └── urls.py            branche /api/ sur l'application api
│   └── api/
│       ├── meilleurs.py       relit les meilleurs modèles de la section 7.18
│       ├── modele.py          la table des trois échelles, le chargement, la prédiction
│       ├── choix.py           le modèle qui répond : le recommandé, un par échelle
│       ├── reseau.py          les LSTM : séquence, normalisation, prédiction
│       ├── observations.py    les trois jeux du notebook et leurs variables décalées
│       ├── importation.py     du relevé journalier aux indices, pour les trois échelles
│       ├── apprentissage.py   la mesure, reprise du notebook
│       ├── evaluation.py      les performances du modèle recommandé sur le test
│       ├── algorithmes.py     la comparaison des quatre meilleurs modèles
│       ├── serializers.py     vérifie les saisies avant toute prédiction
│       ├── views.py           les adresses
│       └── urls.py            la liste de ces adresses
└── frontend/                  la page React
    ├── index.html
    └── src/
        ├── App.jsx            le menu, le choix de l'échelle, les adresses des pages
        ├── api.js             tous les appels au serveur
        ├── Analyse.jsx        le dépôt d'un relevé et son résultat
        ├── Performances.jsx   les mesures des trois modèles
        ├── Algorithmes.jsx    la comparaison des algorithmes
        └── theme.js           les couleurs et les formes, en un seul endroit
```

**Tout ce qui distingue une échelle d'une autre est écrit dans `ECHELLES`, en tête de
`modele.py`** : la question, la cible, et la liste des champs attendus avec leurs
bornes. Le reste du serveur ne connaît que cette table — les sérialiseurs s'en déduisent, la
page web reçoit la liste des champs et se dessine toute seule.

---

## Les adresses du serveur

| Adresse | Méthode | Ce qu'elle renvoie |
|---|---|---|
| `/api/echelles/` | GET | les trois échelles, les neuf stations, les douze mois, les seuils |
| `/api/performances/` | GET | les trois échelles côte à côte, pour les comparer |
| `/api/performances/<echelle>/` | GET | le détail d'une échelle, seuils de décision compris |
| `/api/algorithmes/<echelle>/` | GET | la comparaison des quatre meilleurs modèles à cette échelle |
| `/api/modele/<echelle>/` | GET | le modèle qui répond à cette échelle : le recommandé, son seuil, son rang de validation et ses mesures |
| `/api/prediction/<echelle>/` | POST | la probabilité, à partir d'indices déjà calculés |
| `/api/inspecter-releve/` | POST | ce que contient un fichier : station, périodes évaluables |
| `/api/analyser-releve/` | POST | du relevé journalier jusqu'à la réponse |

`<echelle>` vaut `jour`, `mois` ou `annee`. Une valeur inconnue est refusée avec la liste des
échelles possibles.

Ouvertes dans un navigateur, ces adresses affichent la **page d'exploration de Django REST
Framework** : on y voit la réponse mise en forme, et l'on peut envoyer une prédiction depuis un
formulaire sans écrire une ligne de code. Pratique pour montrer l'API pendant la soutenance.

### Exemple : analyser un relevé

```bash
curl -F "fichier=@dataset/PLUVIOMETRIE_TEMPERATURE_KARA.xlsx" \
     -F "echelle=mois" -F "cle=2019-08" \
     http://127.0.0.1:8000/api/analyser-releve/
```

La réponse porte la probabilité, le seuil appliqué, le verdict, le modèle recommandé qui a
répondu et ses mesures sur le test (`mesures_du_modele`), ainsi que les indices calculés depuis
le fichier.

La clé de période s'écrit `2019-08-15` au jour, `2019-08` au mois, `2019` à l'année. Sans clé,
le serveur prend la période évaluable la plus récente du fichier. C'est toujours le modèle
recommandé de l'échelle qui répond, à son propre seuil ; un champ `modele` qui en nommerait
un autre est refusé.

---

## Ce que le fichier doit contenir

Le format attendu est celui des relevés de l'ANAMET, une ligne par jour :

```text
ANNEES | MOIS | JOURS | PLUIE | Tmax | Tmin
```

Ce qu'il doit **couvrir** dépend de l'échelle, et toujours pour la même raison : les variables
de pluie décrivent la période **précédente**, les températures la période **évaluée**. Donner
la pluie de la période évaluée reviendrait à donner la réponse au modèle — c'est la fuite de
données de la section 6.9 du mémoire.

| Échelle | Ce qu'il faut dans le fichier |
|---|---|
| Jour | les **trente jours** précédant la journée évaluée, avec leurs pluies, plus les températures de cette journée et de la veille |
| Mois | le **mois précédent** avec ses pluies, le mois évalué avec ses températures (trois jours manquants tolérés) |
| Année | l'**année précédente** avec ses pluies, l'année évaluée avec ses températures (quinze jours manquants tolérés) |

Les tolérances sont celles de l'ETCCDI, reprises du notebook. Le serveur ne propose que les
périodes qui les respectent : la liste déroulante ne contient jamais une période qu'il ne
saurait pas calculer honnêtement.

### Vérification du calcul

Les indices calculés depuis un relevé journalier ont été confrontés à ceux que le notebook
produit avec xclim, sur la station de Kara :

| Échelle | Contrôle | Écart maximal |
|---|---|---|
| Mois | PRCPTOT, Rx1day, jours humides, CDD, jours extrêmes sur 60 mois | **0** |
| Année | les huit indices annuels sur 20 années | **0**, sauf R95pTOT (0,8 mm) et CWD (2 jours) |
| Jour | pluies décalées, cumuls 5 j et 30 j, températures sur 40 jours | **0** |

Deux écarts subsistent, tous deux à l'échelle de l'année.

`R95pTOT` : le notebook l'obtient en multipliant une *part* fournie par xclim par le cumul de
l'année ; l'application somme directement les pluies des jours dépassant le p95, ce qui est la
définition même de l'indice. L'écart reste sous le millimètre sur des valeurs de plusieurs
centaines.

`CWD` : la version 0.61.1 de xclim rompt la série humide sur une journée à exactement 1,0 mm —
elle compare en « strictement supérieur à 1 mm ». La convention ETCCDI, qu'applique
l'application, compte une journée humide **à partir de** 1 mm. L'écart touche 16 années sur
277, jusqu'à 2 jours. La version 0.62.0, avec laquelle le notebook avait été exécuté
précédemment, donnait la valeur ETCCDI ; c'est celle à privilégier.

---

## Le seuil de décision

Le modèle recommandé arrive avec le seuil qui maximise son F1 sur la validation 2013-2016
(0,470 pour la régression logistique mensuelle) et c'est lui qui s'applique par défaut. Le seuil reste un
**choix offert à l'utilisateur** sur la page d'analyse, entre 30 % et 70 %. La page des
performances recalcule, pour le modèle recommandé, les détections, manques et fausses alertes à
chaque seuil, le seuil retenu compris.

Le modèle ne change pas, seul le seuil change. Un seuil bas est le réglage d'un système
d'alerte, un seuil haut celui d'une décision coûteuse. Le choix relève de l'usage, pas de
l'algorithme.

---

## Le seuil « jour extrême » dépend de la station

Il n'est pas devinable : c'est le 95ᵉ percentile des jours de pluie de cette station, calculé
sur la seule période de référence 1994-2016, pour que les années de test n'influencent pas
l'étiquette. L'adresse `/api/echelles/` le renvoie pour les neuf stations, lu dans
`sorties/seuils_percentiles.xlsx`, et l'analyse affiche celui qu'elle a utilisé.

---

## La validation des saisies

Un modèle ne sait pas dire « cette question n'a pas de sens ». Sans contrôle, une pluie
négative, un mois numéro 99 ou une station inexistante donneraient une probabilité d'apparence
sérieuse. Un sérialiseur par échelle refuse ces saisies — y compris quand les valeurs viennent
d'un fichier et non d'un formulaire :

```json
{"erreurs": {"station": ["Station inconnue : « PARIS »."]}}
```

Trois sortes de contrôles :

1. **la station** doit faire partie des neuf du réseau ;
2. **chaque valeur** doit être un nombre dans des bornes plausibles, tirées des observations
   1994-2024 et élargies pour ne rejeter que l'absurde ; ces bornes sont écrites une seule
   fois, dans la table `ECHELLES` ;
3. **les cohérences physiques**, propres à chaque échelle : le cumul de trente jours ne peut
   pas être inférieur à celui de cinq, la pluie d'un jour ne peut pas dépasser le total du
   mois, une série humide ne peut pas être plus longue que le nombre de jours de pluie, la
   température minimale ne peut pas dépasser la maximale.

Le relevé lui-même est nettoyé comme en partie 3 du notebook avant tout calcul : codes de
valeur manquante, températures saisies multipliées par dix, valeurs hors limites physiques.
Une seule valeur restée à 221 °C suffirait à fausser la moyenne d'un mois entier.

Une **maximale sous une minimale** n'est pas jetée sans examen. Quand l'écart entre les deux
atteint 5 °C — l'ordre de grandeur de l'amplitude entre le jour et la nuit sous les tropiques —
c'est que les deux colonnes ont été saisies à l'envers : elles sont échangées. C'est ce qui est
arrivé à Dapaong du 3 janvier au 28 février 2017, deux mois entiers. En dessous de cet écart,
on ignore laquelle des deux valeurs est fausse, et les deux sont supprimées comme avant. Le
notebook applique la même règle en section 3.6, en y ajoutant un contrôle climatologique que le
fichier déposé ne permet pas toujours — il peut ne couvrir que deux mois.

---

## Trois points à connaître

**Les températures ne sont pas dans la même unité selon l'échelle.** Le jeu du jour sort du
tableau nettoyé, en degrés Celsius. Ceux du mois et de l'année passent par xclim, qui ramène
tout au Kelvin. Donner 33 à un modèle qui attend 306 passerait inaperçu et donnerait n'importe
quoi. Chaque champ porte donc sa propre conversion dans la table `ECHELLES`, et l'interface
n'affiche jamais que des degrés Celsius.

**Aucun chiffre de performance n'est écrit en dur.** Les pages « Performances » et « Les
algorithmes » recalculent leurs mesures à partir des prédictions que chaque modèle a produites
sur la période de test, enregistrées par le notebook. Rien n'étant réentraîné, les pages
s'affichent immédiatement, et leurs chiffres sont exactement ceux du tableau des meilleurs
modèles du mémoire.

**Les modèles se relisent avec les versions qui les ont écrits.** Le notebook a été exécuté avec
scikit-learn 1.9.0 et Keras 3.15.1 ; le serveur tourne avec scikit-learn 1.9.1, qui relit les
modèles mais le signale au démarrage. Figer l'environnement est une amélioration à apporter.

---

## Faire évoluer l'application

**Ajouter ou modifier un champ** : une ligne dans `ECHELLES`, dans `modele.py`. Le sérialiseur,
la préparation de l'entrée et l'affichage suivent — la page web reçoit la liste des champs du
serveur et se dessine à partir d'elle.

**Ajouter une échelle** : une entrée dans `ECHELLES`, le fichier du modèle dans `modeles/`, le
jeu correspondant dans `observations.FICHIERS`, et la manière d'en calculer les indices depuis
un relevé journalier dans `importation.py`.

**Ajouter une page** : une ligne dans le tableau `PAGES` de `App.jsx`. Le menu et les adresses
suivent automatiquement — chaque page a sa propre URL, que l'on peut mettre en favori.

**Ajouter une adresse au serveur** : la fonction dans `views.py`, puis un `path(...)` dans
`api/urls.py`.

**Changer de modèle** : réexécutez la section 7.18 du notebook, qui réécrit les fichiers
`meilleur_*` et le récapitulatif `meilleurs_<echelle>.json`, puis redémarrez le serveur.

---

## Avant une mise en ligne

L'application est configurée pour le développement. Trois choses seraient à changer :

1. remplacer `SECRET_KEY` dans `settings.py` par une vraie clé, gardée hors du code ;
2. passer `DEBUG` à `False` et renseigner `ALLOWED_HOSTS` ;
3. construire la page avec `npm run build` et la faire servir par un vrai serveur web.

Tant que l'application tourne en local pour la soutenance, ces réglages n'ont pas d'importance.
