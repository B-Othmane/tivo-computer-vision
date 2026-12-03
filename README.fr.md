# TIVO — Vision par ordinateur

[English](README.md) | **Français**

Projet individuel de vision par ordinateur réalisé par **Othmane Bouhddar** à l’ISGA. Il combine l’analyse d’une image de parking calibrée et un prototype local de test de règles avec une webcam.

![Parking fictif avec six places libres repérées en vert](examples/parking-demo.png)

Le [notebook du projet](notebooks/mini_projet_tivo.ipynb) s’ouvre dans Jupyter après l’installation des dépendances ci-dessous. Les cellules utilisent par défaut une [image de parking fictive](examples/parking-input.png) et les [coordonnées des places](examples/demo_places.txt), puis simulent une session. Si vous disposez d’une copie autorisée de la photo du sujet, placez-la à la racine du dépôt sous le nom `parking.jpg`.

## Lancer les démonstrations

Les démonstrations ont été testées avec Python 3.13. Depuis la racine du dépôt, créez un environnement virtuel et installez les dépendances du pipeline de parking.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python parking.py
python surveillance.py --test
```

- **Parking** génère une scène fictive de 12 places repérées, compte **6 places occupées et 6 libres** et enregistre les images annotées sous `resultats/parking/`. Les masques de couleur isolent deux voitures rouges, deux blanches et une noire. Une voiture bleue est comptée parmi les places occupées.
- **Règles de session** utilise des observations simulées pour enregistrer trois événements et arrêter la session à sa limite. Le journal CSV est créé dans `resultats/surveillance/`. Cette simulation fonctionne aussi avec la seule bibliothèque standard de Python.

## Méthode d’analyse du parking

[parking.py](parking.py) sépare le parking de l’extérieur à l’aide d’un masque polygonal, effectue une rotation pour aligner les places, puis mesure le contraste local et la saturation autour de chaque centre repéré à la main. Des masques HSV isolent les véhicules rouges, blancs et noirs. La version publique génère la scène de l’aperçu, ce qui permet de lancer la démo sans la photo du sujet.

La calibration est propre à l’image du projet. Si vous disposez d’une copie autorisée de cette image de 835 × 556 pixels, vous pouvez lancer la même analyse avec les [coordonnées des places fournies](examples/coursework_places.txt).

```bash
python parking.py --image /path/to/parking.jpg --places examples/coursework_places.txt
```

## Prototype webcam facultatif

[surveillance.py](surveillance.py) utilise YOLO11 pour compter les personnes et MediaPipe Face Landmarker pour estimer l’orientation de la tête par rapport à une pose de référence. Un écart continu déclenche un rappel et un événement dans le journal CSV. Celui-ci conserve l’heure, la règle et le compteur. Les images de la caméra sont traitées en mémoire.

Pour une démonstration locale volontaire, créez un environnement séparé et récupérez les modèles depuis les documentations [YOLO11](https://docs.ultralytics.com/models/yolo11/) et [Face Landmarker](https://ai.google.dev/edge/mediapipe/solutions/vision/face_landmarker/python). Cet environnement utilise OpenCV contrib. Le fichier de dépendances installe explicitement les autres paquets pour que la distribution Ultralytics utilise le même module `cv2`.

```bash
python -m venv .venv-webcam
source .venv-webcam/bin/activate
python -m pip install -r requirements-webcam.txt
python -m pip install --no-deps ultralytics==8.4.222
python surveillance.py --webcam \
  --modele-yolo /path/to/yolo11n.pt \
  --modele-visage /path/to/face_landmarker.task
```

La démo en direct nécessite un environnement graphique, une webcam et son autorisation d’accès. Regardez l’écran, puis appuyez sur **C** pour calibrer la pose. Appuyez sur **Q** ou **Échap** pour quitter. Les seuils d’orientation sont indicatifs et sensibles au cadrage et à la lumière.
