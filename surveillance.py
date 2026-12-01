"""Simuler les règles d’une session ou lancer la démonstration webcam locale."""

import argparse
import csv
from datetime import datetime, timedelta
from pathlib import Path
from time import monotonic

DOSSIER = Path(__file__).resolve().parent
RAPPELS = {
    "absence": "Restez devant la camera.",
    "plusieurs personnes": "Vous devez rester seul devant la camera.",
    "visage non visible": "Placez votre visage face a l'ecran.",
    "orientation horizontale": "Ramenez la tete face a l'ecran.",
    "orientation verticale": "Gardez la tete droite face a l'ecran.",
}


class SessionExamen:
    def __init__(self, dossier, maximum=3, duree=1.2, mode="webcam"):
        if maximum < 1 or duree <= 0:
            raise ValueError("Le maximum et la durée doivent être positifs.")
        dossier.mkdir(parents=True, exist_ok=True)
        self.debut = datetime.now().astimezone()
        self.fichier = dossier / f"infractions_{mode}_{self.debut:%Y%m%d_%H%M%S_%f}.csv"
        self.maximum = maximum
        self.duree = duree
        self.compteur = 0
        self.motif = None
        self.debut_motif = 0.0
        self.signale = False
        self.terminee = False
        with self.fichier.open("w", encoding="utf-8", newline="") as fichier:
            csv.writer(fichier, delimiter=";").writerow(["date", "heure", "type", "compteur"])

    def verifier(self, motif, secondes):
        # Un écart bref est ignoré. Une même infraction continue est comptée une fois.
        if self.terminee:
            return False
        if motif != self.motif:
            self.motif = motif
            self.debut_motif = secondes
            self.signale = False
        if motif is None or self.signale or secondes - self.debut_motif < self.duree:
            return False

        date = self.debut + timedelta(seconds=secondes)
        compteur = self.compteur + 1
        with self.fichier.open("a", encoding="utf-8", newline="") as fichier:
            csv.writer(fichier, delimiter=";").writerow(
                [date.strftime("%Y-%m-%d"), date.strftime("%H:%M:%S"), motif, compteur]
            )
        self.compteur = compteur
        self.signale = True
        self.terminee = self.compteur >= self.maximum
        return True


def controler_regles(nombre, angles, reference, seuil_horizontal=25, seuil_vertical=20):
    if nombre == 0:
        return "absence"
    if nombre > 1:
        return "plusieurs personnes"
    if angles is None:
        return "visage non visible"

    vertical = (angles[0] - reference[0] + 180) % 360 - 180
    horizontal = (angles[1] - reference[1] + 180) % 360 - 180
    if abs(horizontal) >= seuil_horizontal:
        return "orientation horizontale"
    if abs(vertical) >= seuil_vertical:
        return "orientation verticale"
    return None


def creer_detecteur_visage(chemin_modele):
    import mediapipe as mp

    vision = mp.tasks.vision
    options = vision.FaceLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=str(chemin_modele)),
        num_faces=1,
        output_facial_transformation_matrixes=True,
    )
    return vision.FaceLandmarker.create_from_options(options)


def analyser_image(image, modele, detecteur_visage):
    import cv2
    import mediapipe as mp

    detection = modele(image, classes=[0], imgsz=640, conf=0.40, device="cpu", verbose=False)[0]
    nombre = len(detection.boxes)
    angles = None
    if nombre == 1:
        rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        entree = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        visage = detecteur_visage.detect(entree)
        if visage.facial_transformation_matrixes:
            rotation = visage.facial_transformation_matrixes[0][:3, :3]
            angles = cv2.RQDecomp3x3(rotation)[0][:2]
    return detection.plot(labels=False, conf=False), nombre, angles


def jouer_alarme():
    import numpy as np
    import sounddevice as sd

    secondes = np.arange(17640) / 44100
    son = (0.35 * np.sin(2 * np.pi * 880 * secondes)).astype(np.float32)
    try:
        sd.play(son, 44100)
    except sd.PortAudioError as erreur:
        print(f"\aSortie audio indisponible : {erreur}")


def afficher_statut(image, nombre, session, message):
    import cv2

    cadre = cv2.copyMakeBorder(image, 70, 0, 0, 0, cv2.BORDER_CONSTANT, value=(26, 26, 26))
    compteur = f"Personnes : {nombre}     Infractions : {session.compteur}/{session.maximum}"
    cv2.putText(cadre, compteur, (12, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (255, 255, 255), 2)
    couleur = (125, 245, 148) if message == "Session en cours" else (70, 190, 255)
    cv2.putText(cadre, message, (12, 54), cv2.FONT_HERSHEY_SIMPLEX, 0.60, couleur, 2)
    return cadre


def lancer_webcam(resultats, modele_yolo, modele_visage, maximum=3, index_camera=0):
    for chemin in (modele_yolo, modele_visage):
        if not chemin.is_file():
            raise FileNotFoundError(f"Modèle introuvable : {chemin}. Voir les liens du README.")

    import cv2
    import sounddevice as sd
    from ultralytics import YOLO

    modele = YOLO(str(modele_yolo))
    camera = cv2.VideoCapture(index_camera)
    fenetre = "TIVO - Surveillance de l'examen"
    try:
        if not camera.isOpened():
            raise RuntimeError("Webcam inaccessible. Vérifiez les permissions de la caméra.")
        session = SessionExamen(resultats, maximum)
        depart = monotonic()
        reference = None
        print("Regardez l'écran puis appuyez sur C pour démarrer. Q ou Échap pour quitter.")
        with creer_detecteur_visage(modele_visage) as detecteur_visage:
            while True:
                ok, image = camera.read()
                if not ok:
                    print("Lecture de la webcam interrompue.")
                    break
                if image.shape[1] != 640:
                    hauteur = round(image.shape[0] * 640 / image.shape[1])
                    image = cv2.resize(image, (640, hauteur))
                vue, nombre, angles = analyser_image(image, modele, detecteur_visage)

                if reference is None:
                    message = "Face a l'ecran, appuyez sur C pour commencer."
                else:
                    motif = controler_regles(nombre, angles, reference)
                    if session.verifier(motif, monotonic() - depart):
                        jouer_alarme()
                        print(f"Infraction {session.compteur}/{session.maximum} : {motif}")
                    message = RAPPELS[motif] if session.signale else "Session en cours"
                    if session.terminee:
                        message = "Session arretee - limite atteinte."

                cv2.imshow(fenetre, afficher_statut(vue, nombre, session, message))
                if session.terminee:
                    cv2.waitKey(1800)
                    break
                touche = cv2.waitKey(1) & 0xFF
                if touche in (ord("q"), 27):
                    break
                if touche == ord("c") and reference is None and nombre == 1 and angles is not None:
                    reference = angles
                    print("Référence du visage enregistrée. Session en cours.")
        print("Journal de la session :", session.fichier)
    finally:
        camera.release()
        cv2.destroyAllWindows()
        sd.stop()


def tester_surveillance(resultats=DOSSIER / "resultats" / "surveillance"):
    # Les horodatages sont simulés, avec les mêmes règles que pour la webcam.
    session = SessionExamen(resultats, maximum=3, mode="simulation")
    reference = (0.0, 0.0)
    exemples = [
        (0.0, 1, (0, 0)), (0.5, 2, None), (1.8, 2, None), (2.5, 2, None),
        (3.0, 1, (0, 0)), (4.0, 1, (0, -35)), (5.3, 1, (0, -35)),
        (6.0, 1, (0, 0)), (6.5, 1, (28, 0)), (7.8, 1, (28, 0)),
    ]
    for secondes, nombre, angles in exemples:
        motif = controler_regles(nombre, angles, reference)
        if session.verifier(motif, secondes):
            print(f"{secondes:.1f} s | {session.compteur}/{session.maximum} | {motif}")
        if session.terminee:
            print("Session arrêtée automatiquement.")
            break
    print("Journal de simulation :", session.fichier)
    return session


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--test", action="store_true", help="Simuler des événements (mode par défaut)")
    mode.add_argument("--webcam", action="store_true", help="Activer la démonstration webcam locale")
    parser.add_argument("--max-infractions", type=int, default=3, help="Limite de la session webcam")
    parser.add_argument("--camera", type=int, default=0, help="Numéro de la webcam")
    parser.add_argument("--out", type=Path, default=DOSSIER / "resultats" / "surveillance")
    parser.add_argument("--modele-yolo", type=Path, default=DOSSIER / "modeles" / "yolo11n.pt")
    parser.add_argument("--modele-visage", type=Path, default=DOSSIER / "modeles" / "face_landmarker.task")
    args = parser.parse_args()

    if not args.webcam:
        tester_surveillance(args.out)
        return
    if args.max_infractions < 1:
        parser.error("--max-infractions doit être supérieur à zéro")
    try:
        lancer_webcam(args.out, args.modele_yolo, args.modele_visage, args.max_infractions, args.camera)
    except ImportError as exc:
        parser.error(f"Dépendance webcam manquante : {exc}. Installez requirements-webcam.txt.")
    except FileNotFoundError as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
