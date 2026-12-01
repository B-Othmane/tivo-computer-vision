"""Analyser les places repérées d’un parking avec OpenCV."""

import argparse
from pathlib import Path

import cv2
import numpy as np


DOSSIER = Path(__file__).resolve().parent
TAILLE_IMAGE = (835, 556)
TAILLE_REDRESSEE = (1020, 920)
LIMITES = np.array([[0, 0], [587, 0], [834, 261], [834, 555], [0, 555]], dtype=np.int32)


def lire_places(chemin):
    places = []
    for ligne in chemin.read_text(encoding="utf-8").splitlines():
        if not ligne.strip():
            continue
        rangee, positions = ligne.split(":", 1)
        for numero, position in enumerate(positions.split(), start=1):
            x, y = map(int, position.split(","))
            places.append((f"{rangee}{numero}", x, y))
    return places


def masques_hsv(pixels):
    teinte, saturation, valeur = np.moveaxis(pixels, -1, 0)
    return {
        "rouge": ((teinte <= 12) | (teinte >= 165)) & (saturation >= 95) & (valeur >= 90),
        "blanche": (saturation <= 65) & (valeur >= 216),
        "noire": (saturation <= 92) & (valeur <= 136),
    }


def couleur_voiture(pixels):
    masques = masques_hsv(pixels)
    if masques["rouge"].mean() >= 0.20:
        return "rouge"
    if masques["blanche"].mean() >= 0.48:
        return "blanche"
    if masques["noire"].mean() >= 0.34 and np.median(pixels[:, 1]) < 125:
        return "noire"
    return None


def isoler_voiture(hsv, zone_valide, couleur, x, y):
    # Garder la peinture autour du centre, puis réunir les parties de la carrosserie.
    demi_l = int(28 + y * 0.021)
    demi_h = int(8 + y * 0.009)
    cadre = np.s_[
        max(0, y - demi_h):min(hsv.shape[0], y + demi_h + 1),
        max(0, x - demi_l):min(hsv.shape[1], x + demi_l + 1),
    ]
    masque = (masques_hsv(hsv[cadre])[couleur] & zone_valide[cadre]).astype(np.uint8)
    masque = cv2.morphologyEx(masque, cv2.MORPH_OPEN, np.ones((3, 3), dtype=np.uint8))
    points = cv2.findNonZero(masque)
    if points is not None and len(points) >= 3:
        cv2.fillConvexPoly(masque, cv2.convexHull(points), 1)
    return cadre, (masque > 0) & zone_valide[cadre]


def matrice_rotation():
    rotation = cv2.getRotationMatrix2D((0, 0), -32, 1)
    rotation[0, 2] = 296
    return rotation


def creer_demo():
    """Construire un parking fictif dans le même repère que le projet."""
    largeur, hauteur = TAILLE_REDRESSEE
    vue = np.full((hauteur, largeur, 3), 172, dtype=np.uint8)
    voitures = {
        (0, 0): ((18, 18, 240), (75, 75, 75)),
        (0, 1): ((243, 243, 243), (92, 92, 92)),
        (1, 1): ((43, 43, 43), (181, 181, 181)),
        (2, 0): ((230, 70, 18), (100, 100, 100)),
        (2, 2): ((18, 18, 240), (75, 75, 75)),
        (3, 1): ((243, 243, 243), (92, 92, 92)),
    }
    places = []
    for ligne, y in enumerate((300, 375, 450, 525)):
        for colonne, x in enumerate((400, 530, 660)):
            places.append((f"{chr(ord('A') + ligne)}{colonne + 1}", x, y))
            cv2.rectangle(vue, (x - 48, y - 24), (x + 48, y + 24), (215, 215, 215), 2)
            if (ligne, colonne) in voitures:
                carrosserie, vitre = voitures[ligne, colonne]
                cv2.rectangle(vue, (x - 34, y - 13), (x + 34, y + 13), carrosserie, -1)
                cv2.rectangle(vue, (x - 8, y - 11), (x + 8, y + 11), vitre, -1)

    inverse = cv2.invertAffineTransform(matrice_rotation())
    image = cv2.warpAffine(vue, inverse, TAILLE_IMAGE, borderValue=(172, 172, 172))
    zone = np.zeros(image.shape[:2], dtype=np.uint8)
    cv2.fillPoly(zone, [LIMITES], 1)
    image[zone == 0] = (81, 124, 66)
    return image, places


def analyser_parking(image, places, resultats):
    if image is None or image.shape[:2] != TAILLE_IMAGE[::-1]:
        raise ValueError("Le préréglage du projet attend une image de 835 × 556 pixels.")
    if not places:
        raise ValueError("Indiquez au moins une place à analyser.")

    resultats.mkdir(parents=True, exist_ok=True)
    hauteur, largeur = image.shape[:2]

    # Le polygone suit le bord du parking et exclut le terrain en herbe.
    masque_parking = np.zeros((hauteur, largeur), dtype=np.uint8)
    cv2.fillPoly(masque_parking, [LIMITES], 255)
    masque_exterieur = cv2.bitwise_not(masque_parking)
    zones = image.copy()
    zones[masque_parking == 255] = (125, 119, 35)
    zones[masque_exterieur == 255] = (37, 112, 223)
    zones = cv2.addWeighted(image, 0.55, zones, 0.45, 0)
    cv2.polylines(zones, [LIMITES], True, (255, 255, 255), 2)

    # La rotation rend les voitures presque horizontales pour lire des rectangles.
    rotation = matrice_rotation()
    redressee = cv2.warpAffine(image, rotation, TAILLE_REDRESSEE)
    zone_valide = cv2.warpAffine(masque_parking, rotation, TAILLE_REDRESSEE)
    zone_valide = cv2.erode(zone_valide, np.ones((5, 5), dtype=np.uint8)) == 255
    inverse = cv2.invertAffineTransform(rotation)
    gris = cv2.cvtColor(redressee, cv2.COLOR_BGR2GRAY)
    gris = cv2.GaussianBlur(gris, (3, 3), 0)
    hsv = cv2.cvtColor(redressee, cv2.COLOR_BGR2HSV)

    masques = {nom: np.zeros_like(gris) for nom in ("rouge", "blanche", "noire")}
    compte_couleurs = {nom: 0 for nom in masques}
    grille = redressee.copy()
    occupes = image.copy()
    libres = image.copy()
    total_libres, total_voitures = 0, 0

    for _, x, y in places:
        # Petite zone au milieu de la place pour éviter les lignes blanches.
        demi_l = int(18 + y * 0.023)
        demi_h = int(4 + y * 0.006)
        if not (demi_l <= x < gris.shape[1] - demi_l and demi_h <= y < gris.shape[0] - demi_h):
            raise ValueError(f"Coordonnées de place hors de l’image redressée : ({x}, {y}).")
        zone = np.s_[y - demi_h:y + demi_h + 1, x - demi_l:x + demi_l + 1]
        valides = zone_valide[zone]
        valeurs = gris[zone][valides]
        pixels = hsv[zone][valides]
        if valeurs.size == 0:
            raise ValueError(f"Une place repérée se trouve hors du parking en ({x}, {y}).")
        sombre, clair = np.percentile(valeurs, [10, 90])
        contraste = clair - sombre
        saturation = np.median(pixels[:, 1])
        point = tuple(np.rint(inverse @ [x, y, 1]).astype(int))

        if contraste >= 46 or saturation >= 60:
            total_voitures += 1
            couleur = couleur_voiture(pixels)
            if couleur is not None:
                compte_couleurs[couleur] += 1
                cadre, objet = isoler_voiture(hsv, zone_valide, couleur, x, y)
                masques[couleur][cadre][objet] = 255
            cv2.circle(occupes, point, 5, (0, 95, 255), -1)
            marque = (0, 95, 255)
        else:
            total_libres += 1
            cv2.circle(libres, point, 11, (43, 75, 36), -1)
            cv2.circle(libres, point, 8, (0, 255, 0), -1)
            marque = (0, 255, 0)

        cv2.rectangle(grille, (x - demi_l, y - demi_h), (x + demi_l, y + demi_h), marque, 1)
        cv2.circle(grille, (x, y), 3, marque, -1)

    for nom, masque in masques.items():
        masque = cv2.warpAffine(masque, inverse, (largeur, hauteur), flags=cv2.INTER_NEAREST)
        selection = cv2.bitwise_and(image, image, mask=masque)
        cv2.imwrite(str(resultats / f"voitures_{nom}s.png"), selection)

    cv2.imwrite(str(resultats / "zones_parking.png"), zones)
    cv2.imwrite(str(resultats / "places_reperees.png"), grille)
    cv2.imwrite(str(resultats / "voitures_comptees.png"), occupes)
    cv2.imwrite(str(resultats / "places_libres.png"), libres)
    print(f"{len(places)} places analysées, {total_voitures} voitures et {total_libres} places libres.")
    print("Voitures retenues par couleur :", compte_couleurs)
    return total_voitures, total_libres, compte_couleurs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", type=Path, help="Image calibrée de 835 × 556 pixels")
    parser.add_argument("--places", type=Path, help="Coordonnées des places dans le repère redressé")
    parser.add_argument("--out", type=Path, default=DOSSIER / "resultats" / "parking")
    args = parser.parse_args()

    if (args.image is None) != (args.places is None):
        parser.error("Indiquez --image et --places ensemble, ou lancez la démo sans ces options.")
    if args.image is None:
        image, places = creer_demo()
        print("Démonstration sur un parking fictif.")
    else:
        image = cv2.imread(str(args.image))
        places = lire_places(args.places)

    analyser_parking(image, places, args.out)
    print("Images produites dans", args.out)


if __name__ == "__main__":
    main()
