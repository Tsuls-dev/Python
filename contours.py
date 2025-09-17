import cv2 as cv
import numpy as np

def detect_edges(image, low_threshold=100, high_threshold=200):
    """
    Détecte les contours dans une image en utilisant l'algorithme Canny.

    Args:
        image (numpy.ndarray): Image en entrée, couleur ou niveaux de gris.
        low_threshold (int): Seuil inférieur pour Canny.
        high_threshold (int): Seuil supérieur pour Canny.

    Returns:
        numpy.ndarray: Image binaire contenant les contours détectés.
    """

    # Si l'image est en couleur, convertir en niveaux de gris
    if len(image.shape) == 3 and image.shape[2] == 3:
        gray = cv.cvtColor(image, cv.COLOR_BGR2GRAY)
    else:
        gray = image

    # Appliquer un flou gaussien pour réduire le bruit
    blurred = cv.GaussianBlur(gray, (5, 5), 1.4)

    # Détection des contours avec Canny
    edges = cv.Canny(blurred, low_threshold, high_threshold)

    return edges
