import cv2

def denoise_image(img):
    """Débruitage de l'image"""
    return cv2.fastNlMeansDenoisingColored(img, None, 10, 10, 7, 21)

def inpaint_image(img, mask_path):
    """Inpainting de l'image avec masque"""
    mask = cv2.imread(mask_path, 0)  # masque en niveaux de gris
    restored = cv2.inpaint(img, mask, 3, cv2.INPAINT_TELEA)
    return restored
