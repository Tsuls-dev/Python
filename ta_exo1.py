from PIL import Image
import numpy as np
import cv2 as cv
import matplotlib.pyplot as plt

def lire_img_pil(nom_fic):
    img = Image.open(nom_fic)
    return img

def lire_img_cv(nom_fic, mode):
    img = cv.imread(nom_fic, mode)
    return img

def img_translate(img, tx, ty):
    num_cols,num_rows = img.shape[:2]
    translation_matrix = np.float32([[1, 0, tx], [0, 1, ty]])
    img_translation = cv.warpAffine(img, translation_matrix, (num_cols, num_rows))
    return img_translation

def rotate_image(img, angle):
    h, w = img.shape[:2]
    center = (w // 2, h // 2)
    matrix_transf = cv.getRotationMatrix2D(center, angle, 1.0)
    rotated = cv.warpAffine(img, matrix_transf, (w, h))
    return rotated

def scale_img(img, k):
    if img is None:
        raise ValueError("Aucune image fournie à scale_img()")

    try:
        k = float(k)
        if k <= 0:
            raise ValueError("Le facteur d'échelle doit être > 0")
    except ValueError:
        raise ValueError("Le facteur d'échelle (k) doit être un nombre positif")

    h, w = img.shape[:2]
    new_w = max(1, int(w * k))
    new_h = max(1, int(h * k))

    scaled = cv.resize(img, (new_w, new_h), interpolation=cv.INTER_LINEAR)
    return scaled


# img = lire_img_cv('images/cat1.png', 0)
# im_rotate = rotate_image(img,45)
# im_scale = scale_img(img,50)
# plt.imshow(im_scale,cmap='gray')
# plt.show()

