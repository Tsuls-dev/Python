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

#transformation exponentielle d'une image
# s= exp(r*ln(1+max(r))) - 1
def trans_exp(im_gray):
    im_exp = (np.exp(im_gray*(np.log(1 + np.max(im_gray)))))-1
    return im_exp
def transformation_logarithme(image):
    c = 255 / np.log(1 + np.max(image.astype(np.float64)))
    log_image = c * (np.log(1 + image.astype(np.float64)))
    return np.array(log_image,dtype=np.uint8)
# img = lire_img_cv('images/lenna.png', 0)
# im = trans_exp(img)
# plt.imshow(im, cmap='gray')
# plt.show()

