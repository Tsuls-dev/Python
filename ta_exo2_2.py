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

#
#histogramme de niveau de gris sans masque
def histo_img_pl(im_gray):
    # alternative way to find histogram of an image
    plt.hist(im_gray.ravel(), 256, [0, 256])
    plt.show()

# histogramme d'une image
# pour une image en niveau de gris, im = image en niveau de gris et channel = 0
# pour une image en couleur, on calcul l'histogramme pour chaque canal ie
# on calcule l'histogramme pour le canal 0 (bleu), 1(green), 2(red)
#si sans masque, mask=Npne sinon on précise le masque de même dim que l'image
# et on color en blanc la plage du masque qu'on veut calculer l'histogramme
def histo_img_with_mask(im, channel, mask):
    hist = cv.calcHist([im], [channel], mask, [256], [0, 256])
    return hist

# compare 2 histogrammes
# methode : cv.HISTCMP_CORREL, cv.HISTCMP_CHISQR, cv.HISTCMP_INTERSECT
# pour une image en couleur, il faut comparer l'histogramme de chaque canal
def compare_hist(hist1, hist2, methode):
    res = cv.compareHist(hist1, hist2, methode)
    return res

def egal_histo_clahe(img_gray):
    clahe = cv.createCLAHE(clipLimit=2, tileGridSize=(8, 8))
    img_dst = clahe.apply(img_gray)
    return img_dst

def egal_histo(img_gray):
    img = cv.equalizeHist(img_gray)
    return img

"""
img = lire_img_cv('images/lenna.png', 1)

im_b = histo_img_cv(img, 0)
im_g = histo_img_cv(img, 1)
im_r = histo_img_cv(img, 2)
#plt.imshow(im, cmap='gray')
# show the plotting graph of an image
plt.title('Histogramme en couleur')
#plt.legend(loc='upper right')
plt.plot(im_b, color='b')
plt.plot(im_g, color='g')
plt.plot(im_r, color='r')
"""
# img = lire_img_cv('images/lenna.png', 1)
# mask = np.zeros(img.shape[:2], np.uint8)
# mask[30:100, 30:100] = 255
# im_b = histo_img_with_mask(img, 0, mask)
# im_g = histo_img_with_mask(img, 1, mask)
# im_r = histo_img_with_mask(img, 2, mask)
# plt.plot(im_b, color='b')
# plt.plot(im_g, color='g')
# plt.plot(im_r, color='r')
# plt.show()

