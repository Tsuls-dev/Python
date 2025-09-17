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

def afficheImg(titre, nomImg):
    #cv2.WINDOW_AUTOSIZE : valeur par defaut
    #cv2.WINDOW_NORMAL: redimensionnable
    cv.namedWindow(titre, cv.WINDOW_AUTOSIZE )
    cv.imshow(titre, nomImg)
    cv.waitKey(0)

def convertImgFloat2U8int(imgSrc):
    return cv.convertScaleAbs(imgSrc)

#conversion image en niveaux de gris (gray*) vers une image de même taille
#en nombre flottants (float*)
def convertType(imgSrc):
   imgDst = np.float64(imgSrc)
   scaling_factor = 1.0/255 #to scale to the typical float-valued range
   imgDst = imgDst*scaling_factor
   return imgDst

def recupereProprietesImgGris(imgSrc):
    rows1,cols1 = imgSrc.shape
    return rows1,cols1

def Filtre(imgSrc, kernel, imgDst):
    filtrage = cv.filter2D(imgSrc, -1, kernel,  imgDst)
    return  filtrage
#filtre pass-haut : Laplacien
def filtre_pass_haut(img):
    img_dst = cv.Laplacian(img, cv.CV_64F)
    return img_dst


noyau_bas = np.ones((3, 3), np.float64) / 9
noyau_haut = np.array([[0, -1, 0],[-1, 5, -1],[0, -1, 0]])

# img = lire_img_cv('images/lenna.png', 0)
# row,col = recupereProprietesImgGris(img)
# print(row,col)
# imgFiltre = np.zeros((row,col,1), img.dtype)
# imgFil = Filtre(img, noyau_bas, imgFiltre)
# #
# # #filtre pass haut
# # #im = filtre_pass_haut(img)
# afficheImg('image', imgFil)




