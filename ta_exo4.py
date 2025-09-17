import cv2 as cv
import sys
import numpy as np


#dx : x direction
#dy : y direction
#calcul le gradient d'une image pour une direction donnée (x ou y)
def calcImgDerivee (imgGray, vformat, dx,dy, ksize ):
    sobel = cv.Sobel(imgGray,vformat,dx,dy,ksize)
    return sobel

def lire_img_cv(nom_fic, mode):
    img = cv.imread(nom_fic, mode)
    return img

def creerImgCercle(vformat, nbChannel):
    #img = np.zeros((512,512,3), np.uint8)
    img = np.zeros((200,200,nbChannel), vformat)
    cv.circle(img,(100,100), 80, (255,255,255), -1)
    return img

def ecrireImg(nomImg, img3):
    cv.imwrite(nomImg, img3)

def afficheImg(titre, nomImg):
    #cv2.WINDOW_AUTOSIZE : valeur par defaut
    #cv2.WINDOW_NORMAL: redimensionnable
    cv.namedWindow(titre, cv.WINDOW_AUTOSIZE )
    cv.imshow(titre, nomImg)
    cv.waitKey(0)

# magnitude = sqrt(Ix^2 + Iy^2)
def magnitude_grad(Ix, Iy):
    magnitude = np.sqrt(((Ix)**2) +((Iy)**2))
    return magnitude

# orient = arctan2(Iy, Ix)
def orientation_grad(Ix, Iy):
    orient = np.arctan2(Iy, Ix)
    return orient

#im_cercle = creerImgCercle(np.uint8, 1)
#ecrireImg('images/disk1c.png', im_cercle)
#
# im_gray = lire_img_cv('images/disk1c.png', 0)
#
# gX = calcImgDerivee(im_gray,cv.CV_64F,1,0,ksize=5)
# gY = calcImgDerivee(im_gray,cv.CV_64F,0,1,ksize=5)
#
# print(gX,gY)
# orient = orientation_grad(gX, gY)
# print(orient)
# #magnitude, orientation = cv.cartToPolar(gX, gY, angleInDegrees=True)
#
# afficheImg('gx', orient)
# #afficheImg('gy', gy)
