import tkinter as tk
from tkinter import ttk, filedialog, messagebox
from PIL import Image, ImageTk
import numpy as np
import cv2 as cv
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from tkinter import filedialog
from ta_exo1 import rotate_image, scale_img,img_translate
from ta_exo2_1 import trans_exp, transformation_logarithme
from ta_exo2_2 import compare_hist, histo_img_pl, histo_img_with_mask, egal_histo_clahe, egal_histo
from ta_exo3 import convertType, recupereProprietesImgGris, Filtre, filtre_pass_haut
from ta_exo4 import calcImgDerivee
from segmentation import segment_kmeans
from contours import detect_edges
def flatlaf_style():
    style = ttk.Style()
    style.theme_use("clam")
    style.configure("TButton", background="#052c65", foreground="white",
                    font=("Segoe UI", 10), padding=6, borderwidth=0)
    style.map("TButton",
              background=[("active", "#505357")],
              foreground=[("disabled", "gray")])
    style.configure("TFrame", background="#212529")
    style.configure("TLabel", background="#2b2b2b", foreground="white")
    style.configure("TEntry", fieldbackground="#3c3f41", foreground='white')
    style.configure("TMenu",background="#052c65", foreground="white")


class ImageProcessingApp:
    def __init__(self, root):
        self.root = root
        self.root.title(" Application de Traitement d'image")
        self.root.geometry("1200x800")
        self.img_loaded = None
        self.setup_menu()
        self.style_menu()
        self.setup_layout()
        self.original_image = None  # Pour stocker l'image d'origine
        self.processed_image = None  # Pour stocker l'image traitée
        flatlaf_style()

    def style_menu(self):
        self.root.option_add('*Menu.background', '#052c65')
        self.root.option_add('*Menu.foreground', 'white')
        self.root.option_add('*Menu.activeBackground', '#1f4287')
        self.root.option_add('*Menu.activeForeground', 'white')
        self.root.option_add('*Menu.font', 'SegoeUI 10')
    def setup_layout(self):
        self.left_panel = tk.Frame(self.root, width=250, bg="#212529")
        self.left_panel.pack(side="left", fill="y")
        self.right_panel = tk.Frame(self.root, bg="#052c65")
        self.right_panel.pack(side="right", expand=True, fill="both")
        self.btn_load = ttk.Button(self.left_panel, text="📂 Charger une image", command=self.load_image)
        self.btn_load2 = ttk.Button(self.left_panel, text="Generer", command=self.load_image)

        self.btn_reini=ttk.Button(self.left_panel, text="Réinitialiser", command=self.reset_image)
        self.btn_save=ttk.Button(self.left_panel, text="Enregistrer", command=self.save_image)

        self.btn_load.pack(pady=10, padx=10, fill="x")
        self.btn_reini.pack(pady=10, padx=10, fill="x")
        self.btn_save.pack(pady=10, padx=10, fill="x")
        self.canvas = tk.Canvas(self.right_panel, bg="#212529")
        self.canvas.pack(expand=True, fill="both", padx=20, pady=20)
        self.entryY = ttk.Entry(self.left_panel,width=10)
        self.entryX = ttk.Entry(self.left_panel,width=10)
        self.entryAngle = ttk.Entry(self.left_panel, width=10)
    def setup_menu(self):
        self.style_menu()
        menu = tk.Menu(self.root)
        fichier = tk.Menu(menu, tearoff=0)
        fichier.add_command(label="Ouvrir", command=self.load_image)
        fichier.add_separator()
        fichier.add_command(label="Quitter", command=self.root.quit)
        menu.add_cascade(label="Fichier", menu=fichier)
        geom = tk.Menu(menu, tearoff=0)
        geom.add_command(label="Translation", command=self.translate_image)
        geom.add_command(label="Rotation", command=self.rotates_image)
        geom.add_command(label="Échelle", command=self.scales_image)
        menu.add_cascade(label="Géométrie", menu=geom)

        transf = tk.Menu(menu, tearoff=0)
        transf.add_command(label="Exponentielle", command=self.expo_image)
        transf.add_command(label="Logarithmique", command=self.transformation_logarithme)
        transf.add_command(label="Négatif", command=self.negatif_image)
        menu.add_cascade(label="Transformation", menu=transf)

        hist = tk.Menu(menu, tearoff=0)
        hist.add_command(label="Avec masque", command=self.hist_img_mask)
        hist.add_command(label="Niveau gris", command=self.hist_img)
        hist.add_command(label="Égalisation", command=self.comparer_hist)
        hist.add_command(label="CLAHE", command=self.egalite_hist)
        menu.add_cascade(label="Histogramme", menu=hist)

        filtre = tk.Menu(menu, tearoff=0)
        filtre.add_command(label="Gaussian", command=self.gaussianFiltre)
        filtre.add_command(label="Conversion", command=self.img_Float2U8int)
        filtre.add_command(label="Spatial", command=self.filtre)
        filtre.add_command(label="Laplacien", command=self.filtreLaplacien)
        menu.add_cascade(label="Filtrage", menu=filtre)

        points = tk.Menu(menu, tearoff=0)
        points.add_command(label="ORB", command=self.orb)
        points.add_command(label="Image Dérivée", command=self.derive)
        menu.add_cascade(label="Points d'intérêt", menu=points)
        self.root.config(menu=menu)
        avancé = tk.Menu(menu, tearoff=0)
        avancé.add_command(label="Segmentation (K-means)", command=self.segmentation_kmeans)
        avancé.add_command(label="Détection de contours (Canny)", command=self.contours_canny)
        menu.add_cascade(label="Avancé", menu=avancé)
        seg = tk.Menu(menu, tearoff=0)
        seg.add_command(label="Seuillage Binaire", command=self.seuil_binaire)
        seg.add_command(label="Seuillage Adaptatif", command=self.seuil_adaptatif)
        seg.add_command(label="Seuillage d’Otsu", command=self.otsu_threshold)
        menu.add_cascade(label="Segmentation", menu=seg)
        edge = tk.Menu(menu, tearoff=0)
        edge.add_command(label="Contours Canny", command=self.canny_edges)
        edge.add_command(label="Contours Sobel", command=self.sobel_edges)
        menu.add_cascade(label="Contours", menu=edge)


    def load_image(self):
        path = filedialog.askopenfilename()
        if path:
            self.img_loaded = cv.imread(path)
            if self.img_loaded.shape[-1] == 4:
                self.img_loaded = self.img_loaded[:, :, :3]
            self.original_image = self.img_loaded.copy()  # Sauvegarde de l’image d’origine
            self.display_image(self.img_loaded)

    def display_image(self, img):
        self.processed_image = img.copy()

        img_rgb = cv.cvtColor(img, cv.COLOR_BGR2RGB)
        img_pil = Image.fromarray(img_rgb).resize((600, 400))
        img_tk = ImageTk.PhotoImage(img_pil)

        self.canvas.delete("all")  # 🧹 Supprimer les anciens éléments du canvas
        self.canvas.create_image(0, 0, anchor=tk.NW, image=img_tk)  # 🖼️ Afficher la nouvelle image
        self.canvas.image = img_tk  # garder une référence pour éviter le garbage collection

    def show_images(self, img1, img2=None, title="Résultat"):
        for widget in self.right_panel.winfo_children():
            widget.destroy()

        fig, axes = plt.subplots(1, 2 if img2 is not None else 1, figsize=(8, 4))
        fig.suptitle(title)

        if img2 is not None:
            axes[0].imshow(cv.cvtColor(img1, cv.COLOR_BGR2RGB))
            axes[0].set_title("Image originale")
            axes[0].axis('off')
            img2_uint8 = cv.convertScaleAbs(img2)  # Convertit en uint8
            axes[1].imshow(cv.cvtColor(img2_uint8, cv.COLOR_BGR2RGB))
            axes[1].set_title("Image transformée")
            axes[1].axis('off')
        else:
            axes.imshow(cv.cvtColor(img1, cv.COLOR_BGR2RGB))
            axes.set_title("Image")
            axes.axis('off')

        canvas = FigureCanvasTkAgg(fig, master=self.right_panel)
        canvas.draw()
        canvas.get_tk_widget().pack(expand=True, fill="both", padx=20, pady=20)

    def reset_image(self):
        if self.original_image is not None:
            self.display_image(self.original_image)
            self.processed_image = self.original_image.copy()
        else:
            messagebox.showwarning("Aucune image", "Veuillez d'abord charger une image.")



    def save_image(self):
        if self.processed_image is not None:
            file_path = filedialog.asksaveasfilename(
                defaultextension=".png",
                filetypes=[("PNG files", "*.png"), ("JPEG files", "*.jpg"), ("All Files", "*.*")]
            )
            if file_path:
                cv.imwrite(file_path, cv.cvtColor(self.processed_image, cv.COLOR_RGB2BGR))
                messagebox.showinfo("Image enregistrée", "L'image a été enregistrée avec succès.")
        else:
            messagebox.showwarning("Aucune image", "Aucune image à enregistrer.")

    def clear_left_panel_except_selected(self):
        for widget in self.left_panel.winfo_children():
            if widget != self.btn_load:
                widget.destroy()
    def affiche_panneau(self):
        ttk.Label(self.left_panel, text="Tx").pack()
        self.entryX.pack(pady=1, padx=10, fill='x')
        ttk.Label(self.left_panel, text="Ty").pack()
        self.entryY.pack(pady=0.2, padx=10, fill='x')
        tx = self.entryX.get().strip()
        ty = self.entryY.get().strip()
        self.btn_load2 = ttk.Button(self.left_panel, text="Generer ", command=self.translate_image2)
        self.btn_load2.pack(pady=50, padx=10, fill="x")

    def affiche_panneau_rotation(self):
        ttk.Label(self.left_panel, text="Angle").pack()
        self.entryAngle.pack(pady=1, padx=10, fill='x')
        angle = self.entryAngle.get().strip()
        self.btn_load2 = ttk.Button(self.left_panel, text="Generer ", command=self.rotation)
        self.btn_load2.pack(pady=50, padx=10, fill="x")

        
    def translate_image(self):
        if self.img_loaded is None: return
        rows, cols = self.img_loaded.shape[:2]
        M = np.float32([[1, 0, 60], [0, 1, 20]])
        translated = cv.warpAffine(self.img_loaded, M, (cols, rows))
        self.show_images(self.img_loaded, translated, "Translation")
        self.btn_load2 = ttk.Button(self.left_panel, text="Afficher panneaux", command=self.affiche_panneau)
        self.btn_load2.pack(pady=50, padx=10, fill="x")


    def translate_image2(self):
        if self.img_loaded is None: return
        tx=self.entryX.get().strip()
        ty = self.entryY.get().strip()
        rows, cols = self.img_loaded.shape[:2]
        M = np.float32([[1, 0, tx], [0, 1, ty]])
        translated = cv.warpAffine(self.img_loaded, M, (cols, rows))
        self.show_images(self.img_loaded, translated, "Translation")
    def rotates_image(self):
        if self.img_loaded is None: return
        rotated = rotate_image(self.img_loaded, 45)
        self.show_images(self.img_loaded, rotated, f"Rotation ")
        self.btn_load2 = ttk.Button(self.left_panel, text="Afficher panneaux", command=self.affiche_panneau_rotation)
        self.btn_load2.pack(pady=50, padx=10, fill="x")


    def rotation(self):
        if self.img_loaded is None: return
        angle2 = self.entryAngle.get().strip()
        angle = int(angle2)
        rotated2 = rotate_image(self.img_loaded, angle)
        self.show_images(self.img_loaded, rotated2, f"Rotation {angle2}°")
    def scales_image(self):
        if self.img_loaded is None: return
        ttk.Label(self.left_panel, text="Scale").pack()
        self.entryX.pack(pady=1, padx=10, fill='x')
        scaled = scale_img(self.img_loaded, 20)
        self.show_images(self.img_loaded, scaled, "Échelle x20")
        self.btn_load = ttk.Button(self.left_panel, text="Generer ", command=self.scale)
        self.btn_load.pack(pady=50, padx=10, fill="x")

    def seuil_binaire(self):
        if self.img_loaded is None: return
        gray = cv.cvtColor(self.img_loaded, cv.COLOR_BGR2GRAY)
        _, thresh = cv.threshold(gray, 127, 255, cv.THRESH_BINARY)
        self.show_images(self.img_loaded, thresh, "Seuillage Binaire")

    def seuil_adaptatif(self):
        if self.img_loaded is None: return
        gray = cv.cvtColor(self.img_loaded, cv.COLOR_BGR2GRAY)
        adapt = cv.adaptiveThreshold(gray, 255, cv.ADAPTIVE_THRESH_GAUSSIAN_C,
                                     cv.THRESH_BINARY, 11, 2)
        self.show_images(self.img_loaded, adapt, "Seuillage Adaptatif")

    def canny_edges(self):
        if self.img_loaded is None: return
        gray = cv.cvtColor(self.img_loaded, cv.COLOR_BGR2GRAY)
        edges = cv.Canny(gray, 100, 200)
        self.show_images(self.img_loaded, edges, "Contours Canny")

    def otsu_threshold(self):
        if self.img_loaded is None: return
        gray = cv.cvtColor(self.img_loaded, cv.COLOR_BGR2GRAY)
        _, otsu = cv.threshold(gray, 0, 255, cv.THRESH_BINARY + cv.THRESH_OTSU)
        self.show_images(self.img_loaded, otsu, "Seuillage d'Otsu")

    def sobel_edges(self):
        if self.img_loaded is None: return
        gray = cv.cvtColor(self.img_loaded, cv.COLOR_BGR2GRAY)
        sobelx = cv.Sobel(gray, cv.CV_64F, 1, 0, ksize=5)
        sobely = cv.Sobel(gray, cv.CV_64F, 0, 1, ksize=5)
        sobel_combined = cv.magnitude(sobelx, sobely)
        self.show_images(self.img_loaded, sobel_combined, "Contours Sobel")

    def scale(self):
        if self.img_loaded is None: return
        k = self.entryX.get().strip()
        k_scale = int(k)
        scaled = scale_img(self.img_loaded, k_scale)
        self.show_images(self.img_loaded, scaled, f"Échelle x{k_scale} ")

    def expo_image(self):
        if self.img_loaded is not None:
            im_gray = cv.cvtColor(self.img_loaded, cv.COLOR_BGR2GRAY).astype(np.float32) / 255.0
            try:
                im_exp = np.exp(im_gray * np.log(1 + np.max(im_gray))) - 1
                im_exp = cv.normalize(im_exp, None, 0, 255, cv.NORM_MINMAX)
                im_exp = np.uint8(im_exp)
                exp_colored = cv.cvtColor(im_exp, cv.COLOR_GRAY2BGR)
                self.show_images(self.img_loaded, exp_colored, "Exponentielle")
            except Exception as e:
                messagebox.showerror("Erreur", f"Erreur lors de la transformation exponentielle : {e}")

    def transformation_logarithme(self):
        if self.img_loaded is None: return
        gray = cv.cvtColor(self.img_loaded, cv.COLOR_BGR2GRAY)
        log_img = transformation_logarithme(gray)
        self.show_images(self.img_loaded, log_img, "Logarithmique")

    def negatif_image(self):
        if self.img_loaded is None: return
        gray = cv.cvtColor(self.img_loaded, cv.COLOR_BGR2GRAY)
        neg_img = 255 - gray
        self.show_images(self.img_loaded, neg_img, "Négatif")

    def segmentation_kmeans(self):
        if self.img_loaded is None: return
        try:
            result = segment_kmeans(self.img_loaded, k=4)
            self.show_images(self.img_loaded, result, "Segmentation K-means")
        except Exception as e:
            print("Error :", e)

    def contours_canny(self):
        if self.img_loaded is None: return
        gray = cv.cvtColor(self.img_loaded, cv.COLOR_BGR2GRAY)
        result = detect_edges(gray)
        self.show_images(self.img_loaded, result, "Contours Canny")

    def hist_img_mask(self):
        if self.img_loaded is None: return
        mask = np.zeros(self.img_loaded.shape[:2], np.uint8)
        mask[30:100, 30:100] = 255
        hist_img = histo_img_with_mask(self.img_loaded, 2, mask)
        self.show_images(self.img_loaded, hist_img, "Histogramme avec masque")

    def hist_img(self):
        if self.img_loaded is None:
            messagebox.showwarning("Avertissement", "Veuillez d'abord charger une image.")
            return

        gray = cv.cvtColor(self.img_loaded, cv.COLOR_BGR2GRAY)
        hist = cv.calcHist([gray], [0], None, [256], [0, 256])
        self.show_images(self.img_loaded, hist, "Histogramme de l'image")

        # plt.figure("Histogramme")
        # plt.title("Histogramme de l'image")
        # plt.xlabel("Intensité")
        # plt.ylabel("Fréquence")
        # plt.plot(hist)
        # plt.xlim([0, 256])
        # plt.grid(True)
        # plt.show()

    def comparer_hist(self):
        if self.img_loaded is None: return
        gray = cv.cvtColor(self.img_loaded, cv.COLOR_BGR2GRAY)
        result = egal_histo(gray)
        self.show_images(self.img_loaded, result, "Histogramme égalisé")

    def egalite_hist(self):
        if self.img_loaded is None: return
        gray = cv.cvtColor(self.img_loaded, cv.COLOR_BGR2GRAY)
        result = egal_histo_clahe(gray)
        self.show_images(self.img_loaded, result, "CLAHE")

    def img_Float2U8int(self):
        if self.img_loaded is None: return
        gray = cv.cvtColor(self.img_loaded, cv.COLOR_BGR2GRAY)
        converted = convertType(gray)
        self.show_images(self.img_loaded, converted, "Conversion")

    def filtre(self):
        if self.img_loaded is None: return
        gray = cv.cvtColor(self.img_loaded, cv.COLOR_BGR2GRAY)
        noyau_bas = np.ones((3, 3), np.float64) / 9
        row, col = recupereProprietesImgGris(gray)
        img_result = np.zeros((row, col, 1), gray.dtype)
        result = Filtre(gray, noyau_bas, img_result)
        self.show_images(self.img_loaded, result, "Filtrage spatial")

    def filtreLaplacien(self):
        if self.img_loaded is None: return
        result = filtre_pass_haut(self.img_loaded)
        self.show_images(self.img_loaded, result, "Filtre Laplacien")

    def gaussianFiltre(self):
        self.clear_left_panel_except_selected([self.btn_load,self.entryX,self.entryY,self.btn_load2])
        if self.img_loaded is None: return
        ttk.Label(self.left_panel,text="Ksize_1").pack()
        self.entryX.pack(pady=1,padx=10,fill='x')
        ttk.Label(self.left_panel, text="Ksize_2").pack()
        self.entryY.pack(pady=0.2,padx=10,fill='x')
        ks1 = self.entryX.get().strip()
        ks2 = self.entryY.get().strip()
        result = cv.GaussianBlur(self.img_loaded, (5, 5), 0)
        self.show_images(self.img_loaded, result, "Filtre Gaussian")
        self.btn_load2 = ttk.Button(self.left_panel, text="Generer ", command=self.gaussian)
        self.btn_load2.pack(pady=50, padx=10, fill="x")
    def gaussian(self):
        if self.img_loaded is None: return
        ks1 = self.entryX.get().strip()
        s1=int(ks1)
        ks2 = self.entryY.get().strip()
        s2 = int(ks2)
        result = cv.GaussianBlur(self.img_loaded, (s1, s2), 0)
        self.show_images(self.img_loaded, result, "Filtre Gaussian")
    def orb(self):
        if self.img_loaded is None: return
        orb = cv.ORB_create()
        keypoints = orb.detect(self.img_loaded, None)
        result = cv.drawKeypoints(self.img_loaded, keypoints, None, color=(0, 255, 0))
        self.show_images(self.img_loaded, result, "ORB Points")

    def derive(self):
        if self.img_loaded is None: return
        gray = cv.cvtColor(self.img_loaded, cv.COLOR_BGR2GRAY)
        deriv = calcImgDerivee(gray, cv.CV_64F, 1, 0, ksize=5)
        self.show_images(self.img_loaded, deriv, "Image dérivée")

if __name__ == "__main__":
    root = tk.Tk()
    app = ImageProcessingApp(root)
    root.mainloop()