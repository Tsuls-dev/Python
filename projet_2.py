import customtkinter as ctk
from tkinter import filedialog, messagebox


from PIL import Image, ImageTk
import numpy as np
import cv2 as cv
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from tkinter import Menu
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
# ----------------- CONFIGURATION DU THEME -----------------
ctk.set_appearance_mode("dark")
ctk.set_default_color_theme("blue")


class ImageProcessingApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Application de Traitement d'image")
        try:
            self.root.iconbitmap("image-processing.png")  # Mets ici ton fichier .ico
        except Exception as e:
            print("Erreur icône :", e)
        # Centrer la fenêtre
        window_width = 1400
        window_height = 800
        screen_width = self.root.winfo_screenwidth()
        screen_height = self.root.winfo_screenheight()
        x = int((screen_width / 2) - (window_width / 2))
        y = int((screen_height / 2) - (window_height / 2))
        self.root.geometry(f"{window_width}x{window_height}+{x}+{y}")

        self.img_loaded = None
        self.original_image = None
        self.processed_image = None

        self.setup_menu()
        self.setup_layout()

    # ----------------- MENU -----------------
    def setup_menu(self):
        # ===================== MENU BAR =====================
        menu_bar = ctk.CTkFrame(self.root, fg_color="#222", height=30)
        menu_bar.pack(fill="x")

        self.add_menu_button(menu_bar, "Fichier", [
            ("Ouvrir", self.load_image),
            ("💾 Enregistrer", self.save_image),
            ("♻ Réinitialiser", self.reset_image),
            ("Quitter", self.root.quit)
        ])

        self.add_menu_button(menu_bar, "Transformations", [
            ("Euclidienne", self.euclidean_transform),
            ("Cisaillement", self.shear_transform),
            ("Recadrage dynamique", self.afficher_scale_crop),
            ("Exponentielle", self.expo_image),
            ("Logarithmique", self.transformation_logarithme),
            ("Gamma", self.afficher_scale_gamma)
        ])

        self.add_menu_button(menu_bar, "Géométrie", [
            ("Translation", self.affiche_panneau_translation),
            ("Rotation", self.affiche_panneau_rotation),
            ("Échelle", self.affiche_panneau_scale)
        ])

        self.add_menu_button(menu_bar, "Histogramme", [
            ("Niveau gris", self.hist_img),
            ("Correction Gamma", self.gamma_correction),
            ("Égalisation", self.comparer_hist),
            ("CLAHE", self.egalite_hist),
            ("Avec masque", self.hist_img_mask)
        ])

        self.add_menu_button(menu_bar, "Filtrage", [
            ("Gaussian", self.affiche_panneau_gaussian),
            ("Conversion", self.afficher_scale_conversion),
            ("Spatial", self.affiche_panneau_filtre_spatial),
            ("Laplacien", self.affiche_panneau_laplacien),
            ("Negatif", self.negatif_image)

        ])

        self.add_menu_button(menu_bar, "Points d'intérêt", [
            ("ORB", self.affiche_panneau_orb),
            ("Image Dérivée", self.affiche_panneau_image_derivee)
        ])

        self.add_menu_button(menu_bar, "Contours", [
            ("Contours Canny", self.affiche_panneau_canny),
            ("Segmentation (K-means)", self.affiche_panneau_kmeans),
            ("Contours Sobel", self.affiche_panneau_sobel)
        ])

        self.add_menu_button(menu_bar, "Segmentation", [
            ("Seuillage Binaire", self.affiche_panneau_seuil_binaire),
            ("Seuillage Adaptatif", self.affiche_panneau_seuil_adaptatif),
            ("Seuillage d’Otsu", self.otsu_threshold2)
        ])

        self.add_menu_button(menu_bar, "", [
            ("Seuillage Binaire", self.affiche_panneau_seuil_binaire),
            ("Seuillage Adaptatif", self.affiche_panneau_seuil_adaptatif),
            ("Seuillage d’Otsu", self.otsu_threshold2)
        ])

    def add_menu_button(self, parent, text, commands):
        """Crée un bouton de menu et un sous-menu flottant"""
        btn = ctk.CTkButton(
            parent, text=text,
            fg_color="#222", hover_color="#333333",
            text_color="white", width=100
        )
        btn.pack(side="left", padx=2)

        # Utiliser Toplevel pour le sous-menu
        submenu = tk.Toplevel(self.root)
        submenu.withdraw()  # Caché au départ
        submenu.overrideredirect(True)  # Pas de bordure
        submenu.configure(bg="#3a3a3a")

        for label, cmd in commands:
            b = ctk.CTkButton(
                submenu, text=label, fg_color="#3a3a3a", hover_color="#555555",
                text_color="white", anchor="w", command=lambda c=cmd: self.run_and_close(c, submenu)
            )
            b.pack(fill="x")

        # Afficher/masquer au clic
        def toggle_submenu():
            if submenu.winfo_viewable():
                submenu.withdraw()
            else:
                x = btn.winfo_rootx()
                y = btn.winfo_rooty() + btn.winfo_height()
                submenu.geometry(f"+{x}+{y}")
                submenu.deiconify()

        btn.configure(command=toggle_submenu)

        # Fermer si clic ailleurs
        self.root.bind("<Button-1>", lambda e: submenu.withdraw())

    def run_and_close(self, cmd, submenu):
        """Exécuter la commande et fermer le sous-menu"""
        submenu.withdraw()
        cmd()
    def setup_layout(self):
        # Panneau gauche
        self.left_panel = ctk.CTkFrame(self.root, width=300, fg_color="#000")
        self.left_panel.pack(side="left", fill="y")

        self.btn_load = ctk.CTkButton(self.left_panel, text="📂 Charger une image", command=self.load_image)
        self.btn_load.pack(pady=10, padx=10, fill="x")
        self.btn_load2 = ctk.CTkButton(self.left_panel, text="Generer", command=self.load_image,fg_color="#dc143c")

        self.btn_reset = ctk.CTkButton(self.left_panel, text="♻ Réinitialiser", command=self.reset_image)
        self.btn_reset.pack(pady=10, padx=10, fill="x")

        self.btn_save = ctk.CTkButton(self.left_panel, text="💾 Enregistrer", command=self.save_image)
        self.btn_save.pack(pady=10, padx=10, fill="x")
        self.entryY = ctk.CTkEntry(self.left_panel, width=10)
        self.entryX = ctk.CTkEntry(self.left_panel, width=10)
        self.entryAngle = ctk.CTkEntry(self.left_panel, width=10)
        # Panneau droit
        self.right_panel = ctk.CTkFrame(self.root, fg_color="#2b2b2b")
        self.right_panel.pack(side="right", expand=True, fill="both")

        self.canvas = ctk.CTkCanvas(self.right_panel, bg="#2b2b2b", highlightthickness=0)
        self.canvas.pack(expand=True, fill="both", padx=20, pady=20)

    # ----------------- CHARGER IMAGE -----------------
    def load_image(self):
        path = filedialog.askopenfilename(filetypes=[("Images", "*.jpg;*.png;*.jpeg;*.bmp")])
        if path:
            self.img_loaded = cv.imread(path)
            if self.img_loaded is None:
                messagebox.showerror("Erreur", "Impossible de charger l'image.")
                return
            self.original_image = self.img_loaded.copy()
            self.display_image(self.img_loaded)


    def display_image(self, img1, img2=None, title="Résultat"):
            # Nettoyer le panneau de droite
            for widget in self.right_panel.winfo_children():
                widget.destroy()

            # Créer la figure
            fig, axes = plt.subplots(1, 2 if img2 is not None else 1, figsize=(8, 4))
            fig.patch.set_facecolor("#2b2b2b")  # Couleur de fond
            fig.suptitle(title, color="white")

            if img2 is not None:
                # Image originale
                axes[0].imshow(cv.cvtColor(img1, cv.COLOR_BGR2RGB))
                axes[0].set_title("Image originale", color="white")
                axes[0].axis('off')

                # Image transformée
                img2_uint8 = cv.convertScaleAbs(img2)
                axes[1].imshow(cv.cvtColor(img2_uint8, cv.COLOR_BGR2RGB))
                axes[1].set_title("Image transformée", color="white")
                axes[1].axis('off')
            else:
                axes.imshow(cv.cvtColor(img1, cv.COLOR_BGR2RGB))
                axes.set_title("Image", color="white")
                axes.axis('off')

            # Retirer les marges
            plt.tight_layout()

            # Afficher dans Tkinter
            canvas = FigureCanvasTkAgg(fig, master=self.right_panel)
            canvas.draw()
            canvas.get_tk_widget().pack(expand=True, fill="both", padx=20, pady=20)

    # ----------------- RESET & SAVE -----------------
    def reset_image(self):
        if self.original_image is not None:
            self.display_image(self.original_image)
        else:
            messagebox.showwarning("Avertissement", "Aucune image chargée.")

    def save_image(self):
        # Vérifier qu'une image traitée existe
        if hasattr(self, "processed_image") and self.processed_image is not None:
            file_path = filedialog.asksaveasfilename(
                defaultextension=".png",
                filetypes=[("PNG files", "*.png"), ("JPEG files", "*.jpg"), ("All files", "*.*")]
            )

            if file_path:
                # Conversion RGB -> BGR pour OpenCV
                image_bgr = cv.cvtColor(self.processed_image, cv.COLOR_RGB2BGR)
                success = cv.imwrite(file_path, image_bgr)

                if success:
                    messagebox.showinfo("Succès", f"Image enregistrée :\n{file_path}")
                else:
                    messagebox.showerror("Erreur", "Impossible d'enregistrer l'image.")
        else:
            messagebox.showwarning("Avertissement", "Aucune image à enregistrer.")

    # ----------------- NOUVELLES FONCTIONS -----------------
    def euclidean_transform(self):
        if self.img_loaded is None: return
        rows, cols = self.img_loaded.shape[:2]
        M = cv.getRotationMatrix2D((cols/2, rows/2), 30, 1.2)  # rotation 30°, scale 1.2
        transformed = cv.warpAffine(self.img_loaded, M, (cols, rows))
        self.display_image(transformed)

    def shear_transform(self):
        if self.img_loaded is None: return
        rows, cols = self.img_loaded.shape[:2]
        M = np.float32([[1, 0.3, 0],
                        [0.3, 1, 0]])
        sheared = cv.warpAffine(self.img_loaded, M, (cols + int(0.3 * rows), rows + int(0.3 * cols)))
        self.display_image(sheared)

    def afficher_scale_crop(self):
        if self.img_loaded is None:
            messagebox.showwarning("Avertissement", "Veuillez charger une image d'abord.")
            return

        # Crée une variable pour stocker le pourcentage de crop
        self.crop_var = tk.DoubleVar(value=50)

        # Crée un label d'information
        crop_label = ctk.CTkLabel(self.left_panel, text="Recadrage (%)", font=("Arial", 12))
        crop_label.pack(pady=(10, 0))

        # Crée le scale sur le left_panel
        self.crop_scale = ttk.Scale(
            self.left_panel,
            from_=0,
            to=90,
            orient="horizontal",
            variable=self.crop_var,
            command=self.dynamic_crop_scale_update
        )
        self.crop_scale.pack(pady=5, fill="x", padx=10)

        # Ajoute un label pour afficher la valeur actuelle
        self.crop_percent_label = ctk.CTkLabel(self.left_panel, text="50 %", font=("Arial", 11))
        self.crop_percent_label.pack(pady=5)

        # Affichage initial
        self.dynamic_crop_scale_update()

    def dynamic_crop_scale_update(self, *args):
        if self.img_loaded is None:
            return

        percent = self.crop_var.get()
        self.crop_percent_label.configure(text=f"{int(percent)} %")

        h, w = self.img_loaded.shape[:2]
        crop_ratio = percent / 100
        dh = int(h * crop_ratio / 2)
        dw = int(w * crop_ratio / 2)

        cropped = self.img_loaded[dh:h - dh, dw:w - dw]
        self.show_images(self.img_loaded, cropped, "Crop dynamique")

    def show_histogram(self):
        if self.img_loaded is None: return
        gray = cv.cvtColor(self.img_loaded, cv.COLOR_BGR2GRAY)
        hist = cv.calcHist([gray], [0], None, [256], [0, 256])

        fig, ax = plt.subplots()
        ax.plot(hist, color='gray')
        ax.set_title("Histogramme")
        ax.set_xlim([0, 256])

        for widget in self.right_panel.winfo_children():
            widget.destroy()

        canvas_hist = FigureCanvasTkAgg(fig, master=self.right_panel)
        canvas_hist.draw()
        canvas_hist.get_tk_widget().pack(expand=True, fill="both")

    def gamma_correction(self):
        if self.img_loaded is None: return
        gamma = 1.5  # plus clair
        inv_gamma = 1.0 / gamma
        table = np.array([(i / 255.0) ** inv_gamma * 255 for i in np.arange(256)]).astype("uint8")
        gamma_img = cv.LUT(self.img_loaded, table)
        self.display_image(gamma_img)

    def show_images(self, img1, img2=None, title="Résultat"):
        for widget in self.right_panel.winfo_children():
            widget.destroy()

        fig, axes = plt.subplots(1, 2 if img2 is not None else 1, figsize=(8, 4))
        fig.suptitle(title)

        if img2 is not None:
            self.processed_image = img2.copy()
            axes[0].imshow(cv.cvtColor(img1, cv.COLOR_BGR2RGB))
            axes[0].set_title("Image originale")
            axes[0].axis('off')
            img2_uint8 = cv.convertScaleAbs(img2)  # Convertit en uint8
            axes[1].imshow(cv.cvtColor(img2_uint8, cv.COLOR_BGR2RGB))
            axes[1].set_title("Image transformée")
            axes[1].axis('off')
        else:
            self.processed_image = img1.copy()
            axes.imshow(cv.cvtColor(img1, cv.COLOR_BGR2RGB))
            axes.set_title("Image")
            axes.axis('off')

        canvas = FigureCanvasTkAgg(fig, master=self.right_panel)
        canvas.draw()
        canvas.get_tk_widget().pack(expand=True, fill="both", padx=20, pady=20)

    def clear_left_panel_except(self, exceptions=None):
        if exceptions is None:
            exceptions = []
        for widget in self.left_panel.winfo_children():
            if widget not in exceptions:
                widget.destroy()

    def affiche_panneau_rotation(self):
        # Nettoyer le panneau gauche sauf le bouton charger
        for widget in self.left_panel.winfo_children():
            if widget != self.btn_load:
                widget.destroy()
                # Variable pour stocker l'angle de rotation
        self.rotation_var = tk.DoubleVar(value=0)

                # Label dynamique affichant la valeur actuelle
        self.rotation_label = ctk.CTkLabel(self.left_panel, text="Angle : 0°", font=("Arial", 12))
        self.rotation_label.pack(pady=(10, 5))

                # Slider pour choisir l'angle entre -180° et 180°
        rotation_slider = ctk.CTkSlider(
            self.left_panel,
            from_=-180,
            to=180,
            number_of_steps=360,
            variable=self.rotation_var,
            command=self.update_rotation_image  # Méthode qui applique et affiche la rotation
                )
        rotation_slider.pack(padx=10, pady=(0, 10), fill="x")

    def affiche_panneau_translation(self):
            # Nettoyer le panneau gauche sauf le bouton charger
            for widget in self.left_panel.winfo_children():
                if widget != self.btn_load:
                    widget.destroy()

            # Recréer les champs de saisie
            ctk.CTkLabel(self.left_panel, text="Tx").pack()
            self.entryX = ctk.CTkEntry(self.left_panel)
            self.entryX.pack(pady=2, padx=10, fill='x')

            ctk.CTkLabel(self.left_panel, text="Ty").pack()
            self.entryY = ctk.CTkEntry(self.left_panel)
            self.entryY.pack(pady=2, padx=10, fill='x')

            # Bouton appliquer
            self.btn_load2 = ctk.CTkButton(
                self.left_panel, text="Appliquer", command=self.apply_translation,fg_color="#dc143c"
            )
            self.btn_load2.pack(pady=10, padx=10, fill="x")

    def apply_translation(self):
        if self.img_loaded is None: return
        try:
            tx = int(self.entryX.get().strip())
            ty = int(self.entryY.get().strip())
        except ValueError:
            messagebox.showerror("Erreur", "Veuillez entrer des nombres valides.")
            return
        rows, cols = self.img_loaded.shape[:2]
        M = np.float32([[1, 0, tx], [0, 1, ty]])
        translated = cv.warpAffine(self.img_loaded, M, (cols, rows))
        self.show_images(self.img_loaded, translated, "Translation")

    def update_rotation_image(self, event=None):
            if self.img_loaded is None:
                return

            angle = self.rotation_var.get()
            self.rotation_label.configure(text=f"Angle : {int(angle)}°")

            # Effectue la rotation de l'image (exemple avec OpenCV)
            (h, w) = self.img_loaded.shape[:2]
            center = (w // 2, h // 2)
            M = cv.getRotationMatrix2D(center, angle, 1.0)
            rotated = cv.warpAffine(self.img_loaded, M, (w, h))

            self.show_images(self.img_loaded, rotated, "Rotation")

    def affiche_panneau_scale(self):
        # Nettoyer le panneau gauche sauf le bouton charger
        for widget in self.left_panel.winfo_children():
            if widget != self.btn_load:
                widget.destroy()
        ctk.CTkLabel(self.left_panel, text="Facteur d’échelle (entier)").pack()
        self.entryX = ctk.CTkEntry(self.left_panel)
        self.entryX.pack(pady=2, padx=10, fill='x')

        self.btn_load2 = ctk.CTkButton(
            self.left_panel, text="Appliquer", command=self.apply_scale,fg_color="#dc143c"
        )
        self.btn_load2.pack(pady=10, padx=10, fill="x")

    def apply_scale(self):
        if self.img_loaded is None: return
        try:
            scale_factor = int(self.entryX.get().strip())
        except ValueError:
            messagebox.showerror("Erreur", "Veuillez entrer un entier valide.")
            return
        scaled = scale_img(self.img_loaded, scale_factor)
        self.show_images(self.img_loaded, scaled, f"Échelle x{scale_factor}")

    def seuil_binaire(self):
        if self.img_loaded is None: return
        gray = cv.cvtColor(self.img_loaded, cv.COLOR_BGR2GRAY)
        _, thresh = cv.threshold(gray, 127, 255, cv.THRESH_BINARY)
        self.show_images(self.img_loaded, thresh, "Seuillage Binaire")

    def affiche_panneau_seuil_binaire(self):
        for widget in self.left_panel.winfo_children():
            if widget != self.btn_load:
                widget.destroy()

        ctk.CTkLabel(self.left_panel, text="Seuil (0-255)").pack()
        self.entrySeuil = ctk.CTkEntry(self.left_panel)
        self.entrySeuil.insert(0, "127")
        self.entrySeuil.pack(pady=1, padx=10, fill='x')

        self.btn_load2 = ctk.CTkButton(
            self.left_panel, text="Générer", command=self.seuil_binaire2,fg_color="#dc143c"
        )
        self.btn_load2.pack(pady=50, padx=10, fill="x")

    def seuil_binaire2(self):
        if self.img_loaded is None: return
        try:
            seuil = int(self.entrySeuil.get())
        except:
            messagebox.showerror("Erreur", "Le seuil doit être un entier.")
            return

        gray = cv.cvtColor(self.img_loaded, cv.COLOR_BGR2GRAY)
        _, thresh = cv.threshold(gray, seuil, 255, cv.THRESH_BINARY)
        self.show_images(self.img_loaded, thresh, "Seuillage binaire")

    def seuil_adaptatif(self):
        if self.img_loaded is None: return
        gray = cv.cvtColor(self.img_loaded, cv.COLOR_BGR2GRAY)
        adapt = cv.adaptiveThreshold(gray, 255, cv.ADAPTIVE_THRESH_GAUSSIAN_C,
                                     cv.THRESH_BINARY, 11, 2)
        self.show_images(self.img_loaded, adapt, "Seuillage Adaptatif")

    def affiche_panneau_filtre_spatial(self):
        for widget in self.left_panel.winfo_children():
            if widget != self.btn_load:
                widget.destroy()

        ctk.CTkLabel(self.left_panel, text="Taille noyau (ex: 3)").pack()
        self.entryKernel = ctk.CTkEntry(self.left_panel)
        self.entryKernel.insert(0, "3")
        self.entryKernel.pack(pady=1, padx=10, fill='x')

        self.btn_load2 = ctk.CTkButton(
            self.left_panel, text="Générer", command=self.filtre_spatial2,fg_color="#dc143c"
        )
        self.btn_load2.pack(pady=50, padx=10, fill="x")

    def affiche_panneau_laplacien(self):
        for widget in self.left_panel.winfo_children():
            if widget != self.btn_load:
                widget.destroy()

        ctk.CTkLabel(self.left_panel, text="Taille noyau (ex: 3)").pack()
        self.entryKernelLap = ctk.CTkEntry(self.left_panel)
        self.entryKernelLap.insert(0, "3")
        self.entryKernelLap.pack(pady=1, padx=10, fill='x')

        self.btn_load2 = ctk.CTkButton(
            self.left_panel, text="Générer", command=self.filtre_laplacien2,fg_color="#dc143c"
        )
        self.btn_load2.pack(pady=50, padx=10, fill="x")

    def filtre_laplacien2(self):
        if self.img_loaded is None: return
        try:
            k = int(self.entryKernelLap.get())
        except:
            messagebox.showerror("Erreur", "La taille du noyau doit être un entier.")
            return
        gray = cv.cvtColor(self.img_loaded, cv.COLOR_BGR2GRAY)
        laplacian = cv.Laplacian(gray, cv.CV_64F, ksize=k)
        self.show_images(self.img_loaded, laplacian, "Filtre Laplacien")
    def affiche_panneau_seuil_adaptatif(self):
        for widget in self.left_panel.winfo_children():
            if widget != self.btn_load:
                widget.destroy()


        ctk.CTkLabel(self.left_panel, text="Block size (impair)").pack()
        self.entryBlockSize = ctk.CTkEntry(self.left_panel)
        self.entryBlockSize.insert(0, "11")
        self.entryBlockSize.pack(pady=1, padx=10, fill='x')

        ctk.CTkLabel(self.left_panel, text="C (constante)").pack()
        self.entryC = ctk.CTkEntry(self.left_panel)
        self.entryC.insert(0, "2")
        self.entryC.pack(pady=1, padx=10, fill='x')

        self.btn_load2 = ctk.CTkButton(
            self.left_panel, text="Générer", command=self.seuil_adaptatif2,fg_color="#dc143c"
        )
        self.btn_load2.pack(pady=50, padx=10, fill="x")

    def seuil_adaptatif2(self):
        if self.img_loaded is None: return
        try:
            block_size = int(self.entryBlockSize.get())
            C = int(self.entryC.get())
        except:
            messagebox.showerror("Erreur", "BlockSize et C doivent être des entiers.")
            return
        gray = cv.cvtColor(self.img_loaded, cv.COLOR_BGR2GRAY)
        adapt = cv.adaptiveThreshold(
            gray, 255, cv.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv.THRESH_BINARY, block_size, C
        )
        self.show_images(self.img_loaded, adapt, "Seuillage adaptatif")

    def filtre_spatial2(self):
        if self.img_loaded is None: return
        try:
            k = int(self.entryKernel.get())
        except:
            messagebox.showerror("Erreur", "La taille du noyau doit être un entier.")
            return
        gray = cv.cvtColor(self.img_loaded, cv.COLOR_BGR2GRAY)
        noyau_bas = np.ones((k, k), np.float64) / (k * k)
        row, col = recupereProprietesImgGris(gray)
        img_result = np.zeros((row, col, 1), gray.dtype)
        result = Filtre(gray, noyau_bas, img_result)
        self.show_images(self.img_loaded, result, "Filtre Spatial")

    def afficher_scale_gamma(self):
        # --- Variable liée au slider ---
        self.gamma_var = tk.DoubleVar(value=1.0)

        # --- Cadre pour tout le bloc ---
        frame_gamma = ctk.CTkFrame(self.left_panel, corner_radius=10)
        frame_gamma.pack(pady=10, padx=10, fill="x")

        # --- Titre de la section ---
        label_title = ctk.CTkLabel(frame_gamma, text="Gamma", font=("Arial", 14, "bold"))
        label_title.pack(pady=(5, 2))

        # --- Valeur dynamique affichée ---
        self.gamma_value_label = ctk.CTkLabel(frame_gamma, text="Gamma : 1.0", font=("Arial", 12))
        self.gamma_value_label.pack()

        # --- Curseur CTkSlider ---
        gamma_slider = ctk.CTkSlider(
            frame_gamma,
            from_=0.1,
            to=5.0,
            number_of_steps=50,
            variable=self.gamma_var,
            command=self.update_gamma_image,
        )
        gamma_slider.pack(padx=10, pady=(5, 10), fill="x")

    def update_gamma_image(self, event=None):
        if self.img_loaded is None: return

        gamma = self.gamma_var.get()
        self.gamma_value_label.configure(text=f"Gamma : {gamma:.2f}")

        invGamma = 1.0 / gamma
        table = np.array([(i / 255.0) ** invGamma * 255 for i in range(256)]).astype("uint8")
        corrected = cv.LUT(self.img_loaded, table)

        self.show_images(self.img_loaded, corrected, "Correction Gamma")

    def otsu_threshold2(self):
        if self.img_loaded is None: return
        gray = cv.cvtColor(self.img_loaded, cv.COLOR_BGR2GRAY)
        _, otsu = cv.threshold(gray, 0, 255, cv.THRESH_BINARY + cv.THRESH_OTSU)
        self.show_images(self.img_loaded, otsu, "Seuillage d'Otsu")

    def sobel_edges(self):
            if self.img_loaded is None:
                return
            try:
                ksize = int(self.entryKsizeSobel.get())
                if ksize % 2 == 0 or ksize > 31:
                    messagebox.showerror("Erreur", "La taille du noyau doit être impaire et ≤ 31.")
                    return
            except:
                messagebox.showerror("Erreur", "La taille du noyau doit être un entier.")
                return

            gray = cv.cvtColor(self.img_loaded, cv.COLOR_BGR2GRAY)
            sobelx = cv.Sobel(gray, cv.CV_64F, 1, 0, ksize=ksize)
            sobely = cv.Sobel(gray, cv.CV_64F, 0, 1, ksize=ksize)

            sobel_combined = cv.magnitude(sobelx, sobely)
            sobel_combined = cv.convertScaleAbs(sobel_combined)  # ✅ Conversion en uint8
            self.show_images(self.img_loaded, sobel_combined, "Contours Edges")

    def affiche_panneau_sobel(self):
        for widget in self.left_panel.winfo_children():
            if widget != self.btn_load:
                widget.destroy()

        ctk.CTkLabel(self.left_panel, text="Taille noyau (ksize)").pack()
        self.entryKsizeSobel = ctk.CTkEntry(self.left_panel)
        self.entryKsizeSobel.insert(0, "5")
        self.entryKsizeSobel.pack(pady=1, padx=10, fill='x')

        self.btn_load2 = ctk.CTkButton(
            self.left_panel, text="Générer", command=self.sobel_edges2,fg_color="#dc143c"
        )
        self.btn_load2.pack(pady=50, padx=10, fill="x")

    def sobel_edges2(self):
        if self.img_loaded is None: return
        try:
            ksize = int(self.entryKsizeSobel.get())
        except:
            messagebox.showerror("Erreur", "La taille du noyau doit être un entier.")
            return

        gray = cv.cvtColor(self.img_loaded, cv.COLOR_BGR2GRAY)
        sobelx = cv.Sobel(gray, cv.CV_64F, 1, 0, ksize=ksize)
        sobely = cv.Sobel(gray, cv.CV_64F, 0, 1, ksize=ksize)
        sobel_combined = cv.magnitude(sobelx, sobely)
        self.show_images(self.img_loaded, sobel_combined, "Contours Edges")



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
        mask[10:50, 10:50] = 255
        hist_img = histo_img_with_mask(self.img_loaded, 2, mask)
        # self.show_images(self.img_loaded, hist_img, "Histogramme avec masque")
        # Créer la figure matplotlib
        fig, ax = plt.subplots(figsize=(5, 3))
        ax.plot(hist_img, color='black')
        ax.set_title("Histogramme avec masque")
        ax.set_xlabel("Intensité")
        ax.set_ylabel("Fréquence")
        ax.set_xlim([0, 256])
        ax.grid(True)

        # Intégrer la figure dans Tkinter via FigureCanvasTkAgg
        canvas = FigureCanvasTkAgg(fig, master=self.right_panel)
        canvas.draw()
        canvas.get_tk_widget().pack(expand=True, fill="both", padx=10, pady=10)

        # Important : fermer la figure matplotlib pour libérer la mémoire
        plt.close(fig)

    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg

    def hist_img(self):
        if self.img_loaded is None:
            messagebox.showwarning("Avertissement", "Veuillez d'abord charger une image.")
            return

        # Nettoyer le panneau droit avant affichage
        for widget in self.right_panel.winfo_children():
            widget.destroy()

        gray = cv.cvtColor(self.img_loaded, cv.COLOR_BGR2GRAY)
        hist = cv.calcHist([gray], [0], None, [256], [0, 256])

        # Créer la figure matplotlib
        fig, ax = plt.subplots(figsize=(5, 3))
        ax.plot(hist, color='black')
        ax.set_title("Histogramme de l'image")
        ax.set_xlabel("Intensité")
        ax.set_ylabel("Fréquence")
        ax.set_xlim([0, 256])
        ax.grid(True)

        # Intégrer la figure dans Tkinter via FigureCanvasTkAgg
        canvas = FigureCanvasTkAgg(fig, master=self.right_panel)
        canvas.draw()
        canvas.get_tk_widget().pack(expand=True, fill="both", padx=10, pady=10)

        # Important : fermer la figure matplotlib pour libérer la mémoire
        plt.close(fig)

    def comparer_hist(self):
        if self.img_loaded is None: return
        gray = cv.cvtColor(self.img_loaded, cv.COLOR_BGR2GRAY)
        result = egal_histo(gray)
        self.show_images(self.img_loaded, result, "Histogramme égalisé")
        fig, ax = plt.subplots(figsize=(5, 3))
        ax.plot(result, color='black')
        ax.set_title("Histogramme égalisé")
        ax.set_xlabel("Intensité")
        ax.set_ylabel("Fréquence")
        ax.set_xlim([0, 256])
        ax.grid(True)

        # Intégrer la figure dans Tkinter via FigureCanvasTkAgg
        canvas = FigureCanvasTkAgg(fig, master=self.right_panel)
        canvas.draw()
        canvas.get_tk_widget().pack(expand=True, fill="both", padx=10, pady=10)

        # Important : fermer la figure matplotlib pour libérer la mémoire
        plt.close(fig)

    def egalite_hist(self):
        if self.img_loaded is None: return
        gray = cv.cvtColor(self.img_loaded, cv.COLOR_BGR2GRAY)
        result = egal_histo_clahe(gray)
        self.show_images(self.img_loaded, result, "CLAHE")
        fig, ax = plt.subplots(figsize=(5, 3))
        ax.plot(result, color='black')
        ax.set_title("Histogramme du CLACHE")
        ax.set_xlabel("Intensité")
        ax.set_ylabel("Fréquence")
        ax.set_xlim([0, 256])
        ax.grid(True)

        # Intégrer la figure dans Tkinter via FigureCanvasTkAgg
        canvas = FigureCanvasTkAgg(fig, master=self.right_panel)
        canvas.draw()
        canvas.get_tk_widget().pack(expand=True, fill="both", padx=10, pady=10)

        # Important : fermer la figure matplotlib pour libérer la mémoire
        plt.close(fig)

    import cv2 as cv
    import numpy as np

    def afficher_scale_conversion(self):
        if self.img_loaded is None:
            return

        # Variable pour le scale
        self.gain_var = tk.DoubleVar(value=1.0)

        # Label pour afficher la valeur
        self.gain_label = ctk.CTkLabel(self.left_panel, text="Gain : 1.0")
        self.gain_label.pack(pady=5)

        # Scale (curseur)
        scale_gain = ttk.Scale(
            self.left_panel,
            from_=0.1, to=5.0,
            variable=self.gain_var,
            orient='horizontal',
            command=self.update_conversion_image
        )
        scale_gain.pack(pady=5, padx=10, fill='x')

        # Affichage initial
        self.update_conversion_image(None)

    def update_conversion_image(self, event):
        gain = self.gain_var.get()
        self.gain_label.configure(text=f"Gain : {gain:.2f}")

        gray = cv.cvtColor(self.img_loaded, cv.COLOR_BGR2GRAY).astype(np.float32)
        # Appliquer gain
        img_mod = gray * gain

        # Convertir avec normalisation
        converted = convertType(img_mod)

        self.show_images(self.img_loaded, converted, "Conversion Float vers Uint8 avec Gain")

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

    def affiche_panneau_gaussian(self):
        for widget in self.left_panel.winfo_children():
            if widget != self.btn_load:
                widget.destroy()
        ctk.CTkLabel(self.left_panel, text="Kernel Size (impair)").pack()
        self.entryX = ctk.CTkEntry(self.left_panel)
        self.entryX.pack(pady=2, padx=10, fill='x')
        ctk.CTkLabel(self.left_panel, text="Kernel Size 2 (impair)").pack()
        self.entryY = ctk.CTkEntry(self.left_panel)
        self.entryY.pack(pady=2, padx=10, fill='x')

        # Bouton appliquer
        self.btn_load2 = ctk.CTkButton(
            self.left_panel, text="Appliquer", command=self.apply_gaussian,fg_color="#dc143c"
        )
        self.btn_load2.pack(pady=10, padx=10, fill="x")

    def apply_gaussian(self):
        if self.img_loaded is None: return
        try:
            ksize1 = int(self.entryX.get().strip())
            ksize2 = int(self.entryY.get().strip())
            # Vérifier si impair
            if ksize1 % 2 == 0 or ksize2 % 2 == 0:
                raise ValueError("Les tailles doivent être impaires")
        except ValueError as e:
            messagebox.showerror("Erreur", f"Entrée invalide: {e}")
            return
        result = cv.GaussianBlur(self.img_loaded, (ksize1, ksize2), 0)
        self.show_images(self.img_loaded, result, "Filtre Gaussian")

    def orb(self):
        if self.img_loaded is None: return
        orb = cv.ORB_create()
        keypoints = orb.detect(self.img_loaded, None)
        result = cv.drawKeypoints(self.img_loaded, keypoints, None, color=(0, 255, 0))
        self.show_images(self.img_loaded, result, "ORB Points")

    def affiche_panneau_orb(self):
        for widget in self.left_panel.winfo_children():
            if widget != self.btn_load:
                widget.destroy()

        ctk.CTkLabel(self.left_panel, text="Nombre de points ORB").pack()
        self.entryORB = ctk.CTkEntry(self.left_panel)
        self.entryORB.insert(0, "500")
        self.entryORB.pack(pady=1, padx=10, fill='x')

        self.btn_load2 = ctk.CTkButton(
            self.left_panel, text="Générer", command=self.orb2,fg_color="#dc143c"
        )
        self.btn_load2.pack(pady=50, padx=10, fill="x")

    def orb2(self):
        if self.img_loaded is None: return
        try:
            n_points = int(self.entryORB.get())
        except:
            messagebox.showerror("Erreur", "Le nombre de points doit être un entier.")
            return

        orb = cv.ORB_create(nfeatures=n_points)
        keypoints = orb.detect(self.img_loaded, None)
        result = cv.drawKeypoints(self.img_loaded, keypoints, None, color=(0, 255, 0))
        self.show_images(self.img_loaded, result, "ORB")

    def derive(self):
        if self.img_loaded is None: return
        gray = cv.cvtColor(self.img_loaded, cv.COLOR_BGR2GRAY)
        deriv = calcImgDerivee(gray, cv.CV_64F, 1, 0, ksize=5)
        self.show_imagess(self.img_loaded, deriv, "Image dérivée")

    def affiche_panneau_image_derivee(self):
        for widget in self.left_panel.winfo_children():
            if widget != self.btn_load:
                widget.destroy()

        ctk.CTkLabel(self.left_panel, text="Taille noyau (ksize)").pack()
        self.entryKsizeDerivee = ctk.CTkEntry(self.left_panel)
        self.entryKsizeDerivee.insert(0, "5")
        self.entryKsizeDerivee.pack(pady=1, padx=10, fill='x')

        self.btn_load2 = ctk.CTkButton(
            self.left_panel, text="Générer", command=self.derive2,fg_color="#dc143c"
        )
        self.btn_load2.pack(pady=50, padx=10, fill="x")

    def derive2(self):
        import tkinter.messagebox as messagebox
        try:
            ksize = int(self.entryKsizeDerivee.get())  # Récupère la valeur entrée
        except ValueError:
                messagebox.showerror("Erreur", "Veuillez entrer un entier valide pour la taille du noyau.")
                return

            # Vérification des contraintes sur ksize
        if ksize < 1 or ksize > 31:
                messagebox.showerror("Erreur", "La taille du noyau doit être comprise entre 1 et 31.")
                return

        if ksize % 2 == 0:
                messagebox.showerror("Erreur", "La taille du noyau doit être un nombre impair.")
                return

            # Traitement
        try:
            gray = cv.cvtColor(self.img_loaded, cv.COLOR_BGR2GRAY)
            deriv = cv.Sobel(gray, cv.CV_64F, 1, 0, ksize=ksize)
            self.show_images(self.img_loaded, deriv, "Image dérivée")
        except ValueError:
            messagebox.showerror("Erreur")
            return

    def affiche_panneau_kmeans(self):
        for widget in self.left_panel.winfo_children():
            if widget != self.btn_load:
                widget.destroy()

        ctk.CTkLabel(self.left_panel, text="Nombre de clusters (k)").pack()
        self.entryK = ctk.CTkEntry(self.left_panel)
        self.entryK.insert(0, "4")  # valeur par défaut
        self.entryK.pack(pady=1, padx=10, fill='x')

        self.btn_load2 = ctk.CTkButton(
            self.left_panel, text="Générer", command=self.segmentation_kmeans2,fg_color="#dc143c"
        )
        self.btn_load2.pack(pady=50, padx=10, fill="x")

    def segmentation_kmeans2(self):
        if self.img_loaded is None: return
        try:
            k = int(self.entryK.get())
        except:
            messagebox.showerror("Erreur", "k doit être un entier.")
            return
        result = segment_kmeans(self.img_loaded, k)
        self.show_images(self.img_loaded, result, "Kmeans")

    def affiche_panneau_canny(self):
        for widget in self.left_panel.winfo_children():
            if widget != self.btn_load:
                widget.destroy()

        ctk.CTkLabel(self.left_panel, text="Seuil bas").pack()
        self.entryCannyLow = ctk.CTkEntry(self.left_panel)
        self.entryCannyLow.insert(0, "100")
        self.entryCannyLow.pack(pady=1, padx=10, fill='x')

        ctk.CTkLabel(self.left_panel, text="Seuil haut").pack()
        self.entryCannyHigh = ctk.CTkEntry(self.left_panel)
        self.entryCannyHigh.insert(0, "200")
        self.entryCannyHigh.pack(pady=1, padx=10, fill='x')

        self.btn_load2 = ctk.CTkButton(
            self.left_panel, text="Générer", command=self.canny_edges2,fg_color="#dc143c"
        )
        self.btn_load2.pack(pady=50, padx=10, fill="x")

    def canny_edges2(self):
        if self.img_loaded is None: return
        try:
            low = int(self.entryCannyLow.get())
            high = int(self.entryCannyHigh.get())
        except:
            messagebox.showerror("Erreur", "Les seuils doivent être des entiers.")
            return
        gray = cv.cvtColor(self.img_loaded, cv.COLOR_BGR2GRAY)
        edges = cv.Canny(gray, low, high)
        self.show_images(self.img_loaded, edges, "Canny edges")


if __name__ == "__main__":
    root = ctk.CTk()
    app = ImageProcessingApp(root)
    root.mainloop()
