import tkinter as tk
from tkinter import filedialog, messagebox
from PIL import Image, ImageTk
import cv2
import os

from restoration import denoise_image, inpaint_image

class ImageRestorationApp:
    def __init__(self, root):
        self.root = root
        self.root.title("🛠 Restauration d'image")
        self.root.geometry("900x600")
        self.img = None
        self.img_path = None
        # Frame pour les boutons
        self.frame = tk.Frame(root, bg="#2c3e50")
        self.frame.pack(side="left", fill="y")

        # Boutons
        tk.Button(self.frame, text="📂 Charger Image", command=self.load_image, width=20, height=2).pack(pady=10)
        tk.Button(self.frame, text="✨ Débruiter", command=self.apply_denoise, width=20, height=2).pack(pady=10)
        tk.Button(self.frame, text="🩹 Inpainting", command=self.apply_inpainting, width=20, height=2).pack(pady=10)
        tk.Button(self.frame, text="💾 Sauvegarder", command=self.save_image, width=20, height=2).pack(pady=10)

        # Zone d'affichage de l'image
        self.panel = tk.Label(root, bg="white")
        self.panel.pack(side="right", expand=True, fill="both")

    def load_image(self):
        self.img_path = filedialog.askopenfilename(filetypes=[("Images", "*.png;*.jpg;*.jpeg")])
        if not self.img_path:
            return
        self.img = cv2.imread(self.img_path)
        self.display_image(self.img)

    def display_image(self, img):
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        im = Image.fromarray(img_rgb)
        im = im.resize((600, 500))
        imgtk = ImageTk.PhotoImage(im)
        self.panel.config(image=imgtk)
        self.panel.image = imgtk

    def apply_denoise(self):
        if self.img is None:
            messagebox.showerror("Erreur", "Veuillez charger une image")
            return
        self.img = denoise_image(self.img)
        self.display_image(self.img)

    def apply_inpainting(self):
        if self.img is None:
            messagebox.showerror("Erreur", "Veuillez charger une image")
            return
        mask_path = filedialog.askopenfilename(title="Charger le masque", filetypes=[("Images", "*.png;*.jpg")])
        if not mask_path:
            return
        self.img = inpaint_image(self.img, mask_path)
        self.display_image(self.img)

    def save_image(self):
        if self.img is None:
            messagebox.showerror("Erreur", "Aucune image à sauvegarder")
            return
        save_path = filedialog.asksaveasfilename(defaultextension=".png",
                                                 filetypes=[("PNG", "*.png"), ("JPEG", "*.jpg")])
        if save_path:
            cv2.imwrite(save_path, self.img)
            messagebox.showinfo("Succès", "Image sauvegardée ✅")

if __name__ == "__main__":
    root = tk.Tk()
    app = ImageRestorationApp(root)
    root.mainloop()
