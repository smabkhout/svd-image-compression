import numpy as np
import matplotlib.pyplot as plt
import os


def load_image(filename="p3_takeoff_base.png"):
    """
    Charge une image depuis un fichier en garantissant une ouverture correcte, 
    quel que soit l'endroit où le script est exécuté.

    Paramètres :
    - filename (optionnel) : Nom du fichier image à charger. Par défaut, "p3_takeoff_base.png".
    
    Retourne :
    - img_full : L'image chargée sous forme de tableau numpy si le fichier existe, sinon None.
    """
    script_dir = os.path.dirname(os.path.abspath(__file__))
    img_path = os.path.join(script_dir, filename)

    if os.path.exists(img_path):
        img_full = plt.imread(img_path)
        return img_full
    else:
        return None


