import numpy as np
import matplotlib.pyplot as plt
import os

import qr

def load_image(filename):
    """
    Charge une image depuis un fichier en garantissant une ouverture correcte, 
    quel que soit l'endroit où le script est exécuté.

    Paramètres :
    - filename : Nom du fichier image à charger
    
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


def image_extract_rgb(pixel_matrix):
    """
    Extrait les canaux de couleur R, G, et B à partir d'une matrice de pixels d'une image.

    Paramètres :
    - pixel_matrix : Une matrice numpy de forme (hauteur, largeur, 3) représentant l'image en couleurs. 
      Chaque pixel contient trois valeurs correspondant aux composantes de couleur R, G, et B.

    Retourne :
    - R : Canal rouge.
    - G : Canal vert.
    - B : Canal bleu.
    """
    R = pixel_matrix[:,:,0]
    G = pixel_matrix[:,:,1]
    B = pixel_matrix[:,:,2]
    return R,G,B


def matrix_compression(A,k,svd_method="numpy"):
    """
    Effectue la compression d'une matrice en utilisant la décomposition en valeurs singulières (SVD).
    
    Paramètres :
    - A : Matrice à compresser.
    - k : Rang souhaité pour la compression.
    - svd_method (optionnel) : Méthode de SVD à utiliser (par défaut "numpy"). Les options disponibles sont :
        - "numpy" : Utilise l'implémentation optimisée de NumPy pour la décomposition SVD.
        - "custom" : Implémentation locale non optimisée.
        - "custom_optimized" : Implémentation locale optimisée.
    
    Retourne :
    - A_comp : Matrice compressée approximant A.
    """
    # Génération d'une valeur de k correcte
    k = min(k,min(A.shape[0],A.shape[1]))

    if svd_method == "numpy":
        U,S,Vt = np.linalg.svd(A,full_matrices=False)
    elif svd_method == "custom":
        U,S,V = qr.svd_qr(A)
        Vt = V.T
    elif svd_method == "custom_optimized":
        pass

    # Retrait de l'information ne correspondant pas au rang souhaité
    S_k = np.diag(S[:k])
    U_k = U[:,:k]
    Vt_k = Vt[:k,:] # Transposée de V

    S = np.diag(S)
    # Reconstruction de la matrice compressée
    A_comp = np.dot(U_k,np.dot(S_k,Vt_k))
    return A_comp


def image_compression(k,filename):
    """
    Effectue la compression d'une image en appliquant la SVD sur chaque canal de couleur.
    
    Paramètres :
    - k : Rang souhaité pour la compression.
    - filename : Nom du fichier image à compresser.
    
    Retourne :
    - A_comp : Image compressée sous forme de matrice numpy.
    """
    # Chargement de l'image et extraction des composantes RGB
    img = load_image(filename)
    R,G,B = image_extract_rgb(img)

    # Compression des composantes RGB
    R_comp = matrix_compression(R,k)
    G_comp = matrix_compression(G,k)
    B_comp = matrix_compression(B,k)

    # Reconstitution de l'image compressée obtenue sous forme matricielle (création des pixels RGB)
    A_comp = np.stack([R_comp,G_comp,B_comp],axis=-1)
    return A_comp


def display_compressed_images(save=False):
    """
    Affiche l'image de base ainsi que plusieurs versions compressées avec différents rangs k.
    
    Paramètres :
    - save (optionnel) : Sauvegarde le visuel global si True.
    """
    # Valeurs de rang souhaitées
    k_values = [1, 5, 10, 50, 100]

    # Chargement de l'image de base
    filename="p3_takeoff_base.png"
    base_image = load_image(filename)
    compressed_images = [image_compression(k, filename) for k in k_values]

    n = len(compressed_images) + 1  # Inclure l'image de base
    cols = 3  # Nombre d'images par ligne
    rows = (n + cols - 1) // cols  # Calcul du nombre de lignes nécessaires

    plt.figure(figsize=(cols * 5, rows * 5))

    # Afficher l'image de base
    plt.subplot(rows, cols, 1)
    plt.imshow(base_image)
    plt.title("Image de base")
    plt.axis('off')

    # Afficher les images compressées
    for i in range(len(compressed_images)):
        plt.subplot(rows, cols, i + 2)
        plt.imshow(compressed_images[i])
        plt.title(f"Compression k = {k_values[i]}")
        plt.axis('off')

    if save:
        plt.savefig('report/img/image_compression.png', format='png')

    plt.tight_layout()
    plt.show()


def plot_compression_efficiency(save=False):
    """
    Trace un graphique de l'erreur d'approximation en fonction du rang k de la compression.
    
    Paramètres :
    - filename (optionnel) : Nom du fichier image (par défaut "p3_takeoff_base.png").
    - save (optionnel) : Sauvegarde le graphique si True.
    """
    # Chargement de l'image originale
    filename="p3_takeoff_base.png"
    base_image = load_image(filename)

    # Génération des valeurs de k possibles
    k_values = [k for k in range(min(base_image.shape[0]+1,base_image.shape[1]+1))]

    # Calcul de l'erreur pour chaque compression
    errors = []
    for k in k_values:
        compressed_image = image_compression(k, filename)
        error = np.linalg.norm(base_image - compressed_image) / np.linalg.norm(base_image)
        errors.append(error)
    
    # Tracé du graphique
    plt.figure(figsize=(8, 5))
    plt.plot(k_values, errors, marker='o', linestyle='-')
    plt.xlabel("Rang k")
    plt.ylabel("Erreur d'approximation (erreur absolue))")
    plt.legend()
    plt.grid(True)

    if save:
        plt.savefig('report/img/error_compression.png', format='png')

    plt.show()
    

if __name__ == '__main__':
    display_compressed_images()
    plot_compression_efficiency()