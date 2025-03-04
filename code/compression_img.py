import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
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
    img_path = os.path.join(script_dir, 'assets' , filename)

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
        - "numpy" : Utilise `numpy.linalg.svd` (par défaut).
        - "custom" : Utilise une factorisation QR complète personnalisée.
        - "custom_optimized" : Utilise une factorisation QR optimisée pour les matrices bidiagonales supérieures.
    
    Retourne :
    - A_comp : Matrice compressée approximant A.
    """
    # Génération d'une valeur de k correcte
    k = min(k,min(A.shape[0],A.shape[1]))

    if svd_method == "numpy":
        U,S,Vt = np.linalg.svd(A,full_matrices=False)
    elif svd_method == "custom":
        U,S,Vt = qr.svd(A,qr_method="custom")
        S = np.diag(S)
    elif svd_method == "custom_optimized":
        U,S,Vt = qr.svd(A,qr_method="custom_optimized")
        S = np.diag(S)

    # Retrait de l'information ne correspondant pas au rang souhaité
    S_k = np.diag(S[:k])
    U_k = U[:,:k]
    Vt_k = Vt[:k,:] # Transposée de V

    # Reconstruction de la matrice compressée
    A_comp = np.dot(U_k,np.dot(S_k,Vt_k))
    return A_comp


def image_compression(k,filename,svd_method="numpy"):
    """
    Effectue la compression d'une image en appliquant la SVD sur chaque canal de couleur.
    
    Paramètres :
    - k : Rang souhaité pour la compression.
    - filename : Nom du fichier image à compresser.
    - svd_method (optionnel) : Méthode de SVD à utiliser (par défaut "numpy"). Les options disponibles sont :
        - "numpy" : Utilise `numpy.linalg.svd` (par défaut).
        - "custom" : Utilise une factorisation QR complète personnalisée.
        - "custom_optimized" : Utilise une factorisation QR optimisée pour les matrices bidiagonales supérieures.
    
    Retourne :
    - A_comp : Image compressée sous forme de matrice numpy.
    """
    # Chargement de l'image et extraction des composantes RGB
    img = load_image(filename)
    R,G,B = image_extract_rgb(img)

    # Compression des composantes RGB
    R_comp = matrix_compression(R,k,svd_method=svd_method)
    G_comp = matrix_compression(G,k,svd_method=svd_method)
    B_comp = matrix_compression(B,k,svd_method=svd_method)

    R_comp = np.clip(R_comp, 0, 1)
    G_comp = np.clip(G_comp, 0, 1)
    B_comp = np.clip(B_comp, 0, 1)

    # Reconstitution de l'image compressée obtenue sous forme matricielle (création des pixels RGB)
    A_comp = np.stack([R_comp,G_comp,B_comp],axis=-1)
    return A_comp


def display_compressed_images(save=False, svd_method="numpy"):
    """
    Affiche l'image de base ainsi que plusieurs versions compressées de l'image en utilisant 
    différentes valeurs de rang k pour une méthode de Décomposition en Valeurs Singulières (SVD).
    
    Paramètres :
    - save (optionnel) : Si True, le visuel global sera sauvegardé dans un fichier.
    - svd_method (optionnel) : Méthode de SVD à utiliser (par défaut "numpy"). Les options disponibles sont :
        - "numpy" : Utilise `numpy.linalg.svd` (par défaut).
        - "custom" : Utilise une factorisation QR complète personnalisée.
        - "custom_optimized" : Utilise une factorisation QR optimisée pour les matrices bidiagonales supérieures.
    """
    # Valeurs de rang souhaitées
    k_values = [5,50,130]

    # Chargement de l'image de base
    filename="p3_takeoff_base.png"
    base_image = load_image(filename)
    compressed_images = [image_compression(k, filename, svd_method=svd_method) for k in k_values]
    n = len(compressed_images) + 1  # Inclure l'image de base
    cols = 4  # Nombre d'images par ligne
    rows = (n + cols - 1) // cols  # Calcul du nombre de lignes nécessaires

    plt.figure(figsize=(cols * 5, rows * 5))

    # Afficher l'image de base
    plt.subplot(rows, cols, 1)
    plt.imshow(base_image)
    plt.title("Image de base")

    # Afficher les images compressées
    for i in range(len(compressed_images)):
        plt.subplot(rows, cols, i + 2)
        plt.imshow(compressed_images[i])
        plt.title(f"Compression k = {k_values[i]}")

    if save:
        plt.savefig('report/img/image_compression.png', format='png')

    plt.tight_layout()
    plt.suptitle(f"Compression d'image avec SVD - Méthode = {svd_method}", fontsize=16)
    plt.show()


def display_compression_comparison(k):
    """
    Affiche une comparaison visuelle entre l'image originale et ses versions compressées 
    pour un rang k, en utilisant différentes méthodes de décomposition en valeurs singulières (SVD).

    Paramètres :
    - k : Le nombre de valeurs singulières conservées pour la compression.
    """
    filename="p3_takeoff_base.png"
    base_image = load_image(filename)

    base_file_name = "p3_takeoff"
    compressed_numpy_name = base_file_name + "_numpy_" + str(k) + ".png"
    compressed_custom_name = base_file_name + "_custom_" + str(k) + ".png"
    compressed_custom_optimized_name = base_file_name + "_custom-optimized_" + str(k) + ".png"

    script_dir = os.path.dirname(os.path.abspath(__file__))
    compressed_numpy_file = os.path.join(script_dir, 'assets' , compressed_numpy_name)
    compressed_custom_file = os.path.join(script_dir, 'assets' , compressed_custom_name)
    compressed_custom_optimized_file = os.path.join(script_dir, 'assets' , compressed_custom_optimized_name)

    # Vérifier si les images existent déjà
    # Numpy
    if os.path.exists(compressed_numpy_file):
        compressed_numpy = load_image(compressed_numpy_file)
    else:
        compressed_numpy = image_compression(k, filename, svd_method="numpy")
        save_path = os.path.join(script_dir, 'assets' , compressed_numpy_name)
        plt.imsave(save_path, compressed_numpy)

    # Compressed
    if os.path.exists(compressed_custom_file):
        compressed_custom = load_image(compressed_custom_file)
    else:
        compressed_custom = image_compression(k, filename, svd_method="custom")
        save_path = os.path.join(script_dir, 'assets' , compressed_custom_name)
        plt.imsave(save_path, compressed_custom)

    # Compressed_optimized
    if os.path.exists(compressed_custom_optimized_file):
        compressed_custom_optimized = load_image(compressed_custom_optimized_file)
    else:
        compressed_custom_optimized = image_compression(k, filename, svd_method="custom_optimized")
        save_path = os.path.join(script_dir, 'assets' , compressed_custom_optimized_name)
        plt.imsave(save_path, compressed_custom_optimized)

    plt.figure(figsize=(4 * 5, 1* 5)) # 4 colonnes, 1 ligne

    # Afficher l'image de base
    plt.subplot(1, 4, 1)
    plt.imshow(base_image)
    plt.title("Image de base")

    # Compression numpy
    plt.subplot(1, 4, 2)
    plt.imshow(compressed_numpy)
    plt.title("NumPy")

    # Compression custom
    plt.subplot(1, 4, 3)
    plt.imshow(compressed_custom)
    plt.title("Custom")

    # Compression custom optimisée
    plt.subplot(1, 4, 4)
    plt.imshow(compressed_custom_optimized)
    plt.title("Custom optimisée")

    plt.tight_layout()
    plt.suptitle(f"Comparaison de compression d'image avec SVD - Rang k = {k}", fontsize=16)
    plt.show()


def plot_compression_efficiency(save=False, csv_filename="compression_errors.csv"):
    """
    Trace un graphique de l'erreur d'approximation en fonction du rang k de la compression.
    Sauvegarde les données dans un fichier CSV si nécessaire.

    Paramètres :
    - save (optionnel) : Sauvegarde le graphique si True.
    - csv_filename (optionnel) : Nom du fichier CSV pour sauvegarder les erreurs (par défaut "compression_errors.csv") ou du fichier existant le cas échéant.
    """
    script_dir = os.path.dirname(os.path.abspath(__file__))
    csv_path = os.path.join(script_dir, 'assets' , csv_filename)

    # Vérifier si le fichier CSV existe déjà
    if os.path.exists(csv_path):
        # Charger les données à partir du fichier CSV
        data = pd.read_csv(csv_path)
        k_values = data['k'].values
        errors_numpy = data['errors_numpy'].values
        errors_custom = data['errors_custom'].values
        errors_custom_optimized = data['errors_custom_optimized'].values
    else:
        # Si le fichier CSV n'existe pas, calculer les erreurs
        # Chargement de l'image originale
        filename = "p3_takeoff_base.png"
        base_image = load_image(filename)

        # Valeurs de k possibles
        k_values = [k for k in range(min(base_image.shape[0] + 1, base_image.shape[1] + 1))]

        # Calcul de l'erreur pour chaque compression
        errors_numpy = []
        errors_custom = []
        errors_custom_optimized = []
        for k in k_values:
            # Calcul des erreurs pour chaque méthode de compression
            compressed_image = image_compression(k, filename, svd_method="numpy")
            error = np.linalg.norm(base_image - compressed_image) / np.linalg.norm(base_image)
            errors_numpy.append(error)

            compressed_image = image_compression(k, filename, svd_method="custom")
            error = np.linalg.norm(base_image - compressed_image) / np.linalg.norm(base_image)
            errors_custom.append(error)

            compressed_image = image_compression(k, filename, svd_method="custom_optimized")
            error = np.linalg.norm(base_image - compressed_image) / np.linalg.norm(base_image)
            errors_custom_optimized.append(error)

        # Sauvegarder les données dans un fichier CSV
        data = {
            'k': k_values,
            'errors_numpy': errors_numpy,
            'errors_custom': errors_custom,
            'errors_custom_optimized': errors_custom_optimized
        }
        df = pd.DataFrame(data)
        df.to_csv(csv_filename, index=False)
        print(f"Données sauvegardées dans le fichier {csv_filename}.")

    # Tracé du graphique
    plt.figure(figsize=(8, 5))
    plt.plot(k_values[1:], errors_numpy[1:], marker='o', linestyle='-', label="NumPy")
    plt.plot(k_values[1:], errors_custom[1:], marker='o', linestyle='-', label="Custom")
    plt.plot(k_values[1:], errors_custom_optimized[1:], marker='o', linestyle='-', label="Custom Optimized")
    plt.xlabel("Rang k")
    plt.ylabel("Erreur d'approximation")
    plt.legend()
    plt.grid(True)

    if save:
        plt.savefig('report/img/error_compression.png', format='png')

    plt.show()
    

if __name__ == '__main__':
    display_compressed_images()
    display_compression_comparison(300)
    plot_compression_efficiency()