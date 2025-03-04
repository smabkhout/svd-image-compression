import numpy as np
import matplotlib.pyplot as plt

import householder
import bidiagonale


def norme_extra_diag(M):
    """
    Calcule la norme euclidienne (L2) des éléments de la sur-diagonale d'une matrice.

    Paramètres :
    - M : Matrice quelconque.

    Retourne :
    - Norme euclidienne des éléments situés sur la première sur-diagonale (k=1).
    """
    extra_diag = np.diag(M, k=1)  # Extraction de la sur-diagonale
    return np.linalg.norm(extra_diag)  # Norme euclidienne (L2)


def diagonalization(BD,Nmax=20,qr_method="numpy",tol=1e-10):
    """
    Effectue la diagonalisation d'une matrice bidiagonale supérieure en utilisant la décomposition QR.

    Paramètres :
    - BD : Matrice bidiagonale supérieure de taille (m, n).
    - Nmax (optionnel) : Nombre maximal d'itérations de l'algorithme QR (par défaut 20).
    - qr_method (optionnel) : Méthode de décomposition QR à utiliser :
        - "numpy" : Utilise `numpy.linalg.qr` (par défaut).
        - "custom" : Utilise une factorisation QR complète personnalisée.
        - "custom_optimized" : Utilise une factorisation QR optimisée pour les matrices bidiagonales supérieures.
    - tol (optionnel) : Seuil de convergence basé sur la norme euclidienne des éléments extra-diagonaux de S (par défaut 1e-10).

    Retourne :
    - U : Matrice orthogonale issue de la décomposition, de taille (m, m).
    - S : Matrice diagonale résultante après convergence de l'algorithme QR.
    - V : Matrice orthogonale issue de la décomposition, de taille (n, n).
    """
    # Récupération des dimensions de BD : m = nombre de lignes, n = nombre de colonnes
    m, n = np.shape(BD)

    # Génération des matrices initiales
    S = BD.copy()
    U = np.eye(m)
    V = np.eye(n)
    i = 0

    # On choisit comme critère d'arrêt un seuil portant la norme euclidienne de l'extra-diagonale de S
    # pour limiter le nombre maximal d'itérations en arrêtant la boucle lorsqu'un résultat suffisamment 
    # précis est atteint
    while(i < Nmax and norme_extra_diag(S)>tol):
        if qr_method == "numpy":
            Q1, R1 = np.linalg.qr(S.T)
            Q2, R2 = np.linalg.qr(R1.T)
        elif qr_method == "custom" :
            Q1, R1 = complete_qr(S.T)
            Q2, R2 = complete_qr(R1.T)
        elif qr_method == "custom_optimized" :
            Q1, R1 = optimized_qr(S.T)
            Q2, R2 = optimized_qr(R1.T)
        S = R2
        U = U @ Q2
        V = Q1.T @ V
        i += 1
        
    return U,S,V


def complete_qr(M):
    """
    Effectue la factorisation QR complète d'une matrice M en utilisant les transformations de Householder.

    Paramètres :
    - M : Matrice de taille (m, n).

    Retourne :
    - Q : Matrice orthogonale de taille (m, m).
    - R : Matrice triangulaire supérieure de taille (m, n).
    """
    m, n = M.shape
    Q = np.eye(m)  # Initialisation de Q comme matrice identité
    R = M.copy()   # R commence comme une copie de M
    
    for k in range(min(m,n)):
        # Extraction du vecteur U : k-ième colonne de R
        U = bidiagonale.extraireColonne(R,k)

        # Construction du vecteur V
        V = bidiagonale.genererVecteurColonne(R,k)

        # Appliquer la transformation de Householder à R
        R = householder.multiply_H_matrice_g(U,V,R)

        # Appliquer la transformation de Householder à Q
        Q = householder.multiply_H_matrice_d(U,V,Q)

    return Q, R


def optimized_qr(BD):
    """
    Effectue une factorisation QR optimisée d'une matrice bidiagonale supérieure en utilisant les transformations de Householder.
    Cette version de la factorisation QR est optimisée pour les matrices bidiagonales supérieures en limitant les calculs
    aux sous-matrices pertinentes de taille 2x2.

    Paramètres :
    - BD : Matrice bidiagonale supérieure de taille (m, n).

    Retourne :
    - Q : Matrice orthogonale de taille (m, m).
    - R : Matrice triangulaire supérieure de taille (m, n).
    """
    m, n = BD.shape
    Q = np.eye(m)  # Initialisation de Q comme matrice identité
    R = BD.copy()  # R commence comme une copie de BD

    for k in range(min(m-1,n)):
        # Extraction du vecteur U : k-ième colonne de R :  on ne récupère que les termes utiles
        U = bidiagonale.extraireColonne(R[k:k+2,k:k+2],0)

        # Construction du vecteur V
        V = bidiagonale.genererVecteurColonne(R[k:k+2,k:k+2],0)

        # Appliquer la transformation de Householder à R
        R[k:k+2,k:] = householder.multiply_H_matrice_g(U,V,R[k:k+2,k:])

        # Appliquer la transformation de Householder à Q
        Q[:,k:k+2] = householder.multiply_H_matrice_d(U,V,Q[:,k:k+2]) 

    return Q, R


def svd(M,Nmax=20,qr_method="custom_optimized"):
    """
    Effectue la décomposition en valeurs singulières (SVD) d'une matrice M.

    Paramètres :
    - M : Matrice d'entrée quelconque de taille (m, n).
    - Nmax (optionnel) : Nombre maximal d'itérations de l'algorithme QR (par défaut 20).
    - qr_method (optionnel) : Méthode de décomposition QR à utiliser :
        - "numpy" : Utilise `numpy.linalg.qr` (par défaut).
        - "custom" : Utilise une factorisation QR complète personnalisée.
        - "custom_optimized" : Utilise une factorisation QR optimisée pour les matrices bidiagonales supérieures.

    Retourne :
    - U : Matrice orthogonale de taille (m, m) contenant les vecteurs singuliers gauches.
    - S : Matrice diagonale contenant les valeurs singulières triées en ordre décroissant.
    - V : Matrice orthogonale de taille (n, n) contenant les vecteurs singuliers droits.
    """
    # Passage de M sous forme bidiagonale supérieure
    Qleft, BD, Qright = bidiagonale.bidiagonale(M)

    # Diagonalisation de BD selon la méthode QR choisie
    if qr_method == "numpy":
        U,S,V = diagonalization(BD,qr_method="numpy",Nmax=Nmax)
    elif qr_method == "custom":
        U,S,V = diagonalization(BD,qr_method="custom",Nmax=Nmax)
    elif qr_method == "custom_optimized":
        U,S,V = diagonalization(BD,qr_method="custom_optimized",Nmax=Nmax)
    
    # Extraction des valeurs singulières (on s'assure qu'elles soient positives)
    Sigma = np.abs(np.diag(S))
    # Récupération des indices permettant leur tri dans l'ordre décroissant
    sorting_index = np.argsort(-Sigma)

    # Réarrangement des vecteurs singuliers pour correspondre aux valeurs singulières triées
    U = U[sorting_index, :]
    V = V[:min(np.shape(BD)[0],np.shape(BD)[1]), :] = V[sorting_index, :]

    # Tri des valeurs singulières
    Sigma = Sigma[sorting_index]

    # Reconstruction des matrices finales avec les rotations accumulées
    return Qleft @ U,S,V @ Qright


def print_conv_S(BD,Nmax):
    """
    Effectue la transformation d'une matrice bidiagonale supérieure en matrice diagonale en utilisant le décomposition QR.
    Affiche le nombre de termes extra-diagonaux non nuls en fonctions du nombre d'itérations.

    - BD: Matrice bidiagonale supérieure
    - Nmax: Nombre maximal d'itérations à effectuer
    """
    m, n = np.shape(BD)

    S = BD.copy()
    U = np.eye(m)
    V = np.eye(n)
    diffs_diags = []
    index = []
    i = 0
    while(i<Nmax and norme_extra_diag(S)>1e-11):
        diffs_diags.append(calculate_diff(S))
        index.append(i)
        Q1, R1 = np.linalg.qr(S.T)
        Q2, R2 = np.linalg.qr(R1.T)
        S = R2
        U = np.dot(U,Q2)
        V = np.dot(Q1.T,V)
        i = i+1
        # Vérification de l'invariant
        assert np.allclose(U @ S @ V, BD), "L'invariant UxSxV = BD n'est pas vérifié"
    
    # Affichage du graphe de convergence
    plt.figure(figsize=(8, 5))
    plt.plot(index, diffs_diags, marker='o')

    plt.xlabel("Nombre d'itérations réalisées")
    plt.ylabel("Nombre de termes sur-diagonaux non nuls")
    #plt.title('Nombre de termes extra-diagonaux nons nuls dans S en fonction de l\'itération')
    plt.grid(True)
    plt.show()

    return diffs_diags


def calculate_diff(S):
    """
    Calcule le nombre de termes non nuls dans la sur-diagonale d'une matrice bidiagonale supérieure.

    Paramètres :
    - S : Matrice bidiagonale supérieure de taille (m, n).

    Retourne :
    - error : Nombre de termes non nuls dans la sur-diagonale.

    Remarque :
    - Seuls les éléments de la sur-diagonale sont testés car la matrice est supposée bidiagonale supérieure.
    - Un seuil de 1e-10 est utilisé pour considérer un terme comme "pratiquement nul".
    """
    # m,n = np.shape(S)
    # error = 0
    # for i in range(m):
    #     for j in range(n):
    #         if(i!=j):
    #             if(S[i][j]>1e-10):
    #                 error += 1
    # return error
    m, n = S.shape
    error = 0
    for i in range(min(m, n - 1)):
        if abs(S[i, i+1]) > 1e-10:  # Vérifie uniquement la surdiagonale, car la matrice d'entrée est bidiagonale.
            error += 1
    return error