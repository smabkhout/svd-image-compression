import numpy as np
import matplotlib.pyplot as plt

def norme_extra_diag(S):
    extra_diag = np.diag(S, k=1)  # Extraction de la sur-diagonale
    return np.linalg.norm(extra_diag)  # Norme euclidienne (L2)

def svd_bidiag_qr(BD,Nmax):
    """
    Effectue la transformation d'une matrice bidiagonale en matrice diagonale en utilisant le décomposition QR
    
    - BD: Matrice bidiagonale
    - Nmax: Nombre maximal d'itérations effectuées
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
    while(i < Nmax and norme_extra_diag(S)>1e-11):
        Q1, R1 = np.linalg.qr(S.T)
        Q2, R2 = np.linalg.qr(R1.T)
        S = R2
        U = np.dot(U,Q2)
        V = np.dot(Q1.T,V)
        i+=1
    return U,S,V

def complete_qr_factorization(A):
    pass

def optimized_bidiag_qr_factorization(A):
    pass

def svd_bidiag_qr_optimized():
    pass

def svd():
    pass

def svd_optimized():
    pass

def print_conv_S(BD,Nmax):
    """
    Effectue la transformation d'une matrice bidiagonale en matrice diagonale en utilisant le décomposition QR.
    Affiche le nombre de termes extra-diagonaux non nuls en fonctions du nombre d'itérations.

    - BD: Matrice bidiagonale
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
    
    # Affichage du graphe
    plt.figure(figsize=(8, 5))
    plt.plot(index, diffs_diags, marker='o', linestyle='-', color='b')

    plt.xlabel('itération')
    plt.ylabel('termes extra-diagonaux nons nuls dans S')
    plt.title('Nombre de termes extra-diagonaux nons nuls dans S en fonction de l\'itération')
    plt.legend()
    plt.grid(True)
    plt.show()

    return diffs_diags

def calculate_diff(S):
    """
    Calcule le nombre de termes extra-diagonaux non nuls d'une matrice.

    - S: Une matrice quelconque
    """
    m,n = np.shape(S)
    error = 0
    for i in range(m):
        for j in range(n):
            if(i!=j):
                if(S[i][j]>1e-10):
                    error += 1
    return error

