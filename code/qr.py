import numpy as np

def svd_bidiag_qr(BD,Nmax):
    # Récupération des dimensions de BD : m = nombre de lignes, n = nombre de colonnes
    m, n = np.shape(BD)

    # Génération des matrices initiales
    S = BD.copy()
    U = np.eye(m)
    V = np.eye(n)
    
    for i in range(Nmax):
        Q1, R1 = np.linalg.qr(S.T)
        Q2, R2 = np.linalg.qr(R1.T)
        S = R2
        U = np.dot(U,Q2)
        V = np.dot(Q1.T,V)
    return U,S,V

def qr_factorization():
    pass

def svd_bidiag_qr_optimized():
    pass

def svd():
    pass

def svd_optimized():
    pass


if __name__ == '__main__':
    # TO CLEAN : CONCEPTION TESTS, PROPER TESTS NEEDED
    m = 4 # lignes
    n = 6 # colonnes
    A = np.zeros((m, n))  # Matrice remplie de zéros

    diagonal = np.arange(1, min(m, n) + 1)  # Diagonale principale
    super_diagonal = np.arange(1, min(m, n))  # Diagonale supérieure

    np.fill_diagonal(A, diagonal)  # Remplissage de la diagonale principale
    np.fill_diagonal(A[:, 1:], super_diagonal)  # Remplissage de la diagonale supérieure

    print(svd_bidiag_qr(A,100))
    print(np.linalg.svd(A))