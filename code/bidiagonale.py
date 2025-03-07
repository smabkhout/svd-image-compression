import numpy as np

import householder

import scipy.linalg as sp

def extraireColonne(M, i) :
    """
    Extrait la i-ème colonne d'une matrice à partir de la i-ème ligne dans un vecteur colonne.

    Paramètres :
    - M : matrice dont on veut extraire une colonne.
    - i : l'indice de la colonne à extraire.

    Retourne:
    - Un nouveau vecteur colonne correspondant à la i-ème colonne de M à partir de la i-ème ligne.
    """
    n, m = np.shape(M)
    H = np.zeros((n, 1))
    for j in range(i, n) :
        H[j, 0] = M[j, i]
    return H

def genererVecteurColonne(M, i) :
    """
    Créé un vecteur colonne dont l'élément en ligne i est la norme du vecteur retourné par extraireColonne appliqué à la i-ème colonne de M.

    Paramètres :
    - M : matrice dont on veut la norme d'une colonne.
    - i : l'indice de la colonne dont on veut la norme, aussi indice de la ligne du vecteur contenant la norme.    

    Retourne:
    - Un nouveau vecteur colonne dont l'élément en ligne i est la norme du vecteur retourné par extraireColonne appliqué à la i-ème colonne de M.
    """
    n, m = np.shape(M)
    N = np.zeros((n, 1))
    H = extraireColonne(M, i)
    N[i, 0] = np.linalg.norm(H)
    return N


def extraireLigne(M, i) :
    """
    Extrait la i-ème ligne d'une matrice à partir de la i+1-ème colonne dans un vecteur ligne.

    Paramètres :
    - M : matrice dont on veut extraire une ligne.
    - i : l'indice de la ligne à extraire.

    Retourne:
    - Un nouveau vecteur ligne correspondant à la i-ème ligne de M à partir de la i+1-ème colonne.
    """
    n, m = np.shape(M)
    H = np.zeros((1, m))
    for j in range(i+1, m) :
        H[0, j] = M[i, j]
    return H


def genererVecteurLigne(M, i) :
    """
    Créé un vecteur ligne dont l'élément en colonne i+1 est la norme du vecteur retourné par extraireLigne appliqué à la i-ème ligne de M.

    Paramètres :
    - M : matrice dont on veut la norme d'une ligne.
    - i : l'indice de la ligne dont on veut la norme, aussi indice de la colonne du vecteur contenant la norme.    

    Retourne:
    - Un nouveau vecteur ligne dont l'élément en colonne i+1 est la norme du vecteur retourné par extraireLigne appliqué à la i-ème ligne de M.
    """
    n, m = np.shape(M)
    N = np.zeros((1, m))
    if (i == m-1):
        return N
    H = extraireLigne(M, i)
    N[0, i+1] = np.linalg.norm(H)
    return N

# def bidiagonale(A) :
#     n, m = np.shape(A)
#     Qleft = np.identity(n)
#     Qright = np.identity(m)
#     BD = A
#     for i in range(n) :
#         ColonneI = extraireColonne(M, i)
#         VecColonne = genererVecteurColonne(BD, i)
#         print("colonne et veccolonne", i,":",ColonneI, VecColonne)
#         Qleft = householder.multiply_H_matrice_d(ColonneI, VecColonne, Qleft) # Qleft * HH
#         BD = householder.multiply_H_matrice_g(ColonneI, VecColonne, BD) # HH * BD
#         print("La bidiag est :", BD)
#         if (i != m-2) :
#             LigneI = extraireLigne(M, i)
#             VecLigne = genererVecteurLigne(BD, i)
#             print("ligne et vecligne", i,":",LigneI, VecLigne)
#             Qright = householder.multiply_H_matrice_g(LigneI.T, VecLigne.T, Qright) #  HH * Qright
#             BD = householder.multiply_H_matrice_d(LigneI.T, VecLigne.T, BD) # BD * HH
#     return (Qleft, BD, Qright)

def bidiagonale(A):
    """
    Applique l'algorithme de mise sous forme bidiagonale

    Paramètres :
    - M : la matrice à mettre sous forme bidiagonale   

    Retourne:
    - trois matrices, Qleft,BD, Qright, BD étant une matrice bidiagonale telle que A=Qleft*BD*Qright
    """
    n, m = np.shape(A)
    Qleft = np.identity(n)
    Qright = np.identity(m)
    BD = A.copy()
    for i in range(min(n, m)) :
        ColonneI = extraireColonne(BD, i)
        VecColonne = genererVecteurColonne(BD, i)
        Q1 = householder.matrice_householderColonne(ColonneI, VecColonne)
        Qleft = np.dot(Qleft, Q1)
        BD = np.dot(Q1, BD)
        if (i != m - 2) :
            LigneI = extraireLigne(BD, i)
            VecLigne = genererVecteurLigne(BD, i)
            Q2 = householder.matrice_householderLigne(LigneI, VecLigne)
            Qright = np.dot(Q2, Qright)
            BD = np.dot(BD, Q2)
        #assert(np.allclose(A,Qleft @ BD @ Qright,atol=1e-10))
    BD = np.where(np.abs(BD)<1e-10, 0, BD)
    return Qleft, BD, Qright

A = np.array([
    [4, 1, 2],
    [1, 2, 3],
    [0, 3, 2],
    [2, 1, 4],
    [6, 7, 10],
    [45, 70, 35]
])

print(A)
print(bidiagonale(A)[1])

print("scipy :")

M = sp.svd(A, full_matrices=False)[1]

print(np.diag(M))