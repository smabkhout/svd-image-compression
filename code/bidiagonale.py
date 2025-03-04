import numpy as np

import householder

# Qleft = Id; Qright = Id; BD = A;
# For i from 0 to (n-1)
#     # Let Q1 be a HH matrix mapping BD[i:n,i] on a vector with a single non-zero element
#     Qleft = Qleft * Q1;
#     BD    = Q1 * BD,
#     If (not(i==(m-2)))
#         # Let Q2 be a HH matrix mapping BD[i,(i+1):m] on a vector with a single non-zero element
#         Qright = Q2 * Qright
#         BD     = BD * Q2
#     End if
# End for
# Return (Qleft, BD, Qright)

def extraireColonne(M, i) :
    n, m = np.shape(M)
    H = np.zeros((n, 1))
    for j in range(i, n) :
        H[j, 0] = M[j, i]
    return H


def genererVecteurColonne(M, i) :
    n, m = np.shape(M)
    N = np.zeros((n, 1))
    H = extraireColonne(M, i)
    N[i, 0] = np.linalg.norm(H)
    return N


def extraireLigne(M, i) :
    n, m = np.shape(M)
    H = np.zeros((1, m))
    for j in range(i+1, m) :
        H[0, j] = M[i, j]
    return H


def genererVecteurLigne(M, i) :
    n, m = np.shape(M)
    N = np.zeros((1, m))
    if (i == m-1):
        return N
    H = extraireLigne(M, i)
    #print(i, m)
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
    n, m = np.shape(A)
    Qleft = np.identity(n)
    Qright = np.identity(m)
    BD = A.copy()
    for i in range(n) :
        ColonneI = extraireColonne(BD, i)
        VecColonne = genererVecteurColonne(BD, i)
        
        Qleft = householder.multiply_H_matrice_d(ColonneI, VecColonne, Qleft) # Qleft * HH
        BD = householder.multiply_H_matrice_g(ColonneI, VecColonne, BD) # HH * BD

        if i != m - 2:
            LigneI = extraireLigne(BD, i)
            VecLigne = genererVecteurLigne(BD, i)
            
            Qright = householder.multiply_H_matrice_g(LigneI.T, VecLigne.T, Qright) #  HH * Qright
            BD = householder.multiply_H_matrice_d(LigneI.T, VecLigne.T, BD) # BD * HH
    
    return Qleft, BD, Qright


if __name__ == '__main__':
    N = [0,548,88,32]
    M = np.array([[11,21,5,12],[48,548,16,887],[47,88,91,45],[17,32,68,17]])

    print(genererVecteurColonne(M, 1))
    print(genererVecteurLigne(M, 1))

    print(f"La matrice bidiagonale est :\n {bidiagonale(M)[1]}")