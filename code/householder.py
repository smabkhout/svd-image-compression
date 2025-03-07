import numpy as np

#H = U - 2*(np.dot(U.T, N))* N

def normal_vector(U, V):
    """
    Calcule le vecteur normal de la symétrie de U par rapport à V
    U et V : Vecteurs
    Renvoie le vecteur normal de la symétrie de U par rapport à V
    """
    norm_diff = np.linalg.norm(U - V)
    if norm_diff == 0 :
        return np.zeros_like(U)  # Retourne un vecteur nul si la norme est nulle
    else :
        return (U - V) / norm_diff

def matrice_householderColonne(U, V) : #Pour les vecteurs colonne de dimensions n*1
    n = np.shape(U)[0]
    N = U - V
    Id = np.identity(n)
    norm = np.dot(N.T, N)
    if (norm[0][0] < 1e-10) :
        return Id
    N = np.dot(N, N.T)
    N = N.reshape(n,n)
    return Id - 2 * (N)/(norm)

def matrice_householderLigne(U, V) : #Pour les vecteurs lignes de dimensions 1*n
    n = np.shape(U)[1]
    N = U - V
    Id = np.identity(n)
    norm = np.dot(N.T, N)
    if (norm[0][0] < 1e-10) :
        return Id
    N = np.dot(N, N.T)
    N = N.reshape(n,n)
    return Id - 2 * (N)/(norm)

def multiply_H(N, W) :
    """
    Calcul le produit de la matrice de Householder Hu,v par W à partir du vecteur normal Nu,v
    N : Vecteur normal
    W : Vecteur
    Renvoie le vecteur symétique à W
    Complexité: linéaire O(n)
    """
    return W - 2*np.dot(W.T, N) * N


def  multiply_H_matrice_g(U, V, M) :
    """
    Calcul le produit matriciel de la matrice de Householder de Hu,v par M
    U et V : Vecteurs
    M : Matrice
    Renvoie Hu,v * M (H à gauche de M)
    Complexité: O(n²)
    """
    N = normal_vector(U,V)
    K = np.zeros((np.shape(M)))
    for i in range(np.shape(M)[1]) :
        K[:, i] = multiply_H(N, M[:, i].reshape(np.shape(M)[0], 1)).reshape(-1)
    # #    for j in range(np.shape(v)[0]):
    # #         #if (v[j,0] > 10**(-10)) :
    # #         K[j, i] = v[j]
    return K


def multiply_H_matrice_d(U, V, M):
    """
    Calcul le produit matriciel de M par la matrice de Householder de Hu,v
    U et V : Vecteurs
    M : Matrice
    Renvoie M * Hu,v (H à droite de M)
    Complexité: O(n²)
    """
    N = normal_vector(U,V)
    K = np.zeros((np.shape(M)))
    for i in range(np.shape(M)[0]):
        K[i, :] = multiply_H(N, M[i, :].reshape(1, np.shape(M)[1]).T).reshape(-1)
        #v = multiply_H(N, M[i, :].reshape(1, np.shape(M)[1]).T).reshape(-1)
        #for j in range(np.shape(v)[0]):
        #    if (v[j,0] > 10**(-10)) :
        #        K[i, j] = v[j, 0]
    return K

U = np.array([1, 2, 3])
V = np.array([4, 5, 6])
U = U.reshape(3,1)
V = V.reshape(3,1)
H = matrice_householderColonne(U, V)
print("Le vecteur U est : ", U)
print("Le vecteur V est : ", V)
print("La matrice Householder de U et V est :", H)

if __name__ == '__main__':
    pass