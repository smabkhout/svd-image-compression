import numpy as np
import time

#H = U - 2*(np.dot(U.T, N))* N

# Calcul le vecteur normal de la symétrie de U par rapport à V
# U et V : Vecteurs
# Renvoie le vecteur normal de la symétrie de U par rapport à V
def normal_vector(U, V):
    return (U - V) / np.linalg.norm(U - V)

# Calcul le produit de la matrice de Householder Hu,v par W à partir du vecteur normal Nu,v
# N : Vecteur normal
# W : Vecteur
# Renvoie le vecteur symétique à W
# Complexité: linéaire O(n)
def multiply_H(N, W) :
    return W - 2*np.dot(W.T, N)* N

# Calcul le produit matriciel de la matrice de Householder de Hu,v par M
# U et V : Vecteurs
# M : Matrice
# Renvoie Hu,v * M (H à gauche de M)
# Complexité: O(n²)
def  multiply_H_matrice_g(U, V, M) :
    N = normal_vector(U,V)
    K = np.zeros((np.shape(M)))
    for i in range(np.shape(M)[1]) :
        v = multiply_H(N, M[:, i].reshape(np.shape(M)[0], 1))
        for j in range(np.shape(v)[0]):
            if (v[j,0] > 10**(-10)) :
                K[j, i] = v[j, 0]
    return K

# Calcul le produit matriciel de M par la matrice de Householder de Hu,v
# U et V : Vecteurs
# M : Matrice
# Renvoie M * Hu,v (H à droite de M)
# Complexité: O(n²)
def multiply_H_matrice_d(U, V, M):
    N = normal_vector(U,V)
    K = np.zeros((np.shape(M)))
    for i in range(np.shape(M)[0]):
        v = multiply_H(N, M[i, :].reshape(1, np.shape(M)[1]).T)
        for j in range(np.shape(v)[0]):
            if (v[j,0] > 10**(-10)) :
                K[i, j] = v[j, 0]
    return K

U=np.array([[3],[4],[0]])
V=np.array([[0],[0],[5]])
    
N = normal_vector(U, V)

H = np.identity(3) - 2*np.dot(N, N.T)

def test_multiply_H():
    K = np.dot(H, U)

    print("Test produit d'un vecteur par H")
    print(K)
    print(multiply_H(N, U))

def test_multiply_H_matrice():
    Number = 5

    M = np.array([[U[i][0] for j in range(Number)] for i in range(3)])

    print("\nTest produit d'une matrice par H à gauche")
    print(multiply_H_matrice_g(U, V, M))

    print("\nTest produit d'une matrice par H à droite")
    M = np.array([[U[j][0] for j in range(3)] for i in range(Number)])
    print(multiply_H_matrice_d(U, V, M))



if __name__ == '__main__':
    test_multiply_H()
    test_multiply_H_matrice()