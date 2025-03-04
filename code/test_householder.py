import numpy as np

import householder


def test_multiply_H(U,V):
    N = householder.normal_vector(U, V)
    H = np.identity(3) - 2 * np.dot(N, N.T)
    K = np.dot(H, U)
    print("Test produit d'un vecteur par H")
    print(K)
    print(householder.multiply_H(N, U))


def test_multiply_H_matrice(U,V):
    Number = 5

    M = np.array([[U[i][0] for j in range(Number)] for i in range(3)])

    print("\nTest produit d'une matrice par H à gauche")
    print(householder.multiply_H_matrice_g(U, V, M))

    print("\nTest produit d'une matrice par H à droite")
    M = np.array([[U[j][0] for j in range(3)] for i in range(Number)])
    print(householder.multiply_H_matrice_d(U, V, M))


if __name__ == '__main__':
    U = np.array([[3],[4],[0]])
    V = np.array([[0],[0],[5]])

    test_multiply_H(U,V)
    test_multiply_H_matrice(U,V)