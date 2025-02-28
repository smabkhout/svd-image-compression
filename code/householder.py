import numpy as np
import time

#H = U - 2*(np.dot(U.T, N))* N

def multiply_H(U, V, W) :
    N = (U - V) / np.linalg.norm(U - V)
    K = W - 2*np.dot(W.T, N)* N
    return K

def  multiply_H_matrice(U, V, M) :
    N = (U - V) / np.linalg.norm(U - V)
    K = np.zeros((np.shape(N)[0], np.shape(M)[1]))
    for i in range(np.shape(M)[1]) :
        v = multiply_H(U, V, M[:, i].reshape(np.shape(M)[0], 1))
        for j in range(np.shape(v)[0]):
            K[j, i] = v[j, 0]
    return K


U=np.array([[3],[4],[0]])
V=np.array([[0],[0],[5]])
    
N = (U - V) / np.linalg.norm(U - V)

H = np.identity(3) - 2*np.dot(N, N.T)

def test_multiply_H():
    K = np.dot(H, U)

    print(K)
    print(multiply_H(U, V, U))

def test_multiply_H_matrice():
    Number = 1000

    M = [[U[i][0] for j in range(Number)] for i in range(3)]

    M = np.array(M)
    print(M)

    t1 = time.time()
    print(multiply_H_matrice(U, V, M))
    print(time.time()-t1)

    t2 = time.time()
    print(np.dot(H, M))
    print(time.time()-t2)


if __name__ == '__main__':
    test_multiply_H()
    test_multiply_H_matrice()