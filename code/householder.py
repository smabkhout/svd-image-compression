import numpy as np
import time

Number = 1000

U=np.array([[3],[4],[0]])
V=np.array([[0],[0],[5]])


N = (U - V) / np.linalg.norm(U - V)

H = np.identity(3) - 2*np.dot(N, N.T)

K = np.dot(H, U)

#H = U - 2*(np.dot(U.T, N))* N

print(K)
#+end_src

def multiply_H(U, V, W) :
    N = (U - V) / np.linalg.norm(U - V)
    K = W - 2*np.dot(W.T, N)* N
    print(np.shape(K))
    return K
def  multiply_H_matrice(U, V, M) :
    N = (U - V) / np.linalg.norm(U - V)
    K = np.zeros((np.shape(N)[0], np.shape(M)[1]))
    for i in range(np.shape(M)[1]) :
        K[:,i] = multiply_H(U, V, M[:,i])
    return K

M = [[U[i][0] for j in range(Number)] for i in range(3)]

M = np.array(M)
print(M)
t1 = time.time()
print(multiply_H_matrice(U, V, M))
print(time.time()-t1)



t2 = time.time()

print(np.dot(H, M))

print(time.time()-t2)