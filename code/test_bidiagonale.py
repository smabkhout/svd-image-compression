import numpy as np
import bidiagonale as bi

def test_extraireColonne():
    M = np.array([[11,21,5,12],[48,548,16,887],[47,88,91,45],[17,32,68,17]])

    first = bi.extraireColonne(M,1)
    assert(all(first[i][0]==M[i][1] for i in range(1,M.shape[0])))

    third = bi.extraireColonne(M,3)
    assert(all(first[i][0]==M[i][1] for i in range(3,M.shape[0])))

def test_genererVecteurColonne():
    M = np.array([[11,21,5,12],[48,548,16,887],[47,88,91,45],[17,32,68,17]])

    first = bi.genererVecteurColonne(M,1)
    assert(first[1][0]==np.linalg.norm(bi.extraireColonne(M,1)))

    third = bi.genererVecteurColonne(M,3)
    assert(third[3][0]==np.linalg.norm(bi.extraireColonne(M,3)))

def test_extraireLigne():
    M = np.array([[11,21,5,12],[48,548,16,887],[47,88,91,45],[17,32,68,17]])

    first = bi.extraireLigne(M,0)
    assert(all(first[0][i]==M[0][i] for i in range(1,M.shape[1])))

    third = bi.extraireLigne(M,2)
    assert(all(third[0][i]==M[2][i] for i in range(3,M.shape[1])))

def test_genererVecteurLigne():
    M = np.array([[11,21,5,12],[48,548,16,887],[47,88,91,45],[17,32,68,17]])

    first = bi.genererVecteurLigne(M,0)
    assert(first[0][1]==np.linalg.norm(bi.extraireLigne(M,0)))

    third = bi.genererVecteurLigne(M,2)
    assert(third[0][3]==np.linalg.norm(bi.extraireLigne(M,2)))
    
def test_bidiagonale():
    M = np.random.randint(0, 100, (20, 20))
    Qleft,M_diag,Q_right = bi.bidiagonale(M)
    
    M_test = np.zeros((20, 20))
    np.fill_diagonal(M_test, np.diag(M_diag))
    np.fill_diagonal(M_test[:, 1:], np.diag(M_diag, k=1))

    assert(np.allclose(M_diag, M_test, atol=1e-10))

if __name__ == '__main__':
    N = [0,548,88,32]
    M = np.array([[11,21,5,12],[48,548,16,887],[47,88,91,45],[17,32,68,17]])
    test_extraireColonne()
    test_genererVecteurColonne()
    test_extraireLigne()
    test_genererVecteurLigne()
    test_bidiagonale()

    #print(f"La matrice bidiagonale est :\n {bidiagonale(M)[1]}")