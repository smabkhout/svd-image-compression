import qr
import numpy as np 

def display_convergence():
    m=10
    n=15
    A = create_matrix(n,m)
    qr.print_conv_S(A,100)

def create_matrix(n,m):
    A = np.zeros((m, n))
    diagonal = np.arange(1, min(m, n) + 1)  # Diagonale principale
    super_diagonal = np.arange(1, min(m, n))  # Diagonale supérieure
    
    np.fill_diagonal(A, diagonal)  # Remplissage de la diagonale principale
    np.fill_diagonal(A[:, 1:], super_diagonal)  # Remplissage de la diagonale supérieure
    return A

def test_svd_bidiag_qr():
    BD=create_matrix(7,7)
    U_np,S_np,V_np = np.linalg.svd(BD)
    S_diag = np.diag(S_np)

    U,S,V = qr.svd_bidiag_qr(BD,200)
    signs = np.sign(np.sum(U * U_np, axis=0))
    U_corrected = U * signs

    error_u = calculate_error(U_np,U_corrected)
    assert(error_u<1e-11)

    error_s = calculate_error(S_diag,S)
    assert(error_s<1e-11)

    error_v = calculate_error(np.abs(V_np),np.abs(V))
    assert(error_v<1e-11)

def calculate_error(ref,impl):
    error = np.linalg.norm(ref - impl)/np.linalg.norm(ref)
    return error

if __name__ == '__main__':
    display_convergence()
    test_svd_bidiag_qr()