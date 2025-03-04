import numpy as np 

import qr


def create_matrix(n,m):
    """
    Crée une matrice bidiagonale supérieure de taille (m, n).

    Paramètres :
    - n : Nombre de colonnes de la matrice.
    - m : Nombre de lignes de la matrice.

    Retourne :
    - A : Une matrice bidiagonale supérieure de taille (m, n).
    """
    A = np.zeros((m, n))
    diagonal = np.arange(1, min(m, n) + 1)  # Diagonale principale
    super_diagonal = np.arange(1, min(m, n))  # Diagonale supérieure
    
    np.fill_diagonal(A, diagonal)  # Remplissage de la diagonale principale
    np.fill_diagonal(A[:, 1:], super_diagonal)  # Remplissage de la diagonale supérieure
    return A


def calculate_error(ref,impl):
    """
    Calcule l'erreur relative entre deux matrices.

    Paramètres :
    - ref : Matrice de référence.
    - impl: Matrice à comparer à la matrice de référence.

    Retourne :
    - error : L'erreur relative entre les deux matrices.

    Une valeur proche de zéro indique que les matrices sont très similaires.
    """
    # Calcul de l'erreur relative en utilisant la norme L2 (euclidienne)
    error = np.linalg.norm(ref - impl)/np.linalg.norm(ref)
    return error


def display_convergence(m=15, n=16):
    A = create_matrix(n,m)
    qr.print_conv_S(A,100)


def test_svd():
    BD = create_matrix(7,7)
    U_np,S_np,V_np = np.linalg.svd(BD)
    S_diag = np.diag(S_np)

    # Test avec QR numpy
    U,S,V = qr.svd(BD,200,qr_method="numpy")
    signs = np.sign(np.sum(U * U_np, axis=0))
    U_corrected = U * signs

    error_u = calculate_error(U_np,U_corrected)
    assert(error_u<1e-6)
    error_s = calculate_error(S_diag,S)
    assert(error_s<1e-6)
    error_v = calculate_error(np.abs(V_np),np.abs(V))
    assert(error_v<1e-6)
    BD_comp = U @ S @ V
    error_BD = calculate_error(BD,BD_comp)
    assert (error_BD<1e-6), "L'invariant UxSxV n'est pas vérifié."


    # Test avec QR custom
    U,S,V = qr.svd(BD,200,qr_method="custom")
    U_signs = np.sign(np.sum(U * U_np, axis=0))
    U_corrected = U * U_signs

    error_u = calculate_error(U_np,U_corrected)
    assert(error_u<1e-6)
    error_s = calculate_error(S_diag,S)
    assert(error_s<1e-6)
    error_v = calculate_error(np.abs(V_np),np.abs(V))
    assert(error_v<1e-6)
    BD_comp = U @ S @ V
    error_BD = calculate_error(BD,BD_comp)
    assert (error_BD<1e-6), "L'invariant UxSxV n'est pas vérifié."

    # Test avec QR custom optimisé
    U,S,V = qr.svd(BD,200,qr_method="custom_optimized")
    U_signs = np.sign(np.sum(U * U_np, axis=0))
    U_corrected = U * U_signs

    error_u = calculate_error(U_np,U_corrected)
    assert(error_u<1e-6)
    error_s = calculate_error(S_diag,S)
    assert(error_s<1e-6)
    error_v = calculate_error(np.abs(V_np),np.abs(V))
    assert(error_v<1e-6)
    BD_comp = U @ S @ V
    error_BD = calculate_error(BD,BD_comp)
    assert (error_BD<1e-6), "L'invariant UxSxV n'est pas vérifié."


if __name__ == '__main__':
    display_convergence()
    test_svd()