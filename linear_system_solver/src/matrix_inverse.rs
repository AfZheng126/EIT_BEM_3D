use ndarray::s;
use structures::{A1, A2};

use crate::qr_factorization::qr_factorization;


// gaussian elimination with pivoting
pub fn invert_matrix(matrix: A2) -> A2 {
    let (q, r) = qr_factorization(matrix);
        
    let r_inverse = invert_upper_triangular_matrix(&r);

    let inverse = r_inverse.dot(&q.t());
    inverse
}

// invert an upper triangular matrix
fn invert_upper_triangular_matrix(matrix: &A2) -> A2 {
    let (rows, cols) = matrix.dim();

    if rows != cols {
        panic!("matrix is not square so cannot be inverted.");
    }

    let n = rows;

    let mut matrix_inverse = A2::eye(n);

    for k in 0..n {
        let mut basis_vector = A1::zeros(n);
        basis_vector[k] = 1.0;

        let matrix_column = back_substitution(matrix, basis_vector).to_owned();
        matrix_inverse.slice_mut(s![..,k]).assign(&matrix_column);
    }

    matrix_inverse
}

// back substitution to solve Rx = b where R is upper triangular
fn back_substitution(matrix: &A2, b: A1) -> A1 {
    let (rows, cols) = matrix.dim();

    if rows != cols {
        panic!("matrix is not square so cannot be inverted.");
    }

    let n = rows;

    let mut x = A1::zeros(n);

    (0..n).rev().for_each(|k| {
        x[k] = b[k];

        // substract known terms (for j > k)
        for j in (k+1)..n {
            x[k] = x[k] - matrix[[k, j]] * x[j];
        }

        // divide by the diagonal element
        if matrix[[k, k]] == 0.0 {
            panic!("matrix is not invertible");
        } else {
            x[k] = x[k] / matrix[[k, k]];
        }

    });

    x
}