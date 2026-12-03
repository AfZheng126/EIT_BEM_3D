use libm::{atan2, cos, sin, sqrt};
use ndarray::s;
use num_complex::{Complex, Complex64};
use structures::{A2, C2};

use crate::get_conjugate_matrix;

pub fn qr_factorization(mut matrix: A2) -> (A2, A2) {
    let (m, n) = (matrix.shape()[0], matrix.shape()[1]);
    let mut q = A2::eye(m);

    // iterate over the columns
    for column_iter in 0..n {
        // check if there is an even or odd number of rows to eliminate
        let is_even = (n - column_iter - 1) % 2 == 0;   
        
        let for_loop_iterations;
        if is_even {
            for_loop_iterations = n - (n - column_iter - 1)/2;
        } else {
            for_loop_iterations = n - (n - column_iter - 2)/2;
        }

        (for_loop_iterations..n).rev().into_iter().for_each(|i| {
            if matrix[[i, column_iter]] != 0.0 {  // only need to do something if that value is not zero
                let j = n - i + column_iter;

                // Apply Givens to eliminate row i using row j
                let cs = compute_givens_real(matrix[[j, column_iter]], matrix[[i, column_iter]]);
                matrix = apply_givens_real(matrix.clone(), &cs, i, j);
                q = apply_givens_real(q.clone(), &cs, i, j);

                // Apply Givens to eliminate row j using row column_iter
                let cs = compute_givens_real(matrix[[column_iter, column_iter]], matrix[[j, column_iter]]);
                matrix = apply_givens_real(matrix.clone(), &cs, j, column_iter);
                q = apply_givens_real(q.clone(), &cs, j, column_iter);
            }
        });
        if is_even == false {
            let i = (n + column_iter)/2;
            let j = column_iter;

            if matrix[[i, column_iter]] != 0.0{
                let cs = compute_givens_real(matrix[[j, column_iter]], matrix[[i, column_iter]]);
                matrix = apply_givens_real(matrix.clone(), &cs, i, j);
                q = apply_givens_real(q.clone(), &cs, i, j);
            }
        }
    }

    let r = matrix;
    let q = q.t().to_owned();

    (q, r)
}

fn apply_givens_real(mut matrix: A2, cs: &A2, i: usize, j: usize) -> A2 {
    let new_j_row = cs[[0, 0]] * matrix.slice(s![j, ..]).to_owned() + cs[[0, 1]] * matrix.slice(s![i, ..]).to_owned();
    let new_i_row = cs[[1, 0]] * matrix.slice(s![j, ..]).to_owned() + cs[[1, 1]] * matrix.slice(s![i, ..]).to_owned();
    matrix.slice_mut(s![j,..]).assign(&new_j_row);
    matrix.slice_mut(s![i,..]).assign(&new_i_row);
    matrix
}

// get the matrix that applies Givens rotation
fn compute_givens_real(a: f64, b: f64) -> A2 {
    let r = sqrt(a * a + b * b);
    let c1;
    let c2;
    if r == 0.0 {
        c1 = 1.0;
        c2 = 0.0;
    } else {
        c1 = a / r;
        c2 = b / r;
    }

    A2::from_shape_vec((2, 2), vec![c1, c2, -c2, c1]).unwrap()
}

// given an n by m matrix, compute its QR factorization with pivoting (that works even for complex matrices)
pub fn qr_factorization_with_pivoting_complex(mut matrix: C2) -> (C2, C2, Vec<usize>) {
    let (m, n) = (matrix.shape()[0], matrix.shape()[1]);
    let mut q = C2::eye(m);

    let mut permutation: Vec<usize> = (0..n).collect(); // Start with identity permutation

    // track column norms for pivoting
    let mut col_norms: Vec<f64> = (0..n)
        .map(|j| matrix.column(j).map(|x| (x * x.conj()).re ).sum())
        .collect();

    // iterate over the columns
    for column_iter in 0..n {
        // Find column with maximum norm among remaining columns
        let mut max_norm = col_norms[column_iter];
        let mut max_idx = column_iter;
        for j in column_iter + 1..n {
            if col_norms[j] > max_norm {
                max_norm = col_norms[j];
                max_idx = j;
            }
        }

        // Swap columns if necessary
        if max_idx != column_iter {
            // Swap columns in matrix
            for row in 0..m {
                matrix.swap((row, column_iter), (row, max_idx));
            }
            // Update permutation vector
            permutation.swap(column_iter, max_idx);
            // Swap column norms
            col_norms.swap(column_iter, max_idx);
        }


        // check if there is an even or odd number of rows to eliminate
        let is_even = (n - column_iter - 1) % 2 == 0;   
        
        let for_loop_iterations;
        if is_even {
            for_loop_iterations = n - (n - column_iter - 1)/2;
        } else {
            for_loop_iterations = n - (n - column_iter - 2)/2;
        }

        (for_loop_iterations..n).rev().into_iter().for_each(|i| {
            if matrix[[i, column_iter]] != Complex::new(0.0, 0.0) {  // only need to do something if that value is not zero
                let j = n - i + column_iter;

                // Apply Givens to eliminate row i using row j
                let cs = compute_givens(matrix[[j, column_iter]], matrix[[i, column_iter]]);
                matrix = apply_givens(matrix.clone(), &cs, i, j);
                q = apply_givens(q.clone(), &cs, i, j);

                // Apply Givens to eliminate row j using row column_iter
                let cs = compute_givens(matrix[[column_iter, column_iter]], matrix[[j, column_iter]]);
                matrix = apply_givens(matrix.clone(), &cs, j, column_iter);
                q = apply_givens(q.clone(), &cs, j, column_iter);
            }
        });
        if is_even == false {
            let i = (n + column_iter)/2;
            let j = column_iter;

            if matrix[[i, column_iter]] != Complex::new(0.0, 0.0) {
                let cs = compute_givens(matrix[[j, column_iter]], matrix[[i, column_iter]]);
                matrix = apply_givens(matrix.clone(), &cs, i, j);
                q = apply_givens(q.clone(), &cs, i, j);
            }
        }

        // Update column norms for remaining columns
        if column_iter < n - 1 {
            for j in column_iter + 1..n {
                // Update norm using the newly eliminated row
                col_norms[j] -= (matrix[[column_iter, j]] * matrix[[column_iter, j]].conj()).re;
                if col_norms[j] < 0.0 {
                    col_norms[j] = 0.0;
                }
            }
        }

    }

    let r = matrix;
    let q = get_conjugate_matrix(&q.t().to_owned());

    (q, r, permutation)
}

// given an n by m matrix, compute its QR factorization (that works even for complex matrices)
pub fn qr_factorization_complex(mut matrix: C2) -> (C2, C2) {
    let (m, n) = (matrix.shape()[0], matrix.shape()[1]);
    let mut q = C2::eye(m);

    // iterate over the columns
    for column_iter in 0..n {
        // check if there is an even or odd number of rows to eliminate
        let is_even = (n - column_iter - 1) % 2 == 0;   
        
        let for_loop_iterations;
        if is_even {
            for_loop_iterations = n - (n - column_iter - 1)/2;
        } else {
            for_loop_iterations = n - (n - column_iter - 2)/2;
        }

        (for_loop_iterations..n).rev().into_iter().for_each(|i| {
            if matrix[[i, column_iter]] != Complex::new(0.0, 0.0) {  // only need to do something if that value is not zero
                let j = n - i + column_iter;

                // Apply Givens to eliminate row i using row j
                let cs = compute_givens(matrix[[j, column_iter]], matrix[[i, column_iter]]);
                matrix = apply_givens(matrix.clone(), &cs, i, j);
                q = apply_givens(q.clone(), &cs, i, j);

                // Apply Givens to eliminate row j using row column_iter
                let cs = compute_givens(matrix[[column_iter, column_iter]], matrix[[j, column_iter]]);
                matrix = apply_givens(matrix.clone(), &cs, j, column_iter);
                q = apply_givens(q.clone(), &cs, j, column_iter);
            }
        });
        if is_even == false {
            let i = (n + column_iter)/2;
            let j = column_iter;

            if matrix[[i, column_iter]] != Complex::new(0.0, 0.0) {
                let cs = compute_givens(matrix[[j, column_iter]], matrix[[i, column_iter]]);
                matrix = apply_givens(matrix.clone(), &cs, i, j);
                q = apply_givens(q.clone(), &cs, i, j);
            }
        }
    }

    let r = matrix;
    let q = get_conjugate_matrix(&q.t().to_owned());

    (q, r)
}

fn apply_givens(mut matrix: C2, cs: &C2, i: usize, j: usize) -> C2 {
    let new_j_row = cs[[0, 0]] * matrix.slice(s![j, ..]).to_owned() + cs[[0, 1]] * matrix.slice(s![i, ..]).to_owned();
    let new_i_row = cs[[1, 0]] * matrix.slice(s![j, ..]).to_owned() + cs[[1, 1]] * matrix.slice(s![i, ..]).to_owned();
    matrix.slice_mut(s![j,..]).assign(&new_j_row);
    matrix.slice_mut(s![i,..]).assign(&new_i_row);
    matrix
}

// get the matrix that applies Givens rotation
fn compute_givens(a: Complex64, b: Complex64) -> C2 {

    // first rotate so that everything is real
    let d1;
    if a.im == 0.0 {
        d1 = 0.0;
    } else {
        d1 = atan2(a.im, a.re);
    }
    let d2;
    if b.im == 0.0 {
        d2 = 0.0;
    } else {
        d2 = atan2(b.im, b.re);
    }

    let rotation1 = Complex::new(cos(d1), -sin(d1));
    let rotation2 = Complex::new(cos(d2), -sin(d2));

    let a = a * rotation1;
    let b = b * rotation2;

    // now everything is real, so just find the rotation

    let r = (a.norm_sqr() + b.norm_sqr()).sqrt();
    C2::from_shape_vec((2, 2), vec![a * rotation1/r, b * rotation2/r, -b * rotation1 / r, a * rotation2 / r]).unwrap()
}