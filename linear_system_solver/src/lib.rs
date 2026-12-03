
pub mod gmres;
pub mod gmres_with_preconditioner;
pub mod gmres_with_fmm_and_preconditioner;
pub mod qr_factorization;
pub mod matrix_inverse;
pub mod gmres_for_adjoint;
pub mod gmres_for_adjoint_matrix;

use gaussian_elimination::{guassian_elimination_real::gaussian_elimination_real};
use ndarray::s;
use structures::{A1, A2, C1, C2};


// solve an overdetermined Ax = b by using QR decomposition.
// Let A = QR, then solve Rx = Q^Tb
// this is a square system if we remove the zero rows at the bottom
pub fn solve_least_squares(a: A2, b: A1) -> A1 {
    let (q, r) = qr_factorization::qr_factorization(a.clone());

    let (rows, cols) = a.dim();
    let smallest_dimension = rows.min(cols);
    let sub_r = r.slice(s![..smallest_dimension, ..smallest_dimension]).to_owned();
    let new_b = q.t().dot(&b);
    let sub_new_b = new_b.slice(s![..smallest_dimension]).to_owned();
    let x = gaussian_elimination_real(sub_r, sub_new_b);
    return x;
}

// pub fn conjugate_transpose(v: C2) -> C2 {
//     let v_transpose = v.t().to_owned();


// }

pub fn get_conjugate_vector(v: &C1) -> C1 {
    v.mapv(|c| c.conj())
}

pub fn get_conjugate_matrix(a: &C2) -> C2 {
    a.mapv(|c| c.conj())
}