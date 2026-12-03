use ndarray::{s, Array1, Array2, Zip};

use crate::{dot_product, dual::Dual, mat_vec_mul, qr_factorization_dual::qr_factorization};

type D1 = Array1<Dual>;
type D2 = Array2<Dual>;
type M1 = Array1<usize>;

// solve an overdetermined Ax = b by using QR decomposition.
// Let A = QR, then solve Rx = Q^Tb
// this is a square system if we remove the zero rows at the bottom
pub fn solve_least_squares_dual(a: D2, b: D1) -> D1 {
    let (q, r) = qr_factorization(a.clone());

    let (rows, cols) = a.dim();
    let smallest_dimension = rows.min(cols);
    let sub_r = r.slice(s![..smallest_dimension, ..smallest_dimension]).to_owned();
    let new_b = mat_vec_mul(&q.t().to_owned(), &b);
    let sub_new_b = new_b.slice(s![..smallest_dimension]).to_owned();
    let x = gaussian_elimination_dual(sub_r, sub_new_b);
    return x;
}

// pub fn conjugate_transpose(v: C2) -> C2 {
//     let v_transpose = v.t().to_owned();


// }

// pub fn get_conjugate_vector(v: &D1) -> D1 {
//     v.mapv(|c| c.conj())
// }

// pub fn get_conjugate_matrix(a: &D2) -> D2 {
//     a.mapv(|c| c.conj())
// }

pub fn gaussian_elimination_dual(mut matrix: D2, b: D1) -> D1 {
    let n = b.dim();
    let mut permutation_vector = M1::from_vec(Vec::from_iter(0..n));

    let mut lower_matrix = D2::eye(n);
    
    for k in 0..n {
        // find the pivot row
        let pivot_index = max_in_column(&matrix, k);

        if pivot_index != k {
            // exchange the pivot row and current row for upper matrix
            let current_row = matrix.slice(s![k, k..]).to_owned();
            let pivot_row = matrix.slice(s![pivot_index, k..]).to_owned();
            matrix.slice_mut(s![k, k..]).assign(&pivot_row);
            matrix.slice_mut(s![pivot_index, k..]).assign(&current_row);

            // exchange the pivot row and current row for lower matrix
            if k > 0 {
                let current_row = lower_matrix.slice(s![k, 0..=k-1]).to_owned();
                let pivot_row = lower_matrix.slice(s![pivot_index, 0..=k-1]).to_owned();
                lower_matrix.slice_mut(s![k, ..=k-1]).assign(&pivot_row);
                lower_matrix.slice_mut(s![pivot_index, ..=k-1]).assign(&current_row);
            }
        }

        permutation_vector.swap(k, pivot_index);

        // eliminate the other entries
        for j in k+1..n {
            lower_matrix[[j, k]] = matrix[[j, k]].clone() / matrix[[k, k]].clone();
            let t1 = matrix.slice(s![j, k..]).to_owned() - matrix.slice(s![k, k..]).to_owned() * lower_matrix[[j, k]].clone();      
            matrix.slice_mut(s![j, k..]).assign(&t1);
        }
    }

    let rhs = permute_elements(b, permutation_vector);
    let z = forward_substitution(lower_matrix, rhs);
    let x = backward_substitution(matrix, z);
    x
}

fn forward_substitution(matrix: D2, b: D1) -> D1 {
    let n = b.dim();
    let mut x = D1::zeros(n);

    x[0] = b[0].clone() / matrix[[0, 0]].clone();
    for i in 1..n {
        let temp_slice = matrix.slice(s![i, ..i]).to_owned();
        x[i] = (b[i].clone() - dot_product(&temp_slice, &x.slice(s![..i]).to_owned())) / matrix[[i,i]].clone();
    }
    x
}

fn backward_substitution(matrix: D2, b: D1) -> D1 {
    let n = b.dim();
    let mut x = D1::zeros(n);

    x[n-1] = b[n-1].clone() / matrix[[n-1, n-1]].clone();
    for i in (0..n-1).rev() {
        let temp_slice = matrix.slice(s![i, i..]).to_owned();
        x[i] = (b[i].clone() - dot_product(&temp_slice, &x.slice(s![i..]).to_owned())) / matrix[[i,i]].clone();
    }
    x
}

fn max_in_column(matrix: &D2, column_num: usize) -> usize {
    let column = matrix.slice(s![column_num.., column_num]);
    let mut max_index = 0;
    let mut max_val = Dual::zero();
    column.iter().enumerate().for_each(|(index, val)| {
        if val.get_value().re.abs() > max_val.get_value().re {
            max_index = index;
            max_val = val.clone();
        }
    });
    max_index + column_num
}

fn permute_elements(b: D1, permutation_vector: M1) -> D1 {
    let n = b.dim();
    let mut new_b = D1::zeros(n);
    Zip::from(&mut new_b).and(&permutation_vector).for_each(|k, index| {
        let val = index.clone();
        *k = b[val].clone();
    });
    new_b
}