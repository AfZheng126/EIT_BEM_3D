use ndarray::{s, Array1, Array2, Zip};
use num_complex::Complex64;

type A1 = Array1<Complex64>;
type A2 = Array2<Complex64>;
type M1 = Array1<usize>;

pub fn guassian_elimination_complex(mut matrix: A2, b: A1) -> A1 {
    let n = b.dim();
    let mut permutation_vector = M1::from_vec(Vec::from_iter(0..n));

    let mut lower_matrix = A2::eye(n);
    
    for k in 0..n-1 {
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
            lower_matrix[[j, k]] = matrix[[j, k]] / matrix[[k, k]];
            let t1 = matrix.slice(s![j, k..]).to_owned() - lower_matrix[[j, k]] * matrix.slice(s![k, k..]).to_owned();      
            matrix.slice_mut(s![j, k..]).assign(&t1);
        }
    }

    let rhs = permute_elements(b, permutation_vector);
    let z = forward_substitution(lower_matrix, rhs);
    let x = backward_substitution(matrix, z);
    x
}


fn forward_substitution(matrix: A2, b: A1) -> A1 {
    let n = b.dim();
    let mut x = A1::zeros(n);

    x[0] = b[0] / matrix[[0, 0]];
    for i in 1..n {
        let temp_slice = matrix.slice(s![i, ..i]);
        x[i] = (b[i] - temp_slice.dot(&x.slice(s![..i]))) / matrix[[i,i]];
    }
    x
}

pub fn backward_substitution(matrix: A2, b: A1) -> A1 {
    let n = b.dim();
    let mut x = A1::zeros(n);

    x[n-1] = b[n-1] / matrix[[n-1, n-1]];
    for i in (0..n-1).rev() {
        let temp_slice = matrix.slice(s![i, i..]);
        x[i] = (b[i] - temp_slice.dot(&x.slice(s![i..]))) / matrix[[i,i]];
    }
    x
}

fn max_in_column(matrix: &A2, column_num: usize) -> usize {
    let column = matrix.slice(s![column_num.., column_num]);
    let mut max_index = 0;
    let mut max_val = 0.0;
    column.iter().enumerate().for_each(|(index, val)| {
        if val.norm() > max_val {
            max_index = index;
            max_val = (*val).norm();
        }
    });
    max_index + column_num
}

fn permute_elements(b: A1, permutation_vector: M1) -> A1 {
    let n = b.dim();
    let mut new_b = A1::zeros(n);
    Zip::from(&mut new_b).and(&permutation_vector).for_each(|k, index| {
        let val = index.clone();
        *k = b[val];
    });
    new_b
}
