use fmm_3d::apply_matrix::get_conjugate_matrix;
use ndarray::s;
use num_complex::Complex64;
use problem_inputs::constants::QR_TOL;
use structures::{C1, C2};

// compute the eigenvalues / eigenvectors of a matrix
pub fn eigen_decomposition(matrix: &C2) -> (C1, C2) {
    let n = matrix.nrows();

    if n == 0 {
        return (C1::zeros(0), C2::zeros((0, 0)));
    }
    if n == 1 {
        let eigenvalues = C1::from_vec(vec![matrix[[0, 0]]]);
        let eigenvectors = C2::eye(1);
        return (eigenvalues, eigenvectors);
    }

    // Store Q for A = Q * T * Q^*
    let q_acc = C2::eye(n);

    // Run the shifted QR algorithm, accumulating Q.
    let (t_final, q_final) = qr_algorithm_with_q(matrix, &q_acc);

    // Diagonal of T_final = eigenvalues.
    let eigenvalues: C1 = (0..n)
        .map(|i| t_final[[i, i]])
        .collect::<Vec<_>>()
        .into();

    // Compute eigenvectors of T_final (upper triangular) by back-substitution, then map them back through Q_final.
    let eigenvectors = eigenvectors_from_schur(&t_final, &q_final);

    // sort eigenvalues and eigenvectors by norm
    let (eigenvalues, eigenvectors) = sort_by_eigenvalue_norm(&eigenvalues, &eigenvectors);

    (eigenvalues, eigenvectors)
}

// Compute eigenvectors of A given A = Q * T * Q^H with T upper triangular.
// For each eigenvalue lambda = T[k, k], solve (T - lambda I) y = 0 by back-substitution
// Then the eigenvector of A is x = Q y.
fn eigenvectors_from_schur(t: &C2, q: &C2) -> C2 {
    let n = t.nrows();
    let mut evecs = C2::zeros((n, n));

    for k in 0..n {
        let lambda = t[[k, k]];

        let mut y = vec![Complex64::new(0.0, 0.0); n];
        y[k] = Complex64::new(1.0, 0.0);

        // Back-substitution.
        for j in (0..k).rev() {
            let mut sum = Complex64::new(0.0, 0.0);
            for i in (j + 1)..=k {
                sum += t[[j, i]] * y[i];
            }

            let denom = t[[j, j]] - lambda;
            if denom.norm() < 1e-14 {
                // Repeated / nearly-repeated eigenvalue: avoid division by a tiny number. A more robust routine would perturb lambda.
                y[j] = Complex64::new(0.0, 0.0);
            } else {
                y[j] = -sum / denom;
            }
        }

        // normalize

        // x = Q * y  (column k of the output).
        for i in 0..n {
            let mut sum = Complex64::new(0.0, 0.0);
            for j in 0..n {
                sum += q[[i, j]] * y[j];
            }
            evecs[[i, k]] = sum;
        }
    }

    evecs
}

// qr algorithm with single shift for finding eigenvalues of a complex matrix
fn qr_algorithm_with_q(matrix: &C2, q: &C2) -> (C2, C2) {
    let nrows = matrix.nrows();
    let mut m_k = matrix.clone();
    let mut q_acc = q.clone();

    if nrows <= 1 { // it is a 1x1 block
        return (m_k, q_acc);
    }

    let mut iter_count = 0;
    let mut active = nrows; // the size of the submatrix we are working on

    // iterate 
    while active > 1 && iter_count < 1000 {
        iter_count += 1;

        if check_converged(&m_k, active) {
            active -= 1;
            continue;
        }
   
        // get the double shifts
        let (trace, discriminant) = get_trace_dis(&m_k, active);
        let sqrt_dis = discriminant.sqrt();
        let shift1 = (trace + sqrt_dis) / 2.0;
        let shift2 = (trace - sqrt_dis) / 2.0;
         
        // Wiklkinson shift: choose the root closer to the bottom right entry of the active matrix
        let d = m_k[[active - 1, active - 1]];
        let shift = if (shift1 - d).norm() < (shift2 - d).norm() {
            shift1
        } else {
            shift2
        };

        // Shifted QR step on the active block
        let q_small;
        (m_k, q_small) = perform_shifted_qr(&m_k, active, shift);

        // apply the small Q into the accumulator
        q_acc = apply_q_to_accumulator(&q_acc, q_small, active);
    }
    (m_k, q_acc)
}

// Multiply the first `active` columns of q_acc on the right by q_small:
//     q_acc <- q_acc * block_diag(q_small, I)
// Keeps A_original = q_acc * m_k * q_acc^H intact after each QR step.
fn apply_q_to_accumulator(q_acc: &C2, q_small: C2, active: usize) -> C2 {

    // determine which method to use.
    let mut result;
    let n = q_acc.nrows();
    if active > n - active {
        let mut temp = C2::eye(n);
        temp.slice_mut(s![0..active, 0..active]).assign(&q_small);
        result = q_acc.dot(&temp);
    } else {
        result = q_acc.clone();
        let block = q_acc.slice(s![.., 0..active]).to_owned();
        let block = block.dot(&q_small);
        result.slice_mut(s![.., 0..active]).assign(&block);
    }

    result
}


fn perform_shifted_qr(matrix: &C2, active: usize, shift: Complex64) -> (C2, C2) {
    let mut m = matrix.clone();
    // println!("shift = {:?}", shift);

    // Extract the active block.
    let block = m.slice(s![0..active, 0..active]).to_owned();
    
    let eye = C2::eye(active);
    // shift
    let shifted_block = block - &eye * shift;

    let (q_small, r_small) = linear_system_solver::qr_factorization::qr_factorization_complex(shifted_block.clone());

    // Unshift
    let new_block = r_small.dot(&q_small) + &eye * shift;

    // Write back
    m.slice_mut(s![0..active, 0..active]).assign(&new_block);
    let b = m.slice(s![0..active, active..]);
    let qq = get_conjugate_matrix(&q_small.t().to_owned());
    let temp = qq.dot(&b);
    m.slice_mut(s![0..active, active..]).assign(&temp);

    (m, q_small)
}

// helper function for trace, discriminant, and determinant
fn get_trace_dis(matrix: &C2, active: usize) -> (Complex64, Complex64) {
    let a = matrix[[active-2, active-2]];
    let b = matrix[[active-2, active-1]];
    let c = matrix[[active-1, active-2]];
    let d = matrix[[active-1, active-1]];
    
    let trace = a + d;
    let determinant = a * d - b * c;
    let discriminant = trace * trace - 4.0 * determinant;

    (trace, discriminant)
}

fn check_converged(matrix: &C2, active: usize) -> bool {
    if active < 2 {
        return false;
    }

    for i in 0..active - 1 {
        if matrix[[active - 1, i]].norm() > QR_TOL {
            return false;
        }
    }
    true
}

fn sort_by_eigenvalue_norm(eigenvalues: &C1, eigenvectors: &C2) -> (C1, C2) {
    let n = eigenvalues.len();
    assert_eq!(eigenvectors.ncols(), n, "eigenvectors must have one column per eigenvalue");

    // Build an index vector [0, 1, 2, ..., n-1] and sort it by |lambda|.
    let mut indices: Vec<usize> = (0..n).collect();
    indices.sort_by(|&i, &j| {
        eigenvalues[i]
            .norm()
            .partial_cmp(&eigenvalues[j].norm())
            .unwrap_or(std::cmp::Ordering::Equal)
    });

    // Build the sorted eigenvalues.
    let sorted_vals: C1 = indices
        .iter()
        .map(|&i| eigenvalues[i])
        .collect::<Vec<_>>()
        .into();

    // Build the sorted eigenvectors by copying columns in the new order.
    let mut sorted_vecs = C2::zeros(eigenvectors.raw_dim());
    for (new_col, &old_col) in indices.iter().enumerate() {
        sorted_vecs
            .column_mut(new_col)
            .assign(&eigenvectors.column(old_col));
    }

    (sorted_vals, sorted_vecs)
}