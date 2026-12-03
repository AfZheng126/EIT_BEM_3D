// use ndarray::{Axis, concatenate, s};
use ndarray::{Axis, concatenate, s};
use num_complex::Complex64;
use structures::{utils::complex_l2_norm, C1, C2};
use gaussian_elimination::guassian_elimination_complex::guassian_elimination_complex;

use crate::{get_conjugate_vector, gmres_with_fmm_and_preconditioner::{apply_givens, apply_preconditioner_inverse}};


// matrix version with preconditioner
pub fn gmres_with_preconditioner(matrix: &C2, mut b: C1, 
    diagonal: &C1, required_blocks: &Vec<C2>, initial_guess: Option<C1>) -> C1 {
    
    let flux_block = &required_blocks[0];
    let voltage_block = &required_blocks[1];
    let q_block = &required_blocks[2];
    let r_block = &required_blocks[3];
    // let old_b = b.clone();
    
    // calculate M^-1 b
    b = apply_preconditioner_inverse(diagonal, &flux_block, &voltage_block, q_block, r_block, b);

    let m1 = b.dim();
    let mut x_vector;
    if initial_guess.is_some() {
        x_vector = initial_guess.unwrap();
    } else {
        x_vector = C1::zeros(m1);
    }
    
    let tol = problem_inputs::constants::GMRES_TOL;
    let restart = problem_inputs::constants::RESTART;
    let max_number_of_restarts = problem_inputs::constants::MAX_NUMBER_OF_RESTARTS;
    
    let max_iter = problem_inputs::constants::MAX_GMRES_ITERATIONS;  // if it takes more iterations, then something is wrong (like intersecting meshes)
    let mut done_restarting = false;
    let mut restart_count = 0;
    let mut total_iterations = 0;

    let b_norm = complex_l2_norm(b.view());
    let mut final_rel_res = 0.0;
    while done_restarting == false {
        restart_count += 1;

        // initialize
        let mut temp_matrix_product_result = matrix.dot(&x_vector);
        temp_matrix_product_result = apply_preconditioner_inverse(diagonal, flux_block, voltage_block, q_block, r_block, temp_matrix_product_result);

        let r0 = &b - &temp_matrix_product_result;
        let r0_norm = complex_l2_norm(r0.view());
        let mut rel_res = r0_norm / b_norm;
        let mut cs = C2::zeros((max_iter, 4));
        let mut q = C2::zeros((r0.dim(), restart + 1));
        q.slice_mut(s![.., 0]).assign(&(r0/r0_norm));
        let mut h = C2::zeros((restart + 1, restart)); // allocates the most memory since rust isn't as good as matlab at concatenation
        let mut c = C1::zeros(max_iter);
        c[0] = Complex64::new(r0_norm, 0.0);
        let mut done = false;
        let mut n = 0;
        while done == false {
            n += 1;
            let (h_temp, q_temp) = arnoldi(&matrix, &q, n, diagonal, flux_block, voltage_block, q_block, r_block);
            q.slice_mut(s![.., n]).assign(&q_temp.slice(s![..,0]).to_owned());
            h.slice_mut(s![..n+1, n-1]).assign(&h_temp);

            let (h_temp, cs_temp, c_temp) = apply_givens(h.slice(s![..n+1, n-1]).to_owned(), &cs, c.clone(), n);
            h.slice_mut(s![..n+1, n-1]).assign(&h_temp);
            cs.slice_mut(s![n-1,..]).assign(&cs_temp);
            c = c_temp;

            rel_res = c[n].norm() / b_norm;

            done = (rel_res < tol) || (n >= restart) || (n + restart*(restart_count - 1) > max_iter);
        }
        total_iterations += n;

        // compute the solution
        x_vector = x_vector + &q.slice(s![.., 0..n]).to_owned().dot(&guassian_elimination_complex(h.slice(s![..n, ..n]).to_owned(), c.slice(s![..n]).to_owned()));
        done_restarting = (rel_res < tol) || (restart * restart_count > max_iter) || (restart_count > max_number_of_restarts + 1);
        if done_restarting {
            final_rel_res = rel_res;
        }
    } 

    if final_rel_res > tol {
        println!("total iterations: {:?}, relative residual = {:?}", total_iterations, final_rel_res);
        // write_result_into_file_3(matrix, "matrix.txt");

        let c = problem_inputs::constants::PENALTY_CONSTANT;
        let number_of_electrodes = flux_block.shape()[0];
        let number_of_nodes = flux_block.shape()[1];
        let matrix_4_top = concatenate(Axis(1), &[C2::zeros((diagonal.shape()[0], diagonal.shape()[0])).view(), voltage_block.view()]).unwrap();
        let matrix_4_bot = concatenate(Axis(1), &[flux_block.view(), C2::from_elem((number_of_electrodes, number_of_electrodes), Complex64::new(c, 0.0)).view()]).unwrap();
        let mut preconditioner = concatenate(Axis(0), &[matrix_4_top.view(), matrix_4_bot.view()]).unwrap();
        for i in 0..number_of_nodes {
            preconditioner[[i, i]] = diagonal[i];
        }
        fmm_3d::apply_matrix::write_result_into_file_3(&preconditioner, "preconditioner.txt");
        fmm_3d::apply_matrix::write_result_into_file_3(&matrix, "matrix.txt");
        // write_result_into_file_4(&old_b, "b.txt");

        panic!("GMRES did not converge. There is a problem.");
    }

    x_vector
}

fn arnoldi(matrix: &C2, q: &C2, n: usize, diagonal: &C1, flux_block: &C2, voltage_block: &C2, q_block: &C2, r_block: &C2) -> (C1, C2) {
    let (shape1, _shape2) = q.dim();
    // write_result_into_file_2(&q.slice(s![.., n-1]).to_owned(), &("test_data/comparison_test/matrix_q_".to_string() + &n.to_string() + ".txt"));

    let mut q2 = matrix.dot(&q.slice(s![.., n-1]).to_owned());
    q2 = apply_preconditioner_inverse(diagonal, flux_block, voltage_block, q_block, r_block, q2);
    // write_result_into_file_2(&q2, &("test_data/comparison_test/matrix_q2_".to_string() + &n.to_string() + ".txt"));

    let mut h = C1::zeros(n+1);

    // modified Gram Schmidt
    for i in 0..n {
        let current_slice = q.slice(s![.., i]).to_owned();
        h[i] = get_conjugate_vector(&current_slice).dot(&q2);
        q2 = q2 - h[i] * &current_slice;
    }
    h[n] = Complex64::new(complex_l2_norm(q2.view()), 0.0);
    q2 = q2 / h[n];

    // convert q2 to A2
    let q2 = q2.into_shape((shape1, 1)).expect("could not convert q2 to A2");
    (h, q2)
}

// pub fn write_result_into_file_3(matrix: &C2, result_file_path: &str) {
//     let mut file = std::fs::File::create(result_file_path).expect("unable to create file");
//     let mut result_string = "".to_string();
    
//     let a = matrix.shape();
//     for i in 0..a[0] {
//         for j in 0..a[1] {
//             let data;
//             if matrix[[i, j]].im != 0.0 {
//                 data = matrix[[i, j]].to_string();
//             } else {
//                 data = matrix[[i, j]].re.to_string();
//             }

//             // let data = matrix[[i, j]].to_string();
//             result_string.push_str(&data);
//             result_string.push_str("\t");
//         }
//         result_string.push_str("\n");
//     }
//     std::io::Write::write_all(&mut file, result_string.as_bytes()).expect("Unable to write result");
// }

// pub fn write_result_into_file_4(vector: &C1, result_file_path: &str) {
//     let mut file = std::fs::File::create(result_file_path).expect("unable to create file");
//     let mut result_string = "".to_string();
    
//     let a = vector.dim();
//     for i in 0..a {
//         let data;
//             if vector[i].im != 0.0 {
//                 data = vector[i].to_string();
//             } else {
//                 data = vector[i].re.to_string();
//             }
//         result_string.push_str(&data);
//         result_string.push_str("\n");
//     }
//     std::io::Write::write_all(&mut file, result_string.as_bytes()).expect("Unable to write result");
// }