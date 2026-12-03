use std::{cmp::min, collections::HashMap};

use fmm_3d::{apply_matrix::apply_full_matrix, tree_structures::Tree};
use libm::{atan2, cos, sin};
use ndarray::{Zip, s};
use num_complex::{Complex, Complex64};
use problem_inputs::problem_inputs::ProblemInputs;
use structures::{node::Node, triangle::Triangle, utils::complex_l2_norm, C1, C2};
use gaussian_elimination::guassian_elimination_complex::{self};

use crate::get_conjugate_vector;

// preconditioner is only for block matrix
pub fn gmres_with_fmm_and_preconditioner(mut tree: Tree, kernal_coefficient: &C1, identity_coefficient: &C1, green_coefficient: &C1, is_on_electrode: &C2, 
    list_of_nodes: &HashMap<usize, Node>, list_of_triangles: &HashMap<usize, Triangle>, nodes_on_outer_boundary: &Vec<usize>, problem_inputs: &ProblemInputs, mut b: C1, 
    diagonal: &C1, required_blocks: &Vec<C2>, initial_guess: Option<C1>) -> C1 {

    let flux_block = &required_blocks[0];
    let voltage_block = &required_blocks[1];
    let q_block = &required_blocks[2];
    let r_block = &required_blocks[3];


    // calculate M^-1 b
    b = apply_preconditioner_inverse(diagonal, &flux_block, &voltage_block, q_block, r_block, b);
    // write_result_into_file_4(&b, "b.txt");

    let m1 = b.dim();
    let mut x_vector;
    if initial_guess.is_some() {
        x_vector = initial_guess.unwrap();
    } else {
        x_vector = C1::zeros(m1);
    }
    
    let tol = problem_inputs::constants::GMRES_TOL;
    let restart = min(problem_inputs::constants::RESTART, m1 + 1);
    let max_number_of_restarts = problem_inputs::constants::MAX_NUMBER_OF_RESTARTS;
    
    let max_iter = m1;
    let mut done_restarting = false;
    let mut restart_count = 0;

    println!("starting gmres");
    let b_norm = complex_l2_norm(b.view());
    
    while done_restarting == false {
        restart_count += 1;

        // initialize
        // println!("restart count: {:?}", restart_count);
        let time = std::time::Instant::now();
        let mut temp_matrix_product_result;
        (tree, temp_matrix_product_result) = apply_full_matrix(tree, &nodes_on_outer_boundary, kernal_coefficient, identity_coefficient, green_coefficient, is_on_electrode, &x_vector, 
            list_of_nodes, list_of_triangles, problem_inputs);
        // let time_taken = time.elapsed().as_secs_f64();
        temp_matrix_product_result = apply_preconditioner_inverse(diagonal, flux_block, voltage_block, q_block, r_block, temp_matrix_product_result);
        println!("applying matrix duration: {:?}", time.elapsed());

        let r0 = &b - &temp_matrix_product_result;
        let r0_norm = complex_l2_norm(r0.view());
        let mut rel_res = r0_norm / b_norm;
        println!("rel_res: {:?}", rel_res);
        let mut cs = C2::zeros((restart, 4));
        let mut q = C2::zeros((r0.dim(), restart + 1));
        q.slice_mut(s![.., 0]).assign(&(r0/r0_norm));
        let mut h = C2::zeros((restart + 1, restart)); // allocates the most memory since rust isn't as good as matlab at concatenation
        let mut c = C1::zeros(restart + 1);
        c[0] = Complex64::new(r0_norm, 0.0);
        let mut done = false;
        let mut n = 0;

        while done == false {
            n += 1;
            let h_temp;
            let q_temp;
            (tree, h_temp, q_temp) = arnoldi(tree, nodes_on_outer_boundary, kernal_coefficient, identity_coefficient, green_coefficient, is_on_electrode, list_of_nodes, list_of_triangles, &q, n, problem_inputs, 
                diagonal, flux_block, voltage_block, q_block, r_block);
            q.slice_mut(s![.., n]).assign(&q_temp.slice(s![..,0]).to_owned());
            h.slice_mut(s![..n+1, n-1]).assign(&h_temp);

            let (h_temp, cs_temp, c_temp) = apply_givens(h.slice(s![..n+1, n-1]).to_owned(), &cs, c.clone(), n);
            h.slice_mut(s![..n+1, n-1]).assign(&h_temp);
            cs.slice_mut(s![n-1,..]).assign(&cs_temp);
            c = c_temp;

            rel_res = c[n].norm() / b_norm;
            // if n == 1 {
            //     println!("rel res: {:?}", rel_res);
            // }
            done = (rel_res < tol) || (n >= restart) || (n + restart*(restart_count - 1) > max_iter);
            if done {
                println!("final rel res = {:?}", rel_res);
            }
        }

        // compute the solution
        // let (h_q, h_r) = qr_factorization_complex(h.slice(s![..n, ..n]).to_owned());
        // let temp = get_conjugate_matrix(&h_q.t().to_owned()).dot(&c.slice(s![..n]).to_owned());
        // let change = guassian_elimination_complex::backward_substitution(h_r, temp);

        let change2 = guassian_elimination_complex::guassian_elimination_complex(h.slice(s![..n, ..n]).to_owned(), c.slice(s![..n]).to_owned());

        // println!("change1 = {:?}\nchange2 = {:?}", change, change2);

        x_vector = x_vector + &q.slice(s![.., 0..n]).to_owned().dot(&change2);
        done_restarting = (rel_res < tol) || (restart * restart_count > max_iter) || (restart_count > max_number_of_restarts + 1);
    }
    println!("restart count: {:?}", &restart_count);
    x_vector
}

fn arnoldi(mut tree: Tree, nodes_on_outer_boundary: &Vec<usize>, kernal_coefficient: &C1, identity_coefficient: &C1, green_coefficient: &C1, is_on_electrode: &C2, list_of_nodes: &HashMap<usize, Node>, list_of_triangles: &HashMap<usize, Triangle>, 
    q: &C2, n: usize, problem_inputs: &ProblemInputs, diagonal: &C1, flux_block: &C2, voltage_block: &C2, q_block: &C2, r_block: &C2) -> (Tree, C1, C2) {
    
    let (shape1, _shape2) = q.dim();
    // write_result_into_file_2(&q.slice(s![.., n-1]).to_owned(), &("test_data/comparison_test/fmm_q_".to_string() + &n.to_string() + ".txt"));

    let mut q2;
    (tree, q2) = apply_full_matrix(tree, nodes_on_outer_boundary, kernal_coefficient, identity_coefficient, green_coefficient, is_on_electrode, &q.slice(s![.., n-1]).to_owned(), list_of_nodes, list_of_triangles, problem_inputs);
    
    q2 = apply_preconditioner_inverse(diagonal, flux_block, voltage_block, q_block, r_block, q2);

    // write_result_into_file_2(&q2, &("test_data/comparison_test/fmm_q2_".to_string() + &n.to_string() + ".txt"));
    // std::process::exit(0x0100);

    let mut h = C1::zeros(n+1);

    // modified Gram Schmidt
    for i in 0..n {
        let current_slice = q.slice(s![.., i]).to_owned();
        h[i] = get_conjugate_vector(&current_slice).dot(&q2);
        q2 = q2 - h[i] * current_slice;
    }
    h[n] = Complex64::new(complex_l2_norm(q2.view()), 0.0);
    // println!("n: {:?}, h[n]: {:?}", n, h[n]);
    // normalize q2
    q2 = q2 /  h[n];

    // convert q2 to C2
    let q2 = q2.into_shape((shape1, 1)).expect("could not convert q2 to C2");
    (tree, h, q2)
}

// pseudo inverse of a diagonal matrix
pub fn apply_preconditioner_inverse(diagonal: &C1, flux_block: &C2, voltage_block: &C2, q: &C2, r: &C2, mut x: C1) -> C1 {
    let number_of_nodes = diagonal.shape()[0];
    let number_of_electrodes = q.shape()[0];

    // first step: zero out flux block
    let scaled = Zip::from(x.slice(s![..number_of_nodes]))
        .and(diagonal)
        .map_collect(|&xi, &d| xi / d);
    let mut x_e = x.slice_mut(s![number_of_nodes..]);
    x_e -= &flux_block.dot(&scaled);

    // second step: Multiply lower right block by Q^* to make it upper triangular
    let q_h = q.mapv(|c| c.conj()).reversed_axes();
    let x_e = x.slice(s![number_of_nodes..]);
    let new_x = q_h.dot(&x_e);
    x.slice_mut(s![number_of_nodes..]).assign(&new_x);

    // third step: Make upper triangular matrix into a diagonal matrix
    (0..number_of_electrodes).rev().for_each(|i| {
        for j in 0..number_of_nodes {
            x[j] = x[j] - (voltage_block[[j, i]] / r[[i, i]]) * x[number_of_nodes + i]; 
        }
        for j in number_of_nodes..(number_of_nodes + i) {
            x[j] = x[j] - (r[[j-number_of_nodes, i]] / r[[i, i]]) * x[number_of_nodes + i];
        }
    });

    // fourth step: Make diagonal the identity by scaling
    for i in 0..number_of_nodes {
        x[i] = x[i] / diagonal[i];
    }
    for i in 0..number_of_electrodes {
        x[number_of_nodes + i] = x[number_of_nodes + i] / r[[i, i]];
    }

    x
}

pub(crate) fn apply_givens(mut h: C1, cs: &C2, mut c: C1, n: usize) -> (C1, C1, C1) {
    // apply all the previous Givens rotation to the nth column of H with entries h
    for i in 0..n-1 {
        let temp = h[i] * cs[[i, 0]] + h[i+1] * cs[[i, 1]];
        h[i+1] = h[i] * cs[[i, 2]] + h[i+1] * cs[[i, 3]];
        h[i] = temp;
    }

    // compute the new Givens rotation to eliminate H(n+1, n)
    let csn = compute_givens(h[n-1], h[n]);

    // zero out H(n+1, n)
    h[n-1] = h[n-1] * csn[[0, 0]] + h[n] * csn[[0, 1]];
    h[n] = Complex64::new(0.0, 0.0);

    //update the right hand side vector
    c[n] = c[n-1] * csn[[1, 0]];
    c[n-1] = c[n-1] * csn[[0, 0]];
    let csn = C1::from_vec(vec![csn[[0, 0]], csn[[0, 1]], csn[[1, 0]], csn[[1, 1]]]);

    (h, csn, c)
}

fn compute_givens(a: Complex64, b: Complex64) -> C2 {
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

    let r = (a.norm_sqr() + b.norm_sqr()).sqrt();
    C2::from_shape_vec((2, 2), vec![a * rotation1/r, b * rotation2/r, -b * rotation1 / r, a * rotation2 / r]).unwrap()
}