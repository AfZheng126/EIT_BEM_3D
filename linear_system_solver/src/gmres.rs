use std::cmp::min;

use ndarray::s;
use num_complex::Complex64;
use structures::{utils::complex_l2_norm, C1, C2};
use gaussian_elimination::guassian_elimination_complex::guassian_elimination_complex;

use crate::{get_conjugate_vector, gmres_with_fmm_and_preconditioner::apply_givens};

pub fn gmres(matrix: &C2, b: &C1) -> C1 {
    let (m1, m2) = matrix.dim();
    let mut x_vector = C1::zeros(m1);
    
    let tol = problem_inputs::constants::GMRES_TOL;
    let restart = min(problem_inputs::constants::RESTART, m1 + 1);
    let max_number_of_restarts = problem_inputs::constants::MAX_NUMBER_OF_RESTARTS;
    
    let max_iter = m2;
    let mut done_restarting = false;
    let mut restart_count = 0;

    let b_norm = complex_l2_norm(b.view());

    while done_restarting == false {
        restart_count += 1;

        // initialize
        // println!("restart count: {:?}", restart_count);
        let r0 = b - matrix.dot(&x_vector);
        
        let r0_norm = complex_l2_norm(r0.view());
        let mut rel_res = r0_norm / b_norm;
        println!("rel res = {:?}", rel_res);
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
            // println!("n = {:?} ----------------", n);
            let (h_temp, q_temp) = arnoldi(&matrix, &q, n);
            // println!("arnoldi, {:?}, {:?}", h_temp.shape(), q_temp.shape());
            q.slice_mut(s![.., n]).assign(&q_temp.slice(s![..,0]).to_owned());
            // println!("q is good");
            h.slice_mut(s![..n+1, n-1]).assign(&h_temp);
            // println!("arnoldi--------------\nq = {:?}\nh = {:?}", q, h);


            let (h_temp, cs_temp, c_temp) = apply_givens(h.slice(s![..n+1, n-1]).to_owned(), &cs, c.clone(), n);
            h.slice_mut(s![..n+1, n-1]).assign(&h_temp);
            cs.slice_mut(s![n-1,..]).assign(&cs_temp);
            c = c_temp;
            // println!("givens");
            // println!("givens-----------------\nh = {:?}\ncs = {:?}\nc = {:?}", h, cs, c);


            rel_res = c[n].norm() / b_norm;
            // if n == 1 {
            //     println!("rel res: {:?}", rel_res);
            // }
            done = (rel_res < tol) || (n >= restart) || (n + restart*(restart_count - 1) > max_iter);
            // done = (rel_res < tol) || (n >= restart);

        }

        // compute the solution
        let change = q.slice(s![.., 0..n]).to_owned().dot(&guassian_elimination_complex(h.slice(s![..n, ..n]).to_owned(), c.slice(s![..n]).to_owned()));
        x_vector = x_vector + &change;
        done_restarting = (rel_res < tol) || (restart * restart_count > max_iter) || (restart_count > max_number_of_restarts + 1);
        // done_restarting = (rel_res < tol) || (restart_count > max_number_of_restarts + 1);
        // std::process::exit(0x0100);
        // println!("done = {:?}, rel_res = {:?}, n = {:?}", done, rel_res, n);
    }
    println!("restart count: {:?}", &restart_count);
    x_vector
}

pub(super) fn arnoldi(matrix: &C2, q: &C2, n: usize) -> (C1, C2) {
    let (shape1, _shape2) = q.dim();
    // write_result_into_file_2(&q.slice(s![.., n-1]).to_owned(), &("test_data/comparison_test/matrix_q_".to_string() + &n.to_string() + ".txt"));

    let mut q2 = matrix.dot(&q.slice(s![.., n-1]).to_owned());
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
