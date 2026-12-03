use core::f64;
use std::{collections::HashMap, time::Instant};

use cem_model::{create_collocation_matrix::{create_identity_coefficients}, preconditioners::create_block_preconditioner};
use dual_numbers::dual::Dual;
use fmm_3d::apply_matrix::get_conjugate_matrix;
use libm::sqrt;
use linear_system_solver::{get_conjugate_vector, gmres_for_adjoint::get_qr_decomposition_of_adjoint_me, gmres_with_preconditioner::gmres_with_preconditioner, solve_least_squares};
use ndarray::{Axis, ShapeBuilder, concatenate, s};
use ndarray_stats::QuantileExt as _;
use num_complex::{Complex64, ComplexFloat};
use problem_inputs::{constants::NUMBER_OF_SPHERICAL_HARMONICS, problem_inputs::ProblemInputs};
use structures::{A1, A2, C1, C2, D1, interface::Interface, node::Node, triangle::Triangle, utils::complex_l2_norm};

use crate::{qr_algorithm::get_real_eigenvalues};

pub fn compute_initial_cost_and_return_matrices(interface: &Interface, list_of_nodes: &HashMap<usize, Node>, list_of_triangles: &HashMap<usize, Triangle>, problem_inputs: &ProblemInputs, 
    true_voltages: &C2, current_injections: &C2, cost_function: fn(&C1, &C1, usize) -> f64) -> (f64, C2, C2, C2, C2, C2, C1, Vec<C2>, Vec<C1>){
    
    let number_of_nodes = list_of_nodes.len();
    let number_of_current_injections = current_injections.ncols();
    let mut all_costs = vec![0.0; number_of_current_injections];
    let mut numerical_data = Vec::new();

    // first pattern
    let b = concatenate(Axis(0), &[C1::zeros(number_of_nodes).view(), current_injections.column(0).to_owned().view()]).unwrap();
    let current_true_data = &true_voltages.column(0).to_owned();

    // let time = Instant::now();
    let (x, matrix, kernal_matrix, green_matrix, diagonal, required_blocks, outer_kernal_matrix, outer_green_matrix) 
        = initial_forward_solve_with_matrices(interface, &list_of_nodes, &list_of_triangles, &problem_inputs, &b);
    // required blocks is [flux block, voltage block]
    // the matrix can now be used for the other current injections
    // evaluate the cost function
    let cost = cost_function(current_true_data, &x, number_of_nodes);
    all_costs[0] = cost;
    numerical_data.push(x);

    // iterate through the different current injection patterns
    for iter_count in 1..number_of_current_injections {
        let b = concatenate(Axis(0), &[C1::zeros(number_of_nodes).view(), current_injections.column(iter_count).to_owned().view()]).unwrap();
        let true_data = &true_voltages.column(iter_count).to_owned();
        
        // forward solve (the matrix is already built)
        let x= gmres_with_preconditioner(&matrix, b, &diagonal, &required_blocks, None);
        // evaluate the cost function
        let cost = cost_function(true_data, &x, number_of_nodes);
        all_costs[iter_count] = cost;

        // save x for latter steps
        numerical_data.push(x);
    }

    // take the average
    let mut current_cost: f64 = all_costs.iter().sum();
    current_cost = current_cost / (number_of_current_injections as f64);
    (current_cost, matrix, kernal_matrix, green_matrix, outer_kernal_matrix, outer_green_matrix, diagonal, required_blocks, numerical_data)
}

pub(crate) fn compute_initial_matrices(interface: &Interface, list_of_nodes: &HashMap<usize, Node>, list_of_triangles: &HashMap<usize, Triangle>, problem_inputs: &ProblemInputs,
    current_injections: &C2) -> (C2, C2, C2, C2, C2, C1, Vec<C2>, C2) {
    // find the outer boundary interactions
    let (outer_kernal_matrix, outer_green_matrix) = cem_model::create_collocation_matrix::create_interactions_matrix_for_outer_interface_interaction_with_itself(interface, list_of_nodes, list_of_triangles);

    // get coefficients
    let (_kernal_coefficient, identity_coefficient, _green_coefficient, _is_on_electrode) = cem_model::create_collocation_matrix::create_cem_coefficients_for_kernal_and_green(interface, list_of_nodes, list_of_triangles, &problem_inputs, None);

    // get block preconditioner
    let (diagonal, flux_block, voltage_block, q, r) = create_block_preconditioner(&interface, &identity_coefficient, &list_of_nodes, &list_of_triangles, &problem_inputs);
    let required_blocks = vec![flux_block.clone(), voltage_block.clone(), q, r];

    // create matrix 
    let (final_matrix, kernal_matrix, green_matrix) = cem_model::cem_model_with_outer_boundary_interactions(interface, list_of_nodes, list_of_triangles, problem_inputs, &outer_kernal_matrix, &outer_green_matrix);
    
    let number_of_nodes = list_of_nodes.len();
    let number_of_current_injections = current_injections.ncols();
    let mut numerical_data = C2::zeros((final_matrix.shape()[0], number_of_current_injections));

    // iterate through the different current injection patterns
    for iter_count in 0..number_of_current_injections {
        let b = concatenate(Axis(0), &[C1::zeros(number_of_nodes).view(), current_injections.column(iter_count).view()]).unwrap();
        
        // forward solve (the matrix is already built)
        let x= gmres_with_preconditioner(&final_matrix, b, &diagonal, &required_blocks, None);
        // evaluate the cost function

        // save x for latter steps
        numerical_data.column_mut(iter_count).assign(&x);
    }
    
    (final_matrix, kernal_matrix, green_matrix, outer_kernal_matrix, outer_green_matrix, diagonal, required_blocks, numerical_data)
}

pub(crate) fn initial_forward_solve_with_matrices(interface: &Interface, list_of_nodes: &HashMap<usize, Node>, list_of_triangles: &HashMap<usize, Triangle>, problem_inputs: &ProblemInputs, b: &C1) -> (C1, C2, C2, C2, C1, Vec<C2>, C2, C2) {
    let time = Instant::now();
    // find the outer boundary interactions
    let (outer_kernal_matrix, outer_green_matrix) = cem_model::create_collocation_matrix::create_interactions_matrix_for_outer_interface_interaction_with_itself(interface, list_of_nodes, list_of_triangles);

    // get coefficients
    let (_kernal_coefficient, identity_coefficient, _green_coefficient, _is_on_electrode) = cem_model::create_collocation_matrix::create_cem_coefficients_for_kernal_and_green(interface, list_of_nodes, list_of_triangles, &problem_inputs, None);

    // get block preconditioner
    let (diagonal, flux_block, voltage_block, q, r) = create_block_preconditioner(&interface, &identity_coefficient, &list_of_nodes, &list_of_triangles, &problem_inputs);
    let required_blocks = vec![flux_block.clone(), voltage_block.clone(), q, r];

    // create matrix 
    let (final_matrix, kernal_matrix, green_matrix) = cem_model::cem_model_with_outer_boundary_interactions(interface, list_of_nodes, list_of_triangles, problem_inputs, &outer_kernal_matrix, &outer_green_matrix);
    println!("\ttime to create full matrix: {:?}", time.elapsed());
    let time: Instant = Instant::now();
    let final_answer = gmres_with_preconditioner(&final_matrix, b.clone(), &diagonal, &required_blocks, None);
    println!("\ttime to perform GMRES: {:?}", time.elapsed());
    (final_answer, final_matrix, kernal_matrix, green_matrix, diagonal, required_blocks, outer_kernal_matrix, outer_green_matrix)
}

// find the "important" current injection patterns (which are likely new due to the svd decomposition) and the estimated voltages corresponding to these new patterns
pub fn find_important_patterns(voltage_data: &C2, number_of_electrodes: usize, ctov: &C2, injection_patterns: &C2) -> (C2, C2, C2) {

    let pattern_to_v = voltage_data.to_owned();

    // println!("pToV = {:?}", pattern_to_v.shape());

    // perform a svd decomposition
    let v = get_singular_vectors_from_svd_decomposition(&pattern_to_v);

    // println!("v = {:?}, injection = {:?}", v.shape(), injection_patterns.shape());

    // compute Pattern * V
    let new_patterns = injection_patterns.dot(&v);
    // let num = min(NUMBER_OF_GRADIENTS_TO_COMPUTE_IN_SVD, number_of_electrodes - 1);
    let num = number_of_electrodes - 1;
    let new_patterns = new_patterns.slice(s![.., 0..num]).to_owned();

    // find the map from new patterns to old patterns
    // it is just the adjoint since V from SVD is semi-unitary.
    let temp = v.slice(s![.., 0..number_of_electrodes - 1]);
    let backward_v_map = get_conjugate_matrix(&temp.t().to_owned());

    // compute electrode voltages at the new data
    let new_voltage_data = ctov.dot(&new_patterns);

    // convert everything to Vec<A1>
    // let mut final_new_data = Vec::new();

    // let mut final_new_patterns = Vec::new();

    // let num = min(NUMBER_OF_GRADIENTS_TO_COMPUTE_IN_SVD, number_of_electrodes - 1);
    // for i in 0..num {
    //     let pattern = new_patterns.column(i).to_owned();
    //     final_new_patterns.push(pattern);

    //     let data = new_voltage_data.column(i).to_owned();
    //     final_new_data.push(data);
    // }

    // println!("new data = {:?}", final_new_data[0]);
    // println!("new pattern = {:?}", final_new_patterns[0]);

    // std::process::exit(0x0100);

    (new_patterns, new_voltage_data, backward_v_map)
}

// compute a SVD decomposition of A = U D V^* and return V
pub(crate) fn get_singular_vectors_from_svd_decomposition(matrix: &C2) -> C2 {
    // perform a svd decomposition
    let (rows, cols) = (matrix.nrows(), matrix.ncols());
    let dmatrix = nalgebra::DMatrix::from_row_slice(rows, cols, matrix.as_slice().unwrap());

    let svd = dmatrix.svd(true, true);
    let vt = svd.v_t.unwrap();
    // println!("vt shape = {:?}", vt.shape());
    
    let data = vt.as_slice().to_vec();
    let v_t = C2::from_shape_vec((vt.nrows(), vt.ncols()).f(), data).unwrap();   
    let v = get_conjugate_matrix(&v_t);
    let v = v.t();

    v.to_owned()
}

pub(crate) fn get_pseudo_inverse(injection_patterns: &C2) -> C2 {
    // first convert injection patterns to nalgebra to compute pseudo inverse
    let (rows, cols) = (injection_patterns.nrows(), injection_patterns.ncols());
    let injection_patterns_dmatrix = nalgebra::DMatrix::from_row_slice(rows, cols, injection_patterns.as_slice().unwrap()); 
    let pseudo_inverse = injection_patterns_dmatrix.pseudo_inverse(1e-10).unwrap();

    // convert back to ndarray
    let data = pseudo_inverse.as_slice().to_vec();
    let pseudo_inverse = C2::from_shape_vec((pseudo_inverse.nrows(), pseudo_inverse.ncols()).f(), data).unwrap();

    pseudo_inverse
}

pub(crate) fn create_preconditioner_blocks(interface: &Interface, list_of_nodes: &HashMap<usize, Node>, list_of_triangles: &HashMap<usize, Triangle>, problem_inputs: &ProblemInputs) -> (C1, Vec<C2>) {
    // create preconditioner
    let identity_coefficient = create_identity_coefficients(interface, list_of_nodes, None);
    let (diagonal, flux_block, voltage_block, q, r) = create_block_preconditioner(interface, &identity_coefficient, list_of_nodes, list_of_triangles, problem_inputs);

    let required_blocks = vec![flux_block, voltage_block, q, r];

    (diagonal, required_blocks)
}


// find the minimum of the chebyshev function and return it rescaled to the interval [a, b]
pub(crate) fn find_minimum_of_chebyshev(coefficients: &A1, a: f64, b: f64) -> (f64, bool) {
    let d_coefficients = derivative_map_chebyshev_polynomials(coefficients);

    // get roots of the derivative using the colleague matrix
    let colleague_matrix = colleague_matrix(&d_coefficients);
    let real_roots = get_real_eigenvalues(&colleague_matrix);

    // check which are minimums (remove the maximums) using second derivative test
    let dd_coefficients = derivative_map_chebyshev_polynomials(&d_coefficients);
    let mut minimums = Vec::new();
    for root in real_roots {
        if evaluate_chebyshev(&dd_coefficients, root) > 0.0 {
            minimums.push(root);
        }
    }

    // what to do when there are no minimums
    if minimums.len() == 0 {
        // tell the algorithm to instead find the roots of the polynomial instead of the minimum 
        return (0.0, false);
    }

    let mut min_val = f64::MAX;
    let mut best_min = minimums[0];

    // go through the potential critical points
    for min_point in minimums {
        // evaluate the chebyshev polynomial at this point  

        // first rescale to the interval [-1, 1]
        let rescaled_root = (b - a) * (min_point + 1.0) / 2.0 + a;
        let val = evaluate_chebyshev(coefficients, min_point);
        if val < min_val {
            best_min = rescaled_root;
            min_val = val;
        }
    }

    return (best_min, true);
}

pub(crate) fn derivative_map_chebyshev_polynomials(coefficients: &A1) -> A1 {
    let n = coefficients.len();

    let derivative_mapping = construct_derivative_map_chebyshev(n);
    
    let derivative_coefficients = derivative_mapping.dot(&coefficients.slice(s![1..n]).to_owned());
    derivative_coefficients
}

pub(crate) fn construct_derivative_map_chebyshev(n: usize) -> A2 {
    // construct matrix
    let mut derivative_mapping = A2::zeros((n-1, n-1));
    for i in 1..n { // iterate over columns (first column of zeros is excluded - hence the n-1 dimension)
        if i & 1 == 1 {
            // i is odd
            let m = (i - 1) / 2;
            
            derivative_mapping[[0, i-1]] = i as f64;

            for j in 1..=m  {
                derivative_mapping[[2 * j, i-1]] = (4 * m + 2) as f64;
            }
        } else {
            // i is even
            let m = i / 2;
            for j in 0..=(m-1) {
                derivative_mapping[[2*j + 1, i-1]] = (4 * m) as f64;
            }
        }
    }

    derivative_mapping
}

// the degee 1 means the constant polynomial
pub(crate) fn fit_chebyshev_with_derivative_information(x: &Vec<f64>, y: &Vec<f64>, degree: usize, gradient: &C1) -> (A1, f64, f64) {
    let number_of_data = x.len();
    if number_of_data < degree {
        panic!("Not enough data points for the specified degree");
    }

    // scale to the interval [-1, 1]
    let mut x = A1::from_vec(x.clone());
    let mut y = y.clone();

    let conj_grad = get_conjugate_vector(&gradient.t().to_owned());
    let grad_condition = conj_grad.dot(gradient).re / complex_l2_norm(gradient.view());
    y.push(grad_condition);

    let y = A1::from_vec(y.clone());
    
    let (a, b) = (x.min().unwrap().to_owned(), x.max().unwrap().to_owned());
    x = x.mapv(|x_val| 2.0 * (x_val - a) / (b - a) - 1.0);

    // create Chebychev polynomial basis
    let mut chebyshev_polynomials = A2::zeros((number_of_data+1, degree+1));

    // generate first two orders
    for i in 0..number_of_data {
        chebyshev_polynomials[[i, 0]] = 1.0;
        chebyshev_polynomials[[i, 1]] = x[i];
    }

    // generate higher order polynomials using recurrence
    for i in 0..number_of_data {
        for n in 2..degree+1 {  // another degree due to derivative condition
            chebyshev_polynomials[[i, n]] = 2.0 * x[i] * chebyshev_polynomials[[i, n - 1]] - chebyshev_polynomials[[i, n-2]];
        }
    }

    // for the last row, also use the derivativ condition f'(a) = < grad cost(x + a grad(c)), grad(c) > which is real
    // first compute T'_i (0) 
    let mut cheby_zero = A1::zeros(degree + 1);
    cheby_zero[0] = 1.0;
    cheby_zero[1] = 0.0;

    for n in 2..degree+1 {
        cheby_zero[n] = - cheby_zero[n-2]; // 2 * 0 * T_n-1 = 0
    }

    // get the derivative map
    let derivative_cheby_map = construct_derivative_map_chebyshev(degree+1);

    chebyshev_polynomials[[degree, 1]] = 1.0;

    // go along each column.
    for i in 2..degree {
        for j in 0..degree {
            if derivative_cheby_map[[j, i]] != 0.0 {
                chebyshev_polynomials[[number_of_data, i]] += derivative_cheby_map[[j, i]] * cheby_zero[j];
            }
        }
    }

    // solve for coefficients using least squares
    let coefficients = solve_least_squares(chebyshev_polynomials, y);

    (coefficients, a, b)
}

// create the collegaue matrix
pub(crate) fn colleague_matrix(coefficients: &A1) -> A2 {
    let degree = coefficients.len() - 1;

    if degree == 1 {
        let mut c = A2::zeros((1, 1));
        c[[0, 0]] = -coefficients[0] / coefficients[1]; 
        return c;
    }

    // make sure coefficients are in monic form
    let mut scaled_coefficients = coefficients / coefficients[degree];

    // build colleague matrix
    let mut c = A2::zeros((degree, degree));
    // off diagonals for collegaue matrix
    for i in 0..degree - 1 {
        c[[i, i+1]] += 0.5;

        if i > 0 {
            c[[i, i-1]] += 0.5;
        }
    }
    if degree >= 2 {
        c[[degree - 1, degree - 2]] += 0.5;
    }

    // first two rows are special
    if degree > 1 {
        c[[0, 1]] = 1.0 / sqrt(2.0);
        c[[1, 0]] = 1.0 / sqrt(2.0);
    }

    // last row contains the coefficients
    scaled_coefficients[0] = scaled_coefficients[0] * sqrt(2.0);
    scaled_coefficients = scaled_coefficients / 2.0;

    for i in 0..degree {
        c[[degree - 1, i]] -= scaled_coefficients[i];
    }

    c
}

pub(crate) fn evaluate_chebyshev(coefficients: &A1, x: f64) -> f64 {
    let n = coefficients.shape()[0];
    
    // compute chebyshev polynomials at this point 

    if n == 1 {
        return 1.0;
    } else if n == 2 {
        return 1.0 + x;
    } else {

        // use recursion
        let mut t = A1::zeros(n);
        t[0] = 1.0;
        t[1] = x;

        for i in 2..n {
            t[i] = 2.0 * x * t[i-1] - t[i-2];
        }

        let val = coefficients.dot(&t);
        return val;
    }
}

pub fn create_small_ctov(true_voltages: &C2, current_injections: &C2) -> C2 {
    // calculate the actual CtoV matrix to approximate the voltages corresponding to these new patterns
    // Voltages = CtoV * injection patterns, so CtoV = Voltages * pinv(injection patterns)
    
    let voltages = true_voltages;

    // first convert injection patterns to nalgebra to compute pseudo inverse
    let (rows, cols) = (current_injections.nrows(), current_injections.ncols());
    let injection_patterns_dmatrix = nalgebra::DMatrix::from_row_slice(rows, cols, current_injections.as_slice().unwrap()); 
    let pseudo_inverse = injection_patterns_dmatrix.pseudo_inverse(1e-10).unwrap();

    // println!("dm:");
    // display_dm(&pseudo_inverse);

    // convert back to ndarray
    let data = pseudo_inverse.as_slice().to_vec();
    let pseudo_inverse = C2::from_shape_vec((pseudo_inverse.nrows(), pseudo_inverse.ncols()).f(), data).unwrap();
    // println!("ndarray");
    // display_matrix(&pseudo_inverse);

    let c_to_v = voltages.dot(&pseudo_inverse);
    c_to_v
}

pub(crate) fn create_adjoint_preconditioner_blocks(interface: &Interface, list_of_nodes: &HashMap<usize, Node>, list_of_triangles: &HashMap<usize, Triangle>, problem_inputs: &ProblemInputs) -> (C1, Vec<C2>) {

    // create preconditioner
    let identity_coefficient = create_identity_coefficients(interface, list_of_nodes, None);
    let (diagonal, flux_block, voltage_block, _q, _r) = create_block_preconditioner(interface, &identity_coefficient, list_of_nodes, list_of_triangles, problem_inputs);
    
    // get adjoint blocks
    let adjoint_diagonal = get_conjugate_vector(&diagonal);
    let adjoint_flux_block = get_conjugate_matrix(&flux_block.t().to_owned());
    let adjoint_voltage_block = get_conjugate_matrix(&voltage_block.t().to_owned());

    // get qr factorization of adjoint me
    let (q_block, r_block) = get_qr_decomposition_of_adjoint_me(&adjoint_diagonal, &adjoint_flux_block, &adjoint_voltage_block);

    let required_blocks = vec![adjoint_flux_block, adjoint_voltage_block, q_block, r_block];
    (adjoint_diagonal, required_blocks)
}

pub(crate) fn find_best_root(x_points: &Vec<f64>, y_points: &Vec<f64>, a: f64, b: f64, coefficients: &A1, line_type: u8) -> f64 {
    // there was no real roots, make new alpha the root of the polynomial (since the best minimum in theory is zero)
    // get roots of the derivative using the colleague matrix
    let colleague_matrix = colleague_matrix(&coefficients);
    let real_roots = get_real_eigenvalues(&colleague_matrix);
    
    // for now choose the best root
    let mut best_root = None;
    for i in 0..real_roots.len() {
        // check if this new point has already been found
        let scaled = (b - a) * (real_roots[i] + 1.0) / 2.0 + a;
        let sampled = already_sampled(scaled, x_points);
        if sampled {
            continue;
        } else {
            best_root = Some(real_roots[i]);
            break;
        }
    }
    let new_alpha;
    if let Some(root) = best_root {
        new_alpha = (b - a) * (root + 1.0) / 2.0 + a;  // rescale to original interval
    } else {
        if line_type == 1 {
            // all points have already been found, pick the largest gap 
            new_alpha = largest_gap_point(&x_points, a, b);
        } else {
            // for simple components, this usually means that the optimizer should not move a lot
            new_alpha = midpoint_of_best_interval(x_points, y_points);
        }
        
    }
    new_alpha
}

pub(crate) fn largest_gap_point(x_points: &Vec<f64>, a: f64, b: f64) -> f64 {
    let mut points = x_points.to_vec();
    points.push(a); 
    points.push(b);
    points.sort_by(|x, y| x.partial_cmp(y).unwrap());
    
    let mut largest_gap = 0.0;
    let mut best_point = (a + b) / 2.0;
    for window in points.windows(2) {
        let left = window[0];
        let right = window[1];
        let gap = right - left;
        
        if gap > largest_gap {
            largest_gap = gap;
            best_point = (left + right) / 2.0;
        }
    }
    // println!("found largest gap");
    best_point
}

pub(crate) fn already_sampled(new_point: f64, x_points: &Vec<f64>) -> bool {

    let already_sampled = x_points.iter().any(|&x| (x - new_point).abs() < 1e-8);
    if already_sampled {
        return true;
    } else {
        return false;
    }
}

pub(crate) fn midpoint_of_best_interval(x_points: &Vec<f64>, y_points: &Vec<f64>) -> f64 {
    assert!(x_points.len() >= 2);
    assert_eq!(x_points.len(), y_points.len());

    // Keep x and y paired together while sorting by x
    let mut points: Vec<(f64, f64)> = x_points
        .iter()
        .copied()
        .zip(y_points.iter().copied())
        .collect();

    points.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap());

    let mut best_midpoint = 0.5 * (points[0].0 + points[1].0);
    let mut best_score = points[0].1 + points[1].1;

    for window in points.windows(2) {
        let (x1, y1) = window[0];
        let (x2, y2) = window[1];

        let score = y1 + y2;

        if score < best_score {
            best_score = score;
            best_midpoint = 0.5 * (x1 + x2);
        }
    }
    // println!("found best midpoint");

    best_midpoint
}

// obtain the initial guess of the hessian inverses
pub(crate) fn initialize_hessian_inverses(problem_inputs: &ProblemInputs) -> (C2, C2, C2, C2, C2, C2) {
    let number_of_interfaces = problem_inputs.get_number_of_interfaces();
    let number_of_electrodes = problem_inputs.get_number_of_electrodes();

    let total_number_of_shape_parameters = (number_of_interfaces - 1) * (3 + problem_inputs::constants::NUMBER_OF_SPHERICAL_HARMONICS + 1);

    let shape_hessian_inverse = C2::eye(total_number_of_shape_parameters);
    let shape_hessian = C2::eye(total_number_of_shape_parameters);

    // these two are of double the dimension (which is fine for now)
    let contanct_impedance_hessian_inverse = C2::eye(2 * number_of_electrodes);
    let contanct_impedance_hessian = C2::eye(2 * number_of_electrodes);
    let conductivity_hessian_inverse = C2::eye(2 * number_of_interfaces);
    let conductivity_hessian = C2::eye(2 * number_of_interfaces);

    (contanct_impedance_hessian, contanct_impedance_hessian_inverse, conductivity_hessian, conductivity_hessian_inverse, shape_hessian, shape_hessian_inverse)
}

// obtain the initial guess of the hessian inverses
pub(crate) fn initialize_hessian_inverse_for_all_components(to_optimize: (bool, bool, bool), problem_inputs: &ProblemInputs) -> (C2, C2) {

    let mut number_of_paramters = 0;
    // optimize impedance
    if to_optimize.0 {
        let number_of_electrodes = problem_inputs.get_number_of_electrodes();
        number_of_paramters += 2 * number_of_electrodes;
    }

    let number_of_interfaces = problem_inputs.get_number_of_interfaces();

    // optimize conductivity
    if to_optimize.1 {
        number_of_paramters += 2 * number_of_interfaces;
    }

    // optimize shape
    if to_optimize.2 {
        let total_number_of_shape_parameters = (number_of_interfaces - 1) * (3 + problem_inputs::constants::NUMBER_OF_SPHERICAL_HARMONICS + 1);
        number_of_paramters += total_number_of_shape_parameters;
    }

    let hessian = C2::eye(number_of_paramters);
    let hessian_inverse = C2::eye(number_of_paramters);

    (hessian, hessian_inverse)
}

// update hessain inverse using Woodbury formula
pub fn update_hessian_inverse_real(old_gradient: &C1, new_gradient: &C1, mut hessian: C2, mut hessian_inverse: C2, update: &C1) -> (C2, C2) {
    let mut y = new_gradient - old_gradient;
    let s = update;
    
    // y^T(Delta x)
    let mut denomiator_term = y.dot(s);
    // if this is very close to zero, BFGS fails
    if denomiator_term.abs() < 1e-15 {
        // skip update
        return (hessian, hessian_inverse);
    }

    // check Powell conditions
    let powell_term = hessian.dot(s);
    let powell_term = s.dot(&powell_term);
    if denomiator_term.re < 0.2 * powell_term.re {
        let theta = 0.8 * powell_term / (powell_term - denomiator_term);
        y = theta * y + (1.0 - theta) * hessian.dot(s);
        denomiator_term = y.dot(s);
    }

    let number_of_parameters = hessian_inverse.shape()[0];
    let identity = C2::eye(number_of_parameters);

    // update H
    let term1 = &identity - outer_product_real(s, &y) / denomiator_term;
    let term2 = &identity - outer_product_real(&y, s) / denomiator_term;

    let temp = hessian_inverse.dot(&term2);
    let temp2 = outer_product_real(s, s) / denomiator_term;

    hessian_inverse = term1.dot(&temp) + temp2;

    // update B
    let temp2 = outer_product_real(&y, &y) / denomiator_term;
    let temp = hessian.dot(&term1);
    hessian = term2.dot(&temp) + temp2;

    (hessian, hessian_inverse)
}

// Compute outer product of two real vectors: a * b^T
fn outer_product_real(a: &C1, b: &C1) -> C2 {
    let mut result = C2::zeros((a.len(), b.len()));
    for i in 0..a.len() {
        for j in 0..b.len() {
            result[[i, j]] = a[i] * b[j];
        }
    }
    result
}

// non-holomorphic BFGS
pub fn update_hessian_inverse_complex(old_gradient: &C1, new_gradient: &C1, mut hessian: C2, mut hessian_inverse: C2, update: &C1) -> (C2, C2) {
    // get the transformation
    let number_of_parameters = update.len();

    let identity = C2::eye(number_of_parameters);

    let coordinate_transform_col_1 = concatenate(Axis(0), &[identity.view(), identity.view()]).expect("unable to concatenate");
    let block1 = Complex64::new(0.0, 1.0) * &identity;
    let block2 = Complex64::new(0.0, -1.0) * &identity;
    let coordinate_transform_col_2 = concatenate(Axis(0), &[block1.view(), block2.view()]).expect("unable to concatenate");
    let coordinate_transform = concatenate(Axis(1), &[coordinate_transform_col_1.view(), coordinate_transform_col_2.view()]).expect("unable to concatenate");

    let coordinate_transform_adjoint = get_conjugate_matrix(&coordinate_transform.t().to_owned());

    // write the differentials in the space (z, bar(z))
    let differential_diff_conj = (new_gradient - old_gradient) / 2.0; // differential is adjoint of gradient divided by 2
    let differential_diff = get_conjugate_vector(&differential_diff_conj);
    let conj_y = concatenate(Axis(0), &[differential_diff_conj.view(), differential_diff.view()]).expect("unable to concatenate");

    // map update into the space (z, bar(z))
    let update_conj = get_conjugate_vector(update);
    let s = concatenate(Axis(0), &[update.view(), update_conj.view()]).expect("unable to concatenate");

    // println!("s = {:?}", s);
    // println!("conj y = {:?}", conj_y);

    // now map to real variables
    let real_s = coordinate_transform_adjoint.dot(&s) * 0.5;
    let mut real_y = coordinate_transform_adjoint.dot(&conj_y) * 0.5;

    // println!("real s = {:?}\nreal y = {:?}", real_s, real_y);

    let mut denomiator_term = real_y.dot(&real_s);
    // println!("denomiator_term = {:?}", denomiator_term);
    // if this is very close to zero, BFGS fails
    if denomiator_term.abs() < 1e-15 {
        // skip update
        return (hessian, hessian_inverse);
    }

    // check Powell conditions
    let powell_term = hessian.dot(&real_s);
    let powell_term = real_s.dot(&powell_term);
    if denomiator_term.re < 0.2 * powell_term.re {
        let theta = 0.8 * powell_term / (powell_term - denomiator_term);
        real_y = theta * real_y + (1.0 - theta) * hessian.dot(&real_s);
        denomiator_term = real_y.dot(&real_s);
    }

    let identity = C2::eye(2 * number_of_parameters);

    let term1 = &identity - outer_product_real(&real_s, &real_y) / denomiator_term;
    let term2 = &identity - outer_product_real(&real_y, &real_s) / denomiator_term;

    let temp = hessian_inverse.dot(&term2);
    let temp2 = outer_product_real(&real_s, &real_s) / denomiator_term;

    hessian_inverse = term1.dot(&temp) + temp2;

    // update B
    let temp = hessian.dot(&term1);
    let temp2 = outer_product_real(&real_y, &real_y) / denomiator_term;
    hessian = term2.dot(&temp) + temp2;

    (hessian, hessian_inverse)
}

pub fn apply_complex_hessian_inverse_in_bfgs(hessian_inverse: &C2, gradient: &C1) -> C1 {
    // get the transformation
    let number_of_parameters = gradient.len();
    let (coordinate_transform, coordinate_transform_inverse) = get_coordinate_transform_and_inverse(number_of_parameters);

    // need to make gradient be in (z, bar(z)) space first and apply coordinate transforms
    let differential_conj = gradient / 2.0;
    let differential = get_conjugate_vector(&differential_conj);
    let d_conj = concatenate(Axis(0), &[differential_conj.view(), differential.view()]).expect("unable to concatenate");

    let mut temp = coordinate_transform_inverse.dot(&d_conj);
    temp = hessian_inverse.dot(&temp);
    temp = coordinate_transform.dot(&temp);

    let direction = temp * (-0.5);

    let final_direction = direction.slice(s![0..number_of_parameters]).to_owned();
    final_direction * 2.0 // switching from differential to gradient
}

pub(crate) fn check_if_you_should_update_hessian(new_gradient: &C1, gradient: &C1) -> bool {
    let old_norm = complex_l2_norm(gradient.view());
    if complex_l2_norm((new_gradient.clone() - gradient).view()) / old_norm > 1e-2 {
        return true;
    } else {
        return false;
    }
}

pub(crate) fn find_direction_of_descent(gradient_labels: Vec<bool>, gradients: &Vec<C1>, use_bfgs: bool, hessian_inverse: &C2) -> C1 {
    // println!("finding direction of descent");
    // println!("gradients = {:?}", gradients.len());
    // println!("hessian inverse = {:?}", hessian_inverse.shape());

    // just return the negative gradients concatenated together
    if use_bfgs == false {
        let mut full_direction = C1::zeros(0);

        for i in 0..gradients.len() {
            let grad = &gradients[i];
            // println!("grad = {:?}", grad.shape());
            full_direction = concatenate(Axis(0), &[full_direction.view(), grad.view()]).expect("unable to concatenate gradients");
        }

        return - full_direction;
    }

    // use bfgs
    let mut number_of_parameters = Vec::new();

    let mut full_real_right_hand_side = C1::zeros(0);

    for i in 0..gradient_labels.len() {
        let gradient = &gradients[i];
        let num_params = gradient.len();
        number_of_parameters.push(num_params);

        if gradient_labels[i] {
            // they are complex variables

            let (_coordinate_transform, coordinate_transform_inverse) = get_coordinate_transform_and_inverse(num_params);

            // need to make gradient be in (z, bar(z)) space first and apply coordinate transforms
            let differential_conj = gradient / 2.0;
            let differential = get_conjugate_vector(&differential_conj);
            let d_conj = concatenate(Axis(0), &[differential_conj.view(), differential.view()]).expect("unable to concatenate");
            let temp = coordinate_transform_inverse.dot(&d_conj);

            full_real_right_hand_side = concatenate(Axis(0), &[full_real_right_hand_side.view(), temp.view()]).expect("unable to concatenate gradients");
        } else {
            // they are real variables
            full_real_right_hand_side = concatenate(Axis(0), &[full_real_right_hand_side.view(), gradient.view()]).expect("unable to concatenate gradients");
        }
    }

    // apply hessian inverse
    let full_real_direction = hessian_inverse.dot(&full_real_right_hand_side);

    // break apart to map back to complex variables
    let mut full_direction = C1::zeros(0);
    let mut start_row = 0;
    for i in 0..gradient_labels.len() {
        let num_params = number_of_parameters[i];

        if gradient_labels[i] {
            // complex variables
            let direction = full_real_direction.slice(s![start_row..start_row + 2*num_params]).to_owned();
            let (coordinate_transform, _coordinate_transform_inverse) = get_coordinate_transform_and_inverse(num_params);
            let direction = - coordinate_transform.dot(&direction) * 0.5;

            let final_direction = direction.slice(s![0..num_params]).to_owned() * 2.0; // multiply by 2 as we are going back to gradient

            full_direction = concatenate(Axis(0), &[full_direction.view(), final_direction.view()]).expect("unable to concatenate gradients");
            start_row = start_row + 2 * num_params;
        } else {
            let direction = - full_real_direction.slice(s![start_row..start_row + num_params]).to_owned();
            full_direction = concatenate(Axis(0), &[full_direction.view(), direction.view()]).expect("unable to concatenate gradients");
            start_row = start_row + num_params;
        }
    }

    full_direction
}

fn get_coordinate_transform_and_inverse(number_of_parameters: usize) -> (C2, C2) {
    let identity = C2::eye(number_of_parameters);

    let coordinate_transform_col_1 = concatenate(Axis(0), &[identity.view(), identity.view()]).expect("unable to concatenate");
    let block1 = Complex64::new(0.0, 1.0) * &identity;
    let block2 = Complex64::new(0.0, -1.0) * &identity;
    let coordinate_transform_col_2 = concatenate(Axis(0), &[block1.view(), block2.view()]).expect("unable to concatenate");
    let coordinate_transform = concatenate(Axis(1), &[coordinate_transform_col_1.view(), coordinate_transform_col_2.view()]).expect("unable to concatenate");

    let coordinate_transform_inverse = get_conjugate_matrix(&coordinate_transform.t().to_owned()) * 0.5;

    (coordinate_transform, coordinate_transform_inverse)
}

// update the hessian inverse and hessian for all components at the same time
pub(crate) fn update_hessian_inverse(mut hessian: C2, mut hessian_inverse: C2, 
    gradient_labels: Vec<bool>,   // tells it what the gradients correspond to complex variables (true) or real varables (false)
    old_gradients: &Vec<C1>, new_gradients: &Vec<C1>, updates: &Vec<C1>) -> (C2, C2)  {
    
    let hessian_size = hessian.shape()[0]; // the hessian should be a square matrix

    let mut full_s = C1::zeros(hessian_size);
    let mut full_y = C1::zeros(hessian_size);

    let mut start_row = 0;
    for i in 0..gradient_labels.len() {
        let old_gradient = &old_gradients[i];
        let number_of_parameters = old_gradient.len();

        let parameters_are_complex = gradient_labels[i];

        let new_gradient = &new_gradients[i];
        let update = &updates[i];

        // println!("is complex = {:?}, num param = {:?}, old grad = {:?}, new grad = {:?}, update = {:?}", parameters_are_complex, number_of_parameters, old_gradient.shape(), new_gradient.shape(), update.shape());
        // println!("start row = {:?}", start_row);

        // determine the coordinate map
        if parameters_are_complex {
            // it is a complex variable

            let (_coordinate_transform, coordinate_transform_inverse) = get_coordinate_transform_and_inverse(number_of_parameters);

            // transform coordinates
            let differential_diff_conj = (new_gradient - old_gradient) / 2.0; // differential is adjoint of gradient divided by 2
            let differential_diff = get_conjugate_vector(&differential_diff_conj);
            let conj_y = concatenate(Axis(0), &[differential_diff_conj.view(), differential_diff.view()]).expect("unable to concatenate");

            let update_conj = get_conjugate_vector(&update);
            let s = concatenate(Axis(0), &[update.view(), update_conj.view()]).expect("unable to concatenate");

            let real_y = coordinate_transform_inverse.dot(&conj_y);
            let real_s = coordinate_transform_inverse.dot(&s);

            full_s.slice_mut(s![start_row..start_row + 2 * number_of_parameters]).assign(&real_s);
            full_y.slice_mut(s![start_row..start_row + 2 * number_of_parameters]).assign(&real_y);
            start_row = start_row + 2 * number_of_parameters;
        } else {
            // it is a real variable so the coordinate transforms are just identities
            let real_s = &update;
            let real_y = new_gradient - old_gradient;

            full_s.slice_mut(s![start_row..start_row + number_of_parameters]).assign(real_s);
            full_y.slice_mut(s![start_row..start_row + number_of_parameters]).assign(&real_y);
            start_row = start_row + number_of_parameters;
        }
    }

    let mut denomiator_term = full_y.dot(&full_s);
    // println!("denomiator_term = {:?}", denomiator_term);
    // if this is very close to zero, BFGS fails
    if denomiator_term.abs() < 1e-15 {
        // skip update
        return (hessian, hessian_inverse);
    }

    // check Powell conditions
    let powell_term = hessian.dot(&full_s);
    let powell_term = full_s.dot(&powell_term);
    if denomiator_term.re < 0.2 * powell_term.re {
        let theta = 0.8 * powell_term / (powell_term - denomiator_term);
        full_y = theta * full_y + (1.0 - theta) * hessian.dot(&full_s);
        denomiator_term = full_y.dot(&full_s);
    }

    let identity = C2::eye(hessian_size);

    let term1 = &identity - outer_product_real(&full_s, &full_y) / denomiator_term;
    let term2 = &identity - outer_product_real(&full_y, &full_s) / denomiator_term;

    let temp = hessian_inverse.dot(&term2);
    let temp2 = outer_product_real(&full_s, &full_s) / denomiator_term;

    hessian_inverse = term1.dot(&temp) + temp2;

    // update B
    let temp = hessian.dot(&term1);
    let temp2 = outer_product_real(&full_y, &full_y) / denomiator_term;
    hessian = term2.dot(&temp) + temp2;

    (hessian, hessian_inverse)
}

// get the centers for all the electrodes
pub(crate) fn get_electrode_locations(problem_inputs: &ProblemInputs) -> A2 {

    let outer_interface_param = problem_inputs.get_interface_params()[0].to_owned();
    let electrodes_per_layer = problem_inputs.get_electrodes_per_layer();

    let radius = outer_interface_param[0];
    let heights = vec![-outer_interface_param[1], outer_interface_param[1]];
    let total_number_of_electrodes = electrodes_per_layer.iter().sum();

    let mut locations = A2::zeros((total_number_of_electrodes, 3));
    let mut iter_count = 0;
    for i in 0..electrodes_per_layer.len() {
        let number_of_electrodes_in_current_layer = electrodes_per_layer[i];
        let angles = A1::linspace(0.0, 2.0 * std::f64::consts::PI, number_of_electrodes_in_current_layer + 1);
        let mut angles_vec = angles.to_vec();
        angles_vec.pop(); // pop the last element as it is cyclic
        for j in 0..number_of_electrodes_in_current_layer {
            let angle = angles_vec[j];
            locations[[iter_count, 0]] = radius * angle.cos();
            locations[[iter_count, 1]] = radius * angle.sin();
            locations[[iter_count, 2]] = heights[i];
            iter_count += 1;
        }
    }

    locations
}

pub fn convert_real_to_dual_parameters(number_of_inner_interfaces: usize, centers: Vec<A1>, spherical_harmonic_coefficients: Vec<A1>) -> (Vec<D1>, Vec<D1>) {
    // get total number of parameters
    let total_number_of_shape_parameters = number_of_inner_interfaces * (3 + NUMBER_OF_SPHERICAL_HARMONICS + 1);

    let mut new_centers = Vec::new();
    new_centers.push(D1::zeros(3)); // the outer interface
    
    let mut param_iter = 0;
    // create centers
    for i in 1..number_of_inner_interfaces+1 {
        let center_vals = centers[i].clone();
        
        let mut grad_x = C1::zeros(total_number_of_shape_parameters);
        grad_x[param_iter] += 1.0;
        let x = Dual::new(Complex64::new(center_vals[0], 0.0), grad_x);
        param_iter += 1;

        let mut grad_y = C1::zeros(total_number_of_shape_parameters);
        grad_y[param_iter] += 1.0;
        let y = Dual::new(Complex64::new(center_vals[1], 0.0), grad_y);
        param_iter += 1;

        let mut grad_z = C1::zeros(total_number_of_shape_parameters);
        grad_z[param_iter] += 1.0;
        let z = Dual::new(Complex64::new(center_vals[2], 0.0), grad_z);
        param_iter += 1;

        let center = D1::from_vec(vec![x, y, z]);
        new_centers.push(center);
    }

    let mut spherical_harmonics = Vec::new();
    // create the spherical harmonic of the outer boundary, which doesn't depend on any shape parameters
    let mut a = D1::zeros(NUMBER_OF_SPHERICAL_HARMONICS + 1);
    a[0] = Dual::one();
    spherical_harmonics.push(a);

    for i in 1..number_of_inner_interfaces+1 {
        let spherical_harmonic_vals = spherical_harmonic_coefficients[i].clone();
        
        let mut s_vec = D1::zeros(NUMBER_OF_SPHERICAL_HARMONICS + 1);
        for j in 0..(NUMBER_OF_SPHERICAL_HARMONICS + 1) {
            let mut grad = C1::zeros(total_number_of_shape_parameters);
            grad[param_iter] += 1.0;
            param_iter += 1;

            let s = Dual::new(Complex64::new(spherical_harmonic_vals[j], 0.0), grad);
            s_vec[j] = s;
        }
        spherical_harmonics.push(s_vec);
    }

    (new_centers, spherical_harmonics)
}