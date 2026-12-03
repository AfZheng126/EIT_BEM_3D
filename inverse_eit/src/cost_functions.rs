use crate::{C1, CTOV_TRUE_EIGENVALUES, CTOV_TRUE_EIGENVECTORS, CostGradType, CostType, ELECTRODE_LOCATIONS, INJECTION_PATTERNS_PSEUDO_INVERSE, linear_programming::solve_linear_programming_problem, qr_algorithm_complex::eigen_decomposition};
use fmm_3d::apply_matrix::get_conjugate_matrix;
use linear_system_solver::get_conjugate_vector;
use ndarray::{concatenate, s, Axis};
use num_complex::Complex64;
use structures::{A1, A2, C2, utils::complex_l2_norm};

// find the correct cost function we are trying to minimize
pub fn find_cost_function(cost_function_type: usize) -> CostType {
    let cost_function: CostType;
    match cost_function_type {
        1 => cost_function = l2_cost_function,
        2 => cost_function = ctov_error,
        3 => cost_function = spectral_cost,
        4 => cost_function = wasserstein_cost,
        _ => panic!("cost function type is not yet implemented"),
    }

    cost_function
}

// find the gradient of the chosen cost function
pub fn find_cost_function_gradient_with_respect_to_x(cost_function_type: usize) -> CostGradType {
    let cost_function_gradient: CostGradType;
    match cost_function_type {
        1 => cost_function_gradient = l2_cost_function_gradient,
        2 => cost_function_gradient = ctov_error_gradient,
        3 => cost_function_gradient = spectral_cost_gradient,
        4 => cost_function_gradient = wasserstein_cost_gradient,
        _ => panic!("cost function type is not yet implemented"),
    }

    cost_function_gradient
}

// simple average of L2^2 error of voltages
fn l2_cost_function(true_voltages: &C2, solutions_x: &C2, number_of_nodes: usize) -> f64 {

    let number_of_injection_patterns = true_voltages.shape()[1];

    let mut cost = 0.0;
    for iter_count in 0..number_of_injection_patterns {
        let true_voltage = true_voltages.column(iter_count).to_owned();
        let x = solutions_x.column(iter_count).to_owned();

        let voltage = x.slice(s![number_of_nodes..]).to_owned();

        let difference = true_voltage - voltage;
        let error = complex_l2_norm(difference.view());
        cost += error;
    }

    cost / (number_of_injection_patterns as f64)
}

// complex differential is df[v] = 2 Re(df/dz [v]), treating \bar{z} as a constant
// complex gradient is just (partial f / partial z)^*, which agrees with the real derivative
// function is sqrt{(tv-v)\bar{tv-v} + ...}, so differential is -\bar{tv-v}

// what is returned is a matrix where each column represents the gradient of a specific injection pattern
// the adjoint method then takes each column, acts on it by the differential g_p and then sums them up
fn l2_cost_function_gradient(true_voltages: &C2, solutions_x: &C2, number_of_nodes: usize) -> C2 {

    let number_of_injection_patterns = true_voltages.ncols();

    let mut gradients = C2::zeros((solutions_x.nrows(), number_of_injection_patterns));

    for iter_count in 0..number_of_injection_patterns {
        let true_voltage = true_voltages.column(iter_count).to_owned();
        let x = solutions_x.column(iter_count).to_owned();
        let voltage = x.slice(s![number_of_nodes..]).to_owned();

        let difference = true_voltage - voltage; // U_T - U

        let error = complex_l2_norm(difference.view()); // sqrt(  sum_i (U_T_i - U_i)^2 )

        let neg_difference = - difference;  // chain rule gives a negative
        let grad = concatenate(Axis(0), &[C1::zeros(number_of_nodes).view(), neg_difference.view()]).unwrap() / (error * number_of_injection_patterns as f64); // cost does not depend on gamma

        gradients.column_mut(iter_count).assign(&grad);
    }

    return gradients;
}


// compute the Frobenius norm^2 of the CtoV matrices
// sum of square difference of each entry in the matrices
fn ctov_error(true_voltage: &C2, solutions_x: &C2, number_of_nodes: usize) -> f64 {
    let voltages = solutions_x.slice(s![number_of_nodes.., ..]).to_owned();

    let injection_patterns_pseudo_inverse = INJECTION_PATTERNS_PSEUDO_INVERSE.get().expect("Not initialized");

    // compute CtoV matrices
    let new_ctov = voltages.dot(injection_patterns_pseudo_inverse); // U B^dag

    let true_ctov = true_voltage.dot(injection_patterns_pseudo_inverse);    // independent of x

    let difference = new_ctov - true_ctov;

    let frobenius_norm_squared = difference.fold(0.0, |acc, x| acc + x.norm_sqr()); // sum of all z \bar{z}

    frobenius_norm_squared
}


// cost function is Sum z_i \bar{z_i}, so differential in z is \bar{z_i}
fn ctov_error_gradient(true_voltage: &C2, solutions_x: &C2, number_of_nodes: usize) -> C2 {
    let voltages = solutions_x.slice(s![number_of_nodes.., ..]).to_owned();

    let injection_patterns_pseudo_inverse = INJECTION_PATTERNS_PSEUDO_INVERSE.get().expect("Not initialized");
    // println!("injection pattern B dag = {:?}", injection_patterns_pseudo_inverse.shape());

    // compute CtoV matrices
    let new_ctov = voltages.dot(injection_patterns_pseudo_inverse);
    let true_ctov = true_voltage.dot(injection_patterns_pseudo_inverse);
    let difference = &new_ctov - &true_ctov;
    
    // differential is B^dag (D^*)
    // gradient is then 2.0 * D * (B^dag)^*
    let temp = get_conjugate_matrix(injection_patterns_pseudo_inverse);
    let pseudo_inverse_adjoint = temp.t().to_owned();
    let gradient = difference.dot(&pseudo_inverse_adjoint) * 2.0;

    let grad = concatenate(Axis(0), &[C2::zeros((number_of_nodes, gradient.ncols())).view(), gradient.view()]).expect("unable to concat");

    grad
}

fn spectral_cost(true_voltage: &C2, solutions_x: &C2, number_of_nodes: usize) -> f64 {
    // construct the CtoV matrices
    let voltages = solutions_x.slice(s![number_of_nodes.., ..]).to_owned();

    let injection_patterns_pseudo_inverse = INJECTION_PATTERNS_PSEUDO_INVERSE.get().expect("Not initialized");

    // compute CtoV matrices
    let new_ctov = voltages.dot(injection_patterns_pseudo_inverse); // U B^dag

    let true_ctov = true_voltage.dot(injection_patterns_pseudo_inverse);    // independent of x

    // compute the eigenvectors for the spectral cost
    let eigenvectors;
    if CTOV_TRUE_EIGENVECTORS.get().is_none() {
        let eigenvalues;
        (eigenvalues, eigenvectors) = eigen_decomposition(&true_ctov);
        CTOV_TRUE_EIGENVECTORS.set(eigenvectors.clone()).unwrap();
        CTOV_TRUE_EIGENVALUES.set(eigenvalues).unwrap();
    } else {
        eigenvectors = CTOV_TRUE_EIGENVECTORS.get().expect("not initialized").clone();
    }

    // discard the first L eigenvectors that correspond to the 0 eigenvector
    let number_of_electrodes = true_ctov.nrows();
    let number_of_vectors_to_consider = number_of_electrodes * (number_of_electrodes + 1) / 2 - number_of_electrodes;
    let mut vectors_to_consider = C2::zeros((number_of_electrodes, number_of_vectors_to_consider));

    // create pairwise sum of the eigenvectors, ignoring the first eigenvector that corresponds to eigenvalue 0
    let mut column_counter = 0;
    for i in 1..number_of_electrodes {
        let v = eigenvectors.column(i).to_owned();
        for j in i..number_of_electrodes {
            let u = eigenvectors.column(j).to_owned();
            let pair_wise_sum = (&v + u) / 2.0;
            vectors_to_consider.column_mut(column_counter).assign(&pair_wise_sum);
            column_counter += 1;
        }
    }
    // apply CtoV matrices to the eigenvectors
    let real_data = true_ctov.dot(&vectors_to_consider);
    let simmulated_data = new_ctov.dot(&vectors_to_consider);

    let difference = simmulated_data - real_data;

    // sum the l2 errors
    let frobenius_norm_squared = difference.fold(0.0, |acc, x| acc + x.norm_sqr()); // sum of all z \bar{z}

    frobenius_norm_squared / (number_of_vectors_to_consider as f64)
}

// see paper on derivation of this gradient
fn spectral_cost_gradient(_true_voltage: &C2, solutions_x: &C2, number_of_nodes: usize) -> C2 {
    let voltages = solutions_x.slice(s![number_of_nodes.., ..]).to_owned();
    let injection_patterns_pseudo_inverse = INJECTION_PATTERNS_PSEUDO_INVERSE.get().expect("Not initialized");
    
    let number_of_patterns = voltages.ncols();

    let adjoint_voltages = get_conjugate_matrix(&voltages).t().to_owned();

    let number_of_electrodes = voltages.nrows();

    let temp = get_conjugate_matrix(injection_patterns_pseudo_inverse);
    let pseudo_inverse_adjoint = temp.t().to_owned();

    // get eigenvalues
    let true_eigenvalues = CTOV_TRUE_EIGENVALUES.get().expect("Eigenvalues not initialized");
    let true_eigenvectors = CTOV_TRUE_EIGENVECTORS.get().expect("not initialized").clone();

    // compute scalar coefficients
    let number_of_vectors_to_consider = number_of_electrodes * (number_of_electrodes + 1) / 2 - number_of_electrodes;
    let mut vectors_to_consider = C2::zeros((number_of_electrodes, number_of_vectors_to_consider));
    // create pairwise sum of the eigenvectors, ignoring the first eigenvector that corresponds to eigenvalue 0
    let mut column_counter = 0;
    for i in 1..number_of_electrodes {
        let v = true_eigenvectors.column(i).to_owned();
        for j in i..number_of_electrodes {
            let u = true_eigenvectors.column(j).to_owned();
            let pair_wise_sum = (&v + u) / 2.0;
            vectors_to_consider.column_mut(column_counter).assign(&pair_wise_sum);
            column_counter += 1;
        }
    }

    // compute the coefficients
    let mut column_counter = 0;
    let mut coefficients = C1::zeros(number_of_vectors_to_consider);
    for i in 1..number_of_electrodes {
        let v = true_eigenvectors.column(i).to_owned();
        let lambda_v = true_eigenvalues[i];
        for j in i..number_of_electrodes {
            let u = true_eigenvectors.column(j).to_owned();
            let lambda_u = true_eigenvalues[j];

            let pair_wise_sum = (&v + u) / 2.0;
            let conj_vector = get_conjugate_vector(&pair_wise_sum);

            let mut temp = adjoint_voltages.dot(&pair_wise_sum);
            temp = pseudo_inverse_adjoint.dot(&temp);
            let val = conj_vector.dot(&temp);

            coefficients[column_counter] = val - (lambda_v + lambda_u) / 2.0 ;
            
            column_counter += 1;
        }
    }
    // compute the final gradient
    let mut column_counter = 0;
    let mut gradient = C2::zeros((number_of_electrodes, number_of_patterns));
    for i in 1..number_of_electrodes {
        let v = true_eigenvectors.column(i).to_owned();
        for j in i..number_of_electrodes {
            let u = true_eigenvectors.column(j).to_owned();

            let pair_wise_sum = (&v + u) / 2.0;
            let conj_vector = get_conjugate_vector(&pair_wise_sum);
            let pair_wise_sum = pair_wise_sum.into_shape((number_of_electrodes, 1)).expect("dimensions do not match");
            let conj_vector = conj_vector.into_shape((1, number_of_electrodes)).expect("dimensions do not match");
            
            let mut temp = pair_wise_sum.dot(&conj_vector);
            temp = temp.dot(&pseudo_inverse_adjoint);

            gradient = gradient + temp * 2.0 * coefficients[column_counter];
            column_counter += 1;
        }
    }

    let grad = concatenate(Axis(0), &[C2::zeros((number_of_nodes, gradient.ncols())).view(), gradient.view()]).expect("unable to concat");

    grad / (number_of_vectors_to_consider as f64)
}

// compute a wasserstein cost (only works for real values for now)
fn wasserstein_cost(true_voltage: &C2, solutions_x: &C2, number_of_nodes: usize) -> f64 {
    // construct the CtoV matrices
    let voltages = solutions_x.slice(s![number_of_nodes.., ..]).to_owned();
    // let injection_patterns_pseudo_inverse = INJECTION_PATTERNS_PSEUDO_INVERSE.get().expect("Not initialized");

    // compute CtoV matrices
    // let new_ctov = voltages.dot(injection_patterns_pseudo_inverse); // U B^dag
    // let true_ctov = true_voltage.dot(injection_patterns_pseudo_inverse);    // independent of x

    // get the cost matrix representing the cost of transporting between the electrodes
    let electrode_locations = ELECTRODE_LOCATIONS.get().expect("Not initialized");
 

    let number_of_injection_patterns = true_voltage.ncols();
    let mut final_cost = 0.0;
    for k in 0..number_of_injection_patterns {
        // apply CtoV to injection pattern
        // if the injection patterns are just the ones we use to construct the CtoV, then CtoV * Pat_I = Voltages

        let simulated_voltage = voltages.column(k).to_owned();
        let true_voltage = true_voltage.column(k).to_owned();
        // println!("U = {:?}\nV = {:?}", simulated_voltage, true_voltage);

        // convert to real values
        let mut simulated_voltage = simulated_voltage.mapv(|z| z.re);
        let mut true_voltage = true_voltage.mapv(|z| z.re);
        // println!("U = {:?}\nV = {:?}", simulated_voltage, true_voltage);

        // Normalize so that they numerically sum to zero
        simulated_voltage = normalize_vector(simulated_voltage);
        true_voltage = normalize_vector(true_voltage);
        // println!("Rescaled\nU = {:?}\nV = {:?}", simulated_voltage, true_voltage);

        // take softmax to make all values positive
        let beta = 0.5;
        simulated_voltage = softmax(simulated_voltage, beta);
        true_voltage = softmax(true_voltage, beta);
        // println!("Positive\nU = {:?}\nV = {:?}", simulated_voltage, true_voltage);

        // solve linear programming problem
        let (cost, _) = solve_linear_programming_problem(simulated_voltage, true_voltage, electrode_locations, electrode_locations);

        final_cost += cost;

    }

    final_cost
}

fn wasserstein_cost_gradient(true_voltage: &C2, solutions_x: &C2, number_of_nodes: usize) -> C2 {
    // construct the CtoV matrices
    let voltages = solutions_x.slice(s![number_of_nodes.., ..]).to_owned();
    // let injection_patterns_pseudo_inverse = INJECTION_PATTERNS_PSEUDO_INVERSE.get().expect("Not initialized");

    // compute CtoV matrices
    // let new_ctov = voltages.dot(injection_patterns_pseudo_inverse); // U B^dag
    // let true_ctov = true_voltage.dot(injection_patterns_pseudo_inverse);    // independent of x

    // get the cost matrix representing the cost of transporting between the electrodes
    let electrode_locations = ELECTRODE_LOCATIONS.get().expect("Not initialized");
    let number_of_electrodes = electrode_locations.nrows();
 
    let number_of_injection_patterns = true_voltage.ncols();
    let mut total_gradient = A2::zeros((0, 1));
    for k in 0..number_of_injection_patterns {
        // apply CtoV to injection pattern
        // if the injection patterns are just the ones we use to construct the CtoV, then CtoV * Pat_I = Voltages

        let simulated_voltage = voltages.column(k).to_owned();
        let true_voltage = true_voltage.column(k).to_owned();

        // convert to real values
        let simulated_voltage = simulated_voltage.mapv(|z| z.re);
        let true_voltage = true_voltage.mapv(|z| z.re);

        // Normalize so that they numerically sum to zero
        let normalized_simulated_voltage = normalize_vector(simulated_voltage.clone());
        let normalized_true_voltage = normalize_vector(true_voltage);
        let normalization_jacobian = normalize_vector_differential(simulated_voltage);

        // take softmax to make all values positive
        let beta = 0.001;
        let source_distribution = softmax(normalized_simulated_voltage.clone(), beta);
        let target_distribution = softmax(normalized_true_voltage, beta);
        let make_positive_jacobian = softmax_differential(normalized_simulated_voltage, beta);
        // linear normalization into probability distribution
        // let (beta, _) = get_min_of_vector(&normalized_true_voltage);
        // let (source_distribution, new_beta) = linear_normalization(normalized_simulated_voltage.clone(), -beta + 1.0);
        // let (target_distribution, _) = linear_normalization(normalized_true_voltage, new_beta);
        // let make_positive_jacobian = linear_normalization_differential(normalized_simulated_voltage, new_beta);

        // solve linear programming problem
        let (_, nu) = solve_linear_programming_problem(source_distribution, target_distribution, electrode_locations, electrode_locations);
        let nu = nu.into_shape((number_of_electrodes, 1)).expect("unable to reshape nu");
        let nu_t = nu.t().to_owned();
        // perform chain rule
        let temp = make_positive_jacobian.dot(&normalization_jacobian);
        let differential = nu_t.dot(&temp);
        
        let gradient = differential.t().to_owned();
        // let gradient = gradient.to_shape(number_of_electrodes).expect("unable to recast gradient");
        total_gradient = concatenate(Axis(0), &[total_gradient.view(), gradient.view()]).expect("unable to concatenate");        
    }

    // turn real vector into complex vector
    let total_gradient = total_gradient.mapv(|x| Complex64::new(x, 0.0));

    // reshape total gradient from a (L-1)L x 1 vector into a L x (L-1) matrix
    let total_gradient = total_gradient.into_shape((number_of_electrodes, number_of_electrodes - 1)).expect("unable to reshape total gradient");

    let grad = concatenate(Axis(0), &[C2::zeros((number_of_nodes, total_gradient.ncols())).view(), total_gradient.view()]).expect("unable to concat");

    grad
}

// normalize vector so that it sums to zero
fn normalize_vector(v: A1) -> A1 {
    let n = v.dim();
    let projection = A2::eye(n) - A2::ones((n, n)) / (n as f64);
    let w = projection.dot(&v);
    w
}

fn normalize_vector_differential(v: A1) -> A2 {
    let n = v.dim();
    let projection = A2::eye(n) - A2::ones((n, n)) / (n as f64);
    projection
}

#[allow(dead_code)]
fn softmax(v: A1, beta: f64) -> A1 {
    let w = v.mapv(|x| (x * beta).exp());
    let sum = w.sum();

    w / sum
}

#[allow(dead_code)]
fn softmax_differential(v: A1, beta: f64) -> A2 {
    let n = v.dim();
    let w = softmax(v, beta);
    let mut diag = A2::eye(n);

    for k in 0..n {
        diag[[k, k]] = w[k];
    }
    let w = w.into_shape((n, 1)).expect("unable to reshape");


    let jacobian= (diag - w.dot(&w.t())) * beta;
    jacobian
}

#[allow(dead_code)]
fn linear_normalization(v: A1, beta: f64) -> (A1, f64) {
    let n = v.len();

    // --- Find min and its (first) argmin, and check uniqueness ---
    let (min_val, _argmin) = get_min_of_vector(&v);

    let shifted_by_min = min_val + beta <= 0.0;

    // --- Shifted values u_i = v_i - min + beta, and denominator S ---
    let mut u = A1::zeros(n);
    let mut s = 0.0;
    for i in 0..n {
        let ui = if shifted_by_min {
            v[i] - min_val + beta
        } else {
            v[i] + beta
        };
        u[i] = ui;
        s += ui;
    }

    // --- Probability vector ---
    let p = &u / s;

    if shifted_by_min {
        return (p, beta);
    } else {
        return (p, beta - min_val);
    }
}

#[allow(dead_code)]
fn linear_normalization_differential(v: A1, beta: f64) -> A2 {
    let n = v.len();

    // --- Find min and its (first) argmin, and check uniqueness ---
    let (min_val, argmin) = get_min_of_vector(&v);

    let shifted_by_min = min_val + beta <= 0.0;

    // --- Shifted values u_i = v_i - min + beta, and denominator S ---
    let mut u = A1::zeros(n);
    let mut s = 0.0;
    for i in 0..n {
        let ui = if shifted_by_min {
            v[i] - min_val + beta
        } else {
            v[i] + beta
        };
        u[i] = ui;
        s += ui;
    }

    // --- Probability vector ---
    let p = &u / s;

    // --- Jacobian ---
    // J_ij = (delta_ij - delta_{j,argmin}) / S
    //        - p_i * (1 - n * delta_{j,argmin}) / S
    //
    //   J = (I - 1 * e_argmin^T) / S  -  p * w^T / S
    // where w_j = 1 - n * delta_{j,argmin}.
    let mut jac = A2::zeros((n, n));

    if !shifted_by_min {
        // J = (I - p * 1^T) / S
        for i in 0..n {
            jac[[i, i]] += 1.0 / s;
            for j in 0..n {
                jac[[i, j]] -= p[i] / s;
            }
        }
    } else {
        // Term 1: (I - 1 e_argmin^T) / S
        for i in 0..n {
            jac[[i, i]] += 1.0 / s;
            jac[[i, argmin]] -= 1.0 / s;
        }
        // Term 2: - p * w^T / S
        for i in 0..n {
            let pi_over_s = p[i] / s;
            for j in 0..n {
                let w_j = if j == argmin { 1.0 - n as f64 } else { 1.0 };
                jac[[i, j]] -= pi_over_s * w_j;
            }
        }
    }

    jac
}

fn get_min_of_vector(v: &A1) -> (f64, usize) {
    let n = v.len();

    // --- Find min and its (first) argmin, and check uniqueness ---
    let mut min_val = v[0];
    let mut argmin = 0;
    // let mut argmin_unique = true;
    for i in 1..n {
        let vi = v[i];
        if vi < min_val {
            min_val = vi;
            argmin = i;
            // argmin_unique = true;
        } else if vi == min_val && i != argmin {
            // argmin_unique = false;
        }
    }

    (min_val, argmin)
}



#[allow(dead_code)]
fn print_vec_array_compact2(vec: &Vec<C1>) {
    vec.iter().enumerate().for_each(|(i, arr)| {
        let nums: Vec<String> = arr.iter().map(|x| format!("{:.16}", x)).collect();
        println!("{}: [{}]", i, nums.join(", "));
    });
}