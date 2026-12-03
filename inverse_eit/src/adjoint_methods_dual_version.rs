use std::{collections::HashMap};

use cem_model::{create_collocation_matrix::create_cem_coefficients_for_kernal_and_green};
use dual_numbers::mat_vec_mul_complex_dual;
use fmm_ad::tree_structures::TreeDual;
use ndarray::{Axis, concatenate, s};
use num_complex::Complex64;
use problem_inputs::{constants::{NUMBER_OF_SPHERICAL_HARMONICS}, problem_inputs::ProblemInputs};
use structures::{C1, C2, D1, interface::Interface, node_dual::NodeDual, node_duals_to_node, triangle_dual::TriangleDual, triangle_duals_to_triangles};

use crate::{line_search_dual_shape::l2_estimate_of_upper_bound_of_radius, utils::create_adjoint_preconditioner_blocks};


pub fn compute_shape_gradient_dual(list_of_nodes: &HashMap<usize, NodeDual>, list_of_triangles: &HashMap<usize, TriangleDual>, matrix: &C2, tree: TreeDual, interface: &Interface,
    cost_function_type: usize, problem_inputs: &ProblemInputs, injection_patterns: &C2, true_data: &C2, simulated_x: &C2, map_back: bool, map_to_old_patterns: &C2) -> C1 {
    
    // get data on the centers and max radius of the inner interfaces
    let mut interface_centers = problem_inputs.get_centers();
    // println!("problem input centers = {:?}", interface_centers);
    interface_centers.remove(0);
    let mut max_radii:Vec<f64> = Vec::new();
    let spherical_harmonics = problem_inputs.get_spherical_harmonic_coefficients();
    for i in 1..=interface_centers.len() {   // skip the outer interface
        let s = spherical_harmonics[i].clone();
        let max_radius = l2_estimate_of_upper_bound_of_radius(&s);
        max_radii.push(max_radius);
    }

    // precompute the preconditioner for the adjoint problem
    let (adjoint_diagonal, adjoint_required_blocks) = compute_adjoint_preconditioner_blocks(interface, list_of_nodes, list_of_triangles, problem_inputs);

    let number_of_parameters = (problem_inputs.get_number_of_interfaces() - 1) * (3 + NUMBER_OF_SPHERICAL_HARMONICS + 1);
    let number_of_current_injections = injection_patterns.ncols();

    let mut all_gps = vec![C2::zeros((simulated_x.nrows(), number_of_current_injections)); number_of_parameters];
    // compute all the derivatives of the constraint with respect to parameters corresponding to the new injection patterns
    for iter_count in 0..number_of_current_injections {
        let old_x = &simulated_x.column(iter_count).to_owned();

        let grad_constraint_p = compute_gradient_of_constraint_with_respect_to_shape(interface, tree.clone(), list_of_nodes, list_of_triangles, problem_inputs, old_x);

        for param_iter in 0..number_of_parameters {
            let column_to_assign = grad_constraint_p.column(param_iter).to_owned();
            let mut temp = all_gps[param_iter].to_owned();
            temp.column_mut(iter_count).assign(&column_to_assign);
            all_gps[param_iter] = temp;
        }
    }

    // now map them back to the old injection patterns
    if map_back {
        // map gradients in p to gradients corresponding to old injection patterns
        for param_iter in 0..number_of_parameters {
            let mut temp = all_gps[param_iter].to_owned(); // get the matrix corresponding to param k (each column corresponds to a different injection pattern)
            temp = temp.dot(map_to_old_patterns);
            all_gps[param_iter] = temp;
        }
    }

    let number_of_patterns;
    if map_back {
        number_of_patterns = map_to_old_patterns.shape()[1];
    } else {
        number_of_patterns = number_of_current_injections;
    }

    // compute the lambdas and the final gradients
    let all_lambda = compute_lambda(matrix, cost_function_type, true_data, &simulated_x, list_of_nodes, &adjoint_diagonal, &adjoint_required_blocks, map_back, map_to_old_patterns);
    
    // get simulated_x for old patterns
    let solution_x_for_adjoint_problem;
    if map_back {
        solution_x_for_adjoint_problem = simulated_x.dot(map_to_old_patterns).to_owned();
    } else {
        solution_x_for_adjoint_problem = simulated_x.to_owned();
    }

    let mut final_gradient = C1::zeros(number_of_parameters);
    for iter_count in 0..number_of_patterns {
        // get the correct lambda and x
        let x = solution_x_for_adjoint_problem.column(iter_count).to_owned();
        let lambda = all_lambda.column(iter_count).to_owned();

        // extract the derivative of the constraint
        let mut grad_constraint_p = C2::zeros((x.len(), number_of_parameters));
        for i in 0..number_of_parameters {
            let temp = all_gps[i].clone();  // get the ith parameter
            let temp = temp.column(iter_count); // get the iter_count row (corresponding to the current pattern)
            grad_constraint_p.column_mut(i).assign(&temp);
        }

        // perform matrix multiplication to get gradient of cost function
        let grad_constraint_p_adjoint = linear_system_solver::get_conjugate_matrix(&grad_constraint_p.t().to_owned());
        let grad_cost_p = grad_constraint_p_adjoint.dot(&lambda);

        // take real part and multiply by 2 so it is in the tangent space of a real manifold
        let gradient = grad_cost_p.mapv(|c| 2.0 * Complex64::new(c.re, 0.0));  // this is also where the 2 appears from the derivative of x^2

        final_gradient = final_gradient + gradient;
    }

    // println!("final gradient = {:?}", final_gradient);

    // std::process::exit(0x0100);
    return final_gradient;
}

fn compute_adjoint_preconditioner_blocks(interface: &Interface, list_of_nodes: &HashMap<usize, NodeDual>, list_of_triangles: &HashMap<usize, TriangleDual>, problem_inputs: &ProblemInputs) -> (C1, Vec<C2>) {

    // get non-dual list of nodes and triangles
    let list_of_nodes_real = node_duals_to_node(list_of_nodes.to_owned());
    let list_of_triangles_real = triangle_duals_to_triangles(list_of_triangles.to_owned());

    // create adjoint preconditioners
    let (adjoint_diagonal, adjoint_required_blocks) = create_adjoint_preconditioner_blocks(interface, &list_of_nodes_real, &list_of_triangles_real, problem_inputs);
    
    (adjoint_diagonal, adjoint_required_blocks)
}

// compute lambda for the adjoint problem (g_x^* \lambda = -f_x, or \lambda = (g_x^*)^-1 (-f_x))
fn compute_lambda(matrix: &C2, cost_function_type: usize, true_data: &C2, x: &C2, list_of_nodes: &HashMap<usize, NodeDual>, diagonal: &C1, required_blocks: &Vec<C2>, map_back: bool, map_to_old_patterns: &C2) -> C2 {
    // get non-dual list of nodes and triangles
    let list_of_nodes_real = node_duals_to_node(list_of_nodes.to_owned());

    let lambda = crate::adjoint_methods_matrix_version::solve_adjoint_problem_matrix_version(matrix, cost_function_type, true_data, x, &list_of_nodes_real, diagonal, required_blocks, map_back, map_to_old_patterns);

    lambda
}

// this returns a matrix of size (N+L) times (number_of_interfaces - 1) * (3 + NUMBER_OF_SPHERICAL_HARMONICS + 1) matrix
fn compute_gradient_of_constraint_with_respect_to_shape(interface: &Interface, tree: TreeDual, list_of_nodes: &HashMap<usize, NodeDual>, list_of_triangles: &HashMap<usize, TriangleDual>, problem_inputs: &ProblemInputs, x: &C1) -> C2  {
    
    // let time = std::time::Instant::now();
    // get non-dual list of nodes and triangles
    let list_of_nodes_real = node_duals_to_node(list_of_nodes.to_owned());
    let list_of_triangles_real = triangle_duals_to_triangles(list_of_triangles.to_owned());

    // define constants
    let number_of_interfaces = problem_inputs.get_number_of_interfaces();
    let contact_impedances = problem_inputs.get_contact_impedances();
    let number_of_nodes = list_of_nodes.len();
    let number_of_electrodes = problem_inputs.get_number_of_electrodes();
    let gamma = x.slice(s![0..number_of_nodes]).to_owned();
    let voltage = x.slice(s![number_of_nodes..]).to_owned();
    let sum_of_voltages = voltage.sum();

    // the coefficients do not depend on shape or center
    let (kernal_coefficient, identity_coefficient, green_coefficient, is_on_electrode) = create_cem_coefficients_for_kernal_and_green(&interface, &list_of_nodes_real, &list_of_triangles_real, problem_inputs, None);
    // println!("time to get coefficients: {:?}", time.elapsed());
    let mut u_block = C1::zeros(number_of_nodes);
    let mut scaled_identity_coefficient = identity_coefficient.clone();
    let mut scaled_kernal_coefficient = kernal_coefficient.clone();
    // only need to look at the outer boundary
    // u_block has -1 when the node is on that particular electrode and 0 if it is not on that particular electrode, so it is just equal to -U_k
    for node_id in interface.get_nodes() {      // this is nodes of the parent interface that has the boundary
        // - U_k
        let node = list_of_nodes.get(&node_id).expect("unable to find node");
        if node.on_electrode() != 0 {
            let which_electrode = (node.on_electrode() - 1) as usize;
            u_block[node_id - 1] = - voltage[which_electrode];     // - U_k for the correct k 
            scaled_identity_coefficient[node_id - 1] = scaled_identity_coefficient[node_id - 1] * contact_impedances[which_electrode];
            scaled_kernal_coefficient[node_id - 1] = scaled_kernal_coefficient[node_id - 1] * contact_impedances[which_electrode];
        }
    }
    // println!("time to scale: {:?}", time.elapsed());

    let original_tree = tree.clone();

    // compute the total number of center variables
    let total_number_of_parameters = (number_of_interfaces - 1) * (3 + NUMBER_OF_SPHERICAL_HARMONICS + 1);

    let mut gradient_of_constraint = C2::zeros((x.shape()[0], total_number_of_parameters));

    // as the outer boundary and x is fixed, the interactions of interface 0 and itself is fixed
    // the flux matrix and the voltage matrix also does not change. Hence, the voltages in x are constant
    let original_interactions= precompute_interface_interactions(interface, original_tree, number_of_interfaces, list_of_nodes, list_of_triangles, &gamma);
    // println!("time to compute interactions: {:?}", time.elapsed());
    // Compute the original Ax
    let ax = compute_ax(original_interactions.clone(), &gamma, &scaled_identity_coefficient, &scaled_kernal_coefficient, 
        &is_on_electrode, &identity_coefficient, &green_coefficient, &kernal_coefficient, &u_block, number_of_nodes, number_of_electrodes, sum_of_voltages);

    // extract the derivative from the dual
    for i in 0..x.shape()[0] {  // iterate over the rows of the jacobian
        let gradient = ax[i].get_gradient();
        for j in 0..total_number_of_parameters {    // iterate over the columns of the jacobian
            let partial_derivative = gradient[j];
            gradient_of_constraint[[i, j]] = partial_derivative;
        }
    }

    // std::process::exit(0x0100);

    // return the gradient
    gradient_of_constraint
}

// precompute interface Kernal/Green interactions for the original parameters
fn precompute_interface_interactions(interface: &Interface, mut original_tree: TreeDual, number_of_interfaces: usize, 
    list_of_nodes: &HashMap<usize, NodeDual>, list_of_triangles: &HashMap<usize, TriangleDual>, gamma: &C1) -> HashMap<(usize, usize), (D1, D1)> {

    let p = problem_inputs::constants::TERMS_IN_MULTIPOLE_EXPANSION;

    // let time = std::time::Instant::now();
    original_tree.upward_pass_for_all_interfaces_individually(list_of_nodes, list_of_triangles, &gamma, p, interface);
    // println!("time for upward pass: {:?}", time.elapsed());

    let mut original_interactions = HashMap::new(); // keys are (i, j), which is interface i is the target and interface j is the source, values are (kernal, green)
    for target_interface_id in 0..number_of_interfaces {
        let (target_interface, _) = interface.get_interface(target_interface_id, 0);

        for source_interface_id in 0..number_of_interfaces {
            let (source_interface, _) = interface.get_interface(source_interface_id, 0);
            if target_interface_id == 0 && source_interface_id == 0 { // the interaction between the outer interface and itself can be ignored as they are independent of the shaper parameters of the inner interfaces
                continue;
            }
            // compute the interaction
            // let time = std::time::Instant::now();
            let (kernal, green) = original_tree.downward_pass_between_interfaces(list_of_nodes, list_of_triangles, &gamma, p, &source_interface, &target_interface);
            // println!("time to compute interaction between {:?} and {:?}: {:?}", target_interface_id, source_interface_id, time.elapsed());
            original_interactions.insert((target_interface_id, source_interface_id), (kernal, green));
        }
    }

    original_interactions
}

// Apply the constraint Ax (-b is independent of the shape parameters)
fn compute_ax(interactions: HashMap<(usize, usize), (D1, D1)>, gamma: &C1, scaled_identity_coefficient: &C1, scaled_kernal_coefficient: &C1, is_on_electrode: &C2, 
    identity_coefficient: &C1, green_coefficient: &C1, kernal_coefficient: &C1, u_block: &C1, number_of_nodes: usize, number_of_electrodes: usize, sum_of_voltages: Complex64) -> D1 {

    let c = problem_inputs::constants::PENALTY_CONSTANT;
    
    // first sum all the contributions of the kernal and green matrices
    let mut full_green = D1::zeros(number_of_nodes);
    let mut full_kernal = D1::zeros(number_of_nodes);

    for (_key, values) in interactions {
        full_kernal = full_kernal + values.0.clone();
        full_green = full_green + values.1.clone();
    }

    // scale by the coefficients
    let a_gamma = full_kernal.clone() * scaled_kernal_coefficient.clone() + full_green * green_coefficient.clone() + u_block.clone() + scaled_identity_coefficient.clone() * gamma;
    // compute current conditions
    let current = mat_vec_mul_complex_dual(is_on_electrode, &(full_kernal * kernal_coefficient.clone() + identity_coefficient.clone() * gamma)) + C1::from_elem(number_of_electrodes, sum_of_voltages * c);
    let ax = concatenate(Axis(0), &[a_gamma.view(), current.view()]).unwrap();

    ax
}