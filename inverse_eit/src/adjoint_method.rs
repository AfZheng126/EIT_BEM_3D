
use std::{collections::HashMap, time::Instant};

use cem_model::{create_collocation_matrix::create_cem_coefficients_for_kernal_and_green};
use fmm_3d::tree_structures::Tree;
use ndarray::{concatenate, s, Axis};
use num_complex::{Complex64};
use problem_inputs::{constants::{self, ADJOINT_DELTA, FINITE_DIFFERENCE_CONVERGENCE_CRITERIA, NUMBER_OF_SPHERICAL_HARMONICS}, problem_inputs::ProblemInputs};

use crate::C1;
use structures::{A1, A2, C2, I2, interface::Interface, node::Node, triangle::Triangle, utils::complex_l2_norm};


// pub fn compute_gradient_of_cost_function_with_respect_to_center(interface: &Interface, tree: Tree, cost_function_type: usize, true_data: &C1, x: &C1,
//     list_of_nodes: &HashMap<usize, Node>, list_of_triangles: &HashMap<usize, Triangle>, array_of_nodes: &A2, array_of_triangles: &I2, problem_inputs: &ProblemInputs) -> C1 {

//     // compute lambda from adjoint problem (g_x^* \lambda = -f_x, or \lambda = (g_x^*)^-1 (-f_x))
//     let lambda = solve_adjoint_problem(interface, tree.clone(), cost_function_type, true_data, x, list_of_nodes, list_of_triangles, problem_inputs);
    
//     // compute the gradient of the constraint with respect to p
//     let grad_constraint_p = constraint_gradient_with_respect_to_center(interface, tree.clone(), list_of_nodes, list_of_triangles, array_of_nodes, array_of_triangles, problem_inputs, x, &lambda);
    
//     // now f_p = 2 Re(<lambda, g_p>) where the inner product is the complex inner product

//     // perform matrix multiplication to get gradient of cost function
//     let grad_constraint_p_adjoint = get_conjugate_matrix(&grad_constraint_p.t().to_owned()); 
//     // this makes it the complex conjugate of the derivative, which lies in the cotangent space, its dimension is now dim(p) X dim(x)
//     let grad_cost_p = grad_constraint_p_adjoint.dot(&lambda);   // perform dot product
//     // dimension is now dim(p) x dim(1)

//     // let grad_cost_p = get_conjugate_vector(&grad_cost_p);

//     // take real part and multiply by 2 so it is in the tangent space of a real manifold
//     let real_part = grad_cost_p.mapv(|c| 2.0 * Complex64::new(c.re, 0.0));  // this is also where the 2 appears from the derivative of x^2

//     real_part
// }

// pub fn compute_gradient_of_cost_function_with_respect_to_spherical_harmonics(interface: &Interface, tree: Tree, cost_function_type: usize, true_data: &C1, x: &C1,
//     list_of_nodes: &HashMap<usize, Node>, list_of_triangles: &HashMap<usize, Triangle>, array_of_nodes: &A2, array_of_triangles: &I2, problem_inputs: &ProblemInputs) -> C1 {

//     // compute lambda from adjoint problem
//     let lambda = solve_adjoint_problem(interface, tree.clone(), cost_function_type, true_data, x, list_of_nodes, list_of_triangles, problem_inputs);

//     // compute the gradient of the constraint with respect to p
//     let grad_constraint_p = constraint_gradient_with_respect_to_spherical_harmonics(interface, tree.clone(), list_of_nodes, list_of_triangles, array_of_nodes, array_of_triangles, problem_inputs, x, &lambda);

//     // perform matrix multiplication to get gradient of cost function
//     let grad_constraint_p_adjoint = get_conjugate_matrix(&grad_constraint_p.t().to_owned());
//     let grad_cost_p = grad_constraint_p_adjoint.dot(&lambda);

//     grad_cost_p
// }

// pub fn compute_gradient_of_cost_function_with_respect_to_electric_conductivities(interface: &Interface, tree: Tree, cost_function_type: usize, true_data: &C1, x: &C1,
//     list_of_nodes: &HashMap<usize, Node>, list_of_triangles: &HashMap<usize, Triangle>, problem_inputs: &ProblemInputs) -> C1 {

//     // compute lambda from adjoint problem 
//     let lambda = solve_adjoint_problem(interface, tree.clone(), cost_function_type, true_data, x, list_of_nodes, list_of_triangles, problem_inputs);

//     // compute the gradient of the constraint with respect to p
//     let grad_constraint_p = contraint_gradient_with_respect_to_electrical_conductivities(interface, tree.clone(), list_of_nodes, list_of_triangles, problem_inputs, x);

//     // perform matrix multiplication to get gradient of cost function
//     let grad_constraint_p_adjoint = get_conjugate_matrix(&grad_constraint_p.t().to_owned());
//     let grad_cost_p = grad_constraint_p_adjoint.dot(&lambda);

//     // it is in a complex hilbert space, so there is no need to take the real part, but still multiply by two
//     let cost_p = grad_cost_p * 2.0;

//     cost_p
// }

// // solve the adjoint problem for A^* \lambda = f_x(x)
// fn solve_adjoint_problem(interface: &Interface, tree: Tree, cost_function_type: usize, true_data: &C1, x: &C1, list_of_nodes: &HashMap<usize, Node>, list_of_triangles: &HashMap<usize, Triangle>, problem_inputs: &ProblemInputs, injection_patterns_pseudo_inverse: &C2) -> C1 {
//     // first compute f_x(x), which is the right hand side
//     let cost_function_gradient = find_cost_function_gradient_with_respect_to_x(cost_function_type);

//     let b = - cost_function_gradient(true_data, x, list_of_nodes.len());
//     // write_result_into_file_4(&b, "useful_data/adjoint_test_2/fx.txt");

//     // create preconditioner
//     let (kernal_coefficient, identity_coefficient, green_coefficient, _is_on_electrode) = create_cem_coefficients_for_kernal_and_green(&interface, list_of_nodes, list_of_triangles, problem_inputs);
//     let (diagonal, flux_block, voltage_block, _q, _r) = create_block_preconditioner(&interface, &identity_coefficient, list_of_nodes, list_of_triangles, problem_inputs);
    
//     let required_blocks = vec![flux_block.clone(), voltage_block.clone()];

//     // // use GMRES to solve adjoint problem with matrix
//     // let matrix_transpose = matrix.t().to_owned();
//     // let matrix_adjoint = get_conjugate_matrix(&matrix_transpose);


//     // use GMRES to solve adjoint problem with FMM
//     let lambda = gmres_for_adjoint(tree, &kernal_coefficient, &identity_coefficient, &green_coefficient, list_of_nodes, list_of_triangles, &interface.get_nodes(), problem_inputs, b, &diagonal, &required_blocks, None);

//     lambda
// }


// gradients of specific parameters ---
fn contraint_gradient_with_respect_to_electrical_conductivities(interface: &Interface, tree: Tree, list_of_nodes: &HashMap<usize, Node>, list_of_triangles: &HashMap<usize, Triangle>, problem_parameters: &ProblemInputs, x: &C1) -> C2  {
    // define constants
    let number_of_interfaces = problem_parameters.get_number_of_interfaces();
    let contact_impedances = problem_parameters.get_contact_impedances();

    let number_of_nodes = list_of_nodes.len();
    let gamma = x.slice(s![0..number_of_nodes]).to_owned();
    let voltage = x.slice(s![number_of_nodes..]).to_owned();

    // compute K_M gamma
    let p = constants::TERMS_IN_MULTIPOLE_EXPANSION;
    let mut tree_clone = tree.clone();
    tree_clone.upward_pass(list_of_nodes, list_of_triangles, &gamma, p);
    let (kernal, _) = tree_clone.downward_pass(list_of_nodes, list_of_triangles, &gamma, p);

    // get coefficients
    let (kernal_coefficient, identity_coefficient, _green_coefficient, _is_on_electrode) = create_cem_coefficients_for_kernal_and_green(&interface, list_of_nodes, list_of_triangles, problem_parameters);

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
    let total_number_of_parameters = number_of_interfaces - 1;  // we do not optimize for background conductivity

    // as the outer boundary and x is fixed, the interactions of interface 0 and itself is fixed
    // the flux matrix and the voltage matrix also does not change. Hence, the voltages in x are constant
    let mut gradient_of_constraint = C2::zeros((x.shape()[0], total_number_of_parameters));


    // iterate over each interface (not including the parent one with the electrodes)
    (1..number_of_interfaces).into_iter().for_each(|current_interface_id| {
        // gradient of parameters that do not cause the interactions to change (things that do not move the interfaces, things that don't change A_k and A_g)
        // examples are sigma values

        // the only thing to change is the diagonal matrices of coefficients. There is no need to change the flux matrix as we assume that sigma0 is not changing. 
        let (current_interface, parent_id) = interface.get_interface(current_interface_id, 0);

        // only keep the rows corresponding to nodes on this particular interface
        let nodes_in_current_interface = current_interface.get_nodes();

        let mut gamma_for_current_interface = C1::zeros(number_of_nodes);
        let mut kernal_for_current_interface = C1::zeros(number_of_nodes);

        for node_id in nodes_in_current_interface {
            gamma_for_current_interface[node_id - 1] = gamma[node_id - 1] / 2.0;    // derivative in sigma is gamma / 2
            kernal_for_current_interface[node_id - 1] = kernal[node_id - 1]; // derivative in sigma is +- int K(x, y) gamma(y) dy 
        }

        // now change the dimensions to include the number of electrodes
        let mut k_vec = C1::zeros(x.shape()[0]);
        let mut g_vec = C1::zeros(x.shape()[0]);
        
        k_vec.slice_mut(s![0..number_of_nodes]).assign(&kernal_for_current_interface);
        g_vec.slice_mut(s![0..number_of_nodes]).assign(&gamma_for_current_interface);
        

        // update the Jacobian for current interface's conductivity
        let mut interface_column = gradient_of_constraint.column_mut(current_interface.get_id() - 1);  // -1 since we are not changing background conductivity
        interface_column -= &k_vec;
        interface_column += &g_vec;
        // this is due to 1/2 (sigma+ + sigma-)gamma + (sigma+ - sigma-) sum int K

        // update the Jacobian for parent interface's conductivity
        if parent_id != 0 {
            let mut interface_column = gradient_of_constraint.column_mut(parent_id - 1);  // -1 since we are not changing background conductivity
            interface_column += &k_vec;
            interface_column += &g_vec;
        }
    });

    // return the gradient
    gradient_of_constraint
}
