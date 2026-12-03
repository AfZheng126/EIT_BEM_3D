
use std::{collections::HashMap};

use cem_model::{create_collocation_matrix::create_cem_coefficients_for_kernal_and_green};
use linear_system_solver::{get_conjugate_matrix, gmres_for_adjoint_matrix::gmres_for_adjoint_matrix_version};
use ndarray::{concatenate, s, Axis};
use num_complex::Complex64;
use problem_inputs::problem_inputs::ProblemInputs;
use rayon::iter::{IndexedParallelIterator, IntoParallelIterator, ParallelIterator};

use crate::{C1, utils::get_singular_vectors_from_svd_decomposition};
use structures::{C2, interface::Interface, node::Node, triangle::Triangle};

use crate::cost_functions::find_cost_function_gradient_with_respect_to_x;

// solve the adjoint problem for A^* \lambda = f_x(x) for all right hand sides
pub(crate) fn solve_adjoint_problem_matrix_version(matrix: &C2, cost_function_type: usize, true_data: &C2, x: &C2, list_of_nodes: &HashMap<usize, Node>, diagonal: &C1, required_blocks: &Vec<C2>, 
    map_back: bool, map_to_old_patterns: &C2) -> C2 {
    // first compute f_x(x), which is the right hand side
    let cost_function_gradient = find_cost_function_gradient_with_respect_to_x(cost_function_type);
    
    let solutions_x_for_adjoint_problem;
    if map_back {
        solutions_x_for_adjoint_problem = x.dot(map_to_old_patterns).to_owned();
    } else {
        solutions_x_for_adjoint_problem = x.to_owned();
    }

    let mut all_right_hand_sides = - &cost_function_gradient(true_data, &solutions_x_for_adjoint_problem, list_of_nodes.len());
    let adjoint_matrix = get_conjugate_matrix(&matrix.t().to_owned());

    // SVD version
    // get the smaller system of right hand sides
    let v = get_singular_vectors_from_svd_decomposition(&all_right_hand_sides);
    let number_of_electrodes = true_data.nrows();
    let v = v.slice(s![.., 0..number_of_electrodes - 1]);
    if map_back {
        // multiply by V on the right
        all_right_hand_sides = all_right_hand_sides.dot(&v);
    }
    let number_of_injection_patterns = all_right_hand_sides.ncols();
    let mut all_lambdas = C2::zeros((matrix.nrows(), number_of_injection_patterns));
    all_lambdas.axis_iter_mut(Axis(1)).into_par_iter().enumerate().for_each(|(iter_count, mut col)| // one mutable view per column
        {
            let b = all_right_hand_sides.column(iter_count).to_owned();
            let lambda = gmres_for_adjoint_matrix_version(&adjoint_matrix, b, diagonal, required_blocks,None);
            col.assign(&lambda);
        });
    if map_back {
        // get the inverse which is the adjoint 
        let backward_v_map = get_conjugate_matrix(&v.t().to_owned());
        all_lambdas = all_lambdas.dot(&backward_v_map);
    }

    all_lambdas
}

// gradients of electrical conductivities (including the background conductivity)
pub(crate) fn contraint_gradient_with_respect_to_electrical_conductivities(interface: &Interface, kernal_matrix: &C2, flux_block: &C2, list_of_nodes: &HashMap<usize, Node>, list_of_triangles: &HashMap<usize, Triangle>, problem_parameters: &ProblemInputs, x: &C1) -> C2  {
    
    // println!("here");
    // let time = std::time::Instant::now();
    
    // define constants
    let number_of_interfaces = problem_parameters.get_number_of_interfaces();
    let contact_impedances = problem_parameters.get_contact_impedances();

    let number_of_nodes = list_of_nodes.len();
    let gamma = x.slice(s![0..number_of_nodes]).to_owned();

    // compute K_M gamma
    let kernal = kernal_matrix.dot(&gamma);

    // get coefficients
    let (kernal_coefficient, identity_coefficient, _green_coefficient, _is_on_electrode) = create_cem_coefficients_for_kernal_and_green(&interface, list_of_nodes, list_of_triangles, problem_parameters, None);

    // let mut u_block = C1::zeros(number_of_nodes);
    let mut scaled_identity_coefficient = identity_coefficient.clone();
    let mut scaled_kernal_coefficient = kernal_coefficient.clone();
    // only need to look at the outer boundary
    for node_id in interface.get_nodes() {      // this is nodes of the parent interface that has the boundary
        let node = list_of_nodes.get(&node_id).expect("unable to find node");
        if node.on_electrode() != 0 {
            let which_electrode = (node.on_electrode() - 1) as usize;
            scaled_identity_coefficient[node_id - 1] = scaled_identity_coefficient[node_id - 1] * contact_impedances[which_electrode];
            scaled_kernal_coefficient[node_id - 1] = scaled_kernal_coefficient[node_id - 1] * contact_impedances[which_electrode];
        }
    }
    let total_number_of_parameters = number_of_interfaces;

    // as the outer boundary and x is fixed, the interactions of interface 0 and itself is fixed
    // the flux matrix and the voltage matrix also does not change. Hence, the voltages in x are constant

    // take derivatives with respect to the background conductivity
    // first deal with nodes on outer boundary
    let nodes_on_outer_boundary = interface.get_nodes();
    let mut gamma_for_current_interface = C1::zeros(number_of_nodes);
    let mut kernal_for_current_interface = C1::zeros(number_of_nodes);
    for node_id in nodes_on_outer_boundary {
        let node = list_of_nodes.get(&node_id).expect("node not found");
        let scale;
        if node.on_electrode() == 0 {
            // not on an electrode
            scale = Complex64::new(1.0, 0.0);
        } else {
            // it is on an electrode, find the correct contact impedance
            let contact_impedance = contact_impedances.get(node.on_electrode() as usize - 1).expect("unable to find contact impedace");
            scale = contact_impedance.to_owned();
        }
        gamma_for_current_interface[node_id - 1] = - scale * gamma[node_id - 1] / 2.0;
        kernal_for_current_interface[node_id - 1] = scale * kernal[node_id - 1];
    }

    // now change the dimensions to include the number of electrodes
    let mut kernal_vec = C1::zeros(x.shape()[0]);
    let mut gamma_vec = C1::zeros(x.shape()[0]);
    
    kernal_vec.slice_mut(s![0..number_of_nodes]).assign(&kernal_for_current_interface);
    gamma_vec.slice_mut(s![0..number_of_nodes]).assign(&gamma_for_current_interface);

    // now deal with the current conditions
    let sigma0 = interface.get_electrical_conductivity();
    // apply flux block to gamma
    let mut temp = flux_block.dot(&gamma); // this already includes the scaling of sigma0
    // divide out the sigma0
    temp = temp / sigma0;

    gamma_vec.slice_mut(s![number_of_nodes..]).assign(&temp);

    let mut gradient_of_constraint = C2::zeros((x.shape()[0], total_number_of_parameters));

    // update the Jacobian for current interface's conductivity
    let mut interface_column = gradient_of_constraint.column_mut(0);  // -1 since we are not changing background conductivity
    interface_column += &kernal_vec;
    interface_column += &gamma_vec;


    // iterate over each interface (not including the parent one with the electrodes)
    let per_interface: Vec<(usize, usize, C1, C1)> = (1..number_of_interfaces).into_par_iter().map(|current_interface_id| {
        // the only thing to change is the diagonal matrices of coefficients. There is no need to change the flux matrix as we assume that sigma0 is not changing. 
        let (current_interface, parent_id) = interface.get_interface(current_interface_id, 0);

        // only keep the rows corresponding to nodes on this particular interface
        let nodes_in_current_interface = current_interface.get_nodes();

        // These fill only positions node_id-1 for nodes on this interface;
        // the rest stay zero. No shared state — pure local buffers.
        let mut gamma_for_current_interface = C1::zeros(number_of_nodes);
        let mut kernal_for_current_interface = C1::zeros(number_of_nodes);
        for node_id in nodes_in_current_interface {
            gamma_for_current_interface[node_id - 1] = gamma[node_id - 1] / 2.0;
            kernal_for_current_interface[node_id - 1] = kernal[node_id - 1];
        }

        // Padded to x.shape()[0] (includes electrode block)
        let mut kernal_vec = C1::zeros(x.shape()[0]);
        let mut gamma_vec = C1::zeros(x.shape()[0]);
        kernal_vec
            .slice_mut(s![0..number_of_nodes])
            .assign(&kernal_for_current_interface);
        gamma_vec
            .slice_mut(s![0..number_of_nodes])
            .assign(&gamma_for_current_interface);

        (current_interface.get_id(), parent_id, kernal_vec, gamma_vec)
    }).collect();

    // ---- Phase 2: update gradient
    let mut gradient_of_constraint = C2::zeros((x.shape()[0], total_number_of_parameters));

    // Column 0: baseline (unchanged by the parallel loop)
    {
        let mut interface_column = gradient_of_constraint.column_mut(0);
        interface_column += &kernal_vec;
        interface_column += &gamma_vec;
    }

    for (current_id, parent_id, kernal_vec, gamma_vec) in per_interface {
        let mut col = gradient_of_constraint.column_mut(current_id);
        col -= &kernal_vec;
        col += &gamma_vec;

        let mut col = gradient_of_constraint.column_mut(parent_id);
        col += &kernal_vec;
        col += &gamma_vec;
    }


    // let gradient_of_constraint_m = Mutex::new(gradient_of_constraint);
    // (1..number_of_interfaces).into_par_iter().for_each(|current_interface_id| {
    //     // gradient of parameters that do not cause the interactions to change (things that do not move the interfaces, things that don't change A_k and A_g)
    //     // examples are sigma values

    //     // the only thing to change is the diagonal matrices of coefficients. There is no need to change the flux matrix as we assume that sigma0 is not changing. 
    //     let (current_interface, parent_id) = interface.get_interface(current_interface_id, 0);

    //     // only keep the rows corresponding to nodes on this particular interface
    //     let nodes_in_current_interface = current_interface.get_nodes();

    //     let mut gamma_for_current_interface = C1::zeros(number_of_nodes);
    //     let mut kernal_for_current_interface = C1::zeros(number_of_nodes);

    //     for node_id in nodes_in_current_interface {
    //         gamma_for_current_interface[node_id - 1] = gamma[node_id - 1] / 2.0;    // derivative in sigma is gamma / 2
    //         kernal_for_current_interface[node_id - 1] = kernal[node_id - 1]; // derivative in sigma is +- int K(x, y) gamma(y) dy 
    //     }

    //     // now change the dimensions to include the number of electrodes
    //     let mut kernal_vec = C1::zeros(x.shape()[0]);
    //     let mut gamma_vec = C1::zeros(x.shape()[0]);
        
    //     kernal_vec.slice_mut(s![0..number_of_nodes]).assign(&kernal_for_current_interface);
    //     gamma_vec.slice_mut(s![0..number_of_nodes]).assign(&gamma_for_current_interface);
        

    //     // update the Jacobian for current interface's conductivity
    //     let mut gradient_of_constraint_temp = gradient_of_constraint_m.lock().expect("gradient of constraint is being used somewhere else");
    //     let mut interface_column = gradient_of_constraint_temp.column_mut(current_interface.get_id());
    //     interface_column -= &kernal_vec;
    //     interface_column += &gamma_vec;
    //     // this is due to 1/2 (sigma+ + sigma-)gamma + (sigma+ - sigma-) sum int K

    //     // update the Jacobian for parent interface's conductivity
    //     let mut interface_column = gradient_of_constraint_temp.column_mut(parent_id);
    //     interface_column += &kernal_vec;
    //     interface_column += &gamma_vec;

    //     drop(gradient_of_constraint_temp);
    // });

    // let gradient_of_constraint = gradient_of_constraint_m.into_inner().unwrap();

    // println!("done {:?}", time.elapsed());
    // return the gradient
    gradient_of_constraint
}

pub(crate) fn contraint_partial_derivative_with_respect_to_contact_impedances(interface: &Interface, kernal_matrix: &C2, list_of_nodes: &HashMap<usize, Node>, problem_parameters: &ProblemInputs, x: &C1) -> C2  {
    
    // create partial derivative
    let total_number_of_parameters = problem_parameters.get_number_of_electrodes();
    let mut partial_derivative_of_constraint = C2::zeros((x.shape()[0], total_number_of_parameters));

    // define constants
    let number_of_nodes = list_of_nodes.len();
    let gamma = x.slice(s![0..number_of_nodes]).to_owned();
    let sigma0 = problem_parameters.get_electrical_conductivities()[0];

    // compute K_M gamma
    let kernal = kernal_matrix.dot(&gamma);

    // only need to look at the outer boundary (assuming that there is no interior body)
    for node_id in interface.get_nodes() {      // this is nodes of the parent interface that has the boundary
        let node = list_of_nodes.get(&node_id).expect("unable to find node");

        if node.on_electrode() != 0 {
            let which_electrode = node.on_electrode() as usize;

            // if node x_i is on an electrode, then the ith equation (which corresponds to the i-1 row of the Jacobian) depends on one of the contact impedances

            // identity term
            partial_derivative_of_constraint[[node_id - 1, which_electrode - 1]] += (-sigma0 * gamma[node_id - 1]) / 2.0;
            // integral term
            partial_derivative_of_constraint[[node_id - 1, which_electrode - 1]] += sigma0 * kernal[node_id - 1];
        }
    }

    // return the gradient
    partial_derivative_of_constraint
}

pub(crate) fn contraint_partial_derivative_with_respect_to_conductivity_and_impedances(interface: &Interface, kernal_matrix: &C2, flux_block: &C2, list_of_nodes: &HashMap<usize, Node>, list_of_triangles: &HashMap<usize, Triangle>, problem_inputs: &ProblemInputs, x: &C1) -> C2  {
    let grad_constraint_impedance = contraint_partial_derivative_with_respect_to_contact_impedances(interface, kernal_matrix, list_of_nodes, problem_inputs, x);
    let grad_constraint_conductivity = contraint_gradient_with_respect_to_electrical_conductivities(interface, kernal_matrix, flux_block, list_of_nodes, list_of_triangles, problem_inputs, x);

    // join them together
    let partial_derivative_of_constraint = concatenate(Axis(1), &[grad_constraint_impedance.view(), grad_constraint_conductivity.view()]).expect("unable to concatenate jacobians");

    // return the gradient
    partial_derivative_of_constraint
}