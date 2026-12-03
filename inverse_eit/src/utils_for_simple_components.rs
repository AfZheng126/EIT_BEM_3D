use std::{collections::HashMap, sync::Mutex};

use cem_model::{create_collocation_matrix::create_cem_coefficients_for_kernal_and_green};
use linear_system_solver::{get_conjugate_matrix, gmres_with_preconditioner::gmres_with_preconditioner};
use ndarray::{Axis, concatenate, s};
use num_complex::Complex64;
use problem_inputs::problem_inputs::ProblemInputs;
use rayon::iter::{IntoParallelIterator, ParallelIterator};
use structures::{interface::Interface, node::Node, triangle::Triangle, C1, C2};

use crate::utils::{create_adjoint_preconditioner_blocks, create_preconditioner_blocks};

// computes cost, the matrix, the required data for the preconditioner, and the x for each current injection with the inputted interface and problem_inputs
// only for the simple components (impedance and conductivity)
pub(crate) fn compute_solution_x(interface: &Interface, list_of_nodes: &HashMap<usize, Node>, list_of_triangles: &HashMap<usize, Triangle>, 
    kernal_matrix: &C2, green_matrix: &C2, problem_inputs: &ProblemInputs, 
    current_injections: &C2) -> C2 {
    
    let number_of_nodes = list_of_nodes.len();
    let number_of_current_injections = current_injections.ncols();

    // build the matrix
    // K_M and G_M are the same as the nodes have not moved
    // the flux block and the voltage block are also the same as the outer boundary is fixed
    let (kernal_coefficient, identity_coefficient, green_coefficient, _is_on_electrode) = create_cem_coefficients_for_kernal_and_green(&interface, &list_of_nodes, &list_of_triangles, &problem_inputs, None);

    let mut scaled_identity_coefficient = identity_coefficient.clone();
    let mut scaled_kernal_coefficient = kernal_coefficient.clone();
    let number_of_nodes_on_outer_boundary = interface.get_number_of_nodes();
    let contact_impedances = problem_inputs.get_contact_impedances();
    
    // only need to look at the outer boundary
    // u_block has -1 when the node is on that particular electrode and 0 if it is not on that particular electrode, so it is just equal to -U_k
    for row_iter in 0..number_of_nodes_on_outer_boundary {
        // - U_k
        let node = list_of_nodes.get(&(row_iter + 1)).expect("unable to find node");
        if node.on_electrode() != 0 {
            let which_electrode = (node.on_electrode() - 1) as usize;
            scaled_identity_coefficient[row_iter] = scaled_identity_coefficient[row_iter] * contact_impedances[which_electrode];
            scaled_kernal_coefficient[row_iter] = scaled_kernal_coefficient[row_iter] * contact_impedances[which_electrode];
        }
    }
    
    // multiply the diagonal scaling coefficients
    let final_collocation_matrix_m = Mutex::new(C2::zeros((number_of_nodes, number_of_nodes)));
    (0..number_of_nodes).into_par_iter().for_each(|i| {
        let mut final_collocation_matrix_temp = final_collocation_matrix_m.lock().expect("collocation matrix currently being used somewhere else."); 
        let kernal = kernal_matrix.slice(s![i,..]).to_owned();
        let green = green_matrix.slice(s![i,..]).to_owned();
        final_collocation_matrix_temp.slice_mut(s![i,..]).assign(&(scaled_kernal_coefficient[i] * kernal + green_coefficient[i] * green));
        final_collocation_matrix_temp[[i, i]] = scaled_identity_coefficient[i] + final_collocation_matrix_temp[[i, i]];
        drop(final_collocation_matrix_temp);
    }); 

    let collocation_matrix = final_collocation_matrix_m.into_inner().unwrap();

    // recreate certain parts of the preconditioner (since the electrical conductivities has changed)
    let (diagonal, required_blocks) = create_preconditioner_blocks(interface, list_of_nodes, list_of_triangles, problem_inputs);

    // add the other blocks
    let number_of_electrodes = problem_inputs.get_number_of_electrodes();
    let flux_block = required_blocks[0].clone();    
    let voltage_block = required_blocks[1].clone();
    
    let c = problem_inputs::constants::PENALTY_CONSTANT;
    let c_block =  C2::from_elem((number_of_electrodes, number_of_electrodes), Complex64::new(c, 0.0));

    let upper_block = concatenate(Axis(1), &[collocation_matrix.view(), voltage_block.view()]).expect("cannot concatenate top block");
    let lower_block = concatenate(Axis(1), &[flux_block.view(), c_block.view()]).expect("cannot concatenate top block");

    let matrix = concatenate(Axis(0), &[upper_block.view(), lower_block.view()]).expect("cannot concatenate top and bottom blocks");

    // iterate through the different current injection patterns
    let mut numerical_data = C2::zeros((matrix.shape()[0], number_of_current_injections));
    for iter_count in 0..number_of_current_injections {
        let b = concatenate(Axis(0), &[C1::zeros(number_of_nodes).view(), current_injections.column(iter_count).view()]).unwrap();
        
        // forward solve (the matrix is already built)
        let x= gmres_with_preconditioner(&matrix, b, &diagonal, &required_blocks, None);

        // save x for latter steps
        numerical_data.column_mut(iter_count).assign(&x);
    }
    
    numerical_data
}

pub(crate) fn compute_solution_x_and_return_matrices(interface: &Interface, list_of_nodes: &HashMap<usize, Node>, list_of_triangles: &HashMap<usize, Triangle>, 
    kernal_matrix: &C2, green_matrix: &C2, problem_inputs: &ProblemInputs, 
    current_injections: &C2) -> (C2, C2) {
    
    let number_of_nodes = list_of_nodes.len();
    let number_of_current_injections = current_injections.ncols();

    // build the matrix
    // K_M and G_M are the same as the nodes have not moved
    // the flux block and the voltage block are also the same as the outer boundary is fixed
    let (kernal_coefficient, identity_coefficient, green_coefficient, _is_on_electrode) = create_cem_coefficients_for_kernal_and_green(&interface, &list_of_nodes, &list_of_triangles, &problem_inputs, None);

    let mut scaled_identity_coefficient = identity_coefficient.clone();
    let mut scaled_kernal_coefficient = kernal_coefficient.clone();
    let number_of_nodes_on_outer_boundary = interface.get_number_of_nodes();
    let contact_impedances = problem_inputs.get_contact_impedances();
    
    // only need to look at the outer boundary
    // u_block has -1 when the node is on that particular electrode and 0 if it is not on that particular electrode, so it is just equal to -U_k
    for row_iter in 0..number_of_nodes_on_outer_boundary {
        // - U_k
        let node = list_of_nodes.get(&(row_iter + 1)).expect("unable to find node");
        if node.on_electrode() != 0 {
            let which_electrode = (node.on_electrode() - 1) as usize;
            scaled_identity_coefficient[row_iter] = scaled_identity_coefficient[row_iter] * contact_impedances[which_electrode];
            scaled_kernal_coefficient[row_iter] = scaled_kernal_coefficient[row_iter] * contact_impedances[which_electrode];
        }
    }
    
    // multiply the diagonal scaling coefficients
    let final_collocation_matrix_m = Mutex::new(C2::zeros((number_of_nodes, number_of_nodes)));
    (0..number_of_nodes).into_par_iter().for_each(|i| {
        let mut final_collocation_matrix_temp = final_collocation_matrix_m.lock().expect("collocation matrix currently being used somewhere else."); 
        let kernal = kernal_matrix.slice(s![i,..]).to_owned();
        let green = green_matrix.slice(s![i,..]).to_owned();
        final_collocation_matrix_temp.slice_mut(s![i,..]).assign(&(scaled_kernal_coefficient[i] * kernal + green_coefficient[i] * green));
        final_collocation_matrix_temp[[i, i]] = scaled_identity_coefficient[i] + final_collocation_matrix_temp[[i, i]];
        drop(final_collocation_matrix_temp);
    }); 

    let collocation_matrix = final_collocation_matrix_m.into_inner().unwrap();

    // recreate certain parts of the preconditioner (since the electrical conductivities has changed)
    let (diagonal, required_blocks) = create_preconditioner_blocks(interface, list_of_nodes, list_of_triangles, problem_inputs);

    // add the other blocks
    let number_of_electrodes = problem_inputs.get_number_of_electrodes();
    let flux_block = required_blocks[0].clone();    
    let voltage_block = required_blocks[1].clone();
    
    let c = problem_inputs::constants::PENALTY_CONSTANT;
    let c_block =  C2::from_elem((number_of_electrodes, number_of_electrodes), Complex64::new(c, 0.0));

    let upper_block = concatenate(Axis(1), &[collocation_matrix.view(), voltage_block.view()]).expect("cannot concatenate top block");
    let lower_block = concatenate(Axis(1), &[flux_block.view(), c_block.view()]).expect("cannot concatenate top block");

    let matrix = concatenate(Axis(0), &[upper_block.view(), lower_block.view()]).expect("cannot concatenate top and bottom blocks");

    // iterate through the different current injection patterns
    let mut numerical_data = C2::zeros((matrix.shape()[0], number_of_current_injections));
    for iter_count in 0..number_of_current_injections {
        let b = concatenate(Axis(0), &[C1::zeros(number_of_nodes).view(), current_injections.column(iter_count).view()]).unwrap();
        
        // forward solve (the matrix is already built)
        let x= gmres_with_preconditioner(&matrix, b, &diagonal, &required_blocks, None);

        // save x for latter steps
        numerical_data.column_mut(iter_count).assign(&x);
    }
    
    (numerical_data, matrix)
}

// compute gradient for simple components
pub(crate) fn compute_gradient(list_of_nodes: &HashMap<usize, Node>, list_of_triangles: &HashMap<usize, Triangle>, true_voltages: &C2, matrix: &C2, kernal_matrix: &C2, interface: &Interface,
    cost_function_type: usize, problem_inputs: &ProblemInputs, simulated_x: &C2, current_injections: &C2, gradient_type: u8, map_back: bool, map_to_old_patterns: &C2) -> C1 {
    
    // get adjoint preconditioner
    let (adjoint_diagonal, adjoint_required_blocks) = create_adjoint_preconditioner_blocks(interface, list_of_nodes, list_of_triangles, problem_inputs);
    let adjoint_flux_block = adjoint_required_blocks[0].to_owned();
    let flux_block = get_conjugate_matrix(&adjoint_flux_block.t().to_owned());

    let number_of_current_injections = current_injections.ncols();

    // compute the gradient
    // iterate through the different current injections
    let number_of_parameters;
    match gradient_type {
        1 => number_of_parameters = problem_inputs.get_number_of_interfaces(), 
        2 => number_of_parameters = problem_inputs.get_number_of_electrodes(),
        3 => number_of_parameters = problem_inputs.get_number_of_electrodes() + problem_inputs.get_number_of_interfaces(),
        _ => panic!("This option is not implemented for gradient calculation")
    }
    let mut all_gps = vec![C2::zeros((simulated_x.nrows(), number_of_current_injections)); number_of_parameters];

    // compute all the derivatives of the constraint with respect to parameters corresponding to the new injection patterns
    for iter_count in 0..number_of_current_injections {
        let old_x = &simulated_x.column(iter_count).to_owned();

        let grad_constraint_p;
        match gradient_type {
            1 => grad_constraint_p = crate::adjoint_methods_matrix_version::contraint_gradient_with_respect_to_electrical_conductivities(interface, kernal_matrix, &flux_block, list_of_nodes, list_of_triangles, problem_inputs, old_x),
            2 => grad_constraint_p = crate::adjoint_methods_matrix_version::contraint_partial_derivative_with_respect_to_contact_impedances(interface, kernal_matrix, list_of_nodes, problem_inputs, old_x),
            3 => grad_constraint_p = crate::adjoint_methods_matrix_version::contraint_partial_derivative_with_respect_to_conductivity_and_impedances(interface, kernal_matrix, &flux_block, list_of_nodes, list_of_triangles, problem_inputs, old_x),
            _ => panic!("This option is not implemented for gradient calculation")
        }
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
        number_of_patterns = map_to_old_patterns.ncols();
    } else {
        number_of_patterns = number_of_current_injections;
    }
    
    // compute the lambdas and the final gradients
    // let time = std::time::Instant::now();
    let all_lambda = crate::adjoint_methods_matrix_version::solve_adjoint_problem_matrix_version(matrix, cost_function_type, true_voltages, 
        &simulated_x, list_of_nodes, &adjoint_diagonal, &adjoint_required_blocks, map_back, map_to_old_patterns);
    // println!("lambda time = {:?}", time.elapsed());
    let solutions_x_for_adjoint_problem;
    if map_back {
        solutions_x_for_adjoint_problem = simulated_x.dot(map_to_old_patterns).to_owned();
    } else {
        solutions_x_for_adjoint_problem = simulated_x.to_owned();
    }

    let mut final_gradient = C1::zeros(number_of_parameters);
    for iter_count in 0..number_of_patterns {
        let x = solutions_x_for_adjoint_problem.column(iter_count).to_owned();
        // compute lambda from adjoint problem 
        let lambda = all_lambda.column(iter_count).to_owned();

        // extract the derivative of the constraint
        let mut grad_constraint_p = C2::zeros((x.len(), number_of_parameters));
        for i in 0..number_of_parameters {
            let temp = all_gps[i].clone();  // get the ith parameter
            let temp = temp.column(iter_count); // get the iter_count row (corresponding to the current pattern)
            grad_constraint_p.column_mut(i).assign(&temp);
        }

        // perform matrix multiplication to get gradient of cost function
        let grad_constraint_p_adjoint = get_conjugate_matrix(&grad_constraint_p.t().to_owned());
        let grad_cost_p = grad_constraint_p_adjoint.dot(&lambda);

        // it is in a complex hilbert space, so there is no need to take the real part, but still multiply by two
        let gradient = grad_cost_p * 2.0;

        final_gradient = final_gradient + gradient;
    }

    if gradient_type == 1 {
        // set background conductivity to have zero gradient
        final_gradient[0] = Complex64::new(0.0, 0.0);
        final_gradient[1] = Complex64::new(final_gradient[1].re, 0.0);
        final_gradient[2] = Complex64::new(final_gradient[2].re, 0.0);
    }
    
    // std::process::exit(0x0100);
    return final_gradient;
}