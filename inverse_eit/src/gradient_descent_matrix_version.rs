use core::f64;
use std::{collections::HashMap, error::Error, panic, time::Instant};

use cem_model::{create_collocation_matrix::{create_identity_coefficients}, preconditioners::create_block_preconditioner};
use data_logger::{DataLogger, InitialLogger};
use fmm_3d::tree_structures::{create_tree_structure, Tree};
use linear_system_solver::{get_conjugate_matrix, get_conjugate_vector, gmres_for_adjoint_matrix::get_qr_decomposition_of_adjoint_me};
use problem_inputs::{constants::{CONVERGENCE_THRESHOLD, LEARNING_RATE, MOMENTUM_COEFFICIENT}, problem_inputs::ProblemInputs};
use structures::{interface::Interface, node::Node, triangle::Triangle, utils::complex_l2_norm, A2, C1, C2, I2};

use crate::{adjoint_methods_matrix_version::{compute_gradient_of_cost_function_with_respect_to_conductivity_and_impedances, compute_gradient_of_cost_function_with_respect_to_contact_impedances, compute_gradient_of_cost_function_with_respect_to_electric_conductivities}, cost_functions::find_cost_function, 
    line_search::{compute_cost_and_return_matrices, initialize_hessian_inverse, print_vec_array_compact, quadratic_line_search}, line_search_for_conductivity::quadratic_line_search_for_conductivity, line_search_for_impedance::quadratic_line_search_for_impedance, line_search_for_impedance_and_conductivity::quadratic_line_search_for_impedance_and_conductivity};


// gradient descent to find contact impedances and background conductivity
pub fn initial_minimization_for_contact_impedance(mut interface: Interface, true_voltages: &Vec<C1>, array_of_nodes: A2, array_of_triangles: I2, mut problem_inputs: ProblemInputs, 
    list_of_nodes: HashMap<usize, Node>, list_of_triangles: HashMap<usize, Triangle>, current_injections: &Vec<C1>, mut logger: InitialLogger) -> ProblemInputs {

    // constants
    let max_iterations = 10;

    // initialize vectors
    let mut numerical_data;

    // find the correct cost function, in this case, it is the l^2 cost
    let cost_function = find_cost_function(1);

    let mut converged = false;
    let mut iteration_counter = 0;

    let mut old_cost;

    // initialization step
    let hessian_inverse = initialize_hessian_inverse(&problem_inputs);
    let mut contact_impedance_momentum: Option<C1> = None;

    // compute cost through forward solve
    let mut matrix;
    let kernal_matrix;
    let green_matrix;
    let required_blocks;
    let current_cost;
    (current_cost, matrix, kernal_matrix, green_matrix, required_blocks, numerical_data) = compute_cost_and_return_matrices(&interface, &list_of_nodes, &list_of_triangles, &problem_inputs, true_voltages, current_injections, cost_function);

    old_cost = current_cost;

    logger.log_iteration(iteration_counter, &problem_inputs, current_cost).expect("Failed to log iteration");
    logger.flush().expect("Failed to flush");
    iteration_counter += 1;
    
    let mut previous_cost = old_cost;

    println!("starting minimization");
    while converged == false {
        // regenerate the tree
        let tree = create_tree_structure(&list_of_nodes, &list_of_triangles);

        let mut current_cost= previous_cost;

        // step in contact impedance
        let old_momentum = contact_impedance_momentum.clone();
            match descend_in_specific_simple_component(&interface, tree.clone(), 1, true_voltages, &numerical_data, current_injections, &list_of_nodes, &list_of_triangles, &array_of_nodes, &array_of_triangles, 
                &problem_inputs, &matrix, &kernal_matrix, &green_matrix, &required_blocks, cost_function, previous_cost, &hessian_inverse, 4, contact_impedance_momentum) {
                
                Ok((new_interface, new_problem_inputs,
                    new_matrix, new_numerical_data, update, new_current_cost, new_momentum)) => {
                    (interface, problem_inputs, matrix, numerical_data, _, current_cost, contact_impedance_momentum)
                        = (new_interface, new_problem_inputs, new_matrix, new_numerical_data, update, new_current_cost, new_momentum)
                } Err(e) => {
                    contact_impedance_momentum = old_momentum;
                    println!("Error = {:?}", e);
                }
            } 
            previous_cost = current_cost;


        logger.log_iteration(iteration_counter, &problem_inputs, previous_cost).expect("Failed to log iteration");

        if iteration_counter % 5 == 0 {
            let centers = problem_inputs.get_centers();
            let spherical_harmonic_coefficients = problem_inputs.get_spherical_harmonic_coefficients();
            let elecetrical_conductivites = problem_inputs.get_electrical_conductivities();
            let contact_impedances = problem_inputs.get_contact_impedances();
            println!("\telectrical conductivities: {:?}", elecetrical_conductivites);
            println!("\tcontact impedances: {:?}", contact_impedances);
            println!("\tcenters:");
            print_vec_array_compact(&centers);
            println!("\tspherical harmonics:");
            print_vec_array_compact(&spherical_harmonic_coefficients);
            println!("\titeration {:?}, current cost = {:?}", iteration_counter, previous_cost);
        }

        logger.flush().expect("Failed to flush");


        // check for convergence
        converged = check_for_convergence(old_cost, previous_cost, iteration_counter, max_iterations);
        old_cost = previous_cost;
        iteration_counter += 1;
    }

    logger.flush().expect("Failed final flush");
    
    problem_inputs
}

// // gradient descent to minimize a cost function
// pub fn minimize_cost(mut interface: Interface, true_voltages: &Vec<C1>, mut array_of_nodes: A2, mut array_of_triangles: I2, mut problem_inputs: ProblemInputs, 
//     mut list_of_nodes: HashMap<usize, Node>, mut list_of_triangles: HashMap<usize, Triangle>, cost_function_type: usize, current_injections: &Vec<C1>) -> ProblemInputs {
    
//     // constants
//     let max_iteration = 10;

//     // initialize vectors
//     let mut numerical_data ;
//     let mut hessian_inverse = initialize_hessian_inverse(&problem_inputs);

//     // find the correct cost function
//     let cost_function = find_cost_function(cost_function_type);

//     let mut converged = false;
//     let mut iteration_counter = 0;

//     let mut previous_cost;
    
//     // initialization step
//     let tree = create_tree_structure(&list_of_nodes, &list_of_triangles);
//     // compute cost through forward solve
//     let time = Instant::now();
//     let matrix;
//     let kernal_matrix;
//     let current_cost;
//     (current_cost, matrix, kernal_matrix, _, _, numerical_data) = compute_cost_and_return_matrices(&interface, &list_of_nodes, &list_of_triangles, &problem_inputs, true_voltages, current_injections, cost_function);
//     println!("time for forward solve = {:?}", time.elapsed());
//     println!("\tinitial current cost = {:?}", current_cost);
//     previous_cost = current_cost;

//     // compute gradient
//     let time = Instant::now();
//     let final_gradient = compute_gradient(&list_of_nodes, &list_of_triangles, &array_of_nodes, &array_of_triangles, true_voltages, 
//         &matrix, &kernal_matrix, tree, &interface, cost_function_type, &problem_inputs, &numerical_data, current_injections, 0);
//     let mut gradient = final_gradient;
//     println!("time for approximation of gradient = {:?}", time.elapsed());
//     // cem_model::write_outputs::write_result_into_file_4(&gradient, &(&("useful_data/adjoint_test_2/gradient_".to_string() + &temp_iter.to_string() + ".txt")));

//     // iterate
//     println!("starting minimization");
//     while converged == false {
//         println!("\niteration = {:?}\n", iteration_counter);
//         println!("gradient = {:?}", gradient);
//         println!("current voltages = {:?}", current_injections);

//         // update the parameters (this includes the direction and line search) -----
//         let time = Instant::now();
//         let current_cost;
//         let matrix;
//         let update;
//         (list_of_nodes, list_of_triangles, array_of_nodes, array_of_triangles, interface, problem_inputs, matrix, numerical_data, update, current_cost) = 
//             quadratic_line_search(&problem_inputs, &gradient, &hessian_inverse, &list_of_nodes, &list_of_triangles, &array_of_nodes, &array_of_triangles, interface, true_voltages, current_injections, cost_function, previous_cost, 0);
//         println!("time for line search = {:?}", time.elapsed());
//         // let step_size = 2.0 * ADJOINT_DELTA;
//         // let update;

//         // (problem_inputs, update) = update_parameters(&gradient, problem_inputs, &hessian_inverse, step_size);
//         let centers = problem_inputs.get_centers();
//         let spherical_harmonic_coefficients = problem_inputs.get_spherical_harmonic_coefficients();
//         println!("\tcenters:");
//         print_vec_array_compact(&centers);
//         println!("\tspherical harmonics:");
//         print_vec_array_compact(&spherical_harmonic_coefficients);
//         println!("\tupdate = {:?}", update);
        
//         println!("\titeration {:?}, current cost = {:?}", iteration_counter, current_cost);
                
//         // regenerate the tree
//         let tree = create_tree_structure(&list_of_nodes, &list_of_triangles);
        
//         let new_gradient = compute_gradient(&list_of_nodes, &list_of_triangles, &array_of_nodes, &array_of_triangles, true_voltages, 
//             &matrix, &kernal_matrix, tree, &interface, cost_function_type, &problem_inputs, &numerical_data, current_injections, 0);

//         // if new gradient is very small, then terminate
//         if complex_l2_norm(new_gradient.view()) < 1e-15 {
//             converged = true;
//             println!("l2 norm of gradient is close to zero: {:?}", complex_l2_norm(new_gradient.view()));
//         }

//         // BFGS update -----
//         hessian_inverse = update_hessian_inverse(&gradient, &new_gradient, hessian_inverse, &update);
//         // cem_model::write_outputs::write_result_into_file_3(&hessian_inverse, &(&("useful_data/adjoint_test_2/".to_string() + &temp_iter.to_string() + "_hessian_inverse.txt")));
//         gradient = new_gradient;
        

//         // condition for if we have found the minimum
//         if (previous_cost - current_cost).abs() < CONVERGENCE_THRESHOLD {
//             println!("convergence is reached");
//             // converged = true;
//         }
//         if previous_cost < current_cost {
//             converged = true;
//             println!("cost function has increased");
//             continue;
//         }
//         previous_cost = current_cost;

//         if previous_cost < 1e-4 {
//             converged = true;
//             println!("minimization is done");
//         }

//         // check if iterations converged
//         if iteration_counter > max_iteration {
//             converged = true;
//         }
        
//         iteration_counter += 1;
//     }

//     // compute final cost
//     let final_cost;
//     (final_cost, _, _, _, _, _) = compute_cost_and_return_matrices(&interface, &list_of_nodes, &list_of_triangles, &problem_inputs, true_voltages, current_injections, cost_function);

//     println!("finished minimization iteration with final cost: {:?}", final_cost);
    
//     problem_inputs
// }

// component-wise gradient descent (no BFGS, parameters are split into 3 types, which are optimized for one after another)
// we also decide to include momentum.
pub fn component_gradient_descent(mut interface: Interface, true_voltages: &Vec<C1>, mut array_of_nodes: A2, mut array_of_triangles: I2, mut problem_inputs: ProblemInputs, 
    mut list_of_nodes: HashMap<usize, Node>, mut list_of_triangles: HashMap<usize, Triangle>, cost_function_type: usize, current_injections: &Vec<C1>, mut logger: DataLogger) -> ProblemInputs {
    // component wise gradient descent
    // first do electric conductivities, then centers, and then spherical harmonics

    // constants
    let max_iterations = 3 * 50; // for the 3 different component types. 

    // initialize vectors
    let mut numerical_data ;
    let hessian_inverse = initialize_hessian_inverse(&problem_inputs);

    // find the correct cost function
    let cost_function = find_cost_function(cost_function_type);

    let mut converged = false;
    let mut iteration_counter = 0;

    let mut old_cost;
    
    // initialization step: generate the momentums
    let mut shape_momentum: Option<C1> = None;
    // let mut spherical_harmonic_momentum;
    let mut electric_conductivity_momentum: Option<C1> = None;
    let mut contact_impedance_momentum: Option<C1> = None;

    let mut optimize_electrical_conductivity = true;
    let mut optimize_contact_impedance = true;
    let mut optimize_shape = true;

    // compute cost through forward solve
    let time = Instant::now();

    let mut matrix;
    let kernal_matrix;
    let green_matrix;
    let required_blocks;
    let current_cost;
    (current_cost, matrix, kernal_matrix, green_matrix, required_blocks, numerical_data) = compute_cost_and_return_matrices(&interface, &list_of_nodes, &list_of_triangles, &problem_inputs, true_voltages, current_injections, cost_function);
    println!("time for forward solve = {:?}", time.elapsed());
    println!("\tinitial current cost = {:?}", current_cost);
    old_cost = current_cost;

    logger.log_iteration(iteration_counter, &problem_inputs, current_cost).expect("Failed to log iteration");
    logger.flush().expect("Failed to flush");
    iteration_counter += 1;

    let mut previous_cost = old_cost;
    println!("starting minimization");
    while converged == false {

        // regenerate the tree
        let tree = create_tree_structure(&list_of_nodes, &list_of_triangles);

        let mut update = C1::zeros(1);
        let mut current_cost = previous_cost;

        // step in both impedance and conductivity at the same time
        // if optimize_electrical_conductivity {
        //     let old_momentum = electric_conductivity_momentum.clone();
        //     match descend_in_specific_simple_component(&interface, tree.clone(), cost_function_type, true_voltages, &numerical_data, current_injections, &list_of_nodes, &list_of_triangles, &array_of_nodes, &array_of_triangles, 
        //         &problem_inputs, &matrix, &kernal_matrix, &green_matrix, &required_blocks, cost_function, previous_cost, &hessian_inverse, 5, electric_conductivity_momentum) {
                
        //         Ok((new_interface, new_problem_inputs, new_matrix, new_numerical_data, new_update, new_current_cost, new_momentum)) => {
        //             (interface, problem_inputs, matrix, numerical_data, update, current_cost, electric_conductivity_momentum)
        //                 = (new_interface, new_problem_inputs, new_matrix, new_numerical_data, new_update, new_current_cost, new_momentum)
        //         } Err(e) => {
        //             optimize_electrical_conductivity = false;
        //             electric_conductivity_momentum = old_momentum;
        //             println!("Error = {:?}", e);
        //         }
        //     } 
        //     previous_cost = current_cost;
        // }
        
        // step in contact impedances
        if optimize_contact_impedance {
            let old_momentum = contact_impedance_momentum.clone();
            match descend_in_specific_simple_component(&interface, tree.clone(), cost_function_type, true_voltages, &numerical_data, current_injections, &list_of_nodes, &list_of_triangles, &array_of_nodes, &array_of_triangles, 
                &problem_inputs, &matrix, &kernal_matrix, &green_matrix, &required_blocks, cost_function, previous_cost, &hessian_inverse, 2, contact_impedance_momentum) {
                
                Ok((new_interface, new_problem_inputs,
                    new_matrix, new_numerical_data, new_update, new_current_cost, new_momentum)) => {
                    (interface, problem_inputs, matrix, numerical_data, update, current_cost, contact_impedance_momentum)
                        = (new_interface, new_problem_inputs, new_matrix, new_numerical_data, new_update, new_current_cost, new_momentum)
                } Err(e) => {
                    optimize_contact_impedance = false;
                    contact_impedance_momentum = old_momentum;
                    println!("Error = {:?}", e);
                }
            } 
            previous_cost = current_cost;
        }


        // step in electric conductivities
        if optimize_electrical_conductivity {
            let old_momentum = electric_conductivity_momentum.clone();
            match descend_in_specific_simple_component(&interface, tree.clone(), cost_function_type, true_voltages, &numerical_data, current_injections, &list_of_nodes, &list_of_triangles, &array_of_nodes, &array_of_triangles, 
                &problem_inputs, &matrix, &kernal_matrix, &green_matrix, &required_blocks, cost_function, previous_cost, &hessian_inverse, 1, electric_conductivity_momentum) {
                
                Ok((new_interface, new_problem_inputs, new_matrix, new_numerical_data, new_update, new_current_cost, new_momentum)) => {
                    (interface, problem_inputs, matrix, numerical_data, update, current_cost, electric_conductivity_momentum)
                        = (new_interface, new_problem_inputs, new_matrix, new_numerical_data, new_update, new_current_cost, new_momentum)
                } Err(e) => {
                    optimize_electrical_conductivity = false;
                    electric_conductivity_momentum = old_momentum;
                    println!("Error = {:?}", e);
                }
            } 
            previous_cost = current_cost;
        }
        
        // step in shapes
        if optimize_shape {
            let old_momentum = shape_momentum.clone();
            match descend_in_specific_component(&interface, tree.clone(), cost_function_type, true_voltages, &numerical_data, current_injections, &list_of_nodes, &list_of_triangles, &array_of_nodes, &array_of_triangles, 
                &problem_inputs, &matrix, &kernal_matrix, cost_function, previous_cost, &hessian_inverse, 2, shape_momentum) {

                Ok((new_list_of_nodes, new_list_of_triangles, new_array_of_nodes, new_array_of_triangles, new_interface, new_problem_inputs, 
                    new_matrix, new_numerical_data, new_update, new_cost, new_momentum)) => {
                    
                    (list_of_nodes, list_of_triangles, array_of_nodes, array_of_triangles, interface, problem_inputs, matrix, numerical_data, update, current_cost, shape_momentum) = 
                        (new_list_of_nodes, new_list_of_triangles, new_array_of_nodes, new_array_of_triangles, new_interface, new_problem_inputs, 
                        new_matrix, new_numerical_data, new_update, new_cost, new_momentum);

                } Err(e) => {
                    optimize_shape = false;
                    shape_momentum = old_momentum;
                    println!("Error = {:?}", e);
                }
            }
            previous_cost = current_cost;
        }


        // finally step in spherical harmonics
        // if optimize_spherical_harmonic {
        //     let old_momentum = center_momentum.clone();
        //     match descend_in_specific_component(&interface, tree.clone(), cost_function_type, true_voltages, &numerical_data, current_injections, &list_of_nodes, &list_of_triangles, &array_of_nodes, &array_of_triangles, 
        //         &problem_inputs, &matrix, &kernal_matrix, cost_function, previous_cost, &hessian_inverse, 3, spherical_harmonic_momentum) {

        //         Ok((new_list_of_nodes, new_list_of_triangles, new_array_of_nodes, new_array_of_triangles, new_interface, new_problem_inputs, 
        //             new_matrix, new_numerical_data, new_update, new_cost, new_momentum)) => {
                    
        //             (list_of_nodes, list_of_triangles, array_of_nodes, array_of_triangles, interface, problem_inputs, matrix, numerical_data, update, current_cost, spherical_harmonic_momentum) = 
        //                 (new_list_of_nodes, new_list_of_triangles, new_array_of_nodes, new_array_of_triangles, new_interface, new_problem_inputs, 
        //                 new_matrix, new_numerical_data, new_update, new_cost, new_momentum);

        //         } Err(e) => {
        //             optimize_center = false;
        //             spherical_harmonic_momentum = old_momentum;
        //             println!("Error = {:?}", e);
        //         }
        //     }
        //     previous_cost = current_cost;
        // }

        logger.log_iteration(iteration_counter, &problem_inputs, previous_cost).expect("Failed to log iteration");

        if iteration_counter % 5 == 0 {

            problem_inputs.display_parameters();
            interface.print_mesh_data();

            println!("update = {:?}", update);
            println!("iteration {:?}, current cost = {:?}\n", iteration_counter, previous_cost);
        }

        logger.flush().expect("Failed to flush");


        // check for convergence
        converged = check_for_convergence(old_cost, previous_cost, iteration_counter, max_iterations);
        old_cost = previous_cost;
        iteration_counter += 1;
    }

    logger.flush().expect("Failed final flush");
    
    problem_inputs
}

// component labels: 
// 2: centers of inner interfaces
// 3: spherical harmonics of inner interfaces
#[allow(dead_code)]
fn descend_in_specific_component(interface: &Interface, tree: Tree, cost_function_type: usize, true_voltages: &Vec<C1>, numerical_data: &Vec<C1>, current_injections: &Vec<C1>, 
    list_of_nodes: &HashMap<usize, Node>, list_of_triangles: &HashMap<usize, Triangle>, array_of_nodes: &A2, array_of_triangles: &I2, problem_inputs: &ProblemInputs, 
    matrix: &C2, kernal_matrix: &C2, cost_function: fn(&C1, &C1, usize) -> f64, previous_cost: f64, hessian_inverse: &C2, component_type: u8, momentum: Option<C1>) 
    -> Result<(HashMap<usize, Node>, HashMap<usize, Triangle>, A2, I2, Interface, ProblemInputs, C2, Vec<C1>, C1, f64, Option<C1>), Box<dyn Error>> {
    
    // compute gradient
    let mut gradient = compute_gradient(list_of_nodes, list_of_triangles, &array_of_nodes, &array_of_triangles, true_voltages, matrix, kernal_matrix, tree, interface, cost_function_type, problem_inputs, numerical_data, current_injections, component_type);

    // combine with momentum 
    if momentum.is_some() {
        let old_momentum = momentum.unwrap();
        gradient = old_momentum * MOMENTUM_COEFFICIENT + gradient * LEARNING_RATE;
        
    }
    let new_momentum = Some(gradient.clone());

    let (list_of_nodes, list_of_triangles, array_of_nodes, array_of_triangles, interface, problem_inputs, matrix, numerical_data, update, new_cost) = 
        quadratic_line_search(&problem_inputs, &gradient, hessian_inverse, list_of_nodes, list_of_triangles, &array_of_nodes, &array_of_triangles, interface.clone(), true_voltages, current_injections, cost_function, previous_cost, component_type)?;

    return Ok((list_of_nodes, list_of_triangles, array_of_nodes, array_of_triangles, interface, problem_inputs, matrix, numerical_data, update, new_cost, new_momentum));
}

fn descend_in_specific_simple_component(interface: &Interface, tree: Tree, cost_function_type: usize, true_voltages: &Vec<C1>, numerical_data: &Vec<C1>, current_injections: &Vec<C1>, 
    list_of_nodes: &HashMap<usize, Node>, list_of_triangles: &HashMap<usize, Triangle>, array_of_nodes: &A2, array_of_triangles: &I2, problem_inputs: &ProblemInputs, 
    matrix: &C2, kernal_matrix: &C2, green_matrix: &C2, required_blocks: &Vec<C2>, cost_function: fn(&C1, &C1, usize) -> f64, previous_cost: f64, hessian_inverse: &C2, component_type: u8, momentum: Option<C1>) 
    -> Result<(Interface, ProblemInputs, C2, Vec<C1>, C1, f64, Option<C1>), Box<dyn Error>> {
    
    // compute gradient
    let mut gradient = compute_gradient(list_of_nodes, list_of_triangles, &array_of_nodes, &array_of_triangles, true_voltages, matrix, kernal_matrix, tree, interface, cost_function_type, problem_inputs, numerical_data, current_injections, component_type);
    println!("component: {:?}\n\tgrad = {:?}", component_type, gradient);
    
    // combine with momentum 
    if momentum.is_some() {
        let old_momentum = momentum.unwrap();
        gradient = old_momentum * MOMENTUM_COEFFICIENT + gradient * LEARNING_RATE;
        println!("momentum = {:?}", gradient);
    }
    let new_momentum = Some(gradient.clone());


    // perform line search (can be optimized if working with matrices, as only the diagonal scaling matrix is changing)
    if component_type == 1 {
        let (new_interface, new_problem_inputs, new_matrix, new_numerical_data, update, new_cost) = 
            quadratic_line_search_for_conductivity(&problem_inputs, &gradient, hessian_inverse, kernal_matrix, green_matrix, required_blocks, list_of_nodes, list_of_triangles, interface, true_voltages, current_injections, cost_function, previous_cost)?;
    
        return Ok((new_interface, new_problem_inputs, new_matrix, new_numerical_data, update, new_cost, new_momentum));
    } else if component_type == 2 {
        let (new_problem_inputs, new_matrix, new_numerical_data, update, new_cost) = 
            quadratic_line_search_for_impedance(&problem_inputs, &gradient, hessian_inverse, kernal_matrix, green_matrix, required_blocks, list_of_nodes, list_of_triangles, interface, true_voltages, current_injections, cost_function, previous_cost)?;
    
        return Ok((interface.clone(), new_problem_inputs, new_matrix, new_numerical_data, update, new_cost, new_momentum));
    } else {
        let (new_interface, new_problem_inputs, new_matrix, new_numerical_data, update, new_cost) = 
            quadratic_line_search_for_impedance_and_conductivity(&problem_inputs, &gradient, hessian_inverse, kernal_matrix, green_matrix, required_blocks, list_of_nodes, list_of_triangles, interface, true_voltages, current_injections, cost_function, previous_cost)?;
        
        return Ok((new_interface, new_problem_inputs, new_matrix, new_numerical_data, update, new_cost, new_momentum));
    }
}

fn compute_gradient(list_of_nodes: &HashMap<usize, Node>, list_of_triangles: &HashMap<usize, Triangle>, array_of_nodes: &A2, array_of_triangles: &I2, true_voltages: &Vec<C1>, matrix: &C2, kernal_matrix: &C2, tree: Tree, interface: &Interface,
    cost_function_type: usize, problem_inputs: &ProblemInputs, numerical_data: &Vec<C1>, current_injections: &Vec<C1>, gradient_type: u8) -> C1 {
    
    let number_of_current_injections = current_injections.len();

    // precompute preconditioner blocks for the adjoint problem
    let (diagonal, required_blocks) = compute_preconditioner_blocks(interface, list_of_nodes, list_of_triangles, problem_inputs);

    // compute the gradient
    // iterate through the different current injections
    // gradient is linear, so it is just sum of gradients of each cost function
    let mut all_gradients = Vec::new(); 
    for iter_count in 0..number_of_current_injections {
        let true_data = &true_voltages[iter_count];
        let x = numerical_data[iter_count].clone();

        let gradient;
        match gradient_type {
            1 => gradient = compute_gradient_of_cost_function_with_respect_to_electric_conductivities(matrix, kernal_matrix, interface, cost_function_type, true_data, &x, list_of_nodes, list_of_triangles, problem_inputs, &diagonal, &required_blocks),
            4 => gradient = compute_gradient_of_cost_function_with_respect_to_contact_impedances(matrix, kernal_matrix, interface, cost_function_type, true_data, &x, list_of_nodes, problem_inputs, &diagonal, &required_blocks),
            5 => gradient = compute_gradient_of_cost_function_with_respect_to_conductivity_and_impedances(matrix, kernal_matrix, interface, cost_function_type, true_data, &x, list_of_nodes, list_of_triangles, problem_inputs, &diagonal, &required_blocks),
            _ => panic!("This option is not implemented for gradient calculation")
        }

        all_gradients.push(gradient);
    }
    
    // save all gradients
    // let mut iter_count = 0;
    // for grad in &all_gradients {
    //     cem_model::write_outputs::write_result_into_file_4(grad,  &("grad_".to_string() + &iter_count.to_string() + ".txt"));
    //     iter_count += 1;
    // }
    // std::process::exit(0x0100);

    // // get the average of the gradients
    // let mut final_gradient = all_gradients[0].clone();

    // for i in 1..number_of_current_injections {
    //     final_gradient = final_gradient + &all_gradients[i];
    // }
    // final_gradient = final_gradient / (number_of_current_injections as f64);
    // println!("gradient = {:?}", final_gradient);
    
    // // if optimizing for contact impedance, be more selective of the injection patterns
    // if gradient_type == 4 && (number_of_current_injections > 2) {
    //     let mut final_gradient = C1::zeros(all_gradients[0].shape()[0]);
    //     for i in 1..number_of_current_injections {
    //         // in each gradient, find the two values that are the biggest in norm 
    //         // best way to acutally do a Kmeans problem and set the cluster around the smaller norm to zero

    //         let mut old_gradient = all_gradients[i].clone();
    //         // Sort
    //         let mut largest_index = 0;
    //         let mut largest_norm = old_gradient[0].norm();
    //         let mut second_index = 1;
    //         let mut second_norm = old_gradient[1].norm();

    //         if second_norm > largest_norm {
    //             std::mem::swap(&mut largest_index, &mut second_index);
    //             std::mem::swap(&mut largest_norm, &mut second_norm);
    //         }

    //         // Scan the rest of the gradient
    //         for i in 2..old_gradient.len() {
    //             let norm = old_gradient[i].norm();
    //             if norm > largest_norm {
    //                 // New largest found, demote current largest to second
    //                 second_index = largest_index;
    //                 second_norm = largest_norm;
    //                 largest_index = i;
    //                 largest_norm = norm;                    
    //             } else if norm > second_norm {
    //                 // New second largest found
    //                 second_index = i;
    //                 second_norm = norm;
    //             }
    //         }

    //         // Zero out everything except the top two
    //         for (i, val) in old_gradient.iter_mut().enumerate() {
    //             if i != largest_index && i != second_index {
    //                 *val = Complex64::new(0.0, 0.0);
    //             }
    //         }

    //         final_gradient = final_gradient + old_gradient;
    //     }
    //     final_gradient = final_gradient / (number_of_current_injections as f64);
    //     println!("custom gradient = {:?}", final_gradient);
    //     return final_gradient;
    // }

    // get the weighted average of the gradients
    let mut total_weight = complex_l2_norm(all_gradients[0].view());
    let mut final_gradient = all_gradients[0].clone() * total_weight;

    for i in 1..number_of_current_injections {
        final_gradient = final_gradient + &all_gradients[i] * complex_l2_norm(all_gradients[i].view());
        total_weight += complex_l2_norm(all_gradients[i].view());
    }
    final_gradient = final_gradient / total_weight;
    // println!("weighted gradient = {:?}", final_gradient);

    // if gradient_type == 5 {
    //     println!("weighted gradient = {:?}", final_gradient);
    // }
    
    // std::process::exit(0x0100);
    return final_gradient;
}

fn check_for_convergence(old_cost: f64, new_cost: f64, iterations: usize, max_iterations: usize) -> bool {
    let mut converged = false;
     // check for convergence
    if (old_cost - new_cost).abs() < CONVERGENCE_THRESHOLD {
        converged = true;
        println!("error has converged");
    }
    if old_cost < new_cost {
        panic!("minimization has a problem, the cost function has increased");
    }

    if new_cost < 1e-4 {
        converged = true;
        println!("convergence is completed");
    }

    // check if max iterations has been reached
    if iterations > max_iterations {
        converged = true;
        println!("maximum iterations reached");
    }

    return converged;
}

pub(crate) fn compute_preconditioner_blocks(interface: &Interface, list_of_nodes: &HashMap<usize, Node>, list_of_triangles: &HashMap<usize, Triangle>, problem_inputs: &ProblemInputs) -> (C1, Vec<C2>) {

    // create preconditioner
    let identity_coefficient = create_identity_coefficients(interface, list_of_nodes);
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