use core::f64;
use std::{collections::HashMap, error::Error, panic, println, time::Instant};

use data_logger::DataLogger;
use dual_numbers::dual_matrix_to_real;
use ndarray::{Axis, concatenate, s};
use num_complex::Complex64;
use problem_inputs::{constants::{CONVERGENCE_THRESHOLD, LEARNING_RATE, MOMENTUM_COEFFICIENT, NUMBER_OF_SPHERICAL_HARMONICS, USE_BFGS}, problem_inputs::ProblemInputs};
use structures::{C1, C2, D2, I2, interface::Interface, node_dual::NodeDual, triangle_dual::TriangleDual};

use crate::{CostType, INJECTION_PATTERNS_PSEUDO_INVERSE, adjoint_methods_dual_version::compute_shape_gradient_dual, armijo_backtracking_all::armijo_backtracking_all, cost_functions::find_cost_function, gradient_decent_dual_version::descend_in_specific_simple_component, utils::{compute_initial_matrices, create_small_ctov, find_direction_of_descent, find_important_patterns, get_pseudo_inverse}};


// component-wise gradient descent (no BFGS, parameters are split into 3 types, which are optimized for one after another)
// we also decide to include momentum.
pub fn gradient_descent(mut interface: Interface, original_measured_voltages: &C2, mut array_of_nodes: D2, mut array_of_triangles: I2, mut problem_inputs: ProblemInputs, 
    mut list_of_nodes: HashMap<usize, NodeDual>, mut list_of_triangles: HashMap<usize, TriangleDual>, cost_function_type: usize, original_injection_patterns: &C2, mut logger: DataLogger, to_optimize: (bool, bool, bool)) -> ProblemInputs {
    // gradient descent
    // first do electric conductivities, then centers, and then spherical harmonics
    // constants
    let max_iterations = 3 * 50; // for the 3 different component types. 
    let number_of_electrodes = problem_inputs.get_number_of_electrodes();

    // choices for solver
    let use_svd = true;    // use a smaller basis for the injection patterns
    let map_back = true;    // use the original cost function (only possible if number of patterns to use in SVD is = L-1 )

    // what to optimize
    let optimize_contact_impedance = to_optimize.0;
    let optimize_electrical_conductivity = to_optimize.1;
    let optimize_shape = to_optimize.2;
    let mut optimize_spherical_harmonics = false;

    // find the correct cost function
    let cost_function = find_cost_function(cost_function_type);
    let mut previous_cost;

    // store previous gradients;
    let mut previous_impedance_gradient = None;
    let mut previous_gradients = None;

    
    // initialization step: generate the momentums
    let mut shape_momentum: Option<C1> = None;
    // let mut spherical_harmonic_momentum;
    let mut electric_conductivity_momentum: Option<C1> = None;
    let mut contact_impedance_momentum: Option<C1> = None;

    // get non-dual list of nodes and triangles
    let list_of_nodes_real = structures::node_duals_to_node(list_of_nodes.clone());
    let list_of_triangles_real = structures::triangle_duals_to_triangles(list_of_triangles.clone());

    // choose which injection patterns to use
    let ctov = create_small_ctov(original_measured_voltages, original_injection_patterns);
    let (chosen_injection_patterns, chosen_measured_voltage, map_to_old_patterns) = find_important_patterns(&original_measured_voltages, number_of_electrodes, &ctov, &original_injection_patterns);
    let mut voltages_to_optimize;
    let injections_to_optimize;
    if use_svd {
        voltages_to_optimize = chosen_measured_voltage.clone();
        injections_to_optimize = chosen_injection_patterns.clone();
    } else {
        voltages_to_optimize = original_measured_voltages.clone();
        injections_to_optimize = original_injection_patterns.clone();
    }
    if map_back {
        voltages_to_optimize = original_measured_voltages.clone();
        let injection_patterns_pseudo_inverse = get_pseudo_inverse(&original_injection_patterns);
        INJECTION_PATTERNS_PSEUDO_INVERSE.set(injection_patterns_pseudo_inverse).unwrap();
    } else {
        let injection_patterns_pseudo_inverse = get_pseudo_inverse(&injections_to_optimize);
        INJECTION_PATTERNS_PSEUDO_INVERSE.set(injection_patterns_pseudo_inverse).unwrap();
    }

    // compute cost through forward solve
    let mut solutions_x ;
    let mut matrix;
    let mut kernal_matrix;
    let green_matrix;
    let outer_kernal_matrix;
    let outer_green_matrix;
    println!("performing initial solve with {:?} patterns", injections_to_optimize.ncols());
    let time = Instant::now();
    (matrix, kernal_matrix, green_matrix, outer_kernal_matrix, outer_green_matrix, _, _, solutions_x) = compute_initial_matrices(&interface, &list_of_nodes_real, &list_of_triangles_real, &problem_inputs, &injections_to_optimize);
    let current_cost;
    if map_back {
        let temp_x = solutions_x.dot(&map_to_old_patterns);
        current_cost = cost_function(&voltages_to_optimize, &temp_x, list_of_nodes.len());
    } else {
        current_cost = cost_function(&voltages_to_optimize, &solutions_x, list_of_nodes.len());
    }
    println!("time for initial forward solve = {:?}", time.elapsed());
    println!("\tinitial current cost = {:?}", current_cost);
    previous_cost = current_cost;

    let mut iteration_counter = 0;
    logger.log_iteration(iteration_counter, &problem_inputs, current_cost).expect("Failed to log iteration");
    logger.flush().expect("Failed to flush");
    iteration_counter += 1;

    println!("starting minimization");
    let mut converged = !optimize_contact_impedance;
    // first minimize in impedance only
    // create a small hessian and hessian inverse for impedances
    let number_of_electrodes = problem_inputs.get_number_of_electrodes();
    let mut impedance_hessian = C2::eye(2 * number_of_electrodes);
    let mut impedance_hessian_inverse = C2::eye(2 * number_of_electrodes);
    while converged == false {
        let mut _update = C1::zeros(1);
        let mut current_cost = previous_cost;

        let old_momentum = contact_impedance_momentum.clone();
        match descend_in_specific_simple_component(&interface, cost_function_type, &voltages_to_optimize, &solutions_x, &injections_to_optimize, &list_of_nodes_real, &list_of_triangles_real, 
            &problem_inputs, &matrix, &kernal_matrix, &green_matrix, cost_function, current_cost, impedance_hessian.clone(), impedance_hessian_inverse.clone(), 2, contact_impedance_momentum, previous_impedance_gradient.clone(), map_back, &map_to_old_patterns) {
            
            Ok((new_interface, new_problem_inputs,
                new_matrix, new_numerical_data, new_update, new_current_cost, new_momentum, new_hessian, new_hessian_inverse, next_gradient)) => {
                (interface, problem_inputs, matrix, solutions_x, _update, current_cost, contact_impedance_momentum, impedance_hessian, impedance_hessian_inverse, previous_impedance_gradient)
                    = (new_interface, new_problem_inputs, new_matrix, new_numerical_data, new_update, new_current_cost, new_momentum, new_hessian, new_hessian_inverse, next_gradient)
            } Err(e) => {
                // optimize_contact_impedance = false;
                contact_impedance_momentum = old_momentum;
                println!("Error = {:?}", e);
            }
        } 
        
        logger.log_iteration(iteration_counter, &problem_inputs, previous_cost).expect("Failed to log iteration");
        logger.flush().expect("Failed to flush");
        iteration_counter += 1;

        problem_inputs.display_parameters(false, true, false);

        converged = check_for_convergence(previous_cost, current_cost, iteration_counter, 10);
        previous_cost = current_cost;
    }

    converged = false;

    // initialize hessians for all components
    let (mut hessian, mut hessian_inverse) = crate::utils::initialize_hessian_inverse_for_all_components(to_optimize, &problem_inputs);

    // use the previous impedance hessians 
    if to_optimize.0 {
        let number_of_electrodes = problem_inputs.get_number_of_electrodes();
        hessian.slice_mut(s![0..(2 * number_of_electrodes),0..(2 * number_of_electrodes)]).assign(&impedance_hessian);
        hessian_inverse.slice_mut(s![0..(2 * number_of_electrodes),0..(2 * number_of_electrodes)]).assign(&impedance_hessian_inverse);
    }

    println!("starting full optimization");
    // now do gradient descent for all components together
    while converged == false {
        // println!("next step");

        let mut _update = C1::zeros(1);
        let mut current_cost = previous_cost;

        match descend_in_all_components(to_optimize, &interface, cost_function_type, &voltages_to_optimize, &injections_to_optimize, &solutions_x, &kernal_matrix, 
            &list_of_nodes, &list_of_triangles, &array_of_nodes, &array_of_triangles, 
            &problem_inputs, &matrix, &outer_kernal_matrix, &outer_green_matrix, cost_function, current_cost, hessian.clone(), hessian_inverse.clone(), shape_momentum.clone(), electric_conductivity_momentum.clone(), contact_impedance_momentum.clone(), 
            map_back, &map_to_old_patterns, previous_gradients.clone(), optimize_spherical_harmonics) {

            Ok((new_list_of_nodes, new_list_of_triangles, new_array_of_nodes, new_array_of_triangles, new_interface, new_problem_inputs, 
                new_matrix, new_kernal_matrix, new_green_matrix, new_numerical_data, new_update, new_cost, new_shape_momentum, conductivity_momentum, impedance_momentum, new_hessian, new_hessian_inverse, next_gradients)) => {
                // println!("descent in all components sucessful");
                (list_of_nodes, list_of_triangles, array_of_nodes, array_of_triangles, interface, problem_inputs, matrix, kernal_matrix, _, solutions_x, _update, current_cost, 
                    shape_momentum, electric_conductivity_momentum, contact_impedance_momentum, hessian, hessian_inverse, previous_gradients) = 
                    (new_list_of_nodes, new_list_of_triangles, new_array_of_nodes, new_array_of_triangles, new_interface, new_problem_inputs, 
                    new_matrix, new_kernal_matrix, new_green_matrix, new_numerical_data, new_update, new_cost, new_shape_momentum, conductivity_momentum, impedance_momentum, new_hessian, new_hessian_inverse, next_gradients);

            } Err(e) => {
                // println!("descent in all components failed");
                // optimize_center = false;
                println!("Error = {:?}", e);
                // turn on spherical harmonic optimization
                if to_optimize.2 {
                    optimize_spherical_harmonics = true;
                }
            }
        }
        logger.log_iteration(iteration_counter, &problem_inputs, current_cost).expect("Failed to log iteration");
        logger.flush().expect("Failed to flush");
        iteration_counter += 1;

        if iteration_counter % 1 == 0 {

            problem_inputs.display_parameters(optimize_electrical_conductivity, optimize_contact_impedance, optimize_shape);
            interface.print_mesh_data(0);

            // println!("update = {:?}", update);
            println!("iteration {:?}, current cost = {:?}\n", iteration_counter, current_cost);
        }

        // check for convergence
        converged = check_for_convergence(previous_cost, current_cost, iteration_counter, max_iterations);
        previous_cost = current_cost;
    }

    logger.flush().expect("Failed final flush");
    
    problem_inputs
}


fn descend_in_all_components(to_optimize: (bool, bool, bool), interface: &Interface, cost_function_type: usize, 
    voltages_to_consider: &C2, injection_patterns: &C2, simulated_x: &C2, // for computing the shape gradient
    kernal_matrix: &C2, 
    list_of_nodes: &HashMap<usize, NodeDual>, list_of_triangles: &HashMap<usize, TriangleDual>, array_of_nodes: &D2, array_of_triangles: &I2, problem_inputs: &ProblemInputs, 
    matrix: &C2, outer_kernal_matrix: &C2, outer_green_matrix: &C2, cost_function: CostType, previous_cost: f64, 
    mut hessian: C2, mut hessian_inverse: C2, 
    mut shape_momentum: Option<C1>, mut conductivity_momentum: Option<C1>, mut impedance_momentum: Option<C1>, // momentums 
    map_back: bool, map_to_old_patterns: &C2,
    previous_gradients: Option<Vec<C1>>,
    optimize_spherical_harmonics: bool
    ) -> Result<(HashMap<usize, NodeDual>, HashMap<usize, TriangleDual>, D2, I2, Interface, ProblemInputs, C2, C2, C2, C2, C1, f64, Option<C1>, Option<C1>, Option<C1>, C2, C2, Option<Vec<C1>>), Box<dyn Error>> {
    
    let mut shape_gradient;
    let mut old_gradients;
    let mut gradient_types = Vec::new();
    if previous_gradients.is_some() {
        let gradients = previous_gradients.unwrap();
        old_gradients = gradients.clone();
        if to_optimize.0 {
            gradient_types.push(true);
        }
        if to_optimize.1 {
            gradient_types.push(true);
        }
        if to_optimize.2 {
            gradient_types.push(false);
        }
    } else {
        old_gradients = Vec::new();
        if to_optimize.2 {
            let tree = fmm_ad::tree_structures::create_tree_structure(&list_of_nodes, &list_of_triangles);
            shape_gradient = compute_shape_gradient_dual(list_of_nodes, list_of_triangles, matrix, tree, interface, cost_function_type, problem_inputs, 
                injection_patterns, voltages_to_consider, simulated_x, map_back, map_to_old_patterns);
            println!("gradient computed: {:?}", shape_gradient.clone());
            if shape_momentum.is_some() {
                let old_momentum = shape_momentum.unwrap();
                shape_gradient = old_momentum * MOMENTUM_COEFFICIENT + shape_gradient * LEARNING_RATE;
                
            }
            shape_momentum = Some(shape_gradient.clone());
        } else {
            shape_gradient = C1::zeros(1);
        }

        // the dual numbers are no longer needed
        let list_of_nodes_real = structures::node_duals_to_node(list_of_nodes.clone());
        let list_of_triangles_real = structures::triangle_duals_to_triangles(list_of_triangles.clone());

        if to_optimize.0 {            
            let mut contact_impedance_gradient = crate::utils_for_simple_components::compute_gradient(&list_of_nodes_real, &list_of_triangles_real, voltages_to_consider, matrix, kernal_matrix, interface, cost_function_type, problem_inputs, 
                simulated_x, injection_patterns, 2, map_back, map_to_old_patterns);
            // println!("component: {:?}\n\tgrad = {:?}", 2, contact_impedance_gradient);

            // combine with momentum 
            if impedance_momentum.is_some() {
                let old_momentum = impedance_momentum.unwrap();
                contact_impedance_gradient = old_momentum * MOMENTUM_COEFFICIENT + contact_impedance_gradient * LEARNING_RATE;
                // println!("momentum = {:?}", gradient);
            }
            impedance_momentum = Some(contact_impedance_gradient.clone());

            old_gradients.push(contact_impedance_gradient.clone());
            gradient_types.push(true);
        }

        // optimize conductivity
        if to_optimize.1 {
            let mut conductivity_gradient = crate::utils_for_simple_components::compute_gradient(&list_of_nodes_real, &list_of_triangles_real, voltages_to_consider, matrix, kernal_matrix, interface, cost_function_type, problem_inputs, 
                simulated_x, injection_patterns, 1, map_back, map_to_old_patterns);
            // println!("component: {:?}\n\tgrad = {:?}", 1, conductivity_gradient);

            // combine with momentum 
            if conductivity_momentum.is_some() {
                let old_momentum = conductivity_momentum.unwrap();
                conductivity_gradient = old_momentum * MOMENTUM_COEFFICIENT + conductivity_gradient * LEARNING_RATE;
                // println!("momentum = {:?}", gradient);
            }
            conductivity_momentum = Some(conductivity_gradient.clone());

            old_gradients.push(conductivity_gradient.clone());
            gradient_types.push(true);
        }

        // only add shape gradient at the end
        if to_optimize.2 {
            old_gradients.push(shape_gradient);
            gradient_types.push(false);
        }
    }

    // get old parameters so we can compute update
    let mut old_impedances = C1::zeros(0);
    let mut old_conductivities = C1::zeros(0);
    let mut old_shapes = C1::zeros(0);
    if to_optimize.0 {
        old_impedances = C1::from_vec(problem_inputs.get_contact_impedances());
    }
    if to_optimize.1 {
        let temp = problem_inputs.get_electrical_conductivities();
        old_conductivities = C1::from_vec(temp);
    }
    if to_optimize.2 {
        let old_centers = problem_inputs.get_centers();

        for i in 1..old_centers.len() {
            let center = &old_centers[i];
            let center = center.mapv(Complex64::from);
            old_shapes = concatenate(Axis(0), &[old_shapes.view(), center.view()]).expect("unable to concatenate old parameters");
        }

        let old_spherical_harmonics = problem_inputs.get_spherical_harmonic_coefficients();

        for i in 1..old_spherical_harmonics.len() {
            let sh = &old_spherical_harmonics[i];
            let sh = sh.mapv(Complex64::from);
            let sh = sh.slice(s![0..(NUMBER_OF_SPHERICAL_HARMONICS+1)]).to_owned();
            old_shapes = concatenate(Axis(0), &[old_shapes.view(), sh.view()]).expect("unable to concatenate old parameters");
        }
    }

    // construct the full gradient for armijo
    let mut full_gradient = C1::zeros(0);
    for i in 0..old_gradients.len() {
        let grad = &old_gradients[i];
        full_gradient = concatenate(Axis(0), &[full_gradient.view(), grad.view()]).expect("unable to concatenate gradients in full gradient descent");
    }

    println!("full gradient = ");
    print_gradient(&full_gradient);

    let mut direction = find_direction_of_descent(gradient_types.clone(), &old_gradients, USE_BFGS, &hessian_inverse);
    // only now check if we want to set the spherical harmonics to zero
    if to_optimize.2 {
        if !optimize_spherical_harmonics {
            let number_of_inner_interfaces = problem_inputs.get_number_of_interfaces() - 1;
            let number_of_electrodes = problem_inputs.get_number_of_electrodes();
            direction = set_spherical_harmonics_gradient_to_zero(number_of_inner_interfaces, to_optimize, number_of_electrodes, direction);
        }
    }

    println!("direction = ");
    print_gradient(&direction);

    // println!("direction shape = {:?}", direction.shape());
    // split direction into the different directions 
    let mut start_row = 0;
    let impedance_direction;
    let number_of_electrodes = problem_inputs.get_number_of_electrodes();
    if to_optimize.0 {
        impedance_direction = direction.slice(s![start_row..start_row + number_of_electrodes]).to_owned();
        start_row += number_of_electrodes;
    } else {
        impedance_direction = C1::zeros(0);
    }
    // println!("start row = {:?}", start_row);
    let number_of_interfaces = problem_inputs.get_number_of_interfaces();
    let conductivity_direction;
    if to_optimize.1 {
        conductivity_direction = direction.slice(s![start_row..start_row + number_of_interfaces]).to_owned();
        start_row += number_of_interfaces;
    } else {
        conductivity_direction = C1::zeros(0);
    }
    // println!("start row = {:?}", start_row);
    let shape_direction;
    if to_optimize.2 {
        let total_number_of_shape_parameters = (number_of_interfaces - 1) * (3 + problem_inputs::constants::NUMBER_OF_SPHERICAL_HARMONICS + 1);
        shape_direction = direction.slice(s![start_row..start_row + total_number_of_shape_parameters]).to_owned();
    } else {
        shape_direction = C1::zeros(0);
    }
    // println!("start row = {:?}", start_row);

    let list_of_nodes_real = structures::node_duals_to_node(list_of_nodes.clone());
    let list_of_triangles_real = structures::triangle_duals_to_triangles(list_of_triangles.clone());
    let array_of_nodes_real = dual_matrix_to_real(&array_of_nodes);

    // println!("starting armijo");

    let (new_list_of_nodes, new_list_of_triangles, new_array_of_nodes, new_array_of_triangles, new_interface, new_problem_inputs, new_matrix, new_kernal_matrix, new_green_matrix, new_simulated_x, new_update, new_new_cost);
    match armijo_backtracking_all(to_optimize, &problem_inputs, &shape_direction, &conductivity_direction, &impedance_direction, &full_gradient, &list_of_nodes_real, &list_of_triangles_real, &array_of_nodes_real, &array_of_triangles, interface.clone(), 
    voltages_to_consider, injection_patterns, cost_function, previous_cost, outer_kernal_matrix, outer_green_matrix, map_back, map_to_old_patterns) {
        Ok((temp_list_of_nodes, temp_list_of_triangles, temp_array_of_nodes, temp_array_of_triangles, temp_interface, temp_problem_inputs, temp_matrix, temp_kernal_matrix, temp_green_matrix,
        temp_numerical_data, temp_update, temp_cost)) => {
            (new_list_of_nodes, new_list_of_triangles, new_array_of_nodes, new_array_of_triangles, new_interface, new_problem_inputs, new_matrix, new_kernal_matrix, new_green_matrix, new_simulated_x, new_update, new_new_cost) 
            = (temp_list_of_nodes, temp_list_of_triangles, temp_array_of_nodes, temp_array_of_triangles, temp_interface, temp_problem_inputs, temp_matrix, temp_kernal_matrix, temp_green_matrix,
        temp_numerical_data, temp_update, temp_cost);
        } Err(_e) => {
            println!("BFGS didn't work, switching to gradient"); 
            let direction = find_direction_of_descent(gradient_types, &old_gradients, false, &hessian_inverse);

            // split direction into the different directions 
            let mut start_row = 0;
            let impedance_direction;
            let number_of_electrodes = problem_inputs.get_number_of_electrodes();
            if to_optimize.0 {
                impedance_direction = direction.slice(s![start_row..start_row + number_of_electrodes]).to_owned();
                start_row += number_of_electrodes;
            } else {
                impedance_direction = C1::zeros(0);
            }
            let number_of_interfaces = problem_inputs.get_number_of_interfaces();
            let conductivity_direction;
            if to_optimize.1 {
                conductivity_direction = direction.slice(s![start_row..start_row + number_of_interfaces]).to_owned();
                start_row += number_of_interfaces;
            } else {
                conductivity_direction = C1::zeros(0);
            }
            let shape_direction;
            if to_optimize.2 {
                let total_number_of_shape_parameters = (number_of_interfaces - 1) * (3 + problem_inputs::constants::NUMBER_OF_SPHERICAL_HARMONICS + 1);
                shape_direction = direction.slice(s![start_row..start_row + total_number_of_shape_parameters]).to_owned();
            } else {
                shape_direction = C1::zeros(0);
            }

            // reset hessian and hessian_inverse;
            let d = hessian.shape()[0];
            hessian = C2::eye(d); 
            hessian_inverse = C2::eye(d);


            (new_list_of_nodes, new_list_of_triangles, new_array_of_nodes, new_array_of_triangles, new_interface, new_problem_inputs, new_matrix, new_kernal_matrix, new_green_matrix, new_simulated_x, new_update, new_new_cost) 
                = armijo_backtracking_all(to_optimize, &problem_inputs, &shape_direction, &conductivity_direction, &impedance_direction, &full_gradient, &list_of_nodes_real, &list_of_triangles_real, &array_of_nodes_real, &array_of_triangles, interface.clone(), 
                voltages_to_consider, injection_patterns, cost_function, previous_cost, outer_kernal_matrix, outer_green_matrix, map_back, map_to_old_patterns)?;
        }
    }

    // update hessians
    let next_gradients;
    if USE_BFGS {
        let new_impedances ;
        let new_conductivities;
        let mut new_shapes = C1::zeros(0);

        let mut new_gradients = Vec::new();

        let mut shape_gradient;
        if to_optimize.2 {
            let tree = fmm_ad::tree_structures::create_tree_structure(&new_list_of_nodes, &new_list_of_triangles);
            shape_gradient = compute_shape_gradient_dual(&new_list_of_nodes, &new_list_of_triangles, &new_matrix, tree, &new_interface, cost_function_type, &new_problem_inputs, 
                injection_patterns, voltages_to_consider, &new_simulated_x, map_back, map_to_old_patterns);
            // println!("gradient computed: {:?}", shape_gradient.clone());
            if shape_momentum.is_some() {
                let old_momentum = shape_momentum.unwrap();
                shape_gradient = old_momentum * MOMENTUM_COEFFICIENT + shape_gradient * LEARNING_RATE;  
            }
            shape_momentum = Some(shape_gradient.clone());
        } else {
            shape_gradient = C1::zeros(1);
        }

        // the dual numbers are no longer needed
        let list_of_nodes_real = structures::node_duals_to_node(new_list_of_nodes.clone());
        let list_of_triangles_real = structures::triangle_duals_to_triangles(new_list_of_triangles.clone());

        let mut updates = Vec::new();
        let mut gradient_types = Vec::new();

        // optimize impedance
        if to_optimize.0 {
            new_impedances = C1::from_vec(new_problem_inputs.get_contact_impedances());
            updates.push(new_impedances - old_impedances);

            let mut contact_impedance_gradient = crate::utils_for_simple_components::compute_gradient(&list_of_nodes_real, &list_of_triangles_real, voltages_to_consider, 
                &new_matrix, &new_kernal_matrix, &new_interface, cost_function_type, &new_problem_inputs, 
                &new_simulated_x, injection_patterns, 2, map_back, map_to_old_patterns);
            // println!("component: {:?}\n\tgrad = {:?}", 2, contact_impedance_gradient);

            // combine with momentum 
            if impedance_momentum.is_some() {
                let old_momentum = impedance_momentum.unwrap();
                contact_impedance_gradient = old_momentum * MOMENTUM_COEFFICIENT + contact_impedance_gradient * LEARNING_RATE;
                // println!("momentum = {:?}", gradient);
            }
            impedance_momentum = Some(contact_impedance_gradient.clone());

            new_gradients.push(contact_impedance_gradient);
            gradient_types.push(true);
        }

        // optimize conductivity
        if to_optimize.1 {
            let temp = new_problem_inputs.get_electrical_conductivities();
            new_conductivities = C1::from_vec(temp);
            updates.push(new_conductivities - old_conductivities);

            let mut conductivity_gradient = crate::utils_for_simple_components::compute_gradient(&list_of_nodes_real, &list_of_triangles_real, voltages_to_consider, 
                &new_matrix, &new_kernal_matrix, &new_interface, cost_function_type, &new_problem_inputs, 
                &new_simulated_x, injection_patterns, 1, map_back, map_to_old_patterns);
            // println!("component: {:?}\n\tgrad = {:?}", 1, conductivity_gradient);

            // combine with momentum 
            if conductivity_momentum.is_some() {
                let old_momentum = conductivity_momentum.unwrap();
                conductivity_gradient = old_momentum * MOMENTUM_COEFFICIENT + conductivity_gradient * LEARNING_RATE;
            }
            conductivity_momentum = Some(conductivity_gradient.clone());

            new_gradients.push(conductivity_gradient);
            gradient_types.push(true);
        }
        
        // only add shape gradient at the end
        if to_optimize.2 {
            let new_centers = new_problem_inputs.get_centers();
            for i in 1..new_centers.len() {
                let center = &new_centers[i];
                let center = center.mapv(Complex64::from);
                new_shapes = concatenate(Axis(0), &[new_shapes.view(), center.view()]).expect("unable to concatenate old parameters");
            }

            let new_spherical_harmonics = new_problem_inputs.get_spherical_harmonic_coefficients();

            for i in 1..new_spherical_harmonics.len() {
                let sh = &new_spherical_harmonics[i];
                let sh = sh.mapv(Complex64::from);
                let sh = sh.slice(s![0..(NUMBER_OF_SPHERICAL_HARMONICS+1)]).to_owned();
                new_shapes = concatenate(Axis(0), &[new_shapes.view(), sh.view()]).expect("unable to concatenate old parameters");
            }

            updates.push(new_shapes - old_shapes);

            new_gradients.push(shape_gradient);
            gradient_types.push(false);
        }
        (hessian, hessian_inverse) = crate::utils::update_hessian_inverse(hessian, hessian_inverse, gradient_types, &old_gradients, &new_gradients, &updates);
        next_gradients = Some(new_gradients);
    } else {
        next_gradients = None;
    }
    return Ok((new_list_of_nodes, new_list_of_triangles, new_array_of_nodes, new_array_of_triangles, new_interface, new_problem_inputs, new_matrix, new_kernal_matrix, new_green_matrix, new_simulated_x, new_update, new_new_cost, 
        shape_momentum, conductivity_momentum, impedance_momentum, hessian, hessian_inverse, next_gradients));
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

    if new_cost < 1e-8 {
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

fn set_spherical_harmonics_gradient_to_zero(number_of_inner_interfaces: usize, to_optimize: (bool, bool, bool), number_of_electrodes: usize, mut gradient: C1) -> C1 {

    let mut param_iter = 0;
    // skip the other parameters
    if to_optimize.0 {
        param_iter += number_of_electrodes;
    }
    if to_optimize.1 {
        param_iter += number_of_inner_interfaces + 1;
    }
    // skip the centers
    param_iter += number_of_inner_interfaces * 3;
    for _ in 1..number_of_inner_interfaces+1 {
        for _ in 0..(problem_inputs::constants::NUMBER_OF_SPHERICAL_HARMONICS + 1) {
            gradient[param_iter] = Complex64::ZERO;
            param_iter += 1;
        }
    }

    gradient
}

fn print_gradient(gradient: &C1) {
    let mut switch = 0;
    for i in 0..gradient.len() {
        let val = gradient[i];
        if switch == 3 {
            if val.im < 0.0 {
                print!("z_{:?}: {:.4} - {:.4}i\n", i, val.re, -val.im);
            } else {
                print!("z_{:?}: {:.4} + {:.4}i\n", i, val.re, val.im);
            }
            switch = 0;
        } else {
            if val.im < 0.0 {
                print!("z_{:?}: {:.4} - {:.4}i, \t", i, val.re, -val.im);
            } else {
                print!("z_{:?}: {:.4} + {:.4}i, \t", i, val.re, val.im);
            }
            switch += 1;
        }
    }
    println!("");
}