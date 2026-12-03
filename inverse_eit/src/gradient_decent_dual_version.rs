use core::f64;
use std::{collections::HashMap, error::Error, time::Instant};


use data_logger::DataLogger;
use dual_numbers::dual_matrix_to_real;
use fmm_ad::tree_structures::TreeDual;
use num_complex::Complex64;
use problem_inputs::{constants::{CONVERGENCE_THRESHOLD, LEARNING_RATE, MOMENTUM_COEFFICIENT, USE_BFGS}, problem_inputs::ProblemInputs};
use structures::{C1, C2, D2, I2, interface::Interface, node::Node, node_dual::NodeDual, triangle::Triangle, triangle_dual::TriangleDual};

use crate::{CostType, ELECTRODE_LOCATIONS, INJECTION_PATTERNS_PSEUDO_INVERSE, adjoint_methods_dual_version::compute_shape_gradient_dual, armijo_backtracking::armijo_backtracking, armijo_backtracking_shape::armijo_backtracking_shape, cost_functions::find_cost_function, utils::{apply_complex_hessian_inverse_in_bfgs, check_if_you_should_update_hessian, compute_initial_matrices, create_small_ctov, find_important_patterns, get_electrode_locations, get_pseudo_inverse, initialize_hessian_inverses}};


// component-wise gradient descent (no BFGS, parameters are split into 3 types, which are optimized for one after another)
// we also decide to include momentum.
pub fn component_gradient_descent(mut interface: Interface, original_measured_voltages: &C2, mut array_of_nodes: D2, mut array_of_triangles: I2, mut problem_inputs: ProblemInputs, 
    mut list_of_nodes: HashMap<usize, NodeDual>, mut list_of_triangles: HashMap<usize, TriangleDual>, cost_function_type: usize, original_injection_patterns: &C2, mut logger: DataLogger, to_optimize: (bool, bool, bool)) -> ProblemInputs {
    // component wise gradient descent
    // first do electric conductivities, then centers, and then spherical harmonics

    println!("optimizing using cost function type {:?}", cost_function_type);

    // constants
    let max_iterations = 3 * 50; // for the 3 different component types. 
    let number_of_electrodes = problem_inputs.get_number_of_electrodes();

    // choices for solver
    let use_svd = true;    // use a smaller basis for the injection patterns
    let map_back = true;    // use the original cost function (only possible if number of patterns to use in SVD is = L-1 )

    // if using the wasserstein cost function, initialize the electrode locations
    if cost_function_type == 4 {
        let locations = get_electrode_locations(&problem_inputs);
        ELECTRODE_LOCATIONS.set(locations).unwrap();
    }

    // initialize hessians
    let (mut impedance_hessian, mut impedance_hessian_inverse, mut conductivity_hessian, mut conductivity_hessian_inverse, mut shape_hessian, mut shape_hessian_inverse) = initialize_hessian_inverses(&problem_inputs);
    
    // store gradients
    let mut previous_shape_gradient = None;
    let mut previous_impedance_gradient = None;
    let mut previous_conductivity_gradient = None;

    // find the correct cost function
    let cost_function = find_cost_function(cost_function_type);
    let mut previous_cost;
    
    // initialization step: generate the momentums
    let mut shape_momentum: Option<C1> = None;
    let mut electric_conductivity_momentum: Option<C1> = None;
    let mut contact_impedance_momentum: Option<C1> = None;

    // first only optimize impedance since it has the greatest effect
    let optimize_electrical_conductivity = to_optimize.1;
    let mut optimize_contact_impedance = to_optimize.0;
    let optimize_shape = to_optimize.2;
    let mut optimize_spherical_harmonics = false;

    // get non-dual list of nodes and triangles
    let mut list_of_nodes_real = structures::node_duals_to_node(list_of_nodes.clone());
    let mut list_of_triangles_real = structures::triangle_duals_to_triangles(list_of_triangles.clone());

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
    // println!("injections = {:?}", injections_to_optimize.shape());
    // println!("pseudo inverse = {:?}", INJECTION_PATTERNS_PSEUDO_INVERSE.get().unwrap().shape());

    // compute cost through forward solve
    let mut solutions_x ;
    let mut matrix;
    let mut kernal_matrix;
    let mut green_matrix;
    let outer_kernal_matrix;
    let outer_green_matrix;
    println!("performing initial solve with {:?} patterns", injections_to_optimize.ncols());
    let time = Instant::now();
    (matrix, kernal_matrix, green_matrix, outer_kernal_matrix, outer_green_matrix, _, _, solutions_x) = compute_initial_matrices(&interface, &list_of_nodes_real, &list_of_triangles_real, &problem_inputs, &injections_to_optimize);
    // now compute initial costs
    // println!("now computing costs {:?}, {:?}", solutions_x.shape(), map_to_old_patterns.shape());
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

    let mut current_cost = previous_cost;
    println!("starting minimization");

    let mut converged = !optimize_contact_impedance;
    // first minimize in impedance only
    while converged == false {
        let mut _update = C1::zeros(1);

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
                eprintln!("Error = {:?}", e);
            }
        } 
        
        logger.log_iteration(iteration_counter, &problem_inputs, current_cost).expect("Failed to log iteration");
        logger.flush().expect("Failed to flush");
        iteration_counter += 1;

        problem_inputs.display_parameters(false, true, false);

        converged = check_for_convergence(previous_cost, current_cost, iteration_counter, 15);
        previous_cost = current_cost;
    }

    // now do gradient descent for all components
    converged = false;
    println!("finished initial optimization in impedance");
    println!("iteration {:?}, current cost = {:?}\n", iteration_counter, previous_cost);

    while converged == false {
        println!("next step");

        let mut update = C1::zeros(1);
        // step in shape
        if optimize_shape {
            // regenerate the tree
            let tree_dual = fmm_ad::tree_structures::create_tree_structure(&list_of_nodes, &list_of_triangles);

            let old_momentum = shape_momentum.clone();
            match descend_in_shape_component(&interface, tree_dual, cost_function_type, &voltages_to_optimize, &injections_to_optimize, &solutions_x, 
                &list_of_nodes, &list_of_triangles, &array_of_nodes, &array_of_triangles, 
                &problem_inputs, &matrix, &outer_kernal_matrix, &outer_green_matrix, cost_function, current_cost, shape_hessian.clone(), shape_hessian_inverse.clone(), shape_momentum, 
                map_back, &map_to_old_patterns, previous_shape_gradient.clone(), optimize_spherical_harmonics) {

                Ok((new_list_of_nodes, new_list_of_triangles, new_array_of_nodes, new_array_of_triangles, new_interface, new_problem_inputs, 
                    new_matrix, new_kernal_matrix, new_green_matrix, new_numerical_data, new_update, new_cost, new_momentum, new_hessian, new_hessian_inverse, new_next_gradient)) => {
                    
                    previous_impedance_gradient = None;
                    (impedance_hessian, impedance_hessian_inverse) = reset_bfgs(impedance_hessian_inverse.ncols());

                    (list_of_nodes, list_of_triangles, array_of_nodes, array_of_triangles, interface, problem_inputs, 
                        matrix, kernal_matrix, green_matrix, solutions_x, update, current_cost, shape_momentum, shape_hessian, shape_hessian_inverse, previous_shape_gradient) = 
                        (new_list_of_nodes, new_list_of_triangles, new_array_of_nodes, new_array_of_triangles, new_interface, new_problem_inputs, 
                        new_matrix, new_kernal_matrix, new_green_matrix, new_numerical_data, new_update, new_cost, new_momentum, new_hessian, new_hessian_inverse, new_next_gradient);

                    // if sucessful, keep on optimizing shape so that the gradient computation is not wasted
                    optimize_contact_impedance = false;

                } Err(e) => {
                    // turn impedance optimization back on
                    if to_optimize.0 {
                        optimize_contact_impedance = true;
                    }

                    // optimize_center = false;
                    shape_momentum = old_momentum;
                    eprintln!("Error = {:?}", e);
                    optimize_spherical_harmonics = false;
                }
            }
            // println!("moved in shape");
            logger.log_iteration(iteration_counter, &problem_inputs, current_cost).expect("Failed to log iteration");
            logger.flush().expect("Failed to flush");
            iteration_counter += 1;
        }

        // get non-dual list of nodes and triangles since they have been updated in update shape
        if optimize_contact_impedance | optimize_electrical_conductivity {
            list_of_nodes_real = structures::node_duals_to_node(list_of_nodes.clone());
            list_of_triangles_real = structures::triangle_duals_to_triangles(list_of_triangles.clone());
        }

        if iteration_counter % 1 == 0 {

            problem_inputs.display_parameters(true, true, true);
            interface.print_mesh_data(0);

            println!("update = {:?}", update);
            println!("iteration {:?}, current cost = {:?}\n", iteration_counter, current_cost);
        }

        let mut _update = C1::zeros(1);

        // step in electric conductivities
        if optimize_electrical_conductivity {
            let old_momentum = electric_conductivity_momentum.clone();
            match descend_in_specific_simple_component(&interface, cost_function_type, &voltages_to_optimize, &solutions_x, &injections_to_optimize, 
                &list_of_nodes_real, &list_of_triangles_real, 
                &problem_inputs, &matrix, &kernal_matrix, &green_matrix, cost_function, current_cost, conductivity_hessian.clone(), conductivity_hessian_inverse.clone(), 1, electric_conductivity_momentum, previous_conductivity_gradient.clone(), map_back, &map_to_old_patterns) {
                
                Ok((new_interface, new_problem_inputs, new_matrix, new_numerical_data, new_update, new_current_cost, new_momentum, new_hessian, new_hessian_inverse, next_gradient)) => {
                    (interface, problem_inputs, matrix, solutions_x, _update, current_cost, electric_conductivity_momentum, conductivity_hessian, conductivity_hessian_inverse, previous_conductivity_gradient)
                        = (new_interface, new_problem_inputs, new_matrix, new_numerical_data, new_update, new_current_cost, new_momentum, new_hessian, new_hessian_inverse, next_gradient);
                    
                    // if sucessful, keep on optimizing shape so that the gradient computation is not wasted
                    previous_impedance_gradient = None;
                    (impedance_hessian, impedance_hessian_inverse) = reset_bfgs(impedance_hessian_inverse.ncols());
                    optimize_contact_impedance = false;

                } Err(e) => {
                    // optimize_electrical_conductivity = false;
                    electric_conductivity_momentum = old_momentum;
                    eprintln!("Error = {:?}", e);

                    // turn impedance optimization back on
                    optimize_contact_impedance = true;
                }
            } 
            // println!("moved in conductivity");
            logger.log_iteration(iteration_counter, &problem_inputs, current_cost).expect("Failed to log iteration");
            logger.flush().expect("Failed to flush");
            iteration_counter += 1;    
        }

        if iteration_counter % 10 == 0 {
            // turn impedance optimization back on
            if to_optimize.0 {
                optimize_contact_impedance = true;
            }
        }

        // step in contact impedances
        if optimize_contact_impedance {
            for _step in 0..5 {
                let old_momentum = contact_impedance_momentum.clone();
                match descend_in_specific_simple_component(&interface, cost_function_type, &voltages_to_optimize, &solutions_x, &injections_to_optimize, &list_of_nodes_real, &list_of_triangles_real, 
                    &problem_inputs, &matrix, &kernal_matrix, &green_matrix, cost_function, current_cost, impedance_hessian.clone(), impedance_hessian_inverse.clone(), 2, contact_impedance_momentum, previous_impedance_gradient.clone(), map_back, &map_to_old_patterns) {
                    
                    Ok((new_interface, new_problem_inputs,
                        new_matrix, new_numerical_data, new_update, new_current_cost, new_momentum, new_hessian, new_hessian_inverse, next_gradient)) => {
                        
                        previous_shape_gradient = None;
                        previous_conductivity_gradient = None;
                        (shape_hessian, shape_hessian_inverse) = reset_bfgs(shape_hessian_inverse.ncols());
                        (conductivity_hessian, conductivity_hessian_inverse) = reset_bfgs(conductivity_hessian.ncols());

                        (interface, problem_inputs, matrix, solutions_x, _update, current_cost, contact_impedance_momentum, impedance_hessian, impedance_hessian_inverse, previous_impedance_gradient)
                            = (new_interface, new_problem_inputs, new_matrix, new_numerical_data, new_update, new_current_cost, new_momentum, new_hessian, new_hessian_inverse, next_gradient)
                    } Err(e) => {
                        // optimize_contact_impedance = false;
                        contact_impedance_momentum = old_momentum;
                        eprintln!("Error = {:?}", e);
                        break;
                    }
                } 
                println!("moved in impedance");
                
                logger.log_iteration(iteration_counter, &problem_inputs, current_cost).expect("Failed to log iteration");
                logger.flush().expect("Failed to flush");
                iteration_counter += 1;
                // println!("update = {:?}", update);
            }

            // turn off impedance optimization
            optimize_contact_impedance = false;
        }

        // check for convergence
        if iteration_counter > 3 {
            converged = check_for_convergence(previous_cost, current_cost, iteration_counter, max_iterations);
        }
        previous_cost = current_cost;
    }

    logger.flush().expect("Failed final flush");
    
    problem_inputs
}

fn descend_in_shape_component(interface: &Interface, tree: TreeDual, cost_function_type: usize, 
    voltages_to_consider: &C2, injection_patterns: &C2, simulated_x: &C2, // for computing the gradient
    list_of_nodes: &HashMap<usize, NodeDual>, list_of_triangles: &HashMap<usize, TriangleDual>, array_of_nodes: &D2, array_of_triangles: &I2, problem_inputs: &ProblemInputs, 
    matrix: &C2, outer_kernal_matrix: &C2, outer_green_matrix: &C2, cost_function: CostType, current_cost: f64, mut hessian: C2, mut hessian_inverse: C2, momentum: Option<C1>, 
    map_back: bool, map_to_old_patterns: &C2, previous_shape_gradient: Option<C1>, optimize_spherical_harmonics: bool) 
    -> Result<(HashMap<usize, NodeDual>, HashMap<usize, TriangleDual>, D2, I2, Interface, ProblemInputs, C2, C2, C2, C2, C1, f64, Option<C1>, C2, C2, Option<C1>), Box<dyn Error>> {
    
    let mut gradient;
    if previous_shape_gradient.is_some() {
        gradient = previous_shape_gradient.unwrap();
    } else {
        gradient = compute_shape_gradient_dual(list_of_nodes, list_of_triangles, matrix, tree, interface, cost_function_type, problem_inputs, 
            injection_patterns, voltages_to_consider, simulated_x, map_back, map_to_old_patterns);
    }        
    // let mut gradient = C1::from_vec(vec![Complex64::new(0.4, 0.0), Complex64::new(-1.4, 0.0), Complex64::new(0.0, 0.0), Complex64::new(0.0, 0.0)]);
    println!("gradient:");
    print_gradient(&gradient);

    // combine with momentum 
    if momentum.is_some() {
        let old_momentum = momentum.unwrap();
        gradient = old_momentum * MOMENTUM_COEFFICIENT + gradient * LEARNING_RATE;
        
    }
    let new_momentum = Some(gradient.clone());

    // set the gradients for the shape to be zero.
    let number_of_inner_interfaces = problem_inputs.get_number_of_interfaces() - 1;
    let temp_gradient = gradient.clone();

    let mut direction;
    if USE_BFGS {
        // all these should be real
        direction = - hessian_inverse.dot(&temp_gradient);
    } else {
        direction = - temp_gradient.clone();
    }

    if !optimize_spherical_harmonics {
        direction = set_spherical_harmonics_gradient_to_zero(number_of_inner_interfaces, direction);
    }

    println!("direction =");
    print_gradient(&direction);

    // the dual numbers are no longer needed
    let list_of_nodes_real = structures::node_duals_to_node(list_of_nodes.clone());
    let list_of_triangles_real = structures::triangle_duals_to_triangles(list_of_triangles.clone());
    let array_of_nodes_real = dual_matrix_to_real(&array_of_nodes);

    // let (list_of_nodes, list_of_triangles, array_of_nodes, array_of_triangles, interface, problem_inputs, matrix, kernal_matrix, green_matrix, numerical_data, update, new_cost) = 
    //     line_search_dual_shape::quadratic_line_search_dual_2(&problem_inputs, &direction, &gradient, &list_of_nodes_real, &list_of_triangles_real, &array_of_nodes_real, &array_of_triangles, interface.clone(), 
    //     original_true_voltages, original_injection_patterns, cost_function, previous_cost, outer_kernal_matrix, outer_green_matrix, map_back, map_to_old_patterns)?;

    let (list_of_nodes, list_of_triangles, array_of_nodes, new_array_of_triangles, new_interface, new_problem_inputs, matrix, kernal_matrix, green_matrix, numerical_data, update, new_cost);
    match armijo_backtracking_shape(&problem_inputs, &direction, &temp_gradient, &list_of_nodes_real, &list_of_triangles_real, &array_of_nodes_real, &array_of_triangles, interface.clone(), 
        voltages_to_consider, injection_patterns, cost_function, current_cost, outer_kernal_matrix, outer_green_matrix, map_back, map_to_old_patterns) {
        Ok((updated_list_of_nodes, updated_list_of_triangles, updated_array_of_nodes, updated_array_of_triangles, updated_interface, updated_problem_inputs,
            updated_matrix, updated_kernal_matrix, updated_green_matrix, 
            updated_numerical_data, updated_updated, updated_cost)) => {
            
            (list_of_nodes, list_of_triangles, array_of_nodes, new_array_of_triangles, new_interface, new_problem_inputs, matrix, kernal_matrix, green_matrix, numerical_data, update, new_cost) = 
                (updated_list_of_nodes, updated_list_of_triangles, updated_array_of_nodes, updated_array_of_triangles, updated_interface, updated_problem_inputs,
                updated_matrix, updated_kernal_matrix, updated_green_matrix, 
                updated_numerical_data, updated_updated, updated_cost)
        } Err(_e) => {
            let n = hessian_inverse.ncols();
            if hessian_inverse == C2::eye(n) {
                return Err("Shape component could not find a better point in gradient descent".into());
            }
            println!("bfgs did not work, switching to gradient");
            let mut direction = - temp_gradient.clone(); // try backstepping instead of BFGS
            if !optimize_spherical_harmonics {
                direction = set_spherical_harmonics_gradient_to_zero(number_of_inner_interfaces, direction);
            }
            // reset the hessian and hessian inverse;
            let d = hessian.shape()[0];
            hessian = C2::eye(d); 
            hessian_inverse = C2::eye(d);

            // println!("direction =");
            // print_gradient(&direction);
            (list_of_nodes, list_of_triangles, array_of_nodes, new_array_of_triangles, new_interface, new_problem_inputs, matrix, kernal_matrix, green_matrix, numerical_data, update, new_cost) = 
            armijo_backtracking_shape(&problem_inputs, &direction, &temp_gradient, &list_of_nodes_real, &list_of_triangles_real, &array_of_nodes_real, &array_of_triangles, interface.clone(), 
        voltages_to_consider, injection_patterns, cost_function, current_cost, outer_kernal_matrix, outer_green_matrix, map_back, map_to_old_patterns)?;
        }
    }

    let next_gradient;
    if USE_BFGS {
        // compute gradient at new point to update hessian
        let tree_dual = fmm_ad::tree_structures::create_tree_structure(&list_of_nodes, &list_of_triangles);
        let new_gradient = compute_shape_gradient_dual(&list_of_nodes, &list_of_triangles, &matrix, tree_dual, &new_interface, cost_function_type, &new_problem_inputs, 
                injection_patterns, voltages_to_consider, simulated_x, map_back, map_to_old_patterns);
        // new_gradient = set_spherical_harmonics_gradient_to_zero(number_of_inner_interfaces, new_gradient);

        // update hessian
        // (hessian, hessian_inverse) = update_hessian_inverse_real(&gradient, &new_gradient, hessian, hessian_inverse, &update);
        (hessian, hessian_inverse) = crate::utils::update_hessian_inverse(hessian, hessian_inverse, vec![false], &vec![gradient], &vec![new_gradient.clone()], &vec![update.clone()]);
        next_gradient = Some(new_gradient);
    } else {
        next_gradient = None;
    }

    return Ok((list_of_nodes, list_of_triangles, array_of_nodes, new_array_of_triangles, new_interface, new_problem_inputs, matrix, kernal_matrix, green_matrix, numerical_data, update, new_cost, new_momentum, hessian, hessian_inverse, next_gradient));
}

pub(crate) fn descend_in_specific_simple_component(interface: &Interface, cost_function_type: usize, true_voltages: &C2, simulated_x: &C2, current_injections: &C2, 
    list_of_nodes: &HashMap<usize, Node>, list_of_triangles: &HashMap<usize, Triangle>, problem_inputs: &ProblemInputs, 
    matrix: &C2, kernal_matrix: &C2, green_matrix: &C2, cost_function: CostType, current_cost: f64, mut hessian: C2, mut hessian_inverse: C2, component_type: u8, momentum: Option<C1>, previous_gradient: Option<C1>, 
    map_back: bool, map_to_old_patterns: &C2) 
    -> Result<(Interface, ProblemInputs, C2, C2, C1, f64, Option<C1>, C2, C2, Option<C1>), Box<dyn Error>> {
    
    // compute gradient
    let mut gradient;
    if previous_gradient.is_some() {
        gradient = previous_gradient.unwrap();
    } else {
        gradient = crate::utils_for_simple_components::compute_gradient(list_of_nodes, list_of_triangles, true_voltages, matrix, kernal_matrix, interface, cost_function_type, problem_inputs, 
            simulated_x, current_injections, component_type, map_back, map_to_old_patterns);
    }
    println!("component: {:?}, grad = ", component_type);
    print_gradient(&gradient);

    // std::process::exit(0x0100);

    // combine with momentum 
    if momentum.is_some() {
        let old_momentum = momentum.unwrap();
        gradient = old_momentum * MOMENTUM_COEFFICIENT + gradient * LEARNING_RATE;
        // println!("momentum = {:?}", gradient);
    }
    let new_momentum = Some(gradient.clone());

    let direction;
    if USE_BFGS {
        // println!("hessian inverse = {:?}", hessian_inverse);
        direction = apply_complex_hessian_inverse_in_bfgs(&hessian_inverse, &gradient);
    } else {
        direction = - gradient.clone();
    }

    // println!("hessian inverse: {:?}", hessian_inverse);
    println!("component: {:?}, direction =", component_type);
    print_gradient(&direction);

    // perform line search (can be optimized if working with matrices, as only the diagonal scaling matrix is changing)
    // let (new_interface, new_problem_inputs, new_matrix, new_solutions_x, update, new_cost) = 
    //     line_search_for_simple_components::quadratic_line_search_for_simple_components(&problem_inputs, &direction, &gradient, kernal_matrix, green_matrix, list_of_nodes, list_of_triangles, interface, true_voltages, 
    //         current_injections, cost_function, previous_cost, component_type, map_back, map_to_old_patterns)?;
    
    let (new_interface, new_problem_inputs, new_matrix, new_solutions_x, update, new_cost);
    if USE_BFGS {
        match armijo_backtracking(&problem_inputs, &direction, &gradient, kernal_matrix, green_matrix, list_of_nodes, list_of_triangles, interface, true_voltages, 
                current_injections, cost_function, current_cost, component_type, map_back, map_to_old_patterns) {
            Ok((updated_interface, updated_problem_inputs, updated_matrix, updated_solutions_x, updated_update, updated_cost)) => {
                (new_interface, new_problem_inputs, new_matrix, new_solutions_x, update, new_cost) = (updated_interface, updated_problem_inputs, updated_matrix, updated_solutions_x, updated_update, updated_cost)
            } Err(_e) => {
                // don't use hessian
                println!("bfgs did not work, switching to gradient");
                let direction = - gradient.clone();
                // println!("component: {:?}, direction = ", component_type);
                // print_gradient(&direction);
                (new_interface, new_problem_inputs, new_matrix, new_solutions_x, update, new_cost) = 
                    armijo_backtracking(&problem_inputs, &direction, &gradient, kernal_matrix, green_matrix, list_of_nodes, list_of_triangles, interface, true_voltages, 
                    current_injections, cost_function, current_cost, component_type, map_back, map_to_old_patterns)?;
                // reset hessian and hessian_inverse;
                let d = hessian.shape()[0];
                hessian = C2::eye(d); 
                hessian_inverse = C2::eye(d);
                // return Ok((new_interface, new_problem_inputs, new_matrix, new_solutions_x, update, new_cost, new_momentum, hessian, hessian_inverse));
            }
        }
    } else {
        (new_interface, new_problem_inputs, new_matrix, new_solutions_x, update, new_cost) = 
            armijo_backtracking(&problem_inputs, &direction, &gradient, kernal_matrix, green_matrix, list_of_nodes, list_of_triangles, interface, true_voltages, 
                current_injections, cost_function, current_cost, component_type, map_back, map_to_old_patterns)?;
    }
    
    let next_gradient;
    if USE_BFGS {
        // compute gradient at new point to update hessian
        let new_gradient = crate::utils_for_simple_components::compute_gradient(list_of_nodes, list_of_triangles, true_voltages, &new_matrix, kernal_matrix, &new_interface, cost_function_type, &new_problem_inputs, 
            &new_solutions_x, current_injections, component_type, map_back, map_to_old_patterns);
        if check_if_you_should_update_hessian(&new_gradient, &gradient) {
            // update hessian
            // println!("updating gradient with update = {:?}", update);
            (hessian, hessian_inverse) = crate::utils::update_hessian_inverse(hessian, hessian_inverse, vec![true], &vec![gradient], &vec![new_gradient.clone()], &vec![update.clone()]);
            // (hessian, hessian_inverse) = update_hessian_inverse_complex(&gradient, &new_gradient, hessian, hessian_inverse, &update);
        }
        next_gradient = Some(new_gradient);
    } else {
        next_gradient = None;
    }

    return Ok((new_interface, new_problem_inputs, new_matrix, new_solutions_x, update, new_cost, new_momentum, hessian, hessian_inverse, next_gradient));
}



fn check_for_convergence(old_cost: f64, new_cost: f64, iterations: usize, max_iterations: usize) -> bool {
    let mut converged = false;
     // check for convergence
    if (old_cost - new_cost).abs() < CONVERGENCE_THRESHOLD {
        converged = true;
        println!("error has converged");
    }
    if old_cost < new_cost {
        println!("minimization has a problem, the cost function has increased");
    }

    if new_cost < 1e-12 {
        converged = true;
        println!("convergence is complete");
    }

    // check if max iterations has been reached
    if iterations > max_iterations {
        converged = true;
        println!("maximum iterations reached");
    }

    return converged;
}

#[allow(dead_code)]
fn set_spherical_harmonics_gradient_to_zero(number_of_inner_interfaces: usize, mut gradient: C1) -> C1 {
    // skip the centers
    let mut param_iter = number_of_inner_interfaces * 3;
    for _ in 1..number_of_inner_interfaces+1 {
        for _ in 0..(problem_inputs::constants::NUMBER_OF_SPHERICAL_HARMONICS + 1) {
            gradient[param_iter] = Complex64::ZERO;
            param_iter += 1;
        }
    }

    gradient
}

#[allow(dead_code)]
fn print_gradient(gradient: &C1) {
    let mut switch = 0;
    for i in 0..gradient.len() {
        let val = gradient[i];
        if switch == 3 {
            if val.im < 0.0 {
                print!("z_{:?}: {:.8} - {:.4}i\n", i, val.re, -val.im);
            } else {
                print!("z_{:?}: {:.8} + {:.4}i\n", i, val.re, val.im);
            }
            switch = 0;
        } else {
            if val.im < 0.0 {
                print!("z_{:?}: {:.8} - {:.4}i, \t", i, val.re, -val.im);
            } else {
                print!("z_{:?}: {:.8} + {:.4}i, \t", i, val.re, val.im);
            }
            switch += 1;
        }
    }
    println!("")
}

fn reset_bfgs(n: usize) -> (C2, C2) {
    let hessian = C2::eye(n);
    let hessian_inverse = C2::eye(n);

    (hessian, hessian_inverse)
}