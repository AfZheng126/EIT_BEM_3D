use core::f64;
use std::{collections::HashMap, error::Error, panic::{self, AssertUnwindSafe}, sync::Mutex};

use cem_model::{cem_model_with_outer_boundary_interactions, create_collocation_matrix::{create_identity_coefficients}, preconditioners::create_block_preconditioner};
use dual_numbers::{real_matrix_to_dual};
use libm::sqrt;
use linear_system_solver::gmres_with_preconditioner::gmres_with_preconditioner;
use mesh_generator::{add_interface_to_parent, add_interface_to_parent_dual, create_interface_from_spherical_harmonic, spherical_harmonics_dual_method::create_interface_from_spherical_harmonic_dual, spherical_harmonics_method::project_single_node_to_boundary_using_spherical_harmonics};
use ndarray::{Axis, concatenate, s};
use ndarray_stats::DeviationExt;
use num_complex::{Complex64};
use problem_inputs::{constants::{INNER_INTERFACE_MESH_SIZE, MAX_LINESEARCH_ITERATION, NUMBER_OF_SPHERICAL_HARMONICS, REGENERATE_MESH}, problem_inputs::ProblemInputs};
use rayon::iter::{IntoParallelIterator, IntoParallelRefMutIterator, ParallelIterator};
use structures::{A1, A2, C1, C2, D2, I2, interface::Interface, node::Node, node_dual::NodeDual, nodes_to_node_duals, triangle::Triangle, triangle_dual::TriangleDual, triangles_to_triangle_duals, utils::complex_l2_norm};

use crate::{CostType, utils::{already_sampled, convert_real_to_dual_parameters, find_best_root, find_minimum_of_chebyshev, fit_chebyshev_with_derivative_information, midpoint_of_best_interval}};

// quadratic method for line seach
// requires two computations of the forward solve
#[allow(dead_code)]
pub(crate) fn quadratic_line_search_dual_2(problem_inputs: &ProblemInputs, direction: &C1, gradient: &C1, 
    list_of_nodes: &HashMap<usize, Node>, list_of_triangles: &HashMap<usize, Triangle>, array_of_nodes: &A2, array_of_triangles: &I2, interface: Interface, 
    true_voltages: &C2, current_injections: &C2, cost_function: CostType, current_cost: f64, outer_kernal_matrix: &C2, outer_green_matrix: &C2,
    map_back: bool, map_to_old_patterns: &C2) -> 
    Result<(HashMap<usize, NodeDual>, HashMap<usize, TriangleDual>, D2, I2, Interface, ProblemInputs, C2, C2, C2, C2, C1, f64), Box<dyn Error>> {

    println!("\ngradient = {:?}", gradient);
    // initialization
    // the bigger the gradient, the smaller the step we should take
    let gradient_norm = complex_l2_norm(gradient.view());
    // let max_stepsize: f64 = 100.0 / (1.0 + gradient_norm);
    // println!("max stepsize = {:?}", max_stepsize);

    let mut alpha = 2.0 / (1.0 + gradient_norm);
    let mut x_points = Vec::new();
    let mut y_points = Vec::new();
    x_points.push(0.0);
    y_points.push(current_cost);

    // initial two steps
    // evaluate cost function at two new points

    let time = std::time::Instant::now();
    // x + alpha
    // update the interface -----
    let current_cost_1;
    // let reached_max;
    // let new_max_stepsize;
    (alpha, current_cost_1) = forward_cost_at_new_point_with_fall_back(alpha, problem_inputs, direction, 
        list_of_nodes, list_of_triangles, &interface, array_of_nodes, array_of_triangles, true_voltages, current_injections, outer_kernal_matrix, outer_green_matrix, cost_function, 
        map_back, map_to_old_patterns).expect("error");
    println!("time for a forward solve in line step = {:?}", time.elapsed());
    x_points.push(alpha);
    y_points.push(current_cost_1);

    // if reached_max {
    //     max_stepsize = new_max_stepsize;
    // }

    // x + 2*alpha
    // update the interface -----
    let current_cost_2;
    let alpha_2;
    // let reached_max;
    // let new_max_stepsize;
    (alpha_2, current_cost_2) = forward_cost_at_new_point_with_fall_back(2.0 * alpha, problem_inputs, direction, 
        list_of_nodes, list_of_triangles, &interface, array_of_nodes, array_of_triangles, true_voltages, current_injections, outer_kernal_matrix, outer_green_matrix, cost_function, 
        map_back, map_to_old_patterns).expect("error");
    x_points.push(alpha_2);
    y_points.push(current_cost_2);

    // if reached_max {
    //     max_stepsize = new_max_stepsize;
    // }

    for iter_count in 0..MAX_LINESEARCH_ITERATION {
        // println!("iter count = {:?}", iter_count);
        // fit quadratic function in terms of step size alpha
        let degree;
        if x_points.len() > 5 {
            degree = 5;
        } else {
            degree = x_points.len();
        }

        // println!("degree = {:?}", degree);
        // let (coefficients, a, b) = fit_chebyshev(&x_points, &y_points, degree);
        let (coefficients, a, b) = fit_chebyshev_with_derivative_information(&x_points, &y_points, degree, gradient);

        // find minimum for chebyshev functions
        let (mut new_alpha, found) = find_minimum_of_chebyshev(&coefficients, a, b);
        // println!("new alpha = {:?}, found = {:?}, max step size = {:?}",  new_alpha, found, max_stepsize);

        if found == false {
            // there was no real roots, make new alpha the root of the polynomial (since the best minimum in theory is zero)
            new_alpha = find_best_root(&x_points, &y_points, a, b, &coefficients, 1);
        }
        if already_sampled(new_alpha, &x_points) {
            // this point was already found, return the midpoint of the best interval
            new_alpha = midpoint_of_best_interval(&x_points, &y_points);
        }

        // check if the new point works
        let new_cost;
        let alpha_2;
        (alpha_2, new_cost) = forward_cost_at_new_point_with_fall_back(new_alpha, problem_inputs, direction, 
            &list_of_nodes, &list_of_triangles, &interface, &array_of_nodes, &array_of_triangles, true_voltages, current_injections, outer_kernal_matrix, outer_green_matrix, cost_function, map_back, map_to_old_patterns).expect("error");
        
        x_points.push(alpha_2);
        y_points.push(new_cost);

        // println!("points to fit = \t{:?},\n\t{:?}", x_points, y_points);

        // finish iteration if you find a better point while adding at least two points
        if (new_cost < current_cost) && (iter_count > 3) {
            // println!("new alpha = {:?}", new_alpha);
            // print!("update = ");
            // print_vec_array_compact2(&vec![update.clone()]);

            // return (new_list_of_nodes, new_list_of_triangles, new_array_of_nodes, new_array_of_triangles, new_interface, new_problem_inputs, new_matrix, new_numerical_data, update, new_cost);
            break;
        }
    }

    // maximum iterations reached, now let new alpha be the best one currently found
    let mut best_alpha = 0.0;
    let mut best_cost = y_points[0];

    for i in 0..x_points.len() {
        if y_points[i] < best_cost {
            best_cost = y_points[i];
            best_alpha = x_points[i];
        }
    }

    // if the new point is better, then return it 
    if best_cost < current_cost {

        // get the new matrix incase the mesh changed the number of nodes
        let (new_list_of_nodes, new_list_of_triangles, new_array_of_nodes, new_array_of_triangles, new_interface, new_problem_inputs, update, new_cost, new_matrix, new_kernal_matrix, new_green_matrix, new_numerical_data) = 
            forward_cost_at_new_point_and_return_matrix(best_alpha, problem_inputs, 
            direction, &list_of_nodes, &list_of_triangles, &interface, array_of_nodes, array_of_triangles, true_voltages, current_injections, outer_kernal_matrix, outer_green_matrix, cost_function, 
            map_back, map_to_old_patterns);

        return Ok((new_list_of_nodes, new_list_of_triangles, new_array_of_nodes, new_array_of_triangles, new_interface, new_problem_inputs, new_matrix, new_kernal_matrix, new_green_matrix, new_numerical_data, update, new_cost));
    } else {
        // else, we could not find a better point 
        println!("alphas = {:?}", x_points);
        println!("costs = {:?}", y_points);
        
        return Err("quadratic step size algorithm could not find a better point".into());
    }
}

// try to evaluate the cost function with the updated alpha parameter
pub(crate) fn forward_cost_at_new_point_with_fall_back(mut alpha: f64, problem_inputs: &ProblemInputs, direction: &C1, list_of_nodes: &HashMap<usize, Node>, list_of_triangles: &HashMap<usize, Triangle>, 
    interface: &Interface, array_of_nodes: &A2, array_of_triangles: &I2, true_voltages: &C2, current_injections: &C2, outer_kernal_matrix: &C2, outer_green_matrix: &C2, cost_function: CostType, 
    map_back: bool, map_to_old_patterns: &C2) -> 
    Result<(f64, f64), f64> {
    
    let mut attemps = 0;
    while attemps < 5 {
        let result = panic::catch_unwind(AssertUnwindSafe(|| {
            // update the shape parameters
            let (allowed, new_problem_inputs, update, step_size) = update_shape_parameters(direction, problem_inputs.clone(), alpha);

            if !allowed {
                return Err(step_size);
            }

            // update the interface -----
            let new_list_of_nodes;
            let new_list_of_triangles;
            let new_interface;
            if REGENERATE_MESH == true {
                (new_list_of_nodes, new_list_of_triangles, new_interface, _, _) = 
                    update_interface(interface.clone(), &new_problem_inputs, list_of_nodes.clone(), list_of_triangles.clone(), array_of_nodes.clone(), array_of_triangles.clone());
            } else {
                (new_list_of_nodes, _) = update_interface_without_mesh_regeneration(interface, &new_problem_inputs, list_of_nodes.clone(), &list_of_triangles, array_of_nodes.clone(), &update);
                new_interface = interface.clone();
                new_list_of_triangles = list_of_triangles.clone();
            }
            
            // let (new_list_of_nodes, new_list_of_triangles, new_interface, new_array_of_nodes, new_array_of_triangles) = update_center_of_interface_dual(center_shift, electrical_conductivity, interface, old_array_of_nodes, old_array_of_triangles);
            // solve forward problem after update -----
            let (_, _, _, solution_x) = compute_solution_x(
                &new_interface, &new_list_of_nodes, &new_list_of_triangles, &new_problem_inputs, current_injections, outer_kernal_matrix, outer_green_matrix);
            let current_cost;
            if map_back {
                let temp_x = solution_x.dot(map_to_old_patterns);
                current_cost = cost_function(true_voltages, &temp_x, new_list_of_nodes.len());
            } else {
                current_cost = cost_function(true_voltages, &solution_x, new_list_of_nodes.len());
            }
            Ok(current_cost)
        }));

        match result {
            Ok(Ok(val)) => {

                return Ok((alpha, val));
            }
            Ok(Err(better_step)) => {
                alpha = better_step;
                if attemps > 1 {
                    alpha = alpha / 4.0;
                }
                attemps += 1;
            }
            Err(_) => {
                alpha /= 4.0;
                attemps += 1;
            }
        }
    }

    return Err(alpha)
}

// try to evaluate the cost function with the updated alpha parameter
pub(crate) fn forward_cost_at_new_point_and_return_matrix(alpha: f64, problem_inputs: &ProblemInputs, direction: &C1, list_of_nodes: &HashMap<usize, Node>, list_of_triangles: &HashMap<usize, Triangle>, 
    interface: &Interface, array_of_nodes: &A2, array_of_triangles: &I2, true_voltages: &C2, current_injections: &C2, outer_kernal_matrix: &C2, outer_green_matrix: &C2, cost_function: CostType,
    map_back: bool, map_to_old_patterns: &C2) -> 
    (HashMap<usize, NodeDual>, HashMap<usize, TriangleDual>, D2, I2, Interface, ProblemInputs, C1, f64, C2, C2, C2, C2) {
    
    // the update should work so there is no need to check it
    let (_, new_problem_inputs, update, _) = update_shape_parameters(direction, problem_inputs.clone(), alpha);

    // update the interface -----
    let new_list_of_nodes;
    let new_list_of_triangles;
    let new_interface;
    let new_array_of_nodes;
    let new_array_of_triangles;
    if REGENERATE_MESH == true {
        (new_list_of_nodes, new_list_of_triangles, new_interface, new_array_of_nodes, new_array_of_triangles) = 
            update_interface(interface.clone(), &new_problem_inputs, list_of_nodes.clone(), list_of_triangles.clone(), array_of_nodes.clone(), array_of_triangles.clone());
    } else {
        (new_list_of_nodes, new_array_of_nodes) = update_interface_without_mesh_regeneration(interface, &new_problem_inputs, list_of_nodes.clone(), &list_of_triangles, array_of_nodes.clone(), &update);
        new_interface = interface.clone();
        new_list_of_triangles = list_of_triangles.clone();
        new_array_of_triangles = array_of_triangles.clone();
    }
    // let (new_list_of_nodes, new_list_of_triangles, new_interface, new_array_of_nodes, new_array_of_triangles) = 
    //     update_interface(interface.clone(), &new_problem_inputs, list_of_nodes.clone(), list_of_triangles.clone(), array_of_nodes.clone(), array_of_triangles.clone());

    // regenerate the dual values
    let (new_list_of_nodes, new_list_of_triangles, new_interface, new_array_of_nodes, new_array_of_triangles) = 
        regenerate_mesh_to_get_dual_values(new_interface, &new_problem_inputs, new_list_of_nodes, new_list_of_triangles, new_array_of_nodes, new_array_of_triangles);

    // convert duals to real
    let list_of_nodes_real = structures::node_duals_to_node(new_list_of_nodes.clone());
    let list_of_triangles_real = structures::triangle_duals_to_triangles(new_list_of_triangles.clone());

    // solve forward problem after update -----
    let (new_matrix, new_kernal_matrix, new_green_matrix, solution_x) = compute_solution_x(
        &new_interface, &list_of_nodes_real, &list_of_triangles_real, &new_problem_inputs, current_injections, outer_kernal_matrix, outer_green_matrix);

    let current_cost;
    if map_back {
        let temp_x = solution_x.dot(map_to_old_patterns);
        current_cost = cost_function(true_voltages, &temp_x, new_list_of_nodes.len());
    } else {
        current_cost = cost_function(true_voltages, &solution_x, new_list_of_nodes.len());
    }

    return (new_list_of_nodes, new_list_of_triangles, new_array_of_nodes, new_array_of_triangles, new_interface, new_problem_inputs, update, current_cost, new_matrix, new_kernal_matrix, new_green_matrix, solution_x);
}

// pub(crate) fn print_vec_array_compact(vec: &Vec<A1>) {
//     vec.iter().enumerate().for_each(|(i, arr)| {
//         let nums: Vec<String> = arr.iter().map(|x| format!("{:.16}", x)).collect();
//         println!("{}: [{}]", i, nums.join(", "));
//     });
// }

// fn print_vec_array_compact2(vec: &Vec<C1>) {
//     vec.iter().enumerate().for_each(|(i, arr)| {
//         let nums: Vec<String> = arr.iter().map(|x| format!("{:.16}", x)).collect();
//         println!("{}: [{}]", i, nums.join(", "));
//     });
// }

pub fn update_shape_parameters(direction: &C1, mut problem_inputs: ProblemInputs, step_size: f64) -> (bool, ProblemInputs, C1, f64) {
    let number_of_interfaces = problem_inputs.get_number_of_interfaces();

    let old_centers = problem_inputs.get_centers();
    let old_spherical_harmonics =  problem_inputs.get_spherical_harmonic_coefficients();

    let mut proposed_centers = old_centers.clone();
    let mut proposed_spherical_harmonics = old_spherical_harmonics.clone();

    // find step size
    let update = direction * step_size;

    let mut parameter_iter = 0;
    // skip the outer interface
    for interface_id in 1..number_of_interfaces {

        // update center
        let mut current_center = proposed_centers[interface_id].clone();

        for i in 0..3 {
            current_center[i] += update[parameter_iter].re;
            parameter_iter += 1;
        }
        proposed_centers[interface_id] = current_center;
    }

    // update all the spherical harmonics
    for interface_id in 1..number_of_interfaces {
        let mut current_spherical_harmonics = proposed_spherical_harmonics[interface_id].clone();
        for i in 0..=NUMBER_OF_SPHERICAL_HARMONICS {
            current_spherical_harmonics[i] += update[parameter_iter].re;
            parameter_iter += 1;
        }
        proposed_spherical_harmonics[interface_id] = current_spherical_harmonics;
    }
    
    // check if the update will intersect the outer boundary
    let (result, results) = check_if_within_outer_boundary(&proposed_centers, &proposed_spherical_harmonics, number_of_interfaces);
    if result == false {
        // find the smallest step size so that it is not hitting the outer boundary
        let mut new_step_size = find_step_size_so_that_interfaces_are_inside_outer_boundary(direction, &old_centers, &old_spherical_harmonics, number_of_interfaces, results);
        println!("something is hitting the outer boundary, new alpha = {:?}, old alpha = {:?}", new_step_size, step_size);

        while new_step_size > step_size {
            new_step_size = new_step_size / 2.0;
        }
        println!("final new step size = {:?}", new_step_size);

        return (false, problem_inputs, update, new_step_size);
    }

    // check if there are any intersections between inner interfaces and if so deal with it
    let (new_centers, new_spherical_harmonics) = check_for_intersections(proposed_centers, proposed_spherical_harmonics, &old_centers, &old_spherical_harmonics, number_of_interfaces);

    // update the update
    let mut update = C1::zeros(direction.len());
    let mut param_iter = 0;
    for interface_id in 1..number_of_interfaces {
        let diff = &new_centers[interface_id] - &old_centers[interface_id];

        for i in 0..3 {
            update[param_iter] = Complex64::new(diff[i], 0.0);
            param_iter += 1;
        }
    }
    for interface_id in 1..number_of_interfaces {
        let diff = &new_spherical_harmonics[interface_id] - &old_spherical_harmonics[interface_id];
        for i in 0..=NUMBER_OF_SPHERICAL_HARMONICS {
            update[param_iter] = Complex64::new(diff[i], 0.0);
            param_iter += 1;
        }
    }

    
    problem_inputs.update_centers(new_centers);
    problem_inputs.update_spherical_harmonics(new_spherical_harmonics);

    (true, problem_inputs, update, step_size)
}

fn update_interface(mut root_interface: Interface, problem_inputs: &ProblemInputs, mut list_of_nodes: HashMap<usize, Node>, mut list_of_triangles: HashMap<usize, Triangle>, mut array_of_nodes: A2, mut array_of_triangles: I2) 
    -> (HashMap<usize, Node>, HashMap<usize, Triangle>, Interface, A2, I2) {
    let number_of_interfaces = problem_inputs.get_number_of_interfaces();
    let electrical_conductivities = problem_inputs.get_electrical_conductivities();
    let spherical_harmonic_coefficients = problem_inputs.get_spherical_harmonic_coefficients();
    let centers = problem_inputs.get_centers();

    // skip the outer interface
    for interface_id in 1..number_of_interfaces {

        // println!("here");
        // find the parent id
        let (_current_interface, parent_id) = root_interface.get_interface(interface_id, 0);

        let center = &centers[interface_id];
        let spherical_harmonic_coefficient = &spherical_harmonic_coefficients[interface_id];
        let electrical_conductivity = electrical_conductivities[interface_id];
        
        // create the mesh of the updated interface
        let (child_list_of_nodes, child_list_of_triangles, child_array_of_nodes, child_array_of_triangles, child_interface) = 
            create_interface_from_spherical_harmonic(&center, &spherical_harmonic_coefficient, electrical_conductivity, interface_id, INNER_INTERFACE_MESH_SIZE);
        // replace the old interface data with the new one
        (list_of_nodes, list_of_triangles, root_interface, array_of_nodes, array_of_triangles) = add_interface_to_parent(root_interface, child_interface.clone(), parent_id,
            list_of_nodes, list_of_triangles, child_list_of_nodes, child_list_of_triangles, &array_of_nodes, &array_of_triangles, child_array_of_nodes, child_array_of_triangles);
    }

    // println!("after updating interface");
    // root_interface.print_mesh_data();
    (list_of_nodes, list_of_triangles, root_interface, array_of_nodes, array_of_triangles)
}

fn update_interface_without_mesh_regeneration(root_interface: &Interface, problem_inputs: &ProblemInputs, mut list_of_nodes: HashMap<usize, Node>, list_of_triangles: &HashMap<usize, Triangle>, array_of_nodes: A2, update: &C1) 
    -> (HashMap<usize, Node>, A2) {
    let number_of_interfaces = problem_inputs.get_number_of_interfaces();

    let new_array_of_nodes_m = Mutex::new(array_of_nodes);
    let number_of_triangles = list_of_triangles.len();
    let closeness_tol = problem_inputs::constants::CLOSENESS_TOLERANCE;
    let centers = problem_inputs.get_centers(); // these are the new centers
    let spherical_harmonics = problem_inputs.get_spherical_harmonic_coefficients(); // these are the new spherical harmonic coefficients

    let mut param_iter = 0;
    // skip the outer interface
    for interface_id in 1..number_of_interfaces {

        // find the parent id
        let (current_interface, _) = root_interface.get_interface(interface_id, 0);

        let spherical_harmonic_coefficients = &spherical_harmonics[interface_id];

        // get the old center
        let center_update = update.slice(s![param_iter..param_iter + 3]).to_owned();
        let mut old_center = centers[interface_id].clone();
        for i in 0..3 {
            old_center[i] -= center_update[i].re;
        }
        // println!("old center = {:?}", old_center);
        let new_center = &centers[interface_id];
        // println!("new center = {:?}", new_center);

        let nodes_to_consider = current_interface.get_nodes();

        nodes_to_consider.into_par_iter().for_each(|node_id| {
            // update array of nodes
            let mut new_array_of_nodes_temp = new_array_of_nodes_m.lock().expect("new array of nodes is being used elsewhere");
            let mut new_node = new_array_of_nodes_temp.slice_mut(s![node_id - 1, ..]).to_owned();

            // first shift to zero to compute norm
            new_node = new_node - &old_center;

            let mut new_node = project_single_node_to_boundary_using_spherical_harmonics(new_node, spherical_harmonic_coefficients);

            new_node = new_node + new_center;

            new_array_of_nodes_temp.slice_mut(s![node_id - 1, ..]).assign(&new_node);
            drop(new_array_of_nodes_temp);
        });

        param_iter += 3;
    }

    let new_array_of_nodes = new_array_of_nodes_m.into_inner().unwrap();

    // the triangles do not change
    // now update the lists so we know which triangles are close to which nodes
    list_of_nodes.par_iter_mut().for_each(|(node_id, node)| {
        let new_coordinate = new_array_of_nodes.slice(s![node_id - 1, ..]).to_owned();
        node.set_coordinate(new_coordinate);
        node.clear_neighbors();
    });

    // now go through them again to get the list of neighboring triangles
    let list_of_nodes_clone = list_of_nodes.clone();
    list_of_nodes.iter_mut().for_each(|(_, node)| {
        for triangle_id in 1..number_of_triangles + 1 {
            let triangle = list_of_triangles.get(&triangle_id).unwrap();
            node.add_nearby_triangle_unmutable(&triangle, closeness_tol, &list_of_nodes_clone);
        }
    });
    // root_interface.print_mesh_data();
    (list_of_nodes, new_array_of_nodes)
}


pub(crate) fn compute_solution_x(interface: &Interface, list_of_nodes: &HashMap<usize, Node>, list_of_triangles: &HashMap<usize, Triangle>, problem_inputs: &ProblemInputs, 
    current_injections: &C2, outer_kernal_matrix: &C2, outer_green_matrix: &C2) -> (C2, C2, C2, C2){
    
    let number_of_nodes = list_of_nodes.len();
    let number_of_current_injections = current_injections.ncols();

    // first pattern
    let b = concatenate(Axis(0), &[C1::zeros(number_of_nodes).view(), current_injections.column(0).view()]).unwrap();

    // let time = Instant::now();
    let (x, matrix, kernal_matrix, green_matrix, diagonal, required_blocks) = forward_solve_matrix_version(interface, &list_of_nodes, &list_of_triangles, &problem_inputs, &b, outer_kernal_matrix, outer_green_matrix);
    let mut numerical_data = C2::zeros((x.len(), number_of_current_injections));

    // required blocks is [flux block, voltage block]
    // the matrix can now be used for the other current injections
    numerical_data.column_mut(0).assign(&x);

    // iterate through the different current injection patterns
    for iter_count in 1..number_of_current_injections {
        let b = concatenate(Axis(0), &[C1::zeros(number_of_nodes).view(), current_injections.column(iter_count).view()]).unwrap();
        
        // forward solve (the matrix is already built)
        let x= gmres_with_preconditioner(&matrix, b, &diagonal, &required_blocks, None);

        // save x for latter steps
        numerical_data.column_mut(iter_count).assign(&x);
    }
    (matrix, kernal_matrix, green_matrix, numerical_data)
}

// // computes cost, the matrix, the required data for the preconditioner, and the x for each current injection
// pub fn compute_cost(interface: &Interface, list_of_nodes: &HashMap<usize, Node>, list_of_triangles: &HashMap<usize, Triangle>, problem_inputs: &ProblemInputs, 
//     true_voltages: &Vec<C1>, current_injections: &Vec<C1>, outer_kernal_matrix: &C2, outer_green_matrix: &C2, cost_function: CostType) -> (f64, C2, C2, C2, C2){
    
//     let number_of_nodes = list_of_nodes.len();
//     let number_of_current_injections = current_injections.len();
//     let mut all_costs = vec![0.0; number_of_current_injections];

//     // first pattern
//     let b = concatenate(Axis(0), &[C1::zeros(number_of_nodes).view(), current_injections[0].view()]).unwrap();
//     let current_true_data = &true_voltages[0];

//     // let time = Instant::now();
//     let (x, matrix, kernal_matrix, green_matrix, diagonal, required_blocks) = forward_solve_matrix_version(interface, &list_of_nodes, &list_of_triangles, &problem_inputs, &b, outer_kernal_matrix, outer_green_matrix);
//     let mut numerical_data = C2::zeros((x.len(), number_of_current_injections));

//     // required blocks is [flux block, voltage block]
//     // the matrix can now be used for the other current injections
//     // evaluate the cost function
//     let cost = cost_function(current_true_data, &x, number_of_nodes);
//     all_costs[0] = cost;
//     numerical_data.column_mut(0).assign(&x);

//     // iterate through the different current injection patterns
//     for iter_count in 1..number_of_current_injections {
//         let b = concatenate(Axis(0), &[C1::zeros(number_of_nodes).view(), current_injections[iter_count].view()]).unwrap();
//         let true_data = &true_voltages[iter_count];
        
//         // forward solve (the matrix is already built)
//         // let time = Instant::now();
//         let x= gmres_with_preconditioner(&matrix, b, &diagonal, &required_blocks, None);
//         // evaluate the cost function
//         let cost = cost_function(true_data, &x, number_of_nodes);
//         all_costs[iter_count] = cost;

//         // save x for latter steps
//         numerical_data.column_mut(iter_count).assign(&x);
//     }

//     // take the average
//     let mut current_cost: f64 = all_costs.iter().sum();
//     current_cost = current_cost / (number_of_current_injections as f64);
//     (current_cost, matrix, kernal_matrix, green_matrix, numerical_data)
// }

fn forward_solve_matrix_version(interface: &Interface, list_of_nodes: &HashMap<usize, Node>, list_of_triangles: &HashMap<usize, Triangle>, problem_inputs: &ProblemInputs, b: &C1, outer_kernal_matrix: &C2, outer_green_matrix: &C2) -> (C1, C2, C2, C2, C1, Vec<C2>) {
    
    let identity_coefficient = create_identity_coefficients(interface, list_of_nodes, None);
    // write_result_into_file_4(&identity_coefficient, &(folder_name.to_string() + "identity.txt"));

    // get block preconditioner
    let (diagonal, flux_block, voltage_block, q, r) = create_block_preconditioner(&interface, &identity_coefficient, &list_of_nodes, &list_of_triangles, &problem_inputs);

    let required_blocks = vec![flux_block.clone(), voltage_block.clone(), q, r];

    // matrix
    let (final_matrix, kernal_matrix, green_matrix) = cem_model_with_outer_boundary_interactions(&interface, &list_of_nodes, &list_of_triangles, &problem_inputs, outer_kernal_matrix, outer_green_matrix);
    // write_result_into_file_3(&final_matrix, &(folder_name.to_string() + "matrix.txt"));

    let final_answer = gmres_with_preconditioner(&final_matrix, b.clone(), &diagonal, &required_blocks, None);
    // write_result_into_file_4(&final_answer, &(folder_name.to_string() + "x.txt"));

    (final_answer, final_matrix, kernal_matrix, green_matrix, diagonal, required_blocks)
}

// takes in real values to create dual variables
fn regenerate_mesh_to_get_dual_values(mut root_interface: Interface, problem_inputs: &ProblemInputs, list_of_nodes: HashMap<usize, Node>, list_of_triangles: HashMap<usize, Triangle>, array_of_nodes: A2, mut array_of_triangles: I2) 
    -> (HashMap<usize, NodeDual>, HashMap<usize, TriangleDual>, Interface, D2, I2) {
    let number_of_interfaces = problem_inputs.get_number_of_interfaces();
    let electrical_conductivities = problem_inputs.get_electrical_conductivities();
    let spherical_harmonic_coefficients = problem_inputs.get_spherical_harmonic_coefficients();
    let centers = problem_inputs.get_centers();

    // convert to duals
    let (centers, spherical_harmonic_coefficients) = convert_real_to_dual_parameters(problem_inputs.get_number_of_interfaces() - 1, centers, spherical_harmonic_coefficients);

    // convert previous data into dual variables (treating them all as constants)
    let mut list_of_nodes = nodes_to_node_duals(list_of_nodes);
    let mut list_of_triangles = triangles_to_triangle_duals(list_of_triangles);
    let mut array_of_nodes = real_matrix_to_dual(&array_of_nodes);

    // skip the outer interface and update the inner interfaces
    for interface_id in 1..number_of_interfaces {
        // find the parent id
        let (_current_interface, parent_id) = root_interface.get_interface(interface_id, 0);

        let center = &centers[interface_id];
        let spherical_harmonic_coefficient = &spherical_harmonic_coefficients[interface_id];

        let electrical_conductivity = electrical_conductivities[interface_id];
        
        // create the mesh of the updated interface
        let (child_list_of_nodes, child_list_of_triangles, child_array_of_nodes, child_array_of_triangles, child_interface) = 
            create_interface_from_spherical_harmonic_dual(&center, &spherical_harmonic_coefficient, electrical_conductivity, interface_id, INNER_INTERFACE_MESH_SIZE);
        // replace the old interface data with the new one
        (list_of_nodes, list_of_triangles, root_interface, array_of_nodes, array_of_triangles) = add_interface_to_parent_dual(root_interface, child_interface.clone(), parent_id,
            list_of_nodes, list_of_triangles, child_list_of_nodes, child_list_of_triangles, &array_of_nodes, &array_of_triangles, child_array_of_nodes, child_array_of_triangles);
    }
    (list_of_nodes, list_of_triangles, root_interface, array_of_nodes, array_of_triangles)
}

// assuming that the outer boundary is at the origin
fn check_if_within_outer_boundary(new_centers: &Vec<A1>, new_spherical_harmonics: &Vec<A1>, number_of_interfaces: usize) -> (bool, Vec<bool>) {
    let outer_boundary_center = &new_centers[0].slice(s![..2]).to_owned();
    let outer_boundary_radius = &new_spherical_harmonics[0];

    let outer_boundary_radius_estimate = l2_estimate_of_upper_bound_of_radius(outer_boundary_radius);

    let mut overall_result = true;
    let mut results = Vec::new();
    for i in 1..number_of_interfaces {
        let interface_center = &new_centers[i].slice(s![..2]).to_owned();
        let interface_sh = &new_spherical_harmonics[i];

        let d = interface_center.l2_dist(outer_boundary_center).expect("unable to compute norm");
        let max_radius_estimate = l2_estimate_of_upper_bound_of_radius(interface_sh);

        if d + max_radius_estimate > outer_boundary_radius_estimate {
            overall_result = false;
            results.push(false);
        } else {
            results.push(true);
        }
    }
    return (overall_result, results);
}

fn find_step_size_so_that_interfaces_are_inside_outer_boundary(direction: &C1, centers: &Vec<A1>, spherical_harmonics: &Vec<A1>, number_of_interfaces: usize, results: Vec<bool>) -> f64 {
    let outer_boundary_center = &centers[0].slice(s![..2]).to_owned();
    let outer_boundary_radius = &spherical_harmonics[0];

    let outer_boundary_radius_estimate = l2_estimate_of_upper_bound_of_radius(outer_boundary_radius);

    let mut step_size = 0.0;

    let mut center_start_row = 0;
    let mut sh_start_row = 3 * (number_of_interfaces - 1);
    for i in 1..number_of_interfaces {
        if results[i - 1] {
            continue;
        }
        // let full_center_movement = direction.slice(s![center_start_row..center_start_row+3]).to_owned().mapv(|x| x.re);
        let center_movement = direction.slice(s![center_start_row..center_start_row+2]).to_owned().mapv(|x| x.re);
        let spherical_harmonic_movement = direction.slice(s![sh_start_row..sh_start_row + (NUMBER_OF_SPHERICAL_HARMONICS + 1)]).to_owned().mapv(|x| x.re);
        center_start_row += 3;
        sh_start_row += NUMBER_OF_SPHERICAL_HARMONICS + 1;

        // let full_interface_center = centers[i].to_owned();
        let interface_center = &centers[i].slice(s![..2]).to_owned();
        let interface_sh = &spherical_harmonics[i];

        // movement in the center approximately linearly shrinks the distance between the inner interface and the outer boundary
        let approximate_distance_change = center_movement.l2_dist(&A1::zeros(2)).expect("unable to compute norm");

        let d = interface_center.l2_dist(outer_boundary_center).expect("unable to compute norm");
        let max_radius_estimate = l2_estimate_of_upper_bound_of_radius(interface_sh);

        // movement in the spherical harmonics is harder, but a cheap upper bound is <= old radius + alpha (radius of change)
        // alpha(center movement) + alpha(change in radius) <= distance to outer boundary = (outer_boundary_radius_estimate - (d + (max_radius_estimate + change in radius))
        // this doesn't help if we are planning to shrink the inner interface
        let radius_change = spherical_harmonic_movement[0];

        // instead could try a quick line search by first choosing so that the center with current radius in within bounds, and then dividing by 2 until it works.
        // println!("O = {:?}, D = {:?}, M = {:?}, A = {:?}", outer_boundary_radius_estimate, d, max_radius_estimate, approximate_distance_change);

        // this is not the best upper bound
        let max_step_size = (outer_boundary_radius_estimate - (d + max_radius_estimate + radius_change)) / (approximate_distance_change + radius_change);

        if i == 1 {
            step_size = max_step_size;
        } else {
            if step_size > max_step_size {
                step_size = max_step_size;
            }
        }
    }

    // do a small line search for an allowed step size. 

    step_size
}

fn check_for_intersections(new_centers: Vec<A1>, new_spherical_harmonics: Vec<A1>, old_centers: &Vec<A1>, _old_spherical_harmonics: &Vec<A1>, number_of_interfaces: usize) -> (Vec<A1>, Vec<A1>) {

    let mut inner_centers = new_centers[1..].to_vec();
    let mut inner_spherical_harmonics = new_spherical_harmonics[1..].to_vec();
    let mut intersecting_pairs = find_intersecting_interfaces(&inner_centers, &inner_spherical_harmonics, number_of_interfaces - 1);

    let zero = A1::zeros(3);

    if intersecting_pairs.len() > 0 {
        // deal with the intersections one by one, as interfaces get updated, some intersecting pairs may no longer need to be considered

        // center reflection idea: 
        // Find the centroid of the proposed centers 
        // For each center, reflect its along the line orthogonal to the direction it is moving which passes through the centroid

        // get the centroid of the proposed centers
        // let mut centroid = A1::zeros(3);

        while intersecting_pairs.len() > 0 {
            let interfaces_to_consider = intersecting_pairs[0].clone();

            // compute the centroid of the proposed centers
            let mut centroid = A1::zeros(3);
            for i in 0..interfaces_to_consider.len() {
                let id = interfaces_to_consider[i];
                centroid = centroid + &inner_centers[id];
            }
            centroid = centroid / (interfaces_to_consider.len() as f64);


            for i in 0..interfaces_to_consider.len() {
                let id = interfaces_to_consider[i];
                let current_center = old_centers[id + 1].clone();

                let movement = &inner_centers[id] - &current_center;

                let movement_norm = movement.l2_dist(&zero).expect("unable to compute norm");

                let movement_direction;
                if movement_norm > 1e-10 {
                    movement_direction = movement / movement_norm;
                } else {
                    // this shape isn't moving, the other one is colliding into it. But still move it otherwise the coding is annoying
                    let diff = &current_center - &centroid;

                    let diff_norm = diff.l2_dist(&zero).expect("unable to compute norm");

                    if diff_norm > 1e-10 {
                        movement_direction = diff / diff_norm;
                    } else {
                        movement_direction = A1::from_vec(vec![1.0, 0.0, 0.0]);
                    }
                }

                // reflect across plane through centroid
                let v = current_center - &centroid;
                let projection = v.dot(&movement_direction) * movement_direction;
                let reflection = &centroid + (v - 2.0 * projection);

                inner_centers[id] = reflection;
            }

            // std::process::exit(0x0100);
            // check if there are any new intersecting pairs
            intersecting_pairs = find_intersecting_interfaces(&inner_centers, &inner_spherical_harmonics, number_of_interfaces - 1);

        }


        // add the center and spherical harmonic of the outer boundary
        inner_centers.insert(0, new_centers[0].clone());
        inner_spherical_harmonics.insert(0, new_spherical_harmonics[0].clone());

        return (inner_centers, inner_spherical_harmonics);
    } else {
        return (new_centers, new_spherical_harmonics);
    }

}

fn find_intersecting_interfaces(centers: &Vec<A1>, spherical_harmonic_coefficients: &Vec<A1>, number_of_inner_interfaces: usize) -> Vec<Vec<usize>> {
    let mut intersecting_pairs = Vec::new();

    for i in 0..number_of_inner_interfaces {
        for j in (i+1)..number_of_inner_interfaces {

            if check_intersection(&centers[i], &spherical_harmonic_coefficients[i], &centers[j], &spherical_harmonic_coefficients[j]) {
                intersecting_pairs.push(vec![i, j]);
            }
        }
    }
    return intersecting_pairs;
}

fn check_intersection(center_1: &A1, spherical_harmonics_1: &A1, center_2: &A1, spherical_harmonics_2: &A1) -> bool {
    // check if two interfaces intersect by looking comparing their maximum radii and centers

    let max_radius_estimate_1 = l2_estimate_of_upper_bound_of_radius(spherical_harmonics_1);

    let max_radius_estimate_2 = l2_estimate_of_upper_bound_of_radius(spherical_harmonics_2);

    let distance_between_centers = center_1.l2_dist(center_2).expect("unable to compute distance");

    if max_radius_estimate_1 + max_radius_estimate_2 < distance_between_centers {
        return false;
    } else {
        return true;
    }
}

// estimate using the addition theorem for spherical harmonics
pub(crate) fn l2_estimate_of_upper_bound_of_radius(spherical_harmonics: &A1) -> f64 {

    let temp = (NUMBER_OF_SPHERICAL_HARMONICS as f64) + 1.0;

    let mut iter = 0;
    let mut sum_value = 0.0;
    for l in 0..(NUMBER_OF_SPHERICAL_HARMONICS + 1) {
        let l = l as i8;
        for _ in -l..=l {
            sum_value += spherical_harmonics[iter].powi(2);
            iter += 1;
        }
    }

    let radius_estimate = sqrt(temp * sum_value);

    return radius_estimate;
}