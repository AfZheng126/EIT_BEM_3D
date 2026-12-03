use core::f64;
use std::{collections::HashMap, error::Error, panic, sync::Mutex};

use dual_numbers::{dual::Dual, real_matrix_to_dual};
use mesh_generator::{add_interface_to_parent, add_interface_to_parent_dual, create_interface_from_spherical_harmonic, spherical_harmonics_dual_method::create_interface_from_spherical_harmonic_dual, spherical_harmonics_method::project_single_node_to_boundary_using_spherical_harmonics};
use ndarray::s;
use num_complex::{Complex64};
use problem_inputs::{constants::{INNER_INTERFACE_MESH_SIZE, NUMBER_OF_SPHERICAL_HARMONICS, REGENERATE_MESH}, problem_inputs::ProblemInputs};
use rayon::iter::{IntoParallelIterator, IntoParallelRefMutIterator, ParallelIterator};
use structures::{A1, A2, C1, C2, D1, D2, I2, interface::Interface, node::Node, node_dual::NodeDual, nodes_to_node_duals, triangle::Triangle, triangle_dual::TriangleDual, triangles_to_triangle_duals};

use crate::{CostType, line_search_dual_shape::compute_solution_x, line_search_for_simple_components::{update_contact_impedances, update_electrical_conductivities}};


// // quadratic method for line seach
// // requires two computations of the forward solve
// fn quadratic_line_search_dual(problem_inputs: &ProblemInputs, shape_direction: &C1, conductivity_direction: &C1, impedance_direction: &C1, full_gradient: &C1, 
//     list_of_nodes: &HashMap<usize, Node>, list_of_triangles: &HashMap<usize, Triangle>, array_of_nodes: &A2, array_of_triangles: &I2, interface: Interface, 
//     true_voltages: &C2, current_injections: &C2, cost_function: CostType, current_cost: f64, outer_kernal_matrix: &C2, outer_green_matrix: &C2,
//     map_back: bool, map_to_old_patterns: &C2) -> 
//     Result<(HashMap<usize, NodeDual>, HashMap<usize, TriangleDual>, D2, I2, Interface, ProblemInputs, C2, C2, C2, C2, C1, f64), Box<dyn Error>> {

//         // initialization
//     // the bigger the gradient, the smaller the step we should take
//     let gradient_norm = complex_l2_norm(full_gradient.view());
//     // let max_stepsize: f64 = 100.0 / (1.0 + gradient_norm);
//     // println!("max stepsize = {:?}", max_stepsize);

//     let mut alpha = 2.0 / (0.5 + gradient_norm);
//     let mut x_points = Vec::new();
//     let mut y_points = Vec::new();
//     x_points.push(0.0);
//     y_points.push(current_cost);

//     // initial two steps
//     // evaluate cost function at two new points

//     let time = std::time::Instant::now();
//     // x + alpha
//     // update the interface -----
//     let current_cost_1;
//     // let reached_max;
//     // let new_max_stepsize;
//     (alpha, current_cost_1, _, _, _, _, _, _, _, _, _, _, _) = forward_cost_at_new_point_with_fall_back(alpha, problem_inputs, shape_direction, conductivity_direction, impedance_direction, 
//         list_of_nodes, list_of_triangles, &interface, array_of_nodes, array_of_triangles, true_voltages, current_injections, outer_kernal_matrix, outer_green_matrix, cost_function);
//     println!("time for a forward solve in line step = {:?}", time.elapsed());
//     x_points.push(alpha);
//     y_points.push(current_cost_1);

//     // if reached_max {
//     //     max_stepsize = new_max_stepsize;
//     // }

//     // x + 2*alpha
//     // update the interface -----
//     let current_cost_2;
//     let alpha_2;
//     // let reached_max;
//     // let new_max_stepsize;
//     (alpha_2, current_cost_2, _, _, _, _, _, _, _, _, _, _, _) = forward_cost_at_new_point_with_fall_back(2.0 * alpha, problem_inputs, shape_direction, conductivity_direction, impedance_direction, 
//         list_of_nodes, list_of_triangles, &interface, array_of_nodes, array_of_triangles, true_voltages, current_injections, outer_kernal_matrix, outer_green_matrix, cost_function);
//     x_points.push(alpha_2);
//     y_points.push(current_cost_2);

//     // if reached_max {
//     //     max_stepsize = new_max_stepsize;
//     // }

//     for iter_count in 0..MAX_LINESEARCH_ITERATION {
//         // println!("iter count = {:?}", iter_count);
//         // fit quadratic function in terms of step size alpha
//         let degree;
//         if x_points.len() > 5 {
//             degree = 5;
//         } else {
//             degree = x_points.len();
//         }

//         // println!("degree = {:?}", degree);
//         // let (coefficients, a, b) = fit_chebyshev(&x_points, &y_points, degree);
//         let (coefficients, a, b) = fit_chebyshev_with_derivative_information(&x_points, &y_points, degree, full_gradient);

//         // find minimum for chebyshev functions
//         let (mut new_alpha, found) = find_minimum_of_chebyshev(&coefficients, a, b);
//         // println!("new alpha = {:?}, found = {:?}, max step size = {:?}",  new_alpha, found, max_stepsize);

//         if found == false {
//             // there was no real roots, make new alpha the root of the polynomial (since the best minimum in theory is zero)
//             new_alpha = find_best_root(&x_points, &y_points, a, b, &coefficients, 1);
//         }
//         if already_sampled(new_alpha, &x_points) {
//             // this point was already found, return the midpoint of the best interval
//             new_alpha = midpoint_of_best_interval(&x_points, &y_points);
//         }

//         // check if the new point works
//         let new_cost;
//         let alpha_2;
//         (alpha_2, new_cost, _, _, _, _, _, _, _, _, _, _, _) = forward_cost_at_new_point_with_fall_back(new_alpha, problem_inputs, shape_direction, conductivity_direction, impedance_direction, 
//             &list_of_nodes, &list_of_triangles, &interface, &array_of_nodes, &array_of_triangles, true_voltages, current_injections, outer_kernal_matrix, outer_green_matrix, cost_function);
        
//         x_points.push(alpha_2);
//         y_points.push(new_cost);

//         // println!("points to fit = \t{:?},\n\t{:?}", x_points, y_points);

//         // finish iteration if you find a better point while adding at least two points
//         if (new_cost < current_cost) && (iter_count > 3) {
//             // println!("new alpha = {:?}", new_alpha);
//             // print!("update = ");
//             // print_vec_array_compact2(&vec![update.clone()]);

//             // return (new_list_of_nodes, new_list_of_triangles, new_array_of_nodes, new_array_of_triangles, new_interface, new_problem_inputs, new_matrix, new_numerical_data, update, new_cost);
//             break;
//         }
//     }

//     // maximum iterations reached, now let new alpha be the best one currently found
//     let mut best_alpha = 0.0;
//     let mut best_cost = y_points[0];

//     for i in 0..x_points.len() {
//         if y_points[i] < best_cost {
//             best_cost = y_points[i];
//             best_alpha = x_points[i];
//         }
//     }

//     // if the new point is better, then return it 
//     if best_cost < current_cost {

//         // get the new matrix incase the mesh changed the number of nodes
//         let (new_list_of_nodes, new_list_of_triangles, new_array_of_nodes, new_array_of_triangles, new_interface, new_problem_inputs, update, new_cost, new_matrix, new_kernal_matrix, new_green_matrix, new_numerical_data) = 
//             forward_cost_at_new_point_and_return_matrix(best_alpha, problem_inputs, 
//             shape_direction, conductivity_direction, impedance_direction, 
//             &list_of_nodes, &list_of_triangles, &interface, array_of_nodes, array_of_triangles, true_voltages, current_injections, outer_kernal_matrix, outer_green_matrix, cost_function, map_back, map_to_old_patterns);



//         return Ok((new_list_of_nodes, new_list_of_triangles, new_array_of_nodes, new_array_of_triangles, new_interface, new_problem_inputs, new_matrix, new_kernal_matrix, new_green_matrix, new_numerical_data, update, new_cost));
//     } else {
//         // else, we could not find a better point 
//         println!("alphas = {:?}", x_points);
//         println!("costs = {:?}", y_points);
        
//         return Err("quadratic step size algorithm could not find a better point".into());
//     }
// }

// try to evaluate the cost function with the updated alpha parameter
pub(crate) fn forward_cost_at_new_point_with_fall_back(to_optimize: (bool, bool, bool), mut alpha: f64, problem_inputs: &ProblemInputs, shape_direction: &C1, conductivity_direction: &C1, impedance_direction: &C1, 
    list_of_nodes: &HashMap<usize, Node>, list_of_triangles: &HashMap<usize, Triangle>, 
    interface: &Interface, array_of_nodes: &A2, array_of_triangles: &I2, true_voltages: &C2, current_injections: &C2, outer_kernal_matrix: &C2, outer_green_matrix: &C2, cost_function: CostType,
    map_back: bool, map_to_old_patterns: &C2) -> 
    Result<(f64, f64), Box<dyn Error>> {
    let mut attemps = 0;

    while attemps < 2 {
        let result = panic::catch_unwind(|| {
            // update the problem inputs
            let mut new_problem_inputs;
            if to_optimize.0 {
                new_problem_inputs = update_contact_impedances(impedance_direction, problem_inputs.clone(), alpha);
            } else {
                new_problem_inputs = problem_inputs.clone();
            }
            let updated_interface;
            if to_optimize.1 {
                (new_problem_inputs, _) = update_electrical_conductivities(conductivity_direction, problem_inputs.clone(), alpha);
                updated_interface = crate::line_search_for_simple_components::update_interface_conductivities(interface.clone(), &new_problem_inputs);
            } else {
                updated_interface = interface.clone();
            }

            // update the interface -----
            let new_list_of_nodes;
            let new_list_of_triangles;
            let new_interface;
            let _new_array_of_nodes;
            let _new_array_of_triangles;
            if to_optimize.2 {
                let update;
                (new_problem_inputs, update) = update_shape_parameters(shape_direction, new_problem_inputs, alpha);

                if REGENERATE_MESH == true {
                    (new_list_of_nodes, new_list_of_triangles, new_interface, _new_array_of_nodes, _new_array_of_triangles) = 
                        update_interface(updated_interface, &new_problem_inputs, list_of_nodes.clone(), list_of_triangles.clone(), array_of_nodes.clone(), array_of_triangles.clone());
                } else {
                    (new_list_of_nodes, _new_array_of_nodes) = update_interface_without_mesh_regeneration(interface, &new_problem_inputs, list_of_nodes.clone(), &list_of_triangles, array_of_nodes.clone(), &update);
                    new_interface = updated_interface;
                    new_list_of_triangles = list_of_triangles.clone();
                    _new_array_of_triangles = array_of_triangles.clone();
                }
            } else {
                new_list_of_nodes = list_of_nodes.clone();
                new_list_of_triangles = list_of_triangles.clone();
                new_interface = updated_interface;
            }

            
            // let (new_list_of_nodes, new_list_of_triangles, new_interface, new_array_of_nodes, new_array_of_triangles) = update_center_of_interface_dual(center_shift, electrical_conductivity, interface, old_array_of_nodes, old_array_of_triangles);
            // solve forward problem after update -----
            // println!("solving x");
            let (_, _, _, solution_x) = compute_solution_x(
                &new_interface, &new_list_of_nodes, &new_list_of_triangles, &new_problem_inputs, current_injections, outer_kernal_matrix, outer_green_matrix);
            // println!("computing cost with x = {:?}", solution_x.shape());
            let current_cost;
            if map_back {
                let temp_x = solution_x.dot(map_to_old_patterns);
                current_cost = cost_function(true_voltages, &temp_x, new_list_of_nodes.len());
            } else {
                current_cost = cost_function(true_voltages, &solution_x, new_list_of_nodes.len());
            }
            return current_cost;
        });

        match result {
            Ok(val) => {

                return Ok((alpha, val));
            }
            Err(_) => {
                alpha /= 4.0;
                attemps += 1;
            }
        }
    }

    panic!("All attemps failed")
}

// try to evaluate the cost function with the updated alpha parameter
pub(crate) fn forward_cost_at_new_point_and_return_matrix(to_optimize: (bool, bool, bool), alpha: f64, problem_inputs: &ProblemInputs, shape_direction: &C1, conductivity_direction: &C1, impedance_direction: &C1, 
    list_of_nodes: &HashMap<usize, Node>, list_of_triangles: &HashMap<usize, Triangle>, 
    interface: &Interface, array_of_nodes: &A2, array_of_triangles: &I2, true_voltages: &C2, current_injections: &C2, outer_kernal_matrix: &C2, outer_green_matrix: &C2, cost_function: CostType, map_back: bool, map_to_old_patterns: &C2) -> 
    (HashMap<usize, NodeDual>, HashMap<usize, TriangleDual>, D2, I2, Interface, ProblemInputs, C1, f64, C2, C2, C2, C2) {
    
    let mut new_problem_inputs;
    if to_optimize.0 {
        new_problem_inputs = update_contact_impedances(impedance_direction, problem_inputs.clone(), alpha);
    } else {
        new_problem_inputs = problem_inputs.clone();
    }
    let updated_interface;
    if to_optimize.1 {
        (new_problem_inputs, _) = update_electrical_conductivities(conductivity_direction, problem_inputs.clone(), alpha);
        updated_interface = crate::line_search_for_simple_components::update_interface_conductivities(interface.clone(), &new_problem_inputs);
    } else {
        updated_interface = interface.clone();
    }

    // update the interface -----
    let new_list_of_nodes;
    let new_list_of_triangles;
    let mut new_interface;
    let new_array_of_nodes;
    let new_array_of_triangles;
    let update;
    if to_optimize.2 {
        let temp_list_of_nodes;
        let temp_array_of_nodes;
        let temp_list_of_triangles;
        let temp_array_of_triangles;
        (new_problem_inputs, update) = update_shape_parameters(shape_direction, new_problem_inputs, alpha);

        if REGENERATE_MESH == true {
            (temp_list_of_nodes, temp_list_of_triangles, new_interface, temp_array_of_nodes, temp_array_of_triangles) = 
                update_interface(updated_interface, &new_problem_inputs, list_of_nodes.clone(), list_of_triangles.clone(), array_of_nodes.clone(), array_of_triangles.clone());
        } else {
            (temp_list_of_nodes, temp_array_of_nodes) = update_interface_without_mesh_regeneration(interface, &new_problem_inputs, list_of_nodes.clone(), &list_of_triangles, array_of_nodes.clone(), &update);
            new_interface = updated_interface;
            temp_list_of_triangles = list_of_triangles.clone();
            temp_array_of_triangles = array_of_triangles.clone();
        }

        // regenerate the dual values
        (new_list_of_nodes, new_list_of_triangles, new_interface, new_array_of_nodes, new_array_of_triangles) = 
            regenerate_mesh_to_get_dual_values(new_interface, &new_problem_inputs, temp_list_of_nodes, temp_list_of_triangles, temp_array_of_nodes, temp_array_of_triangles);
    } else {
        let temp_list_of_nodes = list_of_nodes.clone();
        let temp_list_of_triangles = list_of_triangles.clone();
        new_interface = updated_interface;
        let temp_array_of_nodes = array_of_nodes.clone();
        new_array_of_triangles = array_of_triangles.clone();
        update = C1::zeros(0);

        // convert to dual values
        new_list_of_nodes = nodes_to_node_duals(temp_list_of_nodes);
        new_array_of_nodes = real_matrix_to_dual(&temp_array_of_nodes);
        new_list_of_triangles = triangles_to_triangle_duals(temp_list_of_triangles);
    }
    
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

pub fn update_shape_parameters(direction: &C1, mut problem_inputs: ProblemInputs, step_size: f64) -> (ProblemInputs, C1) {
    let number_of_interfaces = problem_inputs.get_number_of_interfaces();

    let mut old_centers = problem_inputs.get_centers();
    let mut old_spherical_harmonics =  problem_inputs.get_spherical_harmonic_coefficients();

    // find step size
    let update = direction * step_size;

    let mut parameter_iter = 0;
    // skip the outer interface
    for interface_id in 1..number_of_interfaces {

        // update center
        let mut current_center = old_centers[interface_id].clone();

        for i in 0..3 {
            current_center[i] += update[parameter_iter].re;
            parameter_iter += 1;
        }
        old_centers[interface_id] = current_center;
    }

    // update all the spherical harmonics
    for interface_id in 1..number_of_interfaces {
        let mut current_spherical_harmonics = old_spherical_harmonics[interface_id].clone();
        for i in 0..=NUMBER_OF_SPHERICAL_HARMONICS {
            current_spherical_harmonics[i] += update[parameter_iter].re;
            parameter_iter += 1;
        }
        old_spherical_harmonics[interface_id] = current_spherical_harmonics;
    }

    problem_inputs.update_centers(old_centers);
    problem_inputs.update_spherical_harmonics(old_spherical_harmonics);

    (problem_inputs, update)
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

// // computes cost, the matrix, the required data for the preconditioner, and the x for each current injection
// pub fn compute_cost(interface: &Interface, list_of_nodes: &HashMap<usize, Node>, list_of_triangles: &HashMap<usize, Triangle>, problem_inputs: &ProblemInputs, 
//     true_voltages: &C2, current_injections: &C2, outer_kernal_matrix: &C2, outer_green_matrix: &C2, cost_function: CostType) -> (f64, C2, C2, C2, C2){
    
//     let number_of_nodes = list_of_nodes.len();
//     let number_of_current_injections = current_injections.ncols();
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

// fn forward_solve_matrix_version(interface: &Interface, list_of_nodes: &HashMap<usize, Node>, list_of_triangles: &HashMap<usize, Triangle>, problem_inputs: &ProblemInputs, b: &C1, outer_kernal_matrix: &C2, outer_green_matrix: &C2) -> (C1, C2, C2, C2, C1, Vec<C2>) {
    
//     let identity_coefficient = create_identity_coefficients(interface, list_of_nodes);
//     // write_result_into_file_4(&identity_coefficient, &(folder_name.to_string() + "identity.txt"));

//     // get block preconditioner
//     let (diagonal, flux_block, voltage_block, q, r) = create_block_preconditioner(&interface, &identity_coefficient, &list_of_nodes, &list_of_triangles, &problem_inputs);

//     let required_blocks = vec![flux_block.clone(), voltage_block.clone(), q, r];

//     // matrix
//     let (final_matrix, kernal_matrix, green_matrix) = cem_model_with_outer_boundary_interactions(&interface, &list_of_nodes, &list_of_triangles, &problem_inputs, outer_kernal_matrix, outer_green_matrix);
//     // write_result_into_file_3(&final_matrix, &(folder_name.to_string() + "matrix.txt"));

//     let final_answer = gmres_with_preconditioner(&final_matrix, b.clone(), &diagonal, &required_blocks, None);
//     // write_result_into_file_4(&final_answer, &(folder_name.to_string() + "x.txt"));

//     (final_answer, final_matrix, kernal_matrix, green_matrix, diagonal, required_blocks)
// }

fn create_real_parameters(number_of_inner_interfaces: usize, centers: Vec<A1>, spherical_harmonic_coefficients: Vec<A1>) -> (Vec<D1>, Vec<D1>) {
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

fn regenerate_mesh_to_get_dual_values(mut root_interface: Interface, problem_inputs: &ProblemInputs, list_of_nodes: HashMap<usize, Node>, list_of_triangles: HashMap<usize, Triangle>, array_of_nodes: A2, mut array_of_triangles: I2) 
    -> (HashMap<usize, NodeDual>, HashMap<usize, TriangleDual>, Interface, D2, I2) {
    let number_of_interfaces = problem_inputs.get_number_of_interfaces();
    let electrical_conductivities = problem_inputs.get_electrical_conductivities();
    let spherical_harmonic_coefficients = problem_inputs.get_spherical_harmonic_coefficients();
    let centers = problem_inputs.get_centers();

    // convert to duals
    let (centers, spherical_harmonic_coefficients) = create_real_parameters(problem_inputs.get_number_of_interfaces() - 1, centers, spherical_harmonic_coefficients);

    let mut list_of_nodes = nodes_to_node_duals(list_of_nodes);
    let mut list_of_triangles = triangles_to_triangle_duals(list_of_triangles);
    let mut array_of_nodes = real_matrix_to_dual(&array_of_nodes);

    // skip the outer interface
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