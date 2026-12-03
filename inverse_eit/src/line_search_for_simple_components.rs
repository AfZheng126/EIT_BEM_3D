use core::{f64, panic};
use std::{collections::HashMap, error::Error};

use problem_inputs::{constants::MAX_LINESEARCH_ITERATION, problem_inputs::ProblemInputs};
use structures::{interface::Interface, node::Node, triangle::Triangle, utils::complex_l2_norm, C1, C2};

use crate::{CostType, utils::{already_sampled, find_best_root, find_minimum_of_chebyshev, fit_chebyshev_with_derivative_information, midpoint_of_best_interval}};


// quadratic method for line seach
// requires two computations of the forward solve
#[allow(dead_code)]
pub(crate) fn quadratic_line_search_for_simple_components(problem_inputs: &ProblemInputs, direction: &C1, gradient: &C1,
    kernal_matrix: &C2, green_matrix: &C2,
    list_of_nodes: &HashMap<usize, Node>, list_of_triangles: &HashMap<usize, Triangle>, interface: &Interface, 
    true_voltages: &C2, current_injections: &C2, cost_function: CostType, current_cost: f64, component_type: u8,
    map_back: bool, map_to_old_patterns: &C2) -> 
    Result<(Interface, ProblemInputs, C2, C2, C1, f64), Box<dyn Error>> {

    println!("true voltages = {:?}", true_voltages.len());
    // initialization
    // the bigger the gradient, the smaller the step we should take
    let gradient_norm = complex_l2_norm(gradient.view());

    let alpha = 2.0 / (1.0 + gradient_norm);
    let mut x_points = Vec::new();
    let mut y_points = Vec::new();
    x_points.push(0.0);
    y_points.push(current_cost);

    // initial two steps
    // evaluate cost function at two new points

    // x + alpha
    // update the interface -----
    let (current_cost_1, _) = compute_cost(alpha, direction, interface, list_of_nodes, list_of_triangles, kernal_matrix, green_matrix, problem_inputs, true_voltages, current_injections, cost_function, component_type, map_back, map_to_old_patterns);
    x_points.push(alpha);
    y_points.push(current_cost_1);

    // x + 2*alpha
    // update the interface -----
    let (current_cost_2, _) = compute_cost(2.0 * alpha, direction, interface, list_of_nodes, list_of_triangles, kernal_matrix, green_matrix, problem_inputs, true_voltages, current_injections, cost_function, component_type, map_back, map_to_old_patterns);
    x_points.push(2.0 * alpha);
    y_points.push(current_cost_2);

    for iter_count in 0..MAX_LINESEARCH_ITERATION + 3 {
        // println!("iter count = {:?}", iter_count);
        // fit quadratic function in terms of step size alpha
        let degree;
        if x_points.len() > 7 {
            degree = 7;
        } else {
            degree = x_points.len();
        }

        let (coefficients, a, b) = fit_chebyshev_with_derivative_information(&x_points, &y_points, degree, gradient);
        
        // print!("coefficients = ");
        // print_vec_array_compact(&vec![coefficients.clone()]);

        // find minimum for chebyshev functions
        let (mut new_alpha, found) = find_minimum_of_chebyshev(&coefficients, a, b);

        if found == false {
            // there was no real roots, make new alpha the root of the polynomial (since the best minimum in theory is zero)
            new_alpha = find_best_root(&x_points, &y_points, a, b, &coefficients, 2);
        }
        // println!("new_alpha: {:?}, x: {:?}", new_alpha, x_points);
        if already_sampled(new_alpha, &x_points) {
            // [println!("this point was already found, so find a new point");
            // this point was already found, return the midpoint of the best interval
            new_alpha = midpoint_of_best_interval(&x_points, &y_points);
        }

        // check if the new point works
        let (new_cost, _) = compute_cost(new_alpha, direction, interface, list_of_nodes, list_of_triangles, kernal_matrix, green_matrix, problem_inputs, true_voltages, current_injections, cost_function, component_type, map_back, map_to_old_patterns);
        x_points.push(new_alpha);
        y_points.push(new_cost);
    

        // finish iteration if you find a better point while adding at least two points
        if (new_cost < current_cost) && (iter_count > 3) {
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
        println!("alphas = {:?}", x_points);
        println!("costs = {:?}", y_points);

        let (new_cost, new_numerical_data, new_matrix, new_problem_inputs, new_interface, update) = 
            compute_cost_and_return_matrix_and_new_parameters(best_alpha, direction, interface, list_of_nodes, list_of_triangles, kernal_matrix, green_matrix, problem_inputs, true_voltages, current_injections, cost_function, component_type, map_back, map_to_old_patterns);

        return Ok((new_interface, new_problem_inputs, new_matrix, new_numerical_data, update, new_cost));
    } else {
        // else, we could not find a better point 
        println!("alphas = {:?}", x_points);
        println!("costs = {:?}", y_points);
        
        return Err("quadratic step size algorithm for simple component could not find a better point".into());
    }
}

pub(crate) fn update_electrical_conductivities(direction: &C1, mut problem_inputs: ProblemInputs, step_size: f64) -> (ProblemInputs, C1) {
    let number_of_interfaces = problem_inputs.get_number_of_interfaces();

    let mut old_electrical_conductivities = problem_inputs.get_electrical_conductivities();

    // find step size
    let update = direction * step_size;
    for interface_id in 0..number_of_interfaces {
        // update electrical_conductivities 
        old_electrical_conductivities[interface_id] += update[interface_id];

        // do not let electrical conductivity get a negative real value
        if old_electrical_conductivities[interface_id].re < 0.0 {
            old_electrical_conductivities[interface_id].re = 0.0;
        }
    }

    problem_inputs.update_electrical_conductivities(old_electrical_conductivities);

    (problem_inputs, update)
}

// computes cost, the matrix, the required data for the preconditioner, and the x for each current injection
fn compute_cost(alpha: f64, direction: &C1, interface: &Interface, list_of_nodes: &HashMap<usize, Node>, list_of_triangles: &HashMap<usize, Triangle>, 
    kernal_matrix: &C2, green_matrix: &C2, problem_inputs: &ProblemInputs, 
    true_voltages: &C2, current_injections: &C2, cost_function: CostType, component_type: u8,
    map_back: bool, map_to_old_patterns: &C2) -> (f64, C2) {

    let new_problem_inputs;
    let new_interface;
    if component_type == 1 {
        // conductivity
        (new_problem_inputs, _) = update_electrical_conductivities(direction, problem_inputs.clone(), alpha);
        new_interface = update_interface_conductivities(interface.clone(), &new_problem_inputs);
    } else if component_type == 2 {
        // impedance
        new_problem_inputs = update_contact_impedances(direction, problem_inputs.clone(), alpha);
        new_interface = interface.clone();
    } else if component_type == 3 {
        // conductivity and impedance together
        new_problem_inputs = update_impedance_and_conductivity(direction, problem_inputs.clone(), alpha);
        new_interface = update_interface_conductivities(interface.clone(), &new_problem_inputs);
    } else {
        panic!("option is not allowed");
    }

    let solution_x = crate::utils_for_simple_components::compute_solution_x(&new_interface, list_of_nodes, list_of_triangles, kernal_matrix, green_matrix, &new_problem_inputs, current_injections);
    let current_cost;
    if map_back {
        let temp_x = solution_x.dot(map_to_old_patterns);
        current_cost = cost_function(true_voltages, &temp_x, list_of_nodes.len());
    } else {
        current_cost = cost_function(true_voltages, &solution_x, list_of_nodes.len());
    }

    (current_cost, solution_x)
}

// computes cost, the matrix, the required data for the preconditioner, and the x for each current injection
pub(crate) fn compute_cost_and_return_matrix_and_new_parameters(alpha: f64, direction: &C1, interface: &Interface, list_of_nodes: &HashMap<usize, Node>, list_of_triangles: &HashMap<usize, Triangle>, 
    kernal_matrix: &C2, green_matrix: &C2, problem_inputs: &ProblemInputs, 
    true_voltages: &C2, current_injections: &C2, cost_function: CostType, component_type: u8,
    map_back: bool, map_to_old_patterns: &C2) -> (f64, C2, C2, ProblemInputs, Interface, C1) {
    
    let new_problem_inputs;
    let new_interface;
    if component_type == 1 {
        // conductivity
        (new_problem_inputs, _) = update_electrical_conductivities(direction, problem_inputs.clone(), alpha);
        new_interface = update_interface_conductivities(interface.clone(), &new_problem_inputs);
    } else if component_type == 2 {
        // impedance
        new_problem_inputs = update_contact_impedances(direction, problem_inputs.clone(), alpha);
        new_interface = interface.clone();
    } else if component_type == 3 {
        // conductivity and impedance together
        new_problem_inputs = update_impedance_and_conductivity(direction, problem_inputs.clone(), alpha);
        new_interface = update_interface_conductivities(interface.clone(), &new_problem_inputs);
    } else {
        panic!("option is not allowed");
    }

    let update = direction * alpha;

    let (solution_x, matrix) = crate::utils_for_simple_components::compute_solution_x_and_return_matrices(&new_interface, list_of_nodes, list_of_triangles, kernal_matrix, green_matrix, &new_problem_inputs, current_injections);
    let current_cost;
    if map_back {
        let temp_x = solution_x.dot(map_to_old_patterns);
        current_cost = cost_function(true_voltages, &temp_x, list_of_nodes.len());
    } else {
        current_cost = cost_function(true_voltages, &solution_x, list_of_nodes.len());
    }

    (current_cost, solution_x, matrix, new_problem_inputs, new_interface, update)
}

// updating information functions ------------------------

pub(crate) fn update_interface_conductivities(mut root_interface: Interface, problem_inputs: &ProblemInputs) 
    -> Interface {
    let electrical_conductivities = problem_inputs.get_electrical_conductivities();

    root_interface.update_all_conductivities(&electrical_conductivities);
    root_interface
}

pub(crate) fn update_contact_impedances(direction: &C1, mut problem_inputs: ProblemInputs, step_size: f64) -> ProblemInputs {
    let number_of_electrodes = problem_inputs.get_number_of_electrodes();

    let mut old_contact_impedances = problem_inputs.get_contact_impedances();

    // find step size
    let update = direction * step_size;

    for electrode_iter in 0..number_of_electrodes {
        // update electrical_conductivities 
        old_contact_impedances[electrode_iter] += update[electrode_iter];
    }

    problem_inputs.update_contact_impedances(old_contact_impedances);

    problem_inputs
}

fn update_impedance_and_conductivity(direction: &C1, mut problem_inputs: ProblemInputs, step_size: f64) -> ProblemInputs {
    let number_of_electrodes = problem_inputs.get_number_of_electrodes();
    let number_of_interfaces = problem_inputs.get_number_of_interfaces();
    let mut old_contact_impedances = problem_inputs.get_contact_impedances();
    let mut old_electrical_conductivities = problem_inputs.get_electrical_conductivities();

    // compute update
    let update = direction * step_size;
    
    // first update contact impedances
    for electrode_iter in 0..number_of_electrodes {
        old_contact_impedances[electrode_iter] += update[electrode_iter];
    }
    problem_inputs.update_contact_impedances(old_contact_impedances);

    // now update conductivities
    for interface_id in 1..number_of_interfaces { // skip the outer interface
        // update electrical_conductivities 
        old_electrical_conductivities[interface_id] += update[number_of_electrodes + interface_id - 1];

    }
    problem_inputs.update_electrical_conductivities(old_electrical_conductivities);


    problem_inputs
}