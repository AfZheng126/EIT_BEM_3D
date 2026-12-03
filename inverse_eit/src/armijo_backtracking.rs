use std::{collections::HashMap, error::Error};

use linear_system_solver::get_conjugate_vector;
use problem_inputs::{problem_inputs::ProblemInputs};
use structures::{C1, C2, interface::Interface, node::Node, triangle::Triangle};

use crate::{CostType, line_search_for_simple_components::compute_cost_and_return_matrix_and_new_parameters};


/// wolfe line search
/// let phi = f(x + alpha p ) where p is the direction of descent 
pub(crate) fn armijo_backtracking(problem_inputs: &ProblemInputs, direction: &C1, gradient: &C1,
    kernal_matrix: &C2, green_matrix: &C2,
    list_of_nodes: &HashMap<usize, Node>, list_of_triangles: &HashMap<usize, Triangle>, interface: &Interface, 
    true_voltages: &C2, current_injections: &C2, cost_function: CostType, current_cost: f64, component_type: u8,
    map_back: bool, map_to_old_patterns: &C2) -> 
    Result<(Interface, ProblemInputs, C2, C2, C1, f64), Box<dyn Error>> {

    // initialize step size
    let mut alpha = 1.0;            // initial upper bound

    let zero_phi = current_cost;

    // differential acting on direction
    let differential = get_conjugate_vector(gradient) / 2.0;
    let d_phi_zero = (differential.dot(direction)).re; // real part as this should just be the norm of grad f
    // println!("zero_phi = {:?}, d_phi_zero = {:?}", zero_phi, d_phi_zero);
    let mut scale = 2.0;

    // if component_type == 1 {
    //     // if updating electrical conductivity, make sure the background doesn't become negative.
    // }

    let mut previous_cost = 0.0;
    let mut switch = false;
    
    for iter_count in 0..15 {
        // compute phi
        let (phi, new_numerical_data, new_matrix, new_problem_inputs, new_interface, update) = 
            compute_cost_and_return_matrix_and_new_parameters(alpha, direction, interface, list_of_nodes, list_of_triangles, kernal_matrix, green_matrix, 
                problem_inputs, true_voltages, current_injections, cost_function, component_type, map_back, map_to_old_patterns);

        // print!("new cost = {:?}, armijo condition = {:?}, alpha = {:?}, ", phi, zero_phi + 1e-4 * alpha * d_phi_zero, alpha);

        if iter_count == 0 {
            previous_cost = phi;
        }

        // check Armijo condition
        if check_armijo(zero_phi, phi, d_phi_zero, alpha, iter_count, zero_phi) {
            // println!("result = true");
            return Ok((new_interface, new_problem_inputs, new_matrix, new_numerical_data, update, phi));
        } else {
            // println!("result = false");
            // if Armijo condition fails, reduce step size

            if phi > previous_cost {
                // revert the previous scaling 
                if switch {
                    alpha = alpha / scale;
                } else {
                    alpha = alpha * scale;
                }
                switch = !switch;
            }
            // println!("switch = {:?}", switch);

            // check if we want to reduce or increase step size
            if switch {
                // increase step size
                alpha = alpha * scale;
            } else {
                // reduce step size
                alpha = alpha / scale;
            }
        }

        if iter_count > 5 {
            scale = 3.0;
        }
    }
    
    return Err("Wolfe line search for simple component could not find a better point".into());
}

fn check_armijo(zero_phi: f64, new_phi: f64, d_phi_zero: f64, alpha: f64, iteration: usize, previous_phi: f64) -> bool {

    if (new_phi > zero_phi + 1e-4 * alpha * d_phi_zero) || (iteration > 0 && new_phi >= previous_phi) {
        return false;
    } else {
        return true;
    }
}