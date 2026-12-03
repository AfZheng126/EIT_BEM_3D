use std::{collections::HashMap, error::Error};

use ndarray::{Axis, concatenate};
use problem_inputs::{problem_inputs::ProblemInputs};
use structures::{A2, C1, C2, D2, I2, interface::Interface, node::Node, node_dual::NodeDual, triangle::Triangle, triangle_dual::TriangleDual};

use crate::{CostType, line_search_dual::{forward_cost_at_new_point_and_return_matrix, forward_cost_at_new_point_with_fall_back}};

/// let phi = f(x + alpha p ) where p is the direction of descent 
pub(crate) fn armijo_backtracking_all(to_optimize: (bool, bool, bool), problem_inputs: &ProblemInputs, shape_direction: &C1, conductivity_direction: &C1, impedance_direction: &C1, full_gradient: &C1,
    list_of_nodes: &HashMap<usize, Node>, list_of_triangles: &HashMap<usize, Triangle>, array_of_nodes: &A2, array_of_triangles: &I2, interface: Interface, 
    true_voltages: &C2, current_injections: &C2, cost_function: CostType, current_cost: f64, outer_kernal_matrix: &C2, outer_green_matrix: &C2,
    map_back: bool, map_to_old_patterns: &C2) -> 
    Result<(HashMap<usize, NodeDual>, HashMap<usize, TriangleDual>, D2, I2, Interface, ProblemInputs, C2, C2, C2, C2, C1, f64), Box<dyn Error>> {

    let full_direction = concatenate(Axis(0), &[impedance_direction.view(), conductivity_direction.view(), shape_direction.view()]).unwrap();
    // println!("true voltages = {:?}, current injection patterns = {:?}, {:?}, map to old patterns = {:?}", true_voltages.shape(), current_injections.shape(), map_back, map_to_old_patterns.shape());

    // initialize step size
    // let mut alpha = 10.0 * complex_l2_norm(direction.view());            // initial upper bound
    let mut alpha = 1.0;            // initial upper bound

    let zero_phi = current_cost;

    // compute derivative
    let d_phi_zero = (full_gradient.dot(&full_direction)).re; // real part as this should just be the norm of grad f
    let mut scale = 2.0;
    let mut previous_cost = 0.0;
    let mut switch = false;
    // println!("zero_phi = {:?}, d_phi_zero = {:?}", zero_phi, d_phi_zero);
    for iter_count in 0..10 {

        let moved;
        // compute phi
        let phi;
        match forward_cost_at_new_point_with_fall_back(to_optimize, alpha, problem_inputs, shape_direction, conductivity_direction, impedance_direction, 
        list_of_nodes, list_of_triangles, &interface, array_of_nodes, array_of_triangles, true_voltages, current_injections, outer_kernal_matrix, outer_green_matrix, 
        cost_function, map_back, map_to_old_patterns) {
            Ok((new_alpha, cost))  => {
                (alpha, phi) = (new_alpha, cost);
                moved = true;
            } Err (e) => {
            println!("error = {:?}", e);
                phi = 1.0;
                moved = false;
            }
        }
        
        if iter_count == 0 {
            previous_cost = phi;
        }

        if moved == false {
            alpha = alpha / scale;
            println!("failed to move, now alpha is = {:?}", alpha);
        } else {
            // print!("new cost = {:?}, armijo condition = {:?}, alpha = {:?}, ", phi, zero_phi + 1e-4 * alpha * d_phi_zero, alpha);

            // check Armijo condition
            if check_armijo(zero_phi, phi, d_phi_zero, alpha, iter_count, zero_phi) {
                let (new_list_of_nodes, new_list_of_triangles, new_array_of_nodes, new_array_of_triangles, new_interface, new_problem_inputs, update, new_cost, new_matrix, new_kernal_matrix, new_green_matrix, new_numerical_data) = 
                    forward_cost_at_new_point_and_return_matrix(to_optimize, alpha, problem_inputs, 
                    shape_direction, conductivity_direction, impedance_direction, &list_of_nodes, &list_of_triangles, &interface, array_of_nodes, array_of_triangles, true_voltages, current_injections, outer_kernal_matrix, outer_green_matrix, cost_function, map_back, map_to_old_patterns);
                // println!("result = true");

                return Ok((new_list_of_nodes, new_list_of_triangles, new_array_of_nodes, new_array_of_triangles, new_interface, new_problem_inputs, new_matrix, new_kernal_matrix, new_green_matrix, new_numerical_data, update, new_cost));
            } else {
                // print!("result = false, ");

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
        }

        previous_cost = phi;

        if iter_count > 5 {
            scale = 3.0;
        }
    }
    
    return Err("Wolfe line search for shape component could not find a better point".into());
}

fn check_armijo(zero_phi: f64, new_phi: f64, d_phi_zero: f64, alpha: f64, iteration: usize, previous_phi: f64) -> bool {

    if (new_phi > zero_phi + 1e-4 * alpha * d_phi_zero) || (iteration > 0 && new_phi >= previous_phi) {
        return false;
    } else {
        return true;
    }
}