use std::collections::HashMap;

use fmm_3d::{tree_structures::create_tree_structure};
use linear_system_solver::{get_conjugate_vector, gmres_with_preconditioner::gmres_with_preconditioner};
use mesh_generator::read_data::read_evaluation_nodes;
use ndarray::s;
use problem_inputs::constants::TERMS_IN_MULTIPOLE_EXPANSION;
use structures::{C1, C2, node::Node, triangle::Triangle};

use crate::cost_functions::{find_cost_function_gradient_with_respect_to_x};

// compute the topological derivative at a point
// x is the solution to the original forward problem, point is where we want to evaluate the topological derivative
pub fn topological_derivative(directory: String, 
    all_x: &C2, cost_function_type: usize, true_data: &C2, 
    list_of_nodes: &HashMap<usize, Node>, list_of_triangles: &HashMap<usize, Triangle>,
    matrix: &C2, diagonal: &C1, required_blocks: &Vec<C2>) -> C1 {
    // constants
    let number_of_nodes = list_of_nodes.len();
    let number_of_injection_patterns = all_x.shape()[1];
    let number_of_electrodes = all_x.shape()[0] - number_of_nodes;

    // create Tree mesh for FMM
    let tree = create_tree_structure(&list_of_nodes, &list_of_triangles);

    // first solve the forward problem with the new right hand side
    let cost_function_gradient = find_cost_function_gradient_with_respect_to_x(cost_function_type);
    let all_b = - &cost_function_gradient(true_data, all_x, number_of_nodes);
    
    println!("solving other forward problem");
    let mut all_nu = C2::zeros((number_of_electrodes, number_of_injection_patterns));
    for i in 0..number_of_injection_patterns {
        let b = all_b.column(i).to_owned();
        let solution = gmres_with_preconditioner(matrix, b, diagonal, required_blocks, None);
        let nu = solution.slice(s![0..number_of_nodes]).to_owned();
        all_nu.column_mut(i).assign(&nu);
    }

    println!("reading evaluation nodes");
    let evaluation_nodes = read_evaluation_nodes(directory.clone(), 1, number_of_nodes);    // grad = 1: x, 2: y, 3: z

    let mut topological_derivative = C1::zeros(evaluation_nodes.len()); // should be how many evaluation nodes there are
    for grad_direction in 1..=3 {
        println!("grad direction = {:?}", grad_direction);
        for i in 0..number_of_injection_patterns {
            let x = all_x.column(i).to_owned();
            let nu = all_nu.column(i).to_owned();
            // get evaluation nodes
            // change normal derivative so that we do it for all directions to get the full gradient
            let evaluation_nodes = read_evaluation_nodes(directory.clone(), grad_direction, number_of_nodes);    // grad = 1: x, 2: y, 3: z

            // compute the derivatives of the single layer potentials
            let p = TERMS_IN_MULTIPOLE_EXPANSION;
            // first for u
            let gamma = x.slice(s![0..number_of_nodes]).to_owned();
            let mut t_clone = tree.clone();
            t_clone.upward_pass(list_of_nodes, list_of_triangles, &gamma, p);
            let (kernal_gamma, _green_gamma) = t_clone.downward_pass_for_evaluation_points(list_of_nodes, list_of_triangles, evaluation_nodes.clone(), &gamma, p);
            
            // then for nu
            let mut t_clone = tree.clone();
            t_clone.upward_pass(list_of_nodes, list_of_triangles, &nu, p);
            let (kernal_nu, _green_nu) = t_clone.downward_pass_for_evaluation_points(list_of_nodes, list_of_triangles, evaluation_nodes, &nu, p);

            // perform dot product
            // let temp = kernal_gamma * kernal_nu;
            let temp = get_conjugate_vector(&kernal_gamma) * kernal_nu;

            topological_derivative = topological_derivative + temp;

        }
    }

    // take negative and scale by hyperbolic area
    // let hyperbolic_area = compute_hyperbolic_area(evaluation_nodes);

    topological_derivative = - topological_derivative;


    topological_derivative
}

// fn compute_hyperbolic_area(nodes: Vec<Node>) -> C1 {
//     let number_of_nodes = nodes.len();
//     let center = A1::zeros(3);

//     let mut hyperobolic_area = C1::zeros(number_of_nodes);
//     for i in 0..number_of_nodes {
//         let node = nodes[i].get_coordinate();

//         // compute something
//         let norm = node.l2_dist(&center).expect("unable to compute l2 norm in hyperobolic area");
//         hyperobolic_area[i] = - Complex64::new(norm * norm, 0.0) + 1.0;
//     }

//     hyperobolic_area
// }