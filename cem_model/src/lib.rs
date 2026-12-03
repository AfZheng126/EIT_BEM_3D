use std::{collections::HashMap, sync::Mutex, time::Instant};

use ndarray::{concatenate, s, Axis};
use num_complex::{Complex64};
use problem_inputs::problem_inputs::ProblemInputs;
use rayon::iter::{IntoParallelIterator, ParallelIterator};
use structures::{interface::Interface, node::Node, triangle::Triangle, C2};

use crate::create_collocation_matrix::{create_cem_coefficients_for_kernal_and_green, create_cem_collocation_matrix, create_cem_matrix_with_precomputed_outer_boundary_interactions, create_interactions_matrix_for_outer_interface_interaction_with_itself};

pub mod write_outputs;
pub mod preconditioners;
pub mod create_collocation_matrix;

// create the full matrix with all conditions included
pub fn cem_model(interface: &Interface, list_of_nodes: &HashMap<usize, Node>, list_of_triangles: &HashMap<usize, Triangle>, problem_inputs: &ProblemInputs) -> (C2, C2, C2) {
    // get problem input parameters
    let number_of_electrodes = problem_inputs.get_number_of_electrodes();
    
    // create collocation matrix and K_M and G_M
    let time = Instant::now();
    let (collocation_matrix, kernal_matrix, green_matrix) = create_cem_collocation_matrix(interface, &list_of_nodes, &list_of_triangles, problem_inputs);
    println!("time to create matrix = {:?}", time.elapsed());
    // create other block matrices
    let (u_block, bottom_block) = create_other_blocks(kernal_matrix.clone(), number_of_electrodes, list_of_nodes, list_of_triangles, interface, problem_inputs);

    // create big matrix
    let mut final_matrix = concatenate(Axis(1), &[collocation_matrix.view(), u_block.view()]).expect("cannot concatenate top block");
    final_matrix = concatenate(Axis(0), &[final_matrix.view(), bottom_block.view()]).expect("cannot concatenate top and bottom blocks");

    // output collocation matrix and new list of triangles and nodes
    (final_matrix, kernal_matrix, green_matrix)
}

pub fn cem_model_in_steps(interface: &Interface, list_of_nodes: &HashMap<usize, Node>, list_of_triangles: &HashMap<usize, Triangle>, problem_inputs: &ProblemInputs) -> C2 {
    // get problem input parameters
    let number_of_electrodes = problem_inputs.get_number_of_electrodes();
    
    // create collocation matrix and K_M and G_M
    let time = Instant::now();
    let (outer_kernal_matrix, outer_green_matrix) = create_interactions_matrix_for_outer_interface_interaction_with_itself(interface, list_of_nodes, list_of_triangles);
    println!("time to create outer interactions = {:?}", time.elapsed());
    let time = Instant::now();
    let (collocation_matrix, kernal_matrix, _) = create_cem_matrix_with_precomputed_outer_boundary_interactions(interface, list_of_nodes, list_of_triangles, problem_inputs, &outer_kernal_matrix, &outer_green_matrix);
    println!("time to create other interactions = {:?}", time.elapsed());
    // let (collocation_matrix, kernal_matrix, green_matrix) = create_cem_collocation_matrix(interface, &list_of_nodes, &list_of_triangles, problem_inputs);

    // create other block matrices
    let time = Instant::now();
    let (u_block, bottom_block) = create_other_blocks(kernal_matrix.clone(), number_of_electrodes, list_of_nodes, list_of_triangles, interface, problem_inputs);
    println!("time to create other blocks = {:?}", time.elapsed());

    // create big matrix
    let mut final_matrix = concatenate(Axis(1), &[collocation_matrix.view(), u_block.view()]).expect("cannot concatenate top block");
    final_matrix = concatenate(Axis(0), &[final_matrix.view(), bottom_block.view()]).expect("cannot concatenate top and bottom blocks");

    // output collocation matrix and new list of triangles and nodes
    final_matrix
}

pub fn cem_model_with_outer_boundary_interactions(interface: &Interface, list_of_nodes: &HashMap<usize, Node>, list_of_triangles: &HashMap<usize, Triangle>, problem_inputs: &ProblemInputs, outer_kernal_matrix: &C2, outer_green_matrix: &C2) -> (C2, C2, C2) {
    // get problem input parameters
    let number_of_electrodes = problem_inputs.get_number_of_electrodes();
    
    // create collocation matrix and K_M and G_M
    let (collocation_matrix, kernal_matrix, green_matrix) = create_cem_matrix_with_precomputed_outer_boundary_interactions(interface, list_of_nodes, list_of_triangles, problem_inputs, &outer_kernal_matrix, &outer_green_matrix);
    // create other block matrices
    let (u_block, bottom_block) = create_other_blocks(kernal_matrix.clone(), number_of_electrodes, list_of_nodes, list_of_triangles, interface, problem_inputs);

    // create big matrix
    let mut final_matrix = concatenate(Axis(1), &[collocation_matrix.view(), u_block.view()]).expect("cannot concatenate top block");
    final_matrix = concatenate(Axis(0), &[final_matrix.view(), bottom_block.view()]).expect("cannot concatenate top and bottom blocks");

    // output collocation matrix and new list of triangles and nodes
    (final_matrix, kernal_matrix, green_matrix)
}

// create A_e and A_v and block of C
fn create_other_blocks(kernal_matrix: C2, number_of_electrodes: usize, list_of_nodes: &HashMap<usize, Node>, list_of_triangles: &HashMap<usize, Triangle>, interface: &Interface, problem_inputs: &ProblemInputs) -> (C2, C2) {
    let number_of_nodes = list_of_nodes.len();
    
    let mut u_block = C2::zeros((number_of_nodes, number_of_electrodes));
    let c = problem_inputs::constants::PENALTY_CONSTANT;
    let ones_block =  C2::from_elem((number_of_electrodes, number_of_electrodes), Complex64::new(c, 0.0)); // condition to remove a null space

    // u_block has -1 when the node is on that particular electrode and 0 if it is not on that particular electrode
    // only need to look at the outer boundary
    for node_id in interface.get_nodes() {
        let node = list_of_nodes.get(&node_id).expect("unable to find node");
        if node.on_electrode() != 0 {
            u_block[[node_id - 1, (node.on_electrode() - 1) as usize]] = - Complex64::new(1.0, 0.0);
        }
    }

    // n_block is the descritization of the total flux condition
    let flux_matrix = create_flux_matrix(kernal_matrix, list_of_nodes, list_of_triangles, number_of_electrodes, interface, problem_inputs);
    let bottom_block = concatenate(Axis(1), &[flux_matrix.view(), ones_block.view()]).expect("cannot concatenate n block and zero block");

    (u_block, bottom_block)
}

// create the matrix that represents the flux condition (the last rows of the matrix)
fn create_flux_matrix(kernal_matrix: C2, list_of_nodes: &HashMap<usize, Node>, list_of_triangles: &HashMap<usize, Triangle>, number_of_electrodes: usize, interface: &Interface, problem_inputs: &ProblemInputs) -> C2 {
    let number_of_nodes = list_of_nodes.len();

    // scale kernal matrix for other block
    let (kernal_coefficient, identity_coefficient, _green_coefficient, _is_on_electrode) = create_cem_coefficients_for_kernal_and_green(interface, &list_of_nodes, &list_of_triangles, problem_inputs, None);

    let mut scaled_kernal_matrix = kernal_matrix.clone();
    (0..number_of_nodes).into_iter().for_each(|i| {
        let row = scaled_kernal_matrix.slice(s![i,..]).to_owned();
        scaled_kernal_matrix.slice_mut(s![i,..]).assign(&(kernal_coefficient[i] * row));
        scaled_kernal_matrix[[i, i]] = identity_coefficient[i] + scaled_kernal_matrix[[i, i]];
    }); 

    let flux_matrix_m = Mutex::new(C2::zeros((number_of_electrodes, number_of_nodes)));

    // loop over electrodes, which is the rows in the flux matrix
    for electrode_iter in 0..number_of_electrodes {
        // pretending that the function in x is linear on x, so only care about values at the verticies        

        // let mut test_matrix = Mutex::new(A2::zeros((1, number_of_nodes)));
        // loop over all triangles that are on an electrode
        list_of_triangles.clone().into_par_iter().for_each(|(_triangle_iter_x, current_triangle_x)| {
            // if on the correct electrode, add the correct rows of the kernal to the matrix
            if (current_triangle_x.on_electrode()) as usize == electrode_iter + 1{
                let node_id_x = current_triangle_x.get_nodes();
                let jacobian = 2.0 * current_triangle_x.get_area();
                        
                let mut row_1 = scaled_kernal_matrix.slice(s![node_id_x[0] - 1,..]).to_owned();
                let mut row_2 = scaled_kernal_matrix.slice(s![node_id_x[1] - 1,..]).to_owned();
                let mut row_3 = scaled_kernal_matrix.slice(s![node_id_x[2] - 1,..]).to_owned();
    
                // use a 3 point quadrature
                row_1 = row_1 * jacobian / 6.0;
                row_2 = row_2 * jacobian / 6.0;
                row_3 = row_3 * jacobian / 6.0;
    
                let mut flux_matrix_temp = flux_matrix_m.lock().expect("flux matrix being used elsewhere");
                let mut new_row = flux_matrix_temp.slice(s![electrode_iter,..]).to_owned();
                new_row = new_row + row_1 + row_2 + row_3;
                flux_matrix_temp.slice_mut(s![electrode_iter, ..]).assign(&new_row);
                drop(flux_matrix_temp);
            }
        });
    }

    let flux_matrix = flux_matrix_m.into_inner().unwrap();
    flux_matrix
}

// old code for finding other uniqueness condition
// pub fn find_null_matrix(number_of_nodes: usize, number_of_outer_triangles: usize, number_of_outer_nodes: usize, list_of_nodes: &HashMap<usize, Node>, list_of_triangles: &HashMap<usize, Triangle>) -> C2 {
//     let null_vector = C1::zeros(number_of_nodes);
//     let null_vector_m = Mutex::new(null_vector);

//     (1..number_of_outer_triangles+1).into_par_iter().for_each(|triangle_iter| {
//         let current_triangle = list_of_triangles.get(&triangle_iter).expect("triangle ID not found");
//         let jacobian = 2. * current_triangle.get_area();
//         let node_coordinates = current_triangle.get_nodes(); 
        
//         let mut null_vector_temp = null_vector_m.lock().expect("null vector is currently being used somewhere else.");
//         for node in node_coordinates {
//             null_vector_temp[node - 1] += jacobian/6.;
//         }
//         drop(null_vector_temp)
//     });

//     let result = null_vector_m.into_inner().unwrap();
    
//     // now concatenate this (number of outer nodes) times and then append zeros after it 
//     let final_result_m = Mutex::new(C2::zeros((number_of_nodes, number_of_nodes)));
//     (0..number_of_outer_nodes).into_par_iter().for_each(|row_number| {
//         let node = list_of_nodes.get(&(row_number+ 1)).expect("unable to find node");
//         if node.on_electrode() == 0 {
//             let mut final_result_temp = final_result_m.lock().expect("final result is being used somewhere else");
//             final_result_temp.slice_mut(s![row_number,..]).assign(&result);
//             drop(final_result_temp)
//         }
//     });
//     let final_result = final_result_m.into_inner().unwrap();

//     final_result
// }