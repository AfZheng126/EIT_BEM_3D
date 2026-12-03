use std::{collections::HashMap, sync::Mutex};

use analytic_integrals::{analytic_method_evaluate_near_singular_integral, geometric_method_evaluate_singular_integral};
use linear_system_solver::qr_factorization::qr_factorization_complex;
use ndarray::{s, Axis};
use num_complex::Complex64;
use problem_inputs::problem_inputs::ProblemInputs;
use rayon::iter::{IntoParallelIterator, ParallelIterator};
use structures::{interface::Interface, node::Node, triangle::Triangle, A1, A2, C1, C2};

use crate::create_collocation_matrix::{change_node_info_for_geometric_method, change_node_info_to_matrix};


// get information needed for preconditioner
pub fn create_block_preconditioner(interface: &Interface, identity_coefficients: &C1, list_of_nodes: &HashMap<usize, Node>, list_of_triangles: &HashMap<usize, Triangle>, 
    problem_inputs: &ProblemInputs) -> (C1, C2, C2, C2, C2) {
    let contact_impedances = problem_inputs.get_contact_impedances();
    let number_of_nodes = list_of_nodes.len();
    let number_of_electrodes = problem_inputs.get_number_of_electrodes();
    
    // Get D1 and Av
    let mut scaled_identity_coefficient = identity_coefficients.clone();
    let mut voltage_block = C2::zeros((number_of_nodes, number_of_electrodes));
    let mut electrode_nodes = HashMap::new();   // a HashMap of all the nodes on electrodes and its row in the mini-kernal matrix
    let mut row_in_mini_kernal_matrix = 0;
    // only need to look at the outer boundary
    for node_id in interface.get_nodes() {      // this is nodes of the parent interface that has the boundary
        let node = list_of_nodes.get(&node_id).expect("unable to find node");
        if node.on_electrode() != 0 {
            electrode_nodes.insert(node_id, row_in_mini_kernal_matrix);
            row_in_mini_kernal_matrix += 1;
    
            let which_electrode = (node.on_electrode() - 1) as usize;
            voltage_block[[node_id - 1, which_electrode]] = -Complex64::new(1.0, 0.0);     // - U_k for the correct k
            scaled_identity_coefficient[node_id - 1] = identity_coefficients[node_id - 1] * contact_impedances[which_electrode];
            if scaled_identity_coefficient[node_id - 1] == Complex64::new(0.0, 0.0) {    // in case contact impedance or diagonal term is zero.
                if contact_impedances[which_electrode] == Complex64::new(0.0, 0.0) {
                    scaled_identity_coefficient[node_id - 1] = identity_coefficients[node_id - 1];
                } else {
                    scaled_identity_coefficient[node_id - 1] = Complex64::new(1.0, 0.0);
                }
            }
        }
    }

    // get Ae by building kernal matrix only for electrode nodes
    let flux_block = compute_flux_block(interface, &electrode_nodes, list_of_nodes, list_of_triangles, &problem_inputs);

    // compute Me
    let mut m_e_block = C2::zeros((number_of_electrodes, number_of_electrodes));

    let c = problem_inputs::constants::PENALTY_CONSTANT;

    for i in 0..number_of_electrodes {
        for j in 0..number_of_electrodes {
            // element wise division
            let division = flux_block.slice(s![i,..]).to_owned() / scaled_identity_coefficient.clone();
            let verticle_block = voltage_block.slice(s![..,j]).to_owned();
            m_e_block[[i, j]] = c - division.dot(&verticle_block);
        }
    }

    // QR decomposition of Me block
    let (q, r) = qr_factorization_complex(m_e_block);

    // return
    (scaled_identity_coefficient, flux_block, voltage_block, q, r)
}

pub fn apply_preconditioner_inverse(diagonal: &A1, flux_block: &A2, voltage_block: &A2, q: &A2, r: &A2, mut x: A1) -> A1 {
    let number_of_nodes = diagonal.shape()[0];
    let number_of_electrodes = q.shape()[0];

    // first step: zero out flux block
    for i in 0..number_of_nodes {
        for j in 0..number_of_electrodes {
            x[number_of_nodes + j] -= (flux_block[[j, i]] / diagonal[i]) * x[i];
        }
    }

    // second step: Multiply lower right block by Q to make it upper triangular
    let (_, mut x_slice) = x.view_mut().split_at(Axis(0), number_of_nodes);
    let new_x_slice = q.dot(&x_slice);
    x_slice.assign(&new_x_slice);

    // third step: Make upper triangular matrix into a diagonal matrix
    (0..number_of_electrodes).rev().for_each(|i| {
        for j in 0..number_of_nodes {
            x[j] -= (voltage_block[[j, i]] / r[[i, i]]) * x[number_of_nodes + i]; 
        }
        for j in number_of_nodes..(number_of_nodes + i) {
            x[j] -= (r[[j-number_of_nodes, i]] / r[[i, i]]) * x[number_of_nodes + i];
        }
    });

    // fourth step: Make diagonal the identity by scaling
    for i in 0..number_of_nodes {
        x[i] = x[i] / diagonal[i];
    }
    for i in 0..number_of_electrodes {
        x[number_of_nodes + i] = x[number_of_nodes + i] / r[[i, i]];
    }

    x
}


fn get_mini_kernal_collocation_matrix(interface: &Interface, electrode_nodes: &HashMap<usize, usize>, 
    list_of_nodes: &HashMap<usize, Node>, list_of_triangles: &HashMap<usize, Triangle>) -> C2 {

    let sigma0 = interface.get_electrical_conductivity();

    // algorithm parameters
    let number_of_nodes = list_of_nodes.len();
    let number_of_triangles = interface.get_number_of_total_triangles();
    let number_of_electrode_nodes = electrode_nodes.len();

    let mini_kernal_collocation_matrix_m = Mutex::new(C2::zeros((number_of_electrode_nodes, number_of_nodes)));

    electrode_nodes.clone().into_par_iter().for_each(|(node_id, row_number)| {
        let current_node = list_of_nodes.get(&node_id).expect("unable to find node");

        // loop over all triangles
        for triangle_id in 1..number_of_triangles + 1 {
            let current_triangle = list_of_triangles.get(&triangle_id).expect("unable to find triangle");
        
            let (x, normal, triangle) = change_node_info_to_matrix(&current_node, current_triangle, list_of_nodes);
            let kernal_gamma_weights;
            let second_fundamental_form;
            // three regions
            if current_triangle.contains_node(node_id) {                                    // singular region
        
                // evaluate kernal via geometric method
                let (normal_x, triangle, triangle_permutation_vector) = change_node_info_for_geometric_method(&current_node, current_triangle, list_of_nodes);
                second_fundamental_form = current_node.get_second_fundamental_form();
                kernal_gamma_weights = geometric_method_evaluate_singular_integral(&triangle, &normal_x, triangle_permutation_vector, &second_fundamental_form);
            } else if current_node.close_to(current_triangle) {                             // near singular region
                second_fundamental_form = A2::zeros((3, 3));
                kernal_gamma_weights = analytic_method_evaluate_near_singular_integral(&x, &normal, &triangle, 0, false, &second_fundamental_form);
            } else {                                                                                // far away
                // evaluate kernal using 3 point quadrature
                // kernal_gamma_weights = jacobian * calculate_kernal_integral_with_quadrature(current_triangle, list_of_nodes, &current_node, 3);

                // evaluate kernal using analytic formula
                second_fundamental_form = A2::eye(3);                
                kernal_gamma_weights = analytic_method_evaluate_near_singular_integral(&x, &normal, &triangle, 0, false, &second_fundamental_form);
            }

            // update collocation matrix
            let triangle_nodes = current_triangle.get_nodes();
            for j in 0..3 {
                let triangle_node_id = triangle_nodes[j];
                let mut kernal_collocation_matrix_temp = mini_kernal_collocation_matrix_m.lock().expect("collocation matrix currently being used somewhere else."); 
                kernal_collocation_matrix_temp[[row_number, triangle_node_id - 1]] += kernal_gamma_weights[[0, j]];
                drop(kernal_collocation_matrix_temp);
            }
        }
    });

    let mut mini_kernal_collocation_matrix = mini_kernal_collocation_matrix_m.into_inner().unwrap();

    // scale each row by sigma0 and add -1/2 sigma0 on the diagonal (which is no longer the diagonal as the matrix is rectangular)
    electrode_nodes.into_iter().for_each(|(node_id, row_number)| {
        let row = mini_kernal_collocation_matrix.slice(s![*row_number,..]).to_owned();
        mini_kernal_collocation_matrix.slice_mut(s![*row_number,..]).assign(&(sigma0 * row));
        mini_kernal_collocation_matrix[[*row_number, *node_id - 1]] = -(sigma0 / 2.0)  + mini_kernal_collocation_matrix[[*row_number, *node_id - 1]];
    }); 
    
    mini_kernal_collocation_matrix
}

// condition on electrodes
pub fn compute_flux_block(interface: &Interface, electrode_nodes: &HashMap<usize, usize>,
    list_of_nodes: &HashMap<usize, Node>, list_of_triangles: &HashMap<usize, Triangle>, problem_inputs: &ProblemInputs) -> C2 {

    let mini_kernal_collocation_matrix = get_mini_kernal_collocation_matrix(interface, &electrode_nodes, list_of_nodes, list_of_triangles); 

    let number_of_electrodes = problem_inputs.get_number_of_electrodes();
    let number_of_nodes = list_of_nodes.len();
    
    let flux_matrix_m = Mutex::new(C2::zeros((number_of_electrodes, number_of_nodes)));
    // loop over electrodes, which is the rows in the flux matrix
    for electrode_iter in 0..number_of_electrodes {
        // pretending that the function in x is linear on x, so only care about values at the verticies        

        // loop over all triangles that are on an electrode
        list_of_triangles.clone().into_par_iter().for_each(|(_triangle_iter_x, current_triangle_x)| {
            // if on the correct electrode, add the correct row of the kernal to the matrix
            if (current_triangle_x.on_electrode()) as usize == electrode_iter + 1{
                let node_id_x = current_triangle_x.get_nodes();
                let jacobian = 2.0 * current_triangle_x.get_area();
                        
                let row0 = electrode_nodes.get(&node_id_x[0]).expect("node is not an electrode node").to_owned();
                let row1 = electrode_nodes.get(&node_id_x[1]).expect("node is not an electrode node").to_owned();
                let row2 = electrode_nodes.get(&node_id_x[2]).expect("node is not an electrode node").to_owned();
                
                let mut row_1 = mini_kernal_collocation_matrix.slice(s![row0,..]).to_owned();
                let mut row_2 = mini_kernal_collocation_matrix.slice(s![row1,..]).to_owned();
                let mut row_3 = mini_kernal_collocation_matrix.slice(s![row2,..]).to_owned();
    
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