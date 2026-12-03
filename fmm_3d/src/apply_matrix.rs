use std::collections::HashMap;

use ndarray::{concatenate, s, Axis};
use problem_inputs::problem_inputs::ProblemInputs;
use structures::{node::Node, triangle::Triangle, C1, C2};

use crate::tree_structures::Tree;

pub fn apply_matrix_neumann(tree: Tree, kernal_coefficient: &C1, identity_coefficient: &C1, gamma: &C1, 
    list_of_nodes: &HashMap<usize, Node>, list_of_triangles: &HashMap<usize, Triangle>) -> (Tree, C1) {
    let p = problem_inputs::constants::TERMS_IN_MULTIPOLE_EXPANSION;

    let (tree, kernal, _green) = compute_kernal_and_green(tree, list_of_nodes, list_of_triangles, &gamma, p);
    let new_gamma = identity_coefficient.clone() * gamma + kernal_coefficient * &kernal;
    
    (tree, new_gamma)
}

// apply the matrix that represents the CEM model
pub fn apply_full_matrix(tree: Tree, nodes_on_outer_boundary: &Vec<usize>, kernal_coefficient: &C1, identity_coefficient: &C1, green_coefficient: &C1, is_on_electrode: &C2, x: &C1, 
    list_of_nodes: &HashMap<usize, Node>, list_of_triangles: &HashMap<usize, Triangle>, problem_inputs: &ProblemInputs) -> (Tree, C1) {
    let p = problem_inputs::constants::TERMS_IN_MULTIPOLE_EXPANSION;
    let number_of_electrodes = problem_inputs.get_number_of_electrodes();
    let contact_impedances = problem_inputs.get_contact_impedances();

    let number_of_nodes = list_of_nodes.len();
    let gamma = x.slice(s![0..number_of_nodes]).to_owned();
    // Take in gamma and compute kernal and green (which are outputted as two vectors)
    let (tree, kernal, green) = compute_kernal_and_green(tree, list_of_nodes, list_of_triangles, &gamma, p);
    // the multipole data in tree is already cleared inside compute_kernal_and_green

    // deal with voltages U_1, ..., U_k
    let voltage = x.slice(s![number_of_nodes..]).to_owned();

    let mut u_block = C1::zeros(number_of_nodes);
    let mut scaled_identity_coefficient = identity_coefficient.clone();
    let mut scaled_kernal_coefficient = kernal_coefficient.clone();
    // only need to look at the outer boundary
    // u_block has -1 when the node is on that particular electrode and 0 if it is not on that particular electrode, so it is just equal to -U_k
    for node_id in nodes_on_outer_boundary {      // this is nodes of the parent interface that has the boundary
        // - U_k
        let node = list_of_nodes.get(&node_id).expect("unable to find node");
        if node.on_electrode() != 0 {
            let which_electrode = (node.on_electrode() - 1) as usize;
            u_block[node_id - 1] = - voltage[which_electrode];     // - U_k for the correct k 
            scaled_identity_coefficient[node_id - 1] = scaled_identity_coefficient[node_id - 1] * contact_impedances[which_electrode];
            scaled_kernal_coefficient[node_id - 1] = scaled_kernal_coefficient[node_id - 1] * contact_impedances[which_electrode];
        }
    }

    // let new_x =  identity_coefficient * &gamma + kernal_coefficient * &kernal;
    let new_gamma = scaled_identity_coefficient.clone() * &gamma + scaled_kernal_coefficient * &kernal + green_coefficient * green + u_block;

    // last rows
    // voltage = int_e_k [-1/2 sigma0 gamma(x) + sigma0 int K(x, y) gamma(y) dy] dx + sum U_j
    let c = problem_inputs::constants::PENALTY_CONSTANT;
    let sum_value = voltage.sum();
    let new_current = is_on_electrode.dot(&(identity_coefficient * gamma + kernal_coefficient * kernal)) + C1::from_elem(number_of_electrodes, sum_value * c);

    // let new_x = stack(Axis(0), &[new_gamma.view(), new_voltage.view()]).unwrap();
    let new_x = concatenate(Axis(0), &[new_gamma.view(), new_current.view()]).unwrap();
    // std::process::exit(0x0100);

    (tree, new_x)
}

pub fn apply_matrix_and_adjoint(tree: Tree, nodes_on_outer_boundary: &Vec<usize>, kernal_coefficient: &C1, identity_coefficient: &C1, green_coefficient: &C1, x: &C1, 
    list_of_nodes: &HashMap<usize, Node>, list_of_triangles: &HashMap<usize, Triangle>, problem_inputs: &ProblemInputs, voltage_block: &C2, flux_block: &C2) -> (Tree, C1, C1) {
    
    let folder_name = "useful_data/adjoint_test/".to_string();

    let p = problem_inputs::constants::TERMS_IN_MULTIPOLE_EXPANSION;
    let number_of_electrodes = problem_inputs.get_number_of_electrodes();
    let contact_impedances = problem_inputs.get_contact_impedances();

    let number_of_nodes = list_of_nodes.len();
    
    // x = [gamma; voltages]
    let gamma = x.slice(s![0..number_of_nodes]).to_owned();
    let voltages = x.slice(s![number_of_nodes..]).to_owned();
    
    let (tree, kernal, green) = compute_kernal_and_green(tree, list_of_nodes, list_of_triangles, &gamma, p);

    // record data
    // write_result_into_file_4(&kernal, &(folder_name.to_string() + "kernal.txt"));
    // write_result_into_file_4(&green, &(folder_name.to_string() + "green.txt"));
    // write_result_into_file_4(&identity_coefficient, &(folder_name.to_string() + "identity_coefficient.txt"));
    // write_result_into_file_4(&kernal_coefficient, &(folder_name.to_string() + "kernal_coefficient.txt"));
    // write_result_into_file_4(&green_coefficient, &(folder_name.to_string() + "green_coefficient.txt"));
    // write_result_into_file_3(&flux_block, &(folder_name.to_string() + "flux_block.txt"));
    // write_result_into_file_3(&voltage_block, &(folder_name.to_string() + "voltage_block.txt"));
    // write_result_into_file_3(&is_on_electrode, &(folder_name.to_string() + "is_on_electrode.txt"));
    
    // deal with voltages U_1, ..., U_k
    let mut u_block = C1::zeros(number_of_nodes);
    let mut scaled_identity_coefficient = identity_coefficient.clone();
    let mut scaled_kernal_coefficient = kernal_coefficient.clone();
    // only need to look at the outer boundary
    // u_block has -1 when the node is on that particular electrode and 0 if it is not on that particular electrode, so it is just equal to -U_k
    for node_id in nodes_on_outer_boundary {      // this is nodes of the parent interface that has the boundary
        // - U_k
        let node = list_of_nodes.get(&node_id).expect("unable to find node");
        if node.on_electrode() != 0 {
            let which_electrode = (node.on_electrode() - 1) as usize;
            u_block[node_id - 1] = - voltages[which_electrode];     // - U_k for the correct k 
            scaled_identity_coefficient[node_id - 1] = scaled_identity_coefficient[node_id - 1] * contact_impedances[which_electrode];
            scaled_kernal_coefficient[node_id - 1] = scaled_kernal_coefficient[node_id - 1] * contact_impedances[which_electrode];
        }
    }

    write_result_into_file_4(&scaled_identity_coefficient, &(folder_name.to_string() + "scaled_identity_coefficient.txt"));
    write_result_into_file_4(&scaled_kernal_coefficient, &(folder_name.to_string() + "scaled_kernal_coefficient.txt"));

    // let new_x =  identity_coefficient * &gamma + kernal_coefficient * &kernal;
    let new_gamma = scaled_identity_coefficient.clone() * &gamma + &scaled_kernal_coefficient * &kernal + green_coefficient * green + u_block;

    // last rows T
    // voltage = int_e_k [-1/2 sigma0 gamma(x) + sigma0 int K(x, y) gamma(y) dy] dx + sum U_j
    let c = problem_inputs::constants::PENALTY_CONSTANT;
    let sum_value = voltages.sum();
    // let new_voltage = is_on_electrode.dot(&(identity_coefficient * &gamma + kernal_coefficient * kernal)) + C1::from_elem(number_of_electrodes, sum_value * c);
    let new_voltage = flux_block.dot(&gamma) + C1::from_elem(number_of_electrodes, sum_value * c);
        
    let new_x = concatenate(Axis(0), &[new_gamma.view(), new_voltage.view()]).unwrap();

    // now apply adjoint ------------------

    // upper rows
    // there are four blocks: A_1 = D_1 + D_kA_k + D_gA_g, A_v, A_e, 1_L
    // A_1^* = D_1^* + A_k^* D_k^* + A_g^* D_g^*, D_1 is the scaled identity coefficients and D_k, D_g are the kernal/green coefficients 
    let complex_conjugate_of_scaled_kernal_coefficient = get_conjugate_vector(&scaled_kernal_coefficient);
    let complex_conjugate_of_identity_coefficients = get_conjugate_vector(&scaled_identity_coefficient);

    let gamma_kernal = complex_conjugate_of_scaled_kernal_coefficient * &gamma;
    let gamma_green = green_coefficient * &gamma;   // D_g^* = D_g as it is just a diagonal matrix of 1s and 0s.

    write_result_into_file_4(&gamma_kernal, &(folder_name.to_string() + "kernal_gamma.txt"));
    write_result_into_file_4(&gamma_green, &(folder_name.to_string() + "green_gamma.txt"));

    let (tree, adjoint_kernal, adjoint_green, test_vec) = compute_kernal_and_green_with_adjoint(tree, list_of_nodes, list_of_triangles, &gamma_green, &gamma_kernal, p);
    // needs to run FMM with new x = D_k^* gamma as the vector has changed and matrix products do not commute. 

    write_result_into_file_4(&green_coefficient, &(folder_name.to_string() + "green_coefficient.txt"));
    write_result_into_file_4(&adjoint_kernal, &(folder_name.to_string() + "adjoint_kernal.txt"));
    write_result_into_file_4(&adjoint_green, &(folder_name.to_string() + "adjoint_green.txt"));
    write_result_into_file_3(&test_vec, &(folder_name.to_string() + "test_vec.txt"));

    let adjoint_of_flux_block = get_conjugate_matrix(&flux_block.t().to_owned());   // A_e^*
    let adjoint_flux_contribution = adjoint_of_flux_block.dot(&voltages);

    // compute A_1^* gamma + A_e^* voltages
    let upper_rows = complex_conjugate_of_identity_coefficients * &gamma + adjoint_kernal + adjoint_green + adjoint_flux_contribution;

    // last rows in adjoint
    let u_block_adjoint = voltage_block.t().to_owned(); // voltage block A_v is real, so no need to take complex conjugate
    let bottom_rows = u_block_adjoint.dot(&gamma) + C1::from_elem(number_of_electrodes, sum_value * c); // A_c block is self adjoint
    
    let new_adjoint_x = concatenate(Axis(0), &[upper_rows.view(), bottom_rows.view()]).unwrap();

    (tree, new_x, new_adjoint_x)
}


pub fn apply_adjoint(tree: Tree, nodes_on_outer_boundary: &Vec<usize>, kernal_coefficient: &C1, identity_coefficient: &C1, green_coefficient: &C1, x: &C1, 
    list_of_nodes: &HashMap<usize, Node>, list_of_triangles: &HashMap<usize, Triangle>, problem_inputs: &ProblemInputs, voltage_block: &C2, flux_block: &C2) -> (Tree, C1) {
    
    let p = problem_inputs::constants::TERMS_IN_MULTIPOLE_EXPANSION;
    let number_of_electrodes = problem_inputs.get_number_of_electrodes();
    let contact_impedances = problem_inputs.get_contact_impedances();

    let number_of_nodes = list_of_nodes.len();
    let gamma = x.slice(s![0..number_of_nodes]).to_owned();

    // deal with voltages U_1, ..., U_k
    let voltages = x.slice(s![number_of_nodes..]).to_owned();

    let mut scaled_identity_coefficient = identity_coefficient.clone();
    let mut scaled_kernal_coefficient = kernal_coefficient.clone();
    // only need to look at the outer boundary
    for node_id in nodes_on_outer_boundary {      // this is nodes of the parent interface that has the boundary
        let node = list_of_nodes.get(&node_id).expect("unable to find node");
        if node.on_electrode() != 0 {
            let which_electrode = (node.on_electrode() - 1) as usize;
            scaled_identity_coefficient[node_id - 1] = scaled_identity_coefficient[node_id - 1] * contact_impedances[which_electrode];
            scaled_kernal_coefficient[node_id - 1] = scaled_kernal_coefficient[node_id - 1] * contact_impedances[which_electrode];
        }
    }

    let c = problem_inputs::constants::PENALTY_CONSTANT;
    let sum_value = voltages.sum();

    // now apply adjoint ------------------

    // upper rows
    // there are four blocks: A_1 = D_1 + D_kA_k + D_gA_g, A_v, A_e, 1_L
    // A_1^* = D_1^* + A_k^* D_k^* + A_g^* D_g^*, D_1 is the scaled identity coefficients and D_k, D_g are the kernal/green coefficients 
    let complex_conjugate_of_scaled_kernal_coefficient = get_conjugate_vector(&scaled_kernal_coefficient);  // D_k^*
    let complex_conjugate_of_identity_coefficients = get_conjugate_vector(&scaled_identity_coefficient);    // D_1^*

    let gamma_kernal = complex_conjugate_of_scaled_kernal_coefficient * &gamma;
    let gamma_green = green_coefficient * &gamma;

    let (tree, adjoint_kernal, adjoint_green, _) = compute_kernal_and_green_with_adjoint(tree, list_of_nodes, list_of_triangles, &gamma_green, &gamma_kernal, p);
    // needs to run FMM with new x = D_k^* gamma as the vector has changed and matrix products do not commute. 

    let adjoint_of_flux_block = get_conjugate_matrix(&flux_block.t().to_owned());
    let adjoint_flux_contribution = adjoint_of_flux_block.dot(&voltages);

    let upper_rows = complex_conjugate_of_identity_coefficients * &gamma + adjoint_kernal + adjoint_green + adjoint_flux_contribution;

    // last rows in adjoint
    let u_block_adjoint = voltage_block.t().to_owned();
    let bottom_rows = u_block_adjoint.dot(&gamma) + C1::from_elem(number_of_electrodes, sum_value * c);
    
    let new_adjoint_x = concatenate(Axis(0), &[upper_rows.view(), bottom_rows.view()]).unwrap();

    (tree, new_adjoint_x)
}

// upward and downward pass to compute the vectors for kernal and green
// versions for downward pass: 
// downward_pass: uses multipole translations, requires upward pass, O(N log(N))
// downward_pass_local_expansions: uses local expansions, requires upward pass, O(N)
// downward_pass_v3: only downward pass with multipoles, O(N log(N))
fn compute_kernal_and_green(mut tree: Tree, list_of_nodes: &HashMap<usize, Node>, list_of_triangles: &HashMap<usize, Triangle>, gamma: &C1, p: usize) -> (Tree, C1, C1) {
    // let time = std::time::Instant::now();
    tree.upward_pass(list_of_nodes, list_of_triangles, &gamma, p);

    // let time = std::time::Instant::now();
    let (kernal, green) = tree.downward_pass(list_of_nodes, list_of_triangles, gamma, p);

    tree.clear_data();

    (tree, kernal, green)
}

fn compute_kernal_and_green_with_adjoint(mut tree: Tree, list_of_nodes: &HashMap<usize, Node>, list_of_triangles: &HashMap<usize, Triangle>, 
    gamma_green: &C1, gamma_kernal: &C1, p: usize) -> (Tree, C1, C1, C2) {
    // let time = Instant::now();
    tree.upward_pass_with_adjoint(list_of_nodes, list_of_triangles, &gamma_green, gamma_kernal, p);
    let (adjoint_kernal, adjoint_green) = tree.downward_pass_adjoint(list_of_nodes, list_of_triangles, gamma_green, gamma_kernal, p);
    tree.clear_data();

    let test_vec = C2::zeros((1, 1));
    (tree, adjoint_kernal, adjoint_green, test_vec)
}

fn get_conjugate_vector(v: &C1) -> C1 {
    v.mapv(|c| c.conj())
}

pub fn get_conjugate_matrix(a: &C2) -> C2 {
    a.mapv(|c| c.conj())
}

pub fn write_result_into_file_4(vector: &C1, result_file_path: &str) {
    let mut file = std::fs::File::create(result_file_path).expect("unable to create file");
    let mut result_string = "".to_string();
    
    let a = vector.dim();
    for i in 0..a {
        let data;
            if vector[i].im != 0.0 {
                data = vector[i].to_string();
            } else {
                data = vector[i].re.to_string();
            }
        result_string.push_str(&data);
        result_string.push_str("\n");
    }
    std::io::Write::write_all(&mut file, result_string.as_bytes()).expect("Unable to write result");
}

pub fn write_result_into_file_3(matrix: &C2, result_file_path: &str) {
    let mut file = std::fs::File::create(result_file_path).expect("unable to create file");
    let mut result_string = "".to_string();
    
    let a = matrix.shape();
    for i in 0..a[0] {
        for j in 0..a[1] {
            let data;
            if matrix[[i, j]].im != 0.0 {
                data = matrix[[i, j]].to_string();
            } else {
                data = matrix[[i, j]].re.to_string();
            }
            result_string.push_str(&data);
            result_string.push_str("\t");
        }
        result_string.push_str("\n");
    }
    std::io::Write::write_all(&mut file, result_string.as_bytes()).expect("Unable to write result");
}