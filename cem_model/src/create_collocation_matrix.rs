use std::{collections::HashMap, sync::Mutex};

use ndarray::s;
use num_complex::Complex64;
use problem_inputs::problem_inputs::ProblemInputs;
use rayon::iter::{IntoParallelIterator, ParallelIterator};
use structures::{interface::Interface, node::Node, triangle::Triangle, A1, A2, C1, C2};
use analytic_integrals::{analytic_method_evaluate_near_singular_integral, geometric_method_evaluate_singular_integral};


// function to create collocation for cem model
// returns the full collocation matrix, and the individual K_M and G_M matrices
pub fn create_cem_collocation_matrix(interface: &Interface, list_of_nodes: &HashMap<usize, Node>, list_of_triangles: &HashMap<usize, Triangle>, problem_inputs: &ProblemInputs) -> (C2, C2, C2) {
    // create collocation by looping over nodes and then looping over triangles
    // depending on if the node is on the electrode or not, the equation is different
    // we pretend that being on the boundary of the electrode is the same as being in the interior for small enough triangles

    // algorithm parameters
    let number_of_nodes = list_of_nodes.len();
    let number_of_triangles = interface.get_number_of_total_triangles();

    // initialize collocation matrix
    let kernal_collocation_matrix_m = Mutex::new(C2::zeros((number_of_nodes, number_of_nodes)));
    let green_collocation_matrix_m = Mutex::new(C2::zeros((number_of_nodes, number_of_nodes)));

    // loop over nodes
    (1..list_of_nodes.len()+1).into_par_iter().for_each(|node_id| {
        let current_node = list_of_nodes.get(&node_id).expect("unable to find node");
        // testing
        // let mut boundary_type;

        // loop over triangles
        for triangle_id in 1..number_of_triangles + 1 {
            let current_triangle = list_of_triangles.get(&triangle_id).expect("unable to find triangle");
            let (kernal_gamma_weights, final_green_gamma_weights) = compute_node_triangle_interaction(current_node, current_triangle, list_of_nodes);

            // update collocation matrix
            for j in 0..3 {
                let node_location = current_triangle.get_nodes()[j];

                let mut kernal_collocation_matrix_temp = kernal_collocation_matrix_m.lock().expect("collocation matrix currently being used somewhere else."); 
                kernal_collocation_matrix_temp[[node_id - 1, node_location - 1]] += kernal_gamma_weights[[0, j]];
                drop(kernal_collocation_matrix_temp);

                let mut green_collocation_matrix_temp = green_collocation_matrix_m.lock().expect("green collocation matrix is currently being used somewhere else.");
                green_collocation_matrix_temp[[node_id - 1, node_location - 1]] += final_green_gamma_weights[[0, j]];
                drop(green_collocation_matrix_temp);
            }
        }
    });

    let kernal_matrix_result = kernal_collocation_matrix_m.into_inner().unwrap();
    let green_matrix_result = green_collocation_matrix_m.into_inner().unwrap();

    // let k_clone = kernal_matrix_result.clone();
    // let g_clone = green_matrix_result.clone();

    // create coefficients
    let contact_impedances = problem_inputs.get_contact_impedances();
    let (kernal_coefficient, identity_coefficient, green_coefficient, _is_on_electrode) = create_cem_coefficients_for_kernal_and_green(&interface, &list_of_nodes, &list_of_triangles, &problem_inputs, None);
    // println!("coefficients done");

    let mut scaled_identity_coefficient = identity_coefficient.clone();
    let mut scaled_kernal_coefficient = kernal_coefficient.clone();
    let number_of_nodes_on_outer_boundary = interface.get_number_of_nodes();
    
    // only need to look at the outer boundary as that is where the electrode boundaries are
    for row_iter in 0..number_of_nodes_on_outer_boundary {
        let node = list_of_nodes.get(&(row_iter + 1)).expect("unable to find node");
        if node.on_electrode() != 0 {
            let which_electrode = (node.on_electrode() - 1) as usize;
            scaled_identity_coefficient[row_iter] = scaled_identity_coefficient[row_iter] * contact_impedances[which_electrode];
            scaled_kernal_coefficient[row_iter] = scaled_kernal_coefficient[row_iter] * contact_impedances[which_electrode];
        }
    }
    
    let final_collocation_matrix_m = Mutex::new(C2::zeros((number_of_nodes, number_of_nodes)));

    // multiply the diagonal scaling coefficients
    (0..number_of_nodes).into_par_iter().for_each(|i| {
        let mut final_collocation_matrix_temp = final_collocation_matrix_m.lock().expect("collocation matrix currently being used somewhere else."); 
        let kernal = kernal_matrix_result.slice(s![i,..]).to_owned();
        let green = green_matrix_result.slice(s![i,..]).to_owned();
        final_collocation_matrix_temp.slice_mut(s![i,..]).assign(&(scaled_kernal_coefficient[i] * kernal + green_coefficient[i] * green));
        final_collocation_matrix_temp[[i, i]] = scaled_identity_coefficient[i] + final_collocation_matrix_temp[[i, i]];
        drop(final_collocation_matrix_temp);
    }); 

    let final_matrix_result = final_collocation_matrix_m.into_inner().unwrap();

    // (0..number_of_nodes).into_iter().for_each(|i| {
    //     let row = kernal_matrix_result.slice(s![i,..]).to_owned();
    //     kernal_matrix_result.slice_mut(s![i,..]).assign(&(kernal_coefficient[i] * row));
    //     kernal_matrix_result[[i, i]] = identity_coefficient[i] + kernal_matrix_result[[i, i]];

    //     let row = green_matrix_result.slice(s![i,..]).to_owned();
    //     green_matrix_result.slice_mut(s![i,..]).assign(&(green_coefficient[i] * row));
    // }); 
    // println!("collocation matrix done");

    (final_matrix_result, kernal_matrix_result, green_matrix_result)
}

// function to create collocation for cem model
// returns the full collocation matrix, and the individual K_M and G_M matrices
pub fn create_interactions_matrix_for_outer_interface_interaction_with_itself(interface: &Interface, list_of_nodes: &HashMap<usize, Node>, list_of_triangles: &HashMap<usize, Triangle>) -> (C2, C2) {
    // create collocation by looping over nodes and then looping over triangles
    // depending on if the node is on the electrode or not, the equation is different
    // we pretend that being on the boundary of the electrode is the same as being in the interior for small enough triangles

    // keep track of nodes and triangles on the outer boundary
    let outer_boundary_nodes = interface.get_nodes();
    let outer_boundary_triangles = interface.get_triangles();

    // algorithm parameters, these are ordered the correct way based on how we built the mesh and lists
    let number_of_nodes = outer_boundary_nodes.len();
    let number_of_triangles = outer_boundary_triangles.len();

    // initialize collocation matrix
    let kernal_collocation_matrix_m = Mutex::new(C2::zeros((number_of_nodes, number_of_nodes)));
    let green_collocation_matrix_m = Mutex::new(C2::zeros((number_of_nodes, number_of_nodes)));

    // loop over nodes
    (1..number_of_nodes+1).into_par_iter().for_each(|node_id| {
        let current_node = list_of_nodes.get(&node_id).expect("unable to find node");
        // loop over triangles
        for triangle_id in 1..number_of_triangles + 1 {
            let current_triangle = list_of_triangles.get(&triangle_id).expect("unable to find triangle");

            let (kernal_gamma_weights, final_green_gamma_weights) = compute_node_triangle_interaction(current_node, current_triangle, list_of_nodes);

            // update collocation matrix
            for j in 0..3 {
                let node_location = current_triangle.get_nodes()[j];

                let mut kernal_collocation_matrix_temp = kernal_collocation_matrix_m.lock().expect("collocation matrix currently being used somewhere else."); 
                kernal_collocation_matrix_temp[[node_id - 1, node_location - 1]] += kernal_gamma_weights[[0, j]];
                drop(kernal_collocation_matrix_temp);

                let mut green_collocation_matrix_temp = green_collocation_matrix_m.lock().expect("green collocation matrix is currently being used somewhere else.");
                green_collocation_matrix_temp[[node_id - 1, node_location - 1]] += final_green_gamma_weights[[0, j]];
                drop(green_collocation_matrix_temp);
            }
        }
    });

    let kernal_matrix_result = kernal_collocation_matrix_m.into_inner().unwrap();
    let green_matrix_result = green_collocation_matrix_m.into_inner().unwrap();

    (kernal_matrix_result, green_matrix_result)
}

pub fn create_cem_matrix_with_precomputed_outer_boundary_interactions(interface: &Interface, list_of_nodes: &HashMap<usize, Node>, list_of_triangles: &HashMap<usize, Triangle>, problem_inputs: &ProblemInputs, outer_kernal: &C2, outer_green: &C2) -> (C2, C2, C2) {

    // algorithm parameters
    let number_of_nodes = list_of_nodes.len();
    let number_of_triangles = interface.get_number_of_total_triangles();

    // rescale outer kernal and outer green to the correct dimension
    let mut outer_kernal_matrix = C2::zeros((number_of_nodes, number_of_nodes));
    let mut outer_green_matrix = C2::zeros((number_of_nodes, number_of_nodes));
    
    let number_of_outer_nodes = interface.get_nodes().len();
    let number_of_outer_triangles = interface.get_triangles().len();
    outer_kernal_matrix.slice_mut(s![0..number_of_outer_nodes, 0..number_of_outer_nodes]).assign(outer_kernal);
    outer_green_matrix.slice_mut(s![0..number_of_outer_nodes, 0..number_of_outer_nodes]).assign(outer_green);

    // initialize collocation matrix
    let kernal_collocation_matrix_m = Mutex::new(C2::zeros((number_of_nodes, number_of_nodes)));
    let green_collocation_matrix_m = Mutex::new(C2::zeros((number_of_nodes, number_of_nodes)));

    // loop over outer nodes and inner triangles
    (1..number_of_outer_nodes+1).into_par_iter().for_each(|node_id| {
        let current_node = list_of_nodes.get(&node_id).expect("unable to find node");
        // loop over triangles
        (number_of_outer_triangles + 1..number_of_triangles + 1).into_iter().for_each(|triangle_id|{
            let current_triangle = list_of_triangles.get(&triangle_id).expect("unable to find triangle");
            let (kernal_gamma_weights, final_green_gamma_weights) = compute_node_triangle_interaction(current_node, current_triangle, list_of_nodes);
            // update collocation matrix
            for j in 0..3 {
                let node_location = current_triangle.get_nodes()[j];

                let mut kernal_collocation_matrix_temp = kernal_collocation_matrix_m.lock().expect("collocation matrix currently being used somewhere else."); 
                kernal_collocation_matrix_temp[[node_id - 1, node_location - 1]] += kernal_gamma_weights[[0, j]];
                drop(kernal_collocation_matrix_temp);

                let mut green_collocation_matrix_temp = green_collocation_matrix_m.lock().expect("green collocation matrix is currently being used somewhere else.");
                green_collocation_matrix_temp[[node_id - 1, node_location - 1]] += final_green_gamma_weights[[0, j]];
                drop(green_collocation_matrix_temp);
            }
        });
    });

    // loop over inner nodes and all triangles 
    (number_of_outer_nodes+1..number_of_nodes+1).into_par_iter().for_each(|node_id| {
        let current_node = list_of_nodes.get(&node_id).expect("unable to find node");
        // loop over triangles
        (1..number_of_triangles + 1).into_iter().for_each(|triangle_id| {
            let current_triangle = list_of_triangles.get(&triangle_id).expect("unable to find triangle");
            let (kernal_gamma_weights, final_green_gamma_weights) = compute_node_triangle_interaction(current_node, current_triangle, list_of_nodes);

            // check if there are very large values in kernal and green weights
            // let kernel_max = kernal_gamma_weights.iter().map(|x| x.abs()).fold(0.0_f64, f64::max);
            // let green_max  = final_green_gamma_weights.iter().map(|x| x.abs()).fold(0.0_f64, f64::max);
            // if kernel_max > 10.0 {
            //     eprintln!("WARNING: kernel max |value| = {:e}, (node = {:?}, triangle = {:?})", kernel_max, node_id, triangle_id);
            // }
            // if green_max > 10.0 {
            //     eprintln!("WARNING: green max |value| = {:e}, (node = {:?}, triangle = {:?})", green_max, node_id, triangle_id);
            // }

            // update collocation matrix
            for j in 0..3 {
                let node_location = current_triangle.get_nodes()[j];

                let mut kernal_collocation_matrix_temp = kernal_collocation_matrix_m.lock().expect("collocation matrix currently being used somewhere else."); 
                kernal_collocation_matrix_temp[[node_id - 1, node_location - 1]] += kernal_gamma_weights[[0, j]];
                drop(kernal_collocation_matrix_temp);

                let mut green_collocation_matrix_temp = green_collocation_matrix_m.lock().expect("green collocation matrix is currently being used somewhere else.");
                green_collocation_matrix_temp[[node_id - 1, node_location - 1]] += final_green_gamma_weights[[0, j]];
                drop(green_collocation_matrix_temp);
            }
        });
    });


    let inner_kernal_matrix_result = kernal_collocation_matrix_m.into_inner().unwrap();
    let inner_green_matrix_result = green_collocation_matrix_m.into_inner().unwrap();

    let kernal_matrix_result = outer_kernal_matrix + inner_kernal_matrix_result;
    let green_matrix_result = outer_green_matrix + inner_green_matrix_result;
    
    // create coefficients
    let contact_impedances = problem_inputs.get_contact_impedances();
    let (kernal_coefficient, identity_coefficient, green_coefficient, _is_on_electrode) = create_cem_coefficients_for_kernal_and_green(&interface, &list_of_nodes, &list_of_triangles, &problem_inputs, None);
    // println!("coefficients done");

    let mut scaled_identity_coefficient = identity_coefficient.clone();
    let mut scaled_kernal_coefficient = kernal_coefficient.clone();
    let number_of_nodes_on_outer_boundary = interface.get_number_of_nodes();
    
    // only need to look at the outer boundary
    // u_block has -1 when the node is on that particular electrode and 0 if it is not on that particular electrode, so it is just equal to -U_k
    for row_iter in 0..number_of_nodes_on_outer_boundary {
        // - U_k
        let node = list_of_nodes.get(&(row_iter + 1)).expect("unable to find node");
        if node.on_electrode() != 0 {
            let which_electrode = (node.on_electrode() - 1) as usize;
            scaled_identity_coefficient[row_iter] = scaled_identity_coefficient[row_iter] * contact_impedances[which_electrode];
            scaled_kernal_coefficient[row_iter] = scaled_kernal_coefficient[row_iter] * contact_impedances[which_electrode];
        }
    }
    
    let final_collocation_matrix_m = Mutex::new(C2::zeros((number_of_nodes, number_of_nodes)));

    // multiply the diagonal scaling coefficients
    (0..number_of_nodes).into_par_iter().for_each(|i| {
        let mut final_collocation_matrix_temp = final_collocation_matrix_m.lock().expect("collocation matrix currently being used somewhere else."); 
        let kernal = kernal_matrix_result.slice(s![i,..]).to_owned();
        let green = green_matrix_result.slice(s![i,..]).to_owned();
        final_collocation_matrix_temp.slice_mut(s![i,..]).assign(&(scaled_kernal_coefficient[i] * kernal + green_coefficient[i] * green));
        final_collocation_matrix_temp[[i, i]] = scaled_identity_coefficient[i] + final_collocation_matrix_temp[[i, i]];
        drop(final_collocation_matrix_temp);
    }); 

    let final_matrix_result = final_collocation_matrix_m.into_inner().unwrap();
    (final_matrix_result, kernal_matrix_result, green_matrix_result)
}

fn compute_node_triangle_interaction(node: &Node, triangle: &Triangle, list_of_nodes: &HashMap<usize, Node>) -> (A2, A2) {
    let node_id = node.get_id();
    let (x, normal, transformed_triangle) = change_node_info_to_matrix(&node, triangle, list_of_nodes);
    
    let kernal_gamma_weights;
    let mut final_green_gamma_weights = A2::zeros((1, 3));
    let second_fundamental_form;
    
    // three cases
    let boundary_type;
    if triangle.contains_node(node_id) {                                  // singular region
        boundary_type = "singular";

        // evaluate kernal via geometric method
        let (normal_x, triangle, triangle_permutation_vector) = change_node_info_for_geometric_method(&node, triangle, list_of_nodes);
        second_fundamental_form = node.get_second_fundamental_form();
        kernal_gamma_weights = geometric_method_evaluate_singular_integral(&triangle, &normal_x, triangle_permutation_vector, &second_fundamental_form);
    } else if node.close_to(triangle) {                                     // near singular region
        // evaluate kernal analytically
        boundary_type = "near singular";
        
        second_fundamental_form = A2::zeros((3, 3));
        kernal_gamma_weights = analytic_method_evaluate_near_singular_integral(&x, &normal, &transformed_triangle, 0, false, &second_fundamental_form);
    } else {                                                                                // far away
        // evaluate kernal using 3 point quadrature
        boundary_type = "far away";
        second_fundamental_form = A2::eye(3);
        
        // kernal_gamma_weights = jacobian * calculate_kernal_integral_with_quadrature(current_triangle, list_of_nodes, &current_node, 3);
        kernal_gamma_weights = analytic_method_evaluate_near_singular_integral(&x, &normal, &transformed_triangle, 0, false, &second_fundamental_form);
    }
    let kernel_max = kernal_gamma_weights.iter().map(|x| x.abs()).fold(0.0_f64, f64::max);
    if kernel_max > 10.0 {
        eprintln!("WARNING: kernel max |value| = {:e}, (node = {:?}, triangle = {:?}), boundary type = {:?}", kernel_max, node.get_id(), triangle.get_id(), boundary_type);
        eprintln!("second fundamental form = {:?}", second_fundamental_form);
    }

    // Check if we need to compute the integral of greens function due to the current node being on the eelectrode or electrode boundary
    let green_gamma_weights;
    // two regions now since integral of greens function is never strongly singular
    if node.on_electrode() != 0 {          // robin boundary condition
        if triangle.contains_node(node_id) | node.close_to(triangle) {
            // evaluate green analytically
            green_gamma_weights = analytic_method_evaluate_near_singular_integral(&x, &normal, &transformed_triangle, 1, false, &A2::eye(3));
        } else {
            // evaluate green integral with quadrature
            // green_gamma_weights = jacobian * calculate_green_integral_with_quadrature(current_triangle, list_of_nodes, &current_node, 3);
            green_gamma_weights = analytic_method_evaluate_near_singular_integral(&x, &normal, &transformed_triangle, 1, false, &A2::eye(3));
        }

        final_green_gamma_weights = green_gamma_weights.clone();
    } else {                                                                            // neuman boundary condition
        // green_gamma_weights = A2::zeros((1, 3));
        // final_green_gamma_weights = evaluate_cem_integral_analytically(&x, &normal, &triangle, 2, current_triangle.on_electode(), contact_impedance, sigma0);
    }

    return (kernal_gamma_weights, final_green_gamma_weights);
}

// create matrix for Neumann problem
pub fn create_collocation_matrix_for_neumann_problem(interface: &Interface, list_of_nodes: &HashMap<usize, Node>, list_of_triangles: &HashMap<usize, Triangle>, problem_inputs: &ProblemInputs) -> C2 {
    // generate Gauss Legendre Nodes
    // let number_of_gauss_legendre_nodes = problem_inputs::constants::NUMBER_OF_GAUSS_LEGENDRE_NODES;
    // let (nodes, weights) = get_gauss_legendre_nodes(number_of_gauss_legendre_nodes);
    // let (gauss_legendre_x_nodes, gauss_legendre_y_nodes) = meshgrid(nodes.clone(), nodes);
    // let weights = weights.t().dot(&weights);

    // algorithm parameters
    let number_of_nodes = interface.get_number_of_total_nodes();
    let number_of_triangles = interface.get_number_of_total_triangles();

    // initialize collocation matrix
    let kernal_collocation_matrix_m = Mutex::new(C2::zeros((number_of_nodes, number_of_nodes)));
    // let final_collocation_matrix_m = Mutex::new(A2::zeros((number_of_nodes, number_of_nodes)));

    // loop over nodes
    (1..number_of_nodes + 1).into_par_iter().for_each(|node_id| {
        let current_node = list_of_nodes.get(&node_id).unwrap();
        
        // let mut boundary_type;

        // loop over triangles
        for triangle_id in 1..number_of_triangles + 1 {
            // println!("triangle_id = {:?}", triangle_id);
            let current_triangle = list_of_triangles.get(&triangle_id).expect("unable to find triangle");

            let (x, normal, triangle) = change_node_info_to_matrix(&current_node, current_triangle, list_of_nodes);
            let kernal_gamma_weights;
            // let final_gamma_weights;
            // let mut final_green_gamma_weights = A2::zeros((1, 3));
            let second_fundamental_form;

            // three regions: 
            //      1. if triangle contains node, then integral is singular
            //      2. if close by, then integral is near singular
            //      3. if far away, then integral is well behaved
            if current_triangle.contains_node(node_id) {
                // boundary_type = "singular";

                // evaluate kernal via geometric method
                let (normal_x, triangle, triangle_permutation_vector) = change_node_info_for_geometric_method(&current_node, current_triangle, list_of_nodes);
                second_fundamental_form = current_node.get_second_fundamental_form();
                kernal_gamma_weights = geometric_method_evaluate_singular_integral(&triangle, &normal_x, triangle_permutation_vector, &second_fundamental_form);
                    
            } else if current_node.close_to(current_triangle) {
                // boundary_type = "near singular";

                // use analytic formula
                second_fundamental_form = A2::zeros((3, 3));
                kernal_gamma_weights = analytic_method_evaluate_near_singular_integral(&x, &normal, &triangle, 0, false, &second_fundamental_form);

                // use duffy transform
                // gamma_weights = jacobian * integrate_kernal_with_duffy(current_triangle, &current_node, &gauss_legendre_x_nodes, &gauss_legendre_y_nodes, &weights, NUMBER_OF_GAUSS_LEGENDRE_NODES, &list_of_nodes, 0.0, 0.0, 3);
            } else {
                // boundary_type = "far away";
                second_fundamental_form = A2::eye(3);

                // use analytic formula
                kernal_gamma_weights = analytic_method_evaluate_near_singular_integral(&x, &normal, &triangle, 0, false, &second_fundamental_form);
            }

            // check for blow-up
            // for i in &kernal_gamma_weights {
            //     if i.abs() > 0.3 || i.is_nan() {
            //         println!("Integral type: {:?}\nnode id: {:?}, triangle id: {:?}\nkernal value: {:?}, triangle nodes: {:?}", boundary_type, node_id, triangle_id, 
            //             kernal_gamma_weights, current_triangle.get_nodes());
            //         println!("triangle: {:?}", triangle);
            //         println!("x: {:?}", x);
            //         println!("normal x: {:?}", normal);
            //         println!("area: {:?}", current_triangle.get_area());
            //         println!("shape operator: {:?}", second_fundamental_form);

            //         if i.is_nan() {
            //             panic!("this should not happen");
            //         }
            //         break;
            //     }
            // }

            // std::process::exit(0x0100);

            // update collocation matrix
            for j in 0..3 {
                let node_location = current_triangle.get_nodes()[j];

                let mut kernal_collocation_matrix_temp = kernal_collocation_matrix_m.lock().expect("collocation matrix currently being used somewhere else."); 
                kernal_collocation_matrix_temp[[node_id - 1, node_location - 1]] += kernal_gamma_weights[[0, j]];
                drop(kernal_collocation_matrix_temp);

                // let mut final_collocation_matrix_temp = final_collocation_matrix_m.lock().expect("green collocation matrix is currently being used somewhere else.");
                // final_collocation_matrix_temp[[node_id - 1, node_location - 1]] += final_gamma_weights[[0, j]];
                // drop(final_collocation_matrix_temp);

                // let mut green_collocation_matrix_temp = green_collocation_matrix_m.lock().expect("green collocation matrix is currently being used somewhere else.");
                // green_collocation_matrix_temp[[node_id - 1, node_location - 1]] += final_green_gamma_weights[[0, j]];
                // drop(green_collocation_matrix_temp);
            }
        }
    });

    let mut kernal_matrix_result = kernal_collocation_matrix_m.into_inner().unwrap();

    // create coefficients
    let (kernal_coefficient, identity_coefficient, _green_coefficient, _is_on_electrode) = create_cem_coefficients_for_kernal_and_green(&interface, &list_of_nodes, &list_of_triangles, &problem_inputs, None);
    
    (0..number_of_nodes).into_iter().for_each(|i| {
        let row = kernal_matrix_result.slice(s![i,..]).to_owned();
        kernal_matrix_result.slice_mut(s![i,..]).assign(&(kernal_coefficient[i] * row));
        kernal_matrix_result[[i, i]] = identity_coefficient[i] + kernal_matrix_result[[i, i]];

        // let row = green_matrix_result.slice(s![i,..]).to_owned();
        // green_matrix_result.slice_mut(s![i,..]).assign(&(green_coefficient[i] * row));
    }); 

    // subtract away the null space for unique solution
    let null_matrix = find_null_matrix(number_of_nodes, &interface.get_triangles(), &interface.get_nodes(), &list_of_triangles);
    kernal_matrix_result - null_matrix

    // kernal_matrix_result
}

// creates the coefficients for the different matrices. They are vectors as the coefficients are all diagonal matricies. 
pub fn create_cem_coefficients_for_kernal_and_green(interface: &Interface, list_of_nodes: &HashMap<usize, Node>, list_of_triangles: &HashMap<usize, Triangle>, problem_inputs: &ProblemInputs, parent_sigma: Option<Complex64>) -> (C1, C1, C1, C2) {
    // physical parameters
    let sigma = interface.get_electrical_conductivity();
    let number_of_electrodes = problem_inputs.get_number_of_electrodes();

    // println!("sigma0 = {:?}", sigma0);

    // algorithm parameters
    let number_of_nodes = list_of_nodes.len();

    // create coefficients
    let kernal_coefficient_m = Mutex::new(C1::zeros(number_of_nodes));
    let green_coefficient_m = Mutex::new(C1::zeros(number_of_nodes));
    let identity_coefficient_m = Mutex::new(C1::zeros(number_of_nodes));
    
    if interface.get_id() == 0 {
        // first go through parent interface as it has to consider electrodes
        interface.get_nodes().into_par_iter().for_each(|node_id| {
            let current_electrode =  list_of_nodes.get(&node_id).expect("unable to find node").on_electrode();
            if current_electrode == 0 {
                // if off the electrode
                // 0 = -1/2 sigma0 gamma(x) + sigma0(x) int K(x, y) gamma(y) dy

                let mut kernal_coefficient_temp = kernal_coefficient_m.lock().expect("conductivity difference matrix is being used somewhere else.");
                kernal_coefficient_temp[node_id - 1] = sigma;
                drop(kernal_coefficient_temp);

                let mut identity_coefficient_temp = identity_coefficient_m.lock().expect("conductivity difference matrix is being used somewhere else.");
                identity_coefficient_temp[node_id - 1] = - sigma / 2.;
                drop(identity_coefficient_temp);

            } else {
                // if on the electrode
                // U_k = -1/2 z_k sigma0 gamma(x) + int [G(x, y) + z_k sigma0 K(x, y)]gamma(y) dy
                // the contact impedances are scaled later so that these coefficients can be used for the bottom rows of the matrix
                
                let mut kernal_coefficient_temp = kernal_coefficient_m.lock().expect("kernal coefficients are being used somewhere else.");
                kernal_coefficient_temp[node_id - 1] = sigma;
                drop(kernal_coefficient_temp);

                let mut identity_coefficient_temp = identity_coefficient_m.lock().expect("identity coefficients are being used somewhere else.");
                identity_coefficient_temp[node_id - 1] = - sigma / 2.;
                drop(identity_coefficient_temp);

                let mut green_coefficient_temp = green_coefficient_m.lock().expect("green coefficients are being used somewhere else.");
                green_coefficient_temp[node_id - 1] = Complex64::new(1.0, 0.0);
                drop(green_coefficient_temp);
            }
        });
    } else {
        // this is an inner interface
        let sigma_out = parent_sigma.expect("parent sigma not given");
        interface.get_nodes().into_par_iter().for_each(|node_id| {
            // 0 = 1/2 (sigma+ + sigma-)gamma(x) + (simga+ - sigma-)int K(x, y)gamma(y) dy

            let mut kernal_coefficient_temp = kernal_coefficient_m.lock().expect("kernal coefficients are being used somewhere else.");
            kernal_coefficient_temp[node_id - 1] = sigma_out - sigma;
            drop(kernal_coefficient_temp);

            let mut identity_coefficient_temp = identity_coefficient_m.lock().expect("identity coefficients are being used somewhere else.");
            identity_coefficient_temp[node_id - 1] = (sigma_out + sigma) / 2.;
            drop(identity_coefficient_temp);
        });
    }
    let mut kernal_coefficients = kernal_coefficient_m.into_inner().unwrap();
    let mut identity_coefficients = identity_coefficient_m.into_inner().unwrap();
    let green_coefficients = green_coefficient_m.into_inner().unwrap();

    // go through child interfaces
    for inner_interface in interface.get_children() {
        let (inner_kernal_coefficients, inner_identity_coefficients, _, _) = create_cem_coefficients_for_kernal_and_green(&inner_interface, list_of_nodes, list_of_triangles, problem_inputs, Some(sigma));
        
        kernal_coefficients = kernal_coefficients + inner_kernal_coefficients;
        identity_coefficients = identity_coefficients + inner_identity_coefficients;
        // green_coefficients = green_coefficients + inner_green_coefficients;  // inner green coefficients are all zero
    }
    
    let is_on_an_electrode_m = Mutex::new(C2::zeros((number_of_electrodes, number_of_nodes))); // int_x 1/2 gamma(x) int_y K(x, y) gamma(y)dy dx
    if interface.get_id() == 0 {
        // go through triangles for the integral weights of the last few rows (the integral over the electrodes uses 3 point quadrature, so weight is jacobian/6)
        interface.get_triangles().into_par_iter().for_each(|triangle_id| {
            let current_triangle = list_of_triangles.get(&triangle_id).expect("cannot find triangle");
            let current_electrode = current_triangle.on_electrode() as usize;
            if current_electrode != 0 {
                let nodes = current_triangle.get_nodes();
                let jacobian = 2.0 * current_triangle.get_area();

                let mut is_on_an_electrode_temp = is_on_an_electrode_m.lock().expect("is on an electrode is being used somewhere else.");
                is_on_an_electrode_temp[[current_electrode - 1, (nodes[0] - 1) as usize ]] += jacobian / 6.0;
                is_on_an_electrode_temp[[current_electrode - 1, (nodes[1] - 1) as usize ]] += jacobian / 6.0;
                is_on_an_electrode_temp[[current_electrode - 1, (nodes[2] - 1) as usize ]] += jacobian / 6.0;
                drop(is_on_an_electrode_temp);
            }
        });
    }
    let is_on_an_electrode = is_on_an_electrode_m.into_inner().unwrap();

    (kernal_coefficients, identity_coefficients, green_coefficients, is_on_an_electrode)
}

pub fn create_identity_coefficients(interface: &Interface, list_of_nodes: &HashMap<usize, Node>, parent_sigma: Option<Complex64>) -> C1 {
    // physical parameters
    let sigma = interface.get_electrical_conductivity();

    // algorithm parameters
    let number_of_nodes = list_of_nodes.len();

    // create coefficients
    let identity_coefficient_m = Mutex::new(C1::zeros(number_of_nodes));

    if interface.get_id() == 0 {
        // first go through parent interface as it has to consider electrodes
        interface.get_nodes().into_par_iter().for_each(|node_id| {
            let current_electrode =  list_of_nodes.get(&node_id).expect("unable to find node").on_electrode();
            if current_electrode == 0 {
                // if off the electrode
                // 0 = -1/2 sigma0 gamma(x) + sigma0(x) int K(x, y) gamma(y) dy

                let mut identity_coefficient_temp = identity_coefficient_m.lock().expect("conductivity difference matrix is being used somewhere else.");
                identity_coefficient_temp[node_id - 1] = - sigma / 2.;
                drop(identity_coefficient_temp);

            } else {
                // if on the electrode
                // U_k = -1/2 z_k sigma0 gamma(x) + int [G(x, y) + z_k sigma0 K(x, y)]gamma(y) dy
                // the contact impedances are scaled later so that these coefficients can be used for the bottom rows of the matrix
                
                let mut identity_coefficient_temp = identity_coefficient_m.lock().expect("identity coefficients are being used somewhere else.");
                identity_coefficient_temp[node_id - 1] = - sigma / 2.;
                drop(identity_coefficient_temp);
            }
        });
    } else {
        let sigma_out = parent_sigma.expect("parent sigma not given");
        interface.get_nodes().into_par_iter().for_each(|node_id| {
            // 0 = 1/2 (sigma+ + sigma-)gamma(x) + (simga+ - sigma-)int K(x, y)gamma(y) dy

            let mut identity_coefficient_temp = identity_coefficient_m.lock().expect("identity coefficients are being used somewhere else.");
            identity_coefficient_temp[node_id - 1] = (sigma_out + sigma) / 2.;
            drop(identity_coefficient_temp);
        });
    }
    let mut identity_coefficients = identity_coefficient_m.into_inner().unwrap();

    // go through child interfaces
    for inner_interface in interface.get_children() {
        let inner_identity_coeffient = create_identity_coefficients(&inner_interface, list_of_nodes, Some(sigma));
        identity_coefficients = identity_coefficients + inner_identity_coeffient;
    }
    
    identity_coefficients
}

// change Node and Triangle into matrices
pub(crate) fn change_node_info_for_geometric_method(current_node: &Node, current_triangle: &Triangle, list_of_nodes: &HashMap<usize, Node>) -> (A1, A2, Vec<usize>) {
    let node_id = current_node.get_id();
    let normal = current_node.get_normal_vector();
    let triangle_nodes = current_triangle.get_nodes();

    let triangle_permutation_vector;
    // permute so that v1 is the target
    if triangle_nodes[1] == node_id {
        triangle_permutation_vector = vec![1, 0, 2];
    } else if triangle_nodes[2] == node_id {
        triangle_permutation_vector = vec![2, 1, 0];
    } else {
        triangle_permutation_vector = vec![0, 1, 2];
    }

    // the vectors are so that V1 is the node
    let v1 = list_of_nodes.get(&triangle_nodes[triangle_permutation_vector[0]]).unwrap().get_coordinate();
    let v2 = list_of_nodes.get(&triangle_nodes[triangle_permutation_vector[1]]).unwrap().get_coordinate();
    let v3 = list_of_nodes.get(&triangle_nodes[triangle_permutation_vector[2]]).unwrap().get_coordinate();
    let triangle = A2::from_shape_vec((3, 3), vec![v1[0], v1[1], v1[2], v2[0], v2[1], v2[2], v3[0], v3[1], v3[2]]).unwrap();
    
    (normal, triangle, triangle_permutation_vector)
}

// change Node and Triangle into matrices
pub(crate) fn change_node_info_to_matrix(current_node: &Node, current_triangle: &Triangle, list_of_nodes: &HashMap<usize, Node>) -> (A1, A1, A2) {
    let x = current_node.get_coordinate();
    let normal = current_node.get_normal_vector();
    let triangle_nodes = current_triangle.get_nodes();

    let v1 = list_of_nodes.get(&triangle_nodes[0]).expect("cannot find node").get_coordinate();
    let v2 = list_of_nodes.get(&triangle_nodes[1]).expect("cannot find node").get_coordinate();
    let v3 = list_of_nodes.get(&triangle_nodes[2]).expect("cannot find node").get_coordinate();
    let triangle = A2::from_shape_vec((3, 3), vec![v1[0], v1[1], v1[2], v2[0], v2[1], v2[2], v3[0], v3[1], v3[2]]).unwrap();
    (x, normal, triangle)
}

pub(crate) fn find_null_matrix(number_of_nodes: usize, outer_triangles: &Vec<usize>, outer_nodes: &Vec<usize>, list_of_triangles: &HashMap<usize, Triangle>) -> A2 {
    let null_vector = A1::zeros(number_of_nodes);
    let null_vector_m = Mutex::new(null_vector);

    outer_triangles.into_par_iter().for_each(|triangle_iter| {
        let current_triangle = list_of_triangles.get(&triangle_iter).expect("triangle ID not found");
        let jacobian = 2. * current_triangle.get_area();
        let node_coordinates = current_triangle.get_nodes(); 
        
        let mut null_vector_temp = null_vector_m.lock().expect("null vector is currently being used somewhere else.");
        for node in node_coordinates {
            null_vector_temp[node - 1] += jacobian/6.;
        }
        drop(null_vector_temp)
    });

    let result = null_vector_m.into_inner().unwrap();
    
    // now concatenate this (number of outer nodes) times and then append zeros after it 
    let final_result_m = Mutex::new(A2::zeros((number_of_nodes, number_of_nodes)));
    outer_nodes.into_par_iter().for_each(|row_id| {
        let mut final_result_temp = final_result_m.lock().expect("final result is being used somewhere else");
        final_result_temp.slice_mut(s![row_id - 1,..]).assign(&result);
        drop(final_result_temp)
    });
    let final_result = final_result_m.into_inner().unwrap();

    final_result
}