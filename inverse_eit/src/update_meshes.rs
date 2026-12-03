use std::{collections::HashMap, sync::{Mutex, atomic::Ordering}};

use dual_numbers::{NUMBER_OF_SHAPE_PARAMETERS, dual::Dual};
use mesh_generator::{add_interface_to_parent, add_interface_to_parent_dual, create_interface_from_spherical_harmonic, spherical_harmonics_dual_method::create_interface_from_spherical_harmonic_dual, spherical_harmonics_method::project_single_node_to_boundary_using_spherical_harmonics};
use ndarray::s;
use num_complex::Complex64;
use problem_inputs::{constants::NUMBER_OF_SPHERICAL_HARMONICS, problem_inputs::ProblemInputs};
use rayon::iter::{IntoParallelIterator, IntoParallelRefMutIterator, ParallelIterator};
use structures::{A1, A2, C1, D1, D2, I2, interface::Interface, node::Node, node_dual::NodeDual, triangle::Triangle, triangle_dual::TriangleDual};


// updates all the mesh data by regenerating the inner interfaces
pub fn update_interface(mut root_interface: Interface, problem_inputs: &ProblemInputs, mut list_of_nodes: HashMap<usize, Node>, mut list_of_triangles: HashMap<usize, Triangle>, mut array_of_nodes: A2, mut array_of_triangles: I2) 
    -> (HashMap<usize, Node>, HashMap<usize, Triangle>, Interface, A2, I2) {
    let number_of_interfaces = problem_inputs.get_number_of_interfaces();
    let electrical_conductivities = problem_inputs.get_electrical_conductivities();
    let spherical_harmonic_coefficients = problem_inputs.get_spherical_harmonic_coefficients();
    let centers = problem_inputs.get_centers();

    // skip the outer interface
    for interface_id in 1..number_of_interfaces {
        // find the parent id
        let (_current_interface, parent_id) = root_interface.get_interface(interface_id, 0);

        let center = &centers[interface_id];
        let spherical_harmonic_coefficient = &spherical_harmonic_coefficients[interface_id];
        let electrical_conductivity = electrical_conductivities[interface_id];
        
        // create the mesh of the updated interface
        let (child_list_of_nodes, child_list_of_triangles, child_array_of_nodes, child_array_of_triangles, child_interface) = 
            create_interface_from_spherical_harmonic(center, spherical_harmonic_coefficient, electrical_conductivity, interface_id, 0.09);
        // replace the old interface data with the new one
        (list_of_nodes, list_of_triangles, root_interface, array_of_nodes, array_of_triangles) = add_interface_to_parent(root_interface, child_interface.clone(), parent_id,
            list_of_nodes, list_of_triangles, child_list_of_nodes, child_list_of_triangles, &array_of_nodes, &array_of_triangles, child_array_of_nodes, child_array_of_triangles);
    }
    (list_of_nodes, list_of_triangles, root_interface, array_of_nodes, array_of_triangles)
}

pub fn update_interface_dual(mut root_interface: Interface, problem_inputs: &ProblemInputs, mut list_of_nodes: HashMap<usize, NodeDual>, mut list_of_triangles: HashMap<usize, TriangleDual>, mut array_of_nodes: D2, mut array_of_triangles: I2) 
    -> (HashMap<usize, NodeDual>, HashMap<usize, TriangleDual>, Interface, D2, I2) {
    let number_of_interfaces = problem_inputs.get_number_of_interfaces();
    let electrical_conductivities = problem_inputs.get_electrical_conductivities();
    let spherical_harmonic_coefficients = problem_inputs.get_spherical_harmonic_coefficients();
    let centers = problem_inputs.get_centers();

    // turn all the shape parameters into dual numbers
    let (centers, spherical_harmonic_coefficients) = create_real_parameters(number_of_interfaces, centers, spherical_harmonic_coefficients);

    // skip the outer interface
    for interface_id in 1..number_of_interfaces {
        // find the parent id
        let (_current_interface, parent_id) = root_interface.get_interface(interface_id, 0);

        let center = &centers[interface_id];
        let spherical_harmonic_coefficient = &spherical_harmonic_coefficients[interface_id];
        let electrical_conductivity = electrical_conductivities[interface_id];
        
        // create the mesh of the updated interface
        let (child_list_of_nodes, child_list_of_triangles, child_array_of_nodes, child_array_of_triangles, child_interface) = 
            create_interface_from_spherical_harmonic_dual(center, spherical_harmonic_coefficient, electrical_conductivity, interface_id, 0.09);
        // replace the old interface data with the new one
        (list_of_nodes, list_of_triangles, root_interface, array_of_nodes, array_of_triangles) = add_interface_to_parent_dual(root_interface, child_interface.clone(), parent_id,
            list_of_nodes, list_of_triangles, child_list_of_nodes, child_list_of_triangles, &array_of_nodes, &array_of_triangles, child_array_of_nodes, child_array_of_triangles);
    }
    (list_of_nodes, list_of_triangles, root_interface, array_of_nodes, array_of_triangles)
}

pub fn update_interface_without_mesh_regeneration(root_interface: &Interface, problem_inputs: &ProblemInputs, mut list_of_nodes: HashMap<usize, Node>, list_of_triangles: &HashMap<usize, Triangle>, array_of_nodes: A2, update: &C1) 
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
    list_of_nodes.par_iter_mut().for_each(|(_, node)| {
        for triangle_id in 1..number_of_triangles + 1 {
            let triangle = list_of_triangles.get(&triangle_id).unwrap();
            node.add_nearby_triangle_unmutable(&triangle, closeness_tol, &list_of_nodes_clone);
        }
    });
    // root_interface.print_mesh_data();
    (list_of_nodes, new_array_of_nodes)
}

// update the mesh by just moving the current inner interfaces,
pub fn update_interface_without_mesh_regeneration_dual(root_interface: &Interface, old_problem_inputs: &ProblemInputs, new_problem_inputs: &ProblemInputs, mut list_of_nodes: HashMap<usize, NodeDual>, list_of_triangles: &HashMap<usize, TriangleDual>, array_of_nodes: D2) 
    -> (HashMap<usize, NodeDual>, D2) {
    let number_of_interfaces = old_problem_inputs.get_number_of_interfaces();

    let new_array_of_nodes_m = Mutex::new(array_of_nodes);  // clone the array of nodes
    let number_of_triangles = list_of_triangles.len();
    let closeness_tol = problem_inputs::constants::CLOSENESS_TOLERANCE;
    let centers = old_problem_inputs.get_centers(); // these are the old centers
    let spherical_harmonics = old_problem_inputs.get_spherical_harmonic_coefficients(); // these are the old spherical harmonic coefficients

    // turn shape parameters into dual values
    let (centers, _spherical_harmonics) = create_real_parameters(number_of_interfaces - 1, centers, spherical_harmonics);

    // get the new shape parameters
    let new_centers = new_problem_inputs.get_centers();
    let new_spherical_harmonics = new_problem_inputs.get_spherical_harmonic_coefficients();

    let (new_centers, new_spherical_harmonics) = create_real_parameters(number_of_interfaces - 1, new_centers, new_spherical_harmonics);

    // skip the outer interface
    for interface_id in 1..number_of_interfaces {

        // find the parent id
        let (current_interface, _) = root_interface.get_interface(interface_id, 0);

        let old_center = &centers[interface_id];
        let new_center = &new_centers[interface_id];
        let new_spherical_harmonic_coefficient = &new_spherical_harmonics[interface_id];

        let nodes_to_consider = current_interface.get_nodes();

        nodes_to_consider.into_par_iter().for_each(|node_id| {
            // update array of nodes
            let mut new_array_of_nodes_temp = new_array_of_nodes_m.lock().expect("new array of nodes is being used elsewhere");
            let mut new_node = new_array_of_nodes_temp.slice_mut(s![node_id - 1, ..]).to_owned();

            // first move to the origin
            new_node = new_node - old_center;

            // then reproject the points
            let mut new_node = project_single_node_to_boundary_using_spherical_harmonics_dual(new_node, new_spherical_harmonic_coefficient);

            // then move to the new center
            new_node = new_node + new_center;

            new_array_of_nodes_temp.slice_mut(s![node_id - 1, ..]).assign(&new_node);
            drop(new_array_of_nodes_temp);
        });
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
    list_of_nodes.par_iter_mut().for_each(|(_, node)| {
        for triangle_id in 1..number_of_triangles + 1 {
            let triangle = list_of_triangles.get(&triangle_id).unwrap();
            node.add_nearby_triangle_unmutable(&triangle, closeness_tol, &list_of_nodes_clone);
        }
    });
    // root_interface.print_mesh_data();
    (list_of_nodes, new_array_of_nodes)
}


pub fn create_real_parameters(number_of_inner_interfaces: usize, centers: Vec<A1>, spherical_harmonic_coefficients: Vec<A1>) -> (Vec<D1>, Vec<D1>) {
    // get total number of parameters
    let total_number_of_shape_parameters = number_of_inner_interfaces * (3 + NUMBER_OF_SPHERICAL_HARMONICS + 1);

    // edit the constant 
    NUMBER_OF_SHAPE_PARAMETERS.store(total_number_of_shape_parameters, Ordering::SeqCst);
    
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

fn project_single_node_to_boundary_using_spherical_harmonics_dual(coordinate: D1, spherical_harmonic_coefficients: &D1) -> D1 {
    
    // let number_of_spherical_harmonic_expansions = sqrt(spherical_harmonic_coefficients.len() as f64) as usize; 
    let number_of_spherical_harmonic_expansions = NUMBER_OF_SPHERICAL_HARMONICS;
    let (r, theta, phi) = convert_to_spherical_coordinates(&coordinate);

    // compute the spherical harmonics at this theta and phi
    let cos_theta = theta.cos();
    let spherical_harmonics = fmm_ad::compute_legendre::compute_spherical_harmonics(cos_theta, phi, number_of_spherical_harmonic_expansions);

    // compute the correct radius using the spherical harmonics
    let mut true_radius = Dual::zero();
    let mut iter = 0;
    for n_iter in 0..=number_of_spherical_harmonic_expansions {
        let n = n_iter as i8;
        for m in -n..=n {
            let m_iter = (m + n) as usize;
            true_radius += spherical_harmonic_coefficients[iter].clone() * spherical_harmonics[n_iter][m_iter].clone();
            iter += 1;
        }
    }

    // take real part of radius
    let new_radius = true_radius;

    // scale new radius so that it is non-negative
    // let new_radius = libm::log(1.0 + libm::exp(new_radius));
    // let new_radius = 1.0 / (1.0 + libm::exp(-new_radius)); // if you also want to bound it above by 1
    
    // convert spherical coordinates back into euclidian
    let new_node = coordinate * new_radius / r;
    new_node
}

fn convert_to_spherical_coordinates(x: &D1) -> (Dual, Dual, Dual) {
    let r = dual_numbers::dual_l2_norm(x);
    if r.get_value().re.abs() < 1e-15 {
        return (r, Dual::zero(), Dual::zero()); // Not sure if this is correct
    }
    let theta =  (x[2].clone() / r.clone()).acos();
    let phi = dual_numbers::atan2_dual(&x[1], &x[0]);
    return (r, theta, phi);
}