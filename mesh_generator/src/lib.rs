use std::{collections::HashMap, println, sync::Mutex};

use ndarray::prelude::*;
use num_complex::Complex64;

// public
pub mod create_nodes;
pub mod read_data;

// private
mod find_electrode_boundary;
mod distance_mesh;
mod marching_cubes_tables;
mod marching_cubes;
mod trisurfup;
mod uniform;
mod mk2t;
pub mod spherical_harmonics_method;
pub mod spherical_harmonics_dual_method;

type A1 = Array1<f64>;
type A2 = Array2<f64>;
type A3 = Array3<f64>;

type I1 = Array1<usize>;
type I2 = Array2<usize>;

use crate::{create_nodes::convert_arrays_to_nodes_and_triangles, distance_mesh::distance_mesh, find_electrode_boundary::find_electrode_boundary, read_data::create_an_interface_from_array_of_nodes_no_normals_and_approximate_second_fundamental_form, spherical_harmonics_method::{project_single_node_to_boundary_using_spherical_harmonics, spherical_harmonic_mesh}};

use ndarray::{concatenate, Axis};
use problem_inputs::{distance_functions::{find_normal_function, find_pseudo_distance_function}, electrode_boundary_specifications::{check_if_on_electrode, create_initial_nodes_on_electrode_boundary}, problem_inputs::ProblemInputs};
use rayon::iter::{IntoParallelIterator, IntoParallelRefMutIterator, ParallelIterator};
use structures::{D2, interface::Interface, node::Node, node_dual::NodeDual, triangle::Triangle, triangle_dual::TriangleDual};


pub fn create_mesh(problem_inputs: &ProblemInputs, electrode_boundary_value: &A1, starting_interface_id: usize) -> (HashMap<usize, Node>, HashMap<usize, Triangle>, Interface, A2, I2, Vec<Vec<usize>>, Vec<Vec<usize>>) {
    // get input parameters
    let number_of_interfaces = problem_inputs.get_number_of_interfaces();
    let electrical_conductivities = problem_inputs.get_electrical_conductivities();
    let interface_type = problem_inputs.get_interface_types();
    let interface_params = problem_inputs.get_interface_params();
    let centers = problem_inputs.get_centers();
    let mesh_sizes = problem_inputs.get_mesh_sizes();
    let number_of_electrode_nodes = problem_inputs.get_number_of_electrode_nodes();
    let number_of_layers = problem_inputs.get_number_of_layers();
    let electrodes_per_layer = problem_inputs.get_electrodes_per_layer();
    let translations = problem_inputs.get_translations_of_layers();

    // define constants
    let closeness_tol = problem_inputs::constants::CLOSENESS_TOLERANCE;

    let fixed_nodes;
    let number_of_nodes_on_each_electrode;

    if number_of_layers != 0 {
        // create fixed electrode nodes
        let electrode_boundary_type = interface_type[0] as u8;
        let _number_of_electrode_nodes;
        (fixed_nodes, _number_of_electrode_nodes, number_of_nodes_on_each_electrode) = 
            create_initial_nodes_on_electrode_boundary(electrode_boundary_type, &interface_params[0], number_of_electrode_nodes, electrode_boundary_value, &electrodes_per_layer);
    } else {
        fixed_nodes = A2::zeros((0, 0));
        number_of_nodes_on_each_electrode = Vec::new();
    }
    
    // println!("fixed nodes done");
    // println!("done fixed nodes on electrode boundary: {:?}", fixed_nodes);
    // write_result_into_file(&fixed_nodes, "fixed_nodes.txt");

    let mut nodes_per_interface = Vec::new();
    let mut triangles_per_interface:Vec<Vec<usize>> = Vec::new();

    // first create outer boundary
    let box_size = problem_inputs::constants::INITIAL_BOX_SIZE;
    let (mut array_of_nodes, mut array_of_triangles) = distance_mesh(mesh_sizes[0], A2::from_shape_vec((2, 3), vec![-box_size, -box_size, -box_size, box_size, box_size, box_size]).unwrap(), 
    interface_params.get(0).unwrap(), centers.get(0).unwrap(), interface_type[0], &fixed_nodes);

    // println!("distance mesh done");

    // write_result_into_file(&array_of_nodes, "nodes.txt");
    // temp_check_array(&array_of_triangles, "triangles.txt");
    // std::process::exit(0x0100);

    nodes_per_interface.push((1..=array_of_nodes.nrows()).collect());
    triangles_per_interface.push((1..=array_of_triangles.nrows()).collect());

    // create hashmap for nodes/triangles for only the outer boundary, which is used for detecting the electrode boundary and refinement
    let (mut list_of_nodes, list_of_triangles) = convert_arrays_to_nodes_and_triangles(&array_of_nodes, &array_of_triangles, &interface_params, &centers, &interface_type, &nodes_per_interface);

    // find which triangles are close to which nodes
    let copy_of_nodes = list_of_nodes.clone();
    list_of_nodes.par_iter_mut().for_each(|(_node_id, node)| {
        for triangle_id in list_of_triangles.keys() {
            let triangle = list_of_triangles.get(triangle_id).expect("triangle not found in list of triangles");
            node.add_nearby_triangle_unmutable(triangle, 0.0005, &copy_of_nodes);
        }
    });

    // println!("hashmap built");

    // find the full connected path that defines the electrode boundary
    let nodes_on_electrode_boundary: Vec<Vec<usize>>;
    let triangles_on_each_electrode_boundary: Vec<Vec<usize>>;
    if number_of_layers != 0 {    // iterate through the electrode boundaries
        let interface_signed_distance = find_pseudo_distance_function(interface_type[0]);
        let interface_normal_function = find_normal_function(interface_type[0]);

        let translations = problem_inputs.get_translations_of_layers();

        (array_of_nodes, array_of_triangles, nodes_on_electrode_boundary, triangles_on_each_electrode_boundary) = find_electrode_boundary(array_of_nodes, array_of_triangles, list_of_nodes, list_of_triangles, 
            number_of_nodes_on_each_electrode, &centers[0], interface_type[0], &interface_params[0], interface_signed_distance, interface_normal_function, mesh_sizes[0], electrode_boundary_value, &electrodes_per_layer, &translations);
        // std::process::exit(0x0100);
    } else {
        nodes_on_electrode_boundary = Vec::new();
        triangles_on_each_electrode_boundary = Vec::new();
    }

    // println!("electrode boundary path found");
    // println!("electrodeBoundaryNodes = {:?};", nodes_on_electrode_boundary);
    // println!("boundaryTriangles = {:?};", triangles_on_each_electrode_boundary);
    
    // write_result_into_file(&array_of_nodes, "nodes.txt");
    // temp_check_array(&array_of_triangles, "triangles.txt");
    // std::process::exit(0x0100);

    let mut current_number_of_nodes = array_of_nodes.nrows();
    let mut current_number_of_triangles = array_of_triangles.nrows();
    nodes_per_interface[0] = (1..=current_number_of_nodes).collect();
    triangles_per_interface[0] = (1..=current_number_of_triangles).collect();

    // now create the inner interfaces, which do not need extra proccessing as they do not have electrodes
    // iterate through number of interfaces
    for i in 1..number_of_interfaces {
        // construct nodes and triangles
        let (array_of_nodes_temp, mut array_of_triangles_temp) = distance_mesh(mesh_sizes[i], A2::from_shape_vec((2, 3), 
        vec![-box_size, -box_size, -box_size, box_size, box_size, box_size]).unwrap(), interface_params.get(i).unwrap(), centers.get(i).unwrap(), interface_type[i], &A2::zeros((0, 0)));
        nodes_per_interface.push((current_number_of_nodes+1..=current_number_of_nodes + array_of_nodes_temp.shape()[0]).collect());
        triangles_per_interface.push((current_number_of_triangles+1..=current_number_of_triangles + array_of_triangles_temp.shape()[0]).collect());

        // change node indices in new triangles
        array_of_triangles_temp = array_of_triangles_temp + current_number_of_nodes;

        // append everything to the original arrays
        array_of_nodes = concatenate(Axis(0), &[array_of_nodes.view(), array_of_nodes_temp.view()]).expect("unable to concatenate nodes");
        array_of_triangles = concatenate(Axis(0), &[array_of_triangles.view(), array_of_triangles_temp.view()]).expect("unable to concatenate triangles");
        
        current_number_of_nodes = array_of_nodes.shape()[0]; 
        current_number_of_triangles = array_of_triangles.shape()[0];
    }

    // write_result_into_file(&array_of_nodes, "nodes.txt");
    // temp_check_array(&array_of_triangles, "triangles.txt");

    // change arrays to HashMaps
    let (mut list_of_nodes, mut list_of_triangles) = convert_arrays_to_nodes_and_triangles(&array_of_nodes, &array_of_triangles, &interface_params, &centers, &interface_type, &nodes_per_interface);

    // check which nodes are close to which triangles
    // println!("electrode nodes = {:?}", nodes_on_electrode_boundary);
    // iterate through the nodes to see which triangles are close to it and also if it is on the electrode
    let copy_of_nodes = list_of_nodes.clone();
    // let mut finalized = A1::ones(list_of_nodes.len());
    list_of_nodes.par_iter_mut().for_each(|(node_id, node)| {
        for triangle_id in list_of_triangles.keys() {       // find which triangles are close to this node
            let triangle = list_of_triangles.get(triangle_id).expect("triangle not found in list of nodes");
            node.add_nearby_triangle_unmutable(triangle, closeness_tol, &copy_of_nodes);
        }
        let mut found = false;
        for electrode_iter in 0..nodes_on_electrode_boundary.len() {        // check if this node is on an electrode boundary
            let nodes_on_current_electrode_boundary = &nodes_on_electrode_boundary[electrode_iter];
            if nodes_on_current_electrode_boundary.contains(node_id) {   // see which electrode boundary the node is on
                node.set_on_electrode((electrode_iter + 1) as u8);
                found = true;
            }
        }
        if (found == false) && (nodes_per_interface[0].contains(node_id)) && (number_of_layers != 0) {         // label nodes on outer boundary that are not electrode nodes as in or off the electrode
            let temp_node = (*node).clone();
            let (allowed, result) = check_if_on_electrode(interface_type[0], &temp_node.get_coordinate(), electrode_boundary_value, number_of_layers, &electrodes_per_layer, &translations);
            // if *node_id == 2171 {
            //     println!("node = {:?}", temp_node.get_coordinate());
            //     println!("translations = {:?}", translations);
            //     println!("allowed = {:?}, result = {:?}", allowed, result);
            // }
            if allowed {
                node.set_on_electrode(result);
            } else {
                // println!("node that is not finalized: {:?}\n{:?}, result: {:?}", temp_node.get_id(), temp_node.get_coordinate(), result);
                // finalized[node_id - 1] = 0.0;
            }
        }
    });

    // println!("labeling");
    
    // label which triangles are on the electrode
    list_of_triangles.par_iter_mut().for_each(|(triangle_id, triangle)| {
        if triangles_per_interface[0].contains(triangle_id) { // label triangles on outer boundary as in or off the electrode
            let node_ids = triangle.get_nodes();
            let triangle_on_electrode;
            let mut nodes_on_electrode = Vec::new();
            for id in node_ids.clone() {
                let node = list_of_nodes.get(&id).expect("cannot find node id");
                let on_electrode = node.on_electrode();
                nodes_on_electrode.push(on_electrode);
            }

            if nodes_on_electrode.contains(&0) {    // if even one of the nodes are off an electrode, then the triangle is off the electrode.
                triangle_on_electrode = 0;
            } else {
                triangle_on_electrode = nodes_on_electrode[0];
                let t = nodes_on_electrode[0];
                for k in nodes_on_electrode.clone() {
                    if k != t {

                        let node0 = list_of_nodes.get(&node_ids[0]).unwrap().get_coordinate();
                        let node1 = list_of_nodes.get(&node_ids[1]).unwrap().get_coordinate();
                        let node2 = list_of_nodes.get(&node_ids[2]).unwrap().get_coordinate();
                        
                        println!("nodes: {:?}, on electrode: {:?}", node_ids, nodes_on_electrode);
                        println!("{:?}\n{:?}\n{:?}", node0, node1, node2);
                        panic!("something is wrong");
                    }
                }
            }
            triangle.set_if_on_electrode(triangle_on_electrode);
        }
    });

    // println!("creating final interface");

    // create interfaces
    // construct parent interface
    let mut parent_interface = Interface::new(starting_interface_id, electrical_conductivities[0]);
    triangles_per_interface[0].clone().into_iter().for_each(|triangle_id|{
        let triangle_nodes = list_of_triangles.get(&triangle_id).unwrap().get_nodes();
        parent_interface.add_triangle(triangle_id, triangle_nodes);
    });

    // construct other interfaces
    for interface_num in 1..number_of_interfaces {
        let mut current_interface = Interface::new(starting_interface_id + interface_num, electrical_conductivities[interface_num]);

        // add all triangles to current interface
        triangles_per_interface[interface_num].clone().into_iter().for_each(|triangle_id|{
            let triangle_nodes = list_of_triangles.get(&triangle_id).unwrap().get_nodes();
            current_interface.add_triangle(triangle_id, triangle_nodes);
        });
        parent_interface.add_child_interface(0, current_interface);
    }
    
    (list_of_nodes, list_of_triangles, parent_interface, array_of_nodes, array_of_triangles, nodes_on_electrode_boundary, triangles_on_each_electrode_boundary)
}

// create mesh of inner interface (no electrodes)
pub fn create_inner_mesh(electrical_conductivity: Complex64, interface_type: usize, interface_param: &A1, center: &A1, mesh_size: f64, interface_id: usize) -> (HashMap<usize, Node>, HashMap<usize, Triangle>, A2, I2, Interface) {
    // define constants
    let closeness_tol = problem_inputs::constants::CLOSENESS_TOLERANCE;
    let box_size = problem_inputs::constants::INITIAL_BOX_SIZE;

    // construct nodes and triangles
    let (array_of_nodes, array_of_triangles) = distance_mesh(mesh_size, A2::from_shape_vec((2, 3), 
    vec![-box_size, -box_size, -box_size, box_size, box_size, box_size]).unwrap(), interface_param, center, interface_type, &A2::zeros((0, 0)));
   
    // create hashmap for nodes/triangles for only the outer boundary, which is used for detecting the electrode boundary and refinement
    let (mut list_of_nodes, list_of_triangles) = create_nodes::convert_arrays_to_nodes_and_triangles_only_one_interface(&array_of_nodes, &array_of_triangles, interface_param, center, interface_type);

    // find which triangles are close to which nodes
    let copy_of_nodes = list_of_nodes.clone();
    list_of_nodes.par_iter_mut().for_each(|(_node_id, node)| {
        for triangle_id in list_of_triangles.keys() {
            let triangle = list_of_triangles.get(triangle_id).expect("triangle not found in list of triangles");
            node.add_nearby_triangle_unmutable(triangle, closeness_tol, &copy_of_nodes);
        }
    });
    
    // create interfaces
    let mut interface = Interface::new(interface_id, electrical_conductivity);
    (1..array_of_triangles.nrows()+1).into_iter().for_each(|triangle_id|{
        let triangle_nodes = list_of_triangles.get(&triangle_id).unwrap().get_nodes();
        interface.add_triangle(triangle_id, triangle_nodes);
    });

    (list_of_nodes, list_of_triangles, array_of_nodes, array_of_triangles, interface)
}

// add an interface (with a fixed id) to another interface (the parent id) as a child
// we assume that the child interface does not have any electrode boundaries
pub fn add_interface_to_parent(mut root_interface: Interface, new_interface: Interface, parent_id: usize,
    root_list_of_nodes: HashMap<usize, Node>, root_list_of_triangles: HashMap<usize, Triangle>, new_list_of_nodes: HashMap<usize, Node>, new_list_of_triangles: HashMap<usize, Triangle>,
    root_array_of_nodes: &A2, root_array_of_triangles: &I2, new_array_of_nodes: A2, new_array_of_triangles: I2) -> (HashMap<usize, Node>, HashMap<usize, Triangle>, Interface, A2, I2) {

    // define constants
    let closeness_tol = problem_inputs::constants::CLOSENESS_TOLERANCE;
    
    // create array_of_nodes/array_of_triangles for each interface
    let mut collection_of_nodes_and_triangles = root_interface.create_array_of_nodes_and_triangles_for_each_interface(root_array_of_nodes, root_array_of_triangles, &root_list_of_nodes, &root_list_of_triangles);

    // check if this new interface already exists within the root interface (are we adding a new interface, or updating an existing interface?)
    let new_interface_id = new_interface.get_id();
    let new_electric_conductivity = new_interface.get_electrical_conductivity();

    // get the number of interfaces (their ids should start at 0 and ascend in order, no integer should be skipped)
    let number_of_interfaces = collection_of_nodes_and_triangles.keys().len();

    // println!("number of interfaces = {:?}", number_of_interfaces);
    if new_interface_id >= number_of_interfaces {
        // new interface, so find the parent and add it to it
        root_interface.add_child_interface(parent_id, new_interface);
    }

    // if the new interface was already recorded, insert rewrites the old data so this deals with both the case of replacing old data and adding new data
    collection_of_nodes_and_triangles.insert(new_interface_id, (new_array_of_nodes, new_array_of_triangles, new_list_of_nodes, new_list_of_triangles));
    let id_of_interface_that_has_been_changed = new_interface_id;

    // update all interfaces recursively
    let (array_of_nodes, array_of_triangles, mut list_of_nodes, list_of_triangles, _, _) = root_interface.helper_recursive_function(1, 1, 
        &collection_of_nodes_and_triangles, A2::zeros((0, 3)), I2::zeros((0, 3)), HashMap::new(), HashMap::new(), new_electric_conductivity, id_of_interface_that_has_been_changed);

    // update which nodes are close to which other nodes
    let copy_of_nodes = list_of_nodes.clone();
    list_of_nodes.par_iter_mut().for_each(|(_node_id, node)| {
        for triangle_id in list_of_triangles.keys() {       // find which triangles are close to this node
            let triangle = list_of_triangles.get(triangle_id).expect("triangle not found in list of nodes");
            node.add_nearby_triangle_unmutable(triangle, closeness_tol, &copy_of_nodes);
        }
    });

    // in this process, electrode status was unchanged

    // return updated data structures
    (list_of_nodes, list_of_triangles, root_interface, array_of_nodes, array_of_triangles)

}

pub fn add_interface_to_parent_dual(mut root_interface: Interface, new_interface: Interface, parent_id: usize,
    root_list_of_nodes: HashMap<usize, NodeDual>, root_list_of_triangles: HashMap<usize, TriangleDual>, new_list_of_nodes: HashMap<usize, NodeDual>, new_list_of_triangles: HashMap<usize, TriangleDual>,
    root_array_of_nodes: &D2, root_array_of_triangles: &I2, new_array_of_nodes: D2, new_array_of_triangles: I2) -> (HashMap<usize, NodeDual>, HashMap<usize, TriangleDual>, Interface, D2, I2) {

    // define constants
    let closeness_tol = problem_inputs::constants::CLOSENESS_TOLERANCE;
    
    // create array_of_nodes/array_of_triangles for each interface
    let mut collection_of_nodes_and_triangles = root_interface.create_array_of_nodes_and_triangles_for_each_interface_dual(root_array_of_nodes, root_array_of_triangles, &root_list_of_nodes, &root_list_of_triangles);

    // check if this new interface already exists within the root interface (are we adding a new interface, or updating an existing interface?)
    let new_interface_id = new_interface.get_id();
    let new_electric_conductivity = new_interface.get_electrical_conductivity();

    // get the number of interfaces (their ids should start at 0 and ascend in order, no integer should be skipped)
    let number_of_interfaces = collection_of_nodes_and_triangles.keys().len();

    // println!("number of interfaces = {:?}", number_of_interfaces);
    if new_interface_id >= number_of_interfaces {
        // new interface, so find the parent and add it to it
        root_interface.add_child_interface(parent_id, new_interface);
    }

    // if the new interface was already recorded, insert rewrites the old data so this deals with both the case of replacing old data and adding new data
    collection_of_nodes_and_triangles.insert(new_interface_id, (new_array_of_nodes, new_array_of_triangles, new_list_of_nodes, new_list_of_triangles));
    let id_of_interface_that_has_been_changed = new_interface_id;

    // update all interfaces recursively
    let (array_of_nodes, array_of_triangles, mut list_of_nodes, list_of_triangles, _, _) = root_interface.helper_recursive_function_dual(1, 1, 
        &collection_of_nodes_and_triangles, D2::zeros((0, 3)), I2::zeros((0, 3)), HashMap::new(), HashMap::new(), new_electric_conductivity, id_of_interface_that_has_been_changed);

    // update which nodes are close to which other nodes
    let copy_of_nodes = list_of_nodes.clone();
    list_of_nodes.par_iter_mut().for_each(|(_node_id, node)| {
        for triangle_id in list_of_triangles.keys() {       // find which triangles are close to this node
            let triangle = list_of_triangles.get(triangle_id).expect("triangle not found in list of nodes");
            node.add_nearby_triangle_unmutable(triangle, closeness_tol, &copy_of_nodes);
        }
    });

    // in this process, electrode status was unchanged


    // return updated data structures
    (list_of_nodes, list_of_triangles, root_interface, array_of_nodes, array_of_triangles)

}

// create an interface (and its corresponding list/array of nodes/triangles from spherical harmonics)
pub fn create_interface_from_spherical_harmonic(center: &A1, spherical_harmonic_coefficients: &A1, electrical_conductivity: Complex64, interface_id: usize, mesh_size: f64) -> (HashMap<usize, Node>, HashMap<usize, Triangle>, A2, I2, Interface) {

    let box_size = problem_inputs::constants::INITIAL_BOX_SIZE;

    // create array of nodes/triangles
    let (array_of_nodes, array_of_triangles) = spherical_harmonic_mesh(mesh_size, A2::from_shape_vec((2, 3), vec![-box_size, -box_size, -box_size, box_size, box_size, box_size]).unwrap(), 
        &center, &spherical_harmonic_coefficients);

    // create list of nodes/triangles
    let (list_of_nodes, list_of_triangles, interface) = 
        create_an_interface_from_array_of_nodes_no_normals_and_approximate_second_fundamental_form(&array_of_nodes, &array_of_triangles, electrical_conductivity, interface_id);

    (list_of_nodes, list_of_triangles, array_of_nodes, array_of_triangles, interface)
}

pub fn update_spherical_harmonic_of_interface(spherical_harmonic_coefficients: &A1, electrical_conductivity: Complex64, interface: &Interface, old_array_of_nodes: A2, old_array_of_triangles: I2) 
    -> (HashMap<usize, Node>, HashMap<usize, Triangle>, A2, I2, Interface) {

    // iterate over array of nodes, which are ordered in terms of their ids
    let number_of_nodes_in_interface = interface.get_number_of_nodes();

    let new_array_of_nodes_m = Mutex::new(A2::zeros((number_of_nodes_in_interface, 3)));

    let nodes_to_consider = interface.get_nodes();
    let min_node_id = nodes_to_consider.iter().min().unwrap().to_owned();

    nodes_to_consider.into_par_iter().for_each(|node_id| {
        let current_node = old_array_of_nodes.slice(s![node_id - 1, ..]).to_owned();            
        let new_node = project_single_node_to_boundary_using_spherical_harmonics(current_node, spherical_harmonic_coefficients);

        // update
        let mut new_array_of_nodes_temp = new_array_of_nodes_m.lock().expect("new array of nodes is being used elsewhere");
        new_array_of_nodes_temp.slice_mut(s![node_id - min_node_id, ..]).assign(&new_node);
        drop(new_array_of_nodes_temp);
    });
    let new_array_of_nodes = new_array_of_nodes_m.into_inner().unwrap();

    // get shifted triangles
    let triangles_to_consider = interface.get_triangles();
    let number_of_triangles_in_interface = interface.get_number_of_triangles();
    let min_triangle_id = triangles_to_consider.iter().min().unwrap().to_owned();

    let mut new_array_of_triangles = old_array_of_triangles.slice(s![(min_triangle_id - 1)..(min_triangle_id + number_of_triangles_in_interface - 1),..]).to_owned();
    new_array_of_triangles = new_array_of_triangles - min_node_id + 1;

    // std::process::exit(0x0100);
    // create list of nodes/triangles
    let (list_of_nodes, list_of_triangles, interface) = 
        create_an_interface_from_array_of_nodes_no_normals_and_approximate_second_fundamental_form(&new_array_of_nodes, &new_array_of_triangles, electrical_conductivity, interface.get_id());

    (list_of_nodes, list_of_triangles, new_array_of_nodes, old_array_of_triangles.clone(), interface)
}

pub fn update_center_of_interface(center_shift: A1, electrical_conductivity: Complex64, interface: &Interface, old_array_of_nodes: A2, old_array_of_triangles: I2) 
    -> (HashMap<usize, Node>, HashMap<usize, Triangle>, A2, I2, Interface) {

    // iterate over array of nodes, which are ordered in terms of their ids
    let number_of_nodes_in_interface = interface.get_number_of_nodes();

    let new_array_of_nodes_m = Mutex::new(A2::zeros((number_of_nodes_in_interface, 3)));

    let nodes_to_consider = interface.get_nodes();
    let min_node_id = nodes_to_consider.iter().min().unwrap().to_owned();

    nodes_to_consider.into_par_iter().for_each(|node_id| {
        let current_node = old_array_of_nodes.slice(s![node_id - 1, ..]).to_owned();            
        let new_node = current_node + &center_shift;

        // update
        let mut new_array_of_nodes_temp = new_array_of_nodes_m.lock().expect("new array of nodes is being used elsewhere");
        new_array_of_nodes_temp.slice_mut(s![node_id - min_node_id, ..]).assign(&new_node);
        drop(new_array_of_nodes_temp);
    });

    let new_array_of_nodes = new_array_of_nodes_m.into_inner().unwrap();

    // get shifted triangles
    let triangles_to_consider = interface.get_triangles();
    let number_of_triangles_in_interface = interface.get_number_of_triangles();
    let min_triangle_id = triangles_to_consider.iter().min().unwrap().to_owned();
    let mut new_array_of_triangles = old_array_of_triangles.slice(s![(min_triangle_id - 1)..(min_triangle_id + number_of_triangles_in_interface - 1),..]).to_owned();
    new_array_of_triangles = new_array_of_triangles - min_node_id + 1;

    // create list of nodes/triangles
    let (list_of_nodes, list_of_triangles, interface) = 
        create_an_interface_from_array_of_nodes_no_normals_and_approximate_second_fundamental_form(&new_array_of_nodes, &new_array_of_triangles, electrical_conductivity, interface.get_id());

    (list_of_nodes, list_of_triangles, new_array_of_nodes, old_array_of_triangles.clone(), interface)
}

#[allow(dead_code)]
fn write_result_into_file(matrix: &A2, result_file_path: &str) {
    let mut file = std::fs::File::create(result_file_path).expect("unable to create file");
    let mut result_string = "".to_string();
    
    let a = matrix.shape();
    for i in 0..a[0] {
        for j in 0..a[1] {
            let data = matrix[[i, j]].to_string();
            result_string.push_str(&data);
            result_string.push_str("\t");
        }
        result_string.push_str("\n");
    }
    std::io::Write::write_all(&mut file, result_string.as_bytes()).expect("Unable to write result");
}

#[allow(dead_code)]
fn temp_check_array(a: &I2, path_name: &str) {
    let mut file = std::fs::File::create(path_name).expect("unable to create file");
    let mut result_string = "".to_string();
    for row in 0..a.shape()[0] {
        for column in 0..a.shape()[1] {
            let data = a[[row, column]].to_string();
            result_string.push_str(&data);
            result_string.push_str("\t");
        }
        result_string.push_str("\n");
    }
    std::io::Write::write_all(&mut file, result_string.as_bytes()).expect("unable to write result");
}