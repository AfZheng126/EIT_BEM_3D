use std::{collections::HashMap, usize};

use libm::sqrt;
use mesh_generator::create_nodes::convert_arrays_to_nodes_and_triangles;
use ndarray::{concatenate, s, Axis};
use ndarray_stats::{DeviationExt, QuantileExt};
use problem_inputs::{distance_functions::{calculate_distance_from_interface, calculate_distance_gradients}, electrode_boundary_specifications::{check_if_on_electrode}, problem_inputs::ProblemInputs};
use structures::{interface::Interface, node::Node, triangle::Triangle, A1, A2, I1, I2};


// refine this the mesh on this interface and its children
pub fn refine_interfaces(only_electrode: bool, all_interfaces: bool, mut a: f64, mut array_of_nodes: A2, mut array_of_triangles: I2, mut list_of_triangles: HashMap<usize, Triangle>, 
    problem_inputs: &ProblemInputs, electrode_boundary_location_value: &A1,
    mut nodes_per_interface: Vec<Vec<usize>>, mut triangles_per_interface: Vec<Vec<usize>>,
    mut electrode_boundary_nodes: Vec<Vec<usize>>, mut electrode_boundary_triangles: Vec<Vec<usize>>, mut interface: Interface) -> 
    (f64, Interface, A2, I2, HashMap<usize, Node>, HashMap<usize, Triangle>, Vec<Vec<usize>>, Vec<Vec<usize>>, Vec<Vec<usize>>, Vec<Vec<usize>>) {


    if only_electrode {
        // check if this interface is the root interface
        if interface.get_id() != 0 {
            panic!("only the root interface has an electrode boundary");
        }
    } else {
        if all_interfaces {
            // first make all children refine their meshes (not considering nested interfaces yet) <- For this, the mesh refinement function should be a function in Interface (but I have not yet decided on how to structure the crates for that)
            panic!("nested interfaces are not yet implemented, just refine only the outer interace as that is the one that has the electrode boundary")
        }
    }

    // get problem inputs
    let interface_id = interface.get_id();
    let interface_type = problem_inputs.get_interface_types();
    let number_of_electrodes = problem_inputs.get_number_of_electrodes();
    let interface_params = problem_inputs.get_interface_params();
    let centers = problem_inputs.get_centers();
    let electrodes_per_layer = problem_inputs.get_electrodes_per_layer();
    let translations = problem_inputs.get_translations_of_layers();

    // get parameters
    let closeness_tol = problem_inputs::constants::CLOSENESS_TOLERANCE;
    let interface_signed_distance = problem_inputs::distance_functions::find_pseudo_distance_function(interface_type[interface_id]);
    a = a / 2.0;

    let distance_epsilon = sqrt(2.22044604925031e-16) * a;

    // refine only this interface
    (array_of_nodes, array_of_triangles, electrode_boundary_nodes, electrode_boundary_triangles, nodes_per_interface, triangles_per_interface, interface) = refine_interface_mesh(
        only_electrode, array_of_nodes, array_of_triangles, electrode_boundary_triangles, electrode_boundary_nodes, &list_of_triangles, interface_params.get(interface_id).expect("invalid interface id"), centers.get(interface_id).expect("invalid interface id"), distance_epsilon, interface_signed_distance, 
        nodes_per_interface, triangles_per_interface, interface);

    // println!("interface nodes: {:?}, nodes per interface: {:?}, triangles per interface: {:?}, array of nodes: {:?}", interface.get_nodes().len(), nodes_per_interface, triangles_per_interface, array_of_nodes.shape()[0]);

    // println!("electrode_boundary_nodes = {:?};", electrode_boundary_nodes);

    // now update the Hashmaps and node/triangle relationships (this only needs to be done once, meaning we don't need to do this for the children nodes)
    let mut list_of_nodes;
    (list_of_nodes, list_of_triangles) = convert_arrays_to_nodes_and_triangles(&array_of_nodes, &array_of_triangles, &interface_params, &centers, &interface_type, &nodes_per_interface);

    // update relations of nodes and triangles
    let copy_of_nodes = list_of_nodes.clone();
    list_of_nodes.iter_mut().for_each(|(node_id, node)| {
        // check which nodes are close to which triangles
        for triangle_id in list_of_triangles.keys() {
            let triangle = list_of_triangles.get(triangle_id).expect("triangle not found in list of nodes");
            node.add_nearby_triangle_unmutable(triangle, closeness_tol, &copy_of_nodes);
        }

        // keep track of the nodes on each electrode
        let mut found = false;
        for electrode_iter in 0..number_of_electrodes {
            let nodes_on_current_electrode_boundary = &electrode_boundary_nodes[electrode_iter];
            if nodes_on_current_electrode_boundary.contains(node_id) {
                node.set_on_electrode((electrode_iter + 1) as u8);
                found = true;
            }
        }

        if number_of_electrodes != 0 {
            if (found == false) && (interface.get_nodes().contains(node_id)) {         // label nodes on outer boundary as in or off the electrode
                let (allowed, result) = check_if_on_electrode(interface_type[interface_id], &node.get_coordinate(), electrode_boundary_location_value, number_of_electrodes, &electrodes_per_layer, &translations);
                if allowed {
                    node.set_on_electrode(result);
                } else {    // this should not happen as otherwise it should have been moved off the electrode boundary in the mesh creation step
                    println!("id: {:?}, coordinate: {:?}", node_id, node.get_coordinate());
                    panic!("something that is on the electrode boundary is not labeled as an electrode node")
                }
            }
        }
    });

    // label which triangles are on the electrode
    list_of_triangles.iter_mut().for_each(|(triangle_id, triangle)| {
        if interface.get_triangles().contains(triangle_id) { // label triangles on outer boundary as in or off the electrode
            let node_ids = triangle.get_nodes();
            let triangle_on_electrode;
            let mut nodes_electrode_status = Vec::new();
            for id in node_ids.clone() {
                let node = list_of_nodes.get(&id).expect("cannot find node id");
                let on_electrode = node.on_electrode();
                nodes_electrode_status.push(on_electrode);
            }
            if nodes_electrode_status.contains(&0) {    // if even one node is off the electrode, then the triangle is not on an electrode
                triangle_on_electrode = 0;
            } else {
                triangle_on_electrode = nodes_electrode_status[0];
                // test check that all nodes are on the same electrode
                let t = nodes_electrode_status[0];
                for k in nodes_electrode_status.clone() {
                    if k != t {
                        println!("on electrode: {:?}", nodes_electrode_status);
                        panic!("something is wrong");
                    }
                }
            }
            triangle.set_if_on_electrode(triangle_on_electrode);
        }
    });

    // return import data
    (a, interface, array_of_nodes, array_of_triangles, list_of_nodes, list_of_triangles, nodes_per_interface, triangles_per_interface, electrode_boundary_nodes, electrode_boundary_triangles)
}

// refines the mesh and returns the arrays of nodes/triangles
fn refine_interface_mesh(only_electrode_boundary: bool, mut array_of_nodes: A2, mut array_of_triangles: I2, mut electrode_boundary_triangles: Vec<Vec<usize>>, mut electrode_boundary_nodes: Vec<Vec<usize>>,
    list_of_triangles: &HashMap<usize, Triangle>, interface_params: &A1, centers: &A1, distance_epsilon: f64, interface_signed_distance: fn(f64, f64, f64, &A1, &A1) -> f64,
    mut nodes_per_interface: Vec<Vec<usize>>, mut triangles_per_interface: Vec<Vec<usize>>, mut interface: Interface) -> (A2, I2, Vec<Vec<usize>>, Vec<Vec<usize>>, Vec<Vec<usize>>, Vec<Vec<usize>>, Interface) {
    
    let interface_id = interface.get_id();

    if only_electrode_boundary && (interface_id != 0) {
        // return info as there is nothing to refine
        return (array_of_nodes, array_of_triangles, electrode_boundary_nodes, electrode_boundary_triangles, nodes_per_interface, triangles_per_interface, interface);
    }

    println!("refining mesh on interface {:?} using mid points", interface_id);
    
    let node_id_before_refinement = array_of_nodes.shape()[0];  // know how many nodes there were before
    let number_of_electrodes = electrode_boundary_nodes.len();

    // first pass to see which triangles to refine and which edges to split 
    let mut edges_to_split: HashMap<(usize, usize), bool> = HashMap::new();
    let mut triangles_to_refine = std::collections::HashSet::new();

    // iterate through the triangles
    list_of_triangles.iter().for_each(|(triangle_id, triangle)| {   // iterate through triangles
        // iterate through each electrode to find which electrode the triangle is a boundary of
        let mut should_refine_triangle = false;
        if only_electrode_boundary {
            for i in 0..number_of_electrodes {
                if electrode_boundary_triangles[i].contains(triangle_id) {
                    should_refine_triangle = true;
                    break;
                }
            }
        } else {
            should_refine_triangle = true;
        }

        // check if we can refine the triangle
        if should_refine_triangle && (interface.get_triangles().contains(triangle_id)) {
            let nodes = triangle.get_nodes();
            triangles_to_refine.insert(*triangle_id);

            // Global refinement: split all 3 edges
            let edge_0 = if nodes[0] < nodes[1] { (nodes[0], nodes[1]) } else { (nodes[1], nodes[0]) };
            let edge_1 = if nodes[1] < nodes[2] { (nodes[1], nodes[2]) } else { (nodes[2], nodes[1]) };
            let edge_2 = if nodes[2] < nodes[0] { (nodes[2], nodes[0]) } else { (nodes[0], nodes[2]) };
            edges_to_split.insert(edge_0, true);
            edges_to_split.insert(edge_1, true);
            edges_to_split.insert(edge_2, true);
        }
    });
    // Make sure neighbors split marked edges
    let mut changed = true;
    while changed {
        changed = false;
        list_of_triangles.iter().for_each(|(triangle_id, triangle)| {
            if !triangles_to_refine.contains(triangle_id) {
                let nodes = triangle.get_nodes();
                let edge_0 = if nodes[0] < nodes[1] { (nodes[0], nodes[1]) } else { (nodes[1], nodes[0]) };
                let edge_1 = if nodes[1] < nodes[2] { (nodes[1], nodes[2]) } else { (nodes[2], nodes[1]) };
                let edge_2 = if nodes[2] < nodes[0] { (nodes[2], nodes[0]) } else { (nodes[0], nodes[2]) };

                let split_0 = edges_to_split.contains_key(&edge_0);
                let split_1 = edges_to_split.contains_key(&edge_1);
                let split_2 = edges_to_split.contains_key(&edge_2);

                let num_splits = (split_0 as u8) + (split_1 as u8) + (split_2 as u8);

                if num_splits > 0 {
                    triangles_to_refine.insert(*triangle_id);
                }
                if num_splits == 2 {
                    changed = true;
                    // if splitting two edges, the third edge also needs to be split
                    edges_to_split.insert(edge_0, true);
                    edges_to_split.insert(edge_1, true);
                    edges_to_split.insert(edge_2, true);
                }
            }
        });
    }    

    // Pass 2: Split the edges efficiently 
    let mut current_new_node_id = node_id_before_refinement + 1; // id for new node that we create
    let mut current_new_triangle_id = list_of_triangles.len() + 1;

    let triangles_to_process: Vec<usize> = triangles_to_refine.into_iter().collect();
    for triangle_id in triangles_to_process {
        // Re-fetch the triangle as it might have been modified
        let triangle = list_of_triangles.get(&triangle_id).expect("unable to find triangle");
        let nodes = triangle.get_nodes();

        // Determine which local edges are split
        let edge_0 = if nodes[0] < nodes[1] { (nodes[0], nodes[1]) } else { (nodes[1], nodes[0]) };
        let edge_1 = if nodes[1] < nodes[2] { (nodes[1], nodes[2]) } else { (nodes[2], nodes[1]) };
        let edge_2 = if nodes[2] < nodes[0] { (nodes[2], nodes[0]) } else { (nodes[0], nodes[2]) };

        let split_0 = edges_to_split.contains_key(&edge_0);
        let split_1 = edges_to_split.contains_key(&edge_1);
        let split_2 = edges_to_split.contains_key(&edge_2);

        let num_splits = (split_0 as u8) + (split_1 as u8) + (split_2 as u8);

        // println!("num splits = {:?}", num_splits);
        if num_splits == 0 {
            continue;
        }

        // Fetch/compute all midpoints (we project them for all 3, but only use the ones we need)
        let mut mid_points = triangle.get_points_for_refinement_array_version(&array_of_nodes);
        mid_points = project_mid_points_to_boundary(mid_points, interface_params, centers, interface_signed_distance, distance_epsilon, 20);

        // Only add the midpoints that were actually split to the interface and node lists
        let mut actual_mid_points = Vec::new();
        if split_0 { actual_mid_points.extend_from_slice(mid_points.row(0).to_slice().unwrap()); }
        if split_1 { actual_mid_points.extend_from_slice(mid_points.row(1).to_slice().unwrap()); }
        if split_2 { actual_mid_points.extend_from_slice(mid_points.row(2).to_slice().unwrap()); }
        let actual_mid_points_array = A2::from_shape_vec((num_splits as usize, 3), actual_mid_points).expect("failed to reshape midpoints");
        // println!("actual mid points = {:?}", actual_mid_points_array);

        // println!("projecting mid points = {:?}, {:?}, {:?}", node_id_before_refinement, current_new_node_id, array_of_nodes.shape());

        let mid_point_ids;
        let mut new_node_ids;
        (array_of_nodes, mid_point_ids, current_new_node_id, new_node_ids) = record_mid_points(actual_mid_points_array.clone(), array_of_nodes.clone(), node_id_before_refinement, current_new_node_id);
        nodes_per_interface[interface_id].append(&mut new_node_ids);
        interface.add_nodes(mid_point_ids.clone());

        let mut which_electrode = 0;
        for i in 0..number_of_electrodes {
            if electrode_boundary_triangles[i].contains(&triangle_id) {
                which_electrode = i;
                break;
            }
        }
        // println!("mid points made");

        // depending on if the nodes are on the electrode, 
        let mut edge_midpoints: [Option<usize>; 3] = [None; 3];
        let mut id_idx = 0;
        if split_0 { edge_midpoints[0] = Some(mid_point_ids[id_idx]); id_idx += 1; }
        if split_1 { edge_midpoints[1] = Some(mid_point_ids[id_idx]); id_idx += 1; }
        if split_2 { edge_midpoints[2] = Some(mid_point_ids[id_idx]); }
        let mut which_electrode_each_node_and_mid_point_is_on = HashMap::new();
        // println!("edge mid points = {:?}", edge_midpoints);

        // first check the current triangle nodes
        for node_id in &nodes {
            for j in 0..number_of_electrodes {
                if electrode_boundary_nodes[j].contains(node_id) {
                    which_electrode_each_node_and_mid_point_is_on.insert(*node_id, j);
                    break;
                }
            }
        }

        if which_electrode > 0 {
            // iterate over the new midpoints and check 
            if let Some(m_id) = edge_midpoints[0] {
                if electrode_boundary_nodes[which_electrode].contains(&nodes[0]) && electrode_boundary_nodes[which_electrode].contains(&nodes[1]) {
                    if !electrode_boundary_nodes[which_electrode].contains(&m_id) {
                        electrode_boundary_nodes[which_electrode].push(m_id);
                        which_electrode_each_node_and_mid_point_is_on.insert(m_id, which_electrode);
                    }
                }
            }
            if let Some(m_id) = edge_midpoints[1] {
                if electrode_boundary_nodes[which_electrode].contains(&nodes[1]) && electrode_boundary_nodes[which_electrode].contains(&nodes[2]) {
                    if !electrode_boundary_nodes[which_electrode].contains(&m_id) {
                        electrode_boundary_nodes[which_electrode].push(m_id);
                        which_electrode_each_node_and_mid_point_is_on.insert(m_id, which_electrode);
                    }
                }
            }
            if let Some(m_id) = edge_midpoints[2] {
                if electrode_boundary_nodes[which_electrode].contains(&nodes[2]) && electrode_boundary_nodes[which_electrode].contains(&nodes[0]) {
                    if !electrode_boundary_nodes[which_electrode].contains(&m_id) {
                        electrode_boundary_nodes[which_electrode].push(m_id);
                        which_electrode_each_node_and_mid_point_is_on.insert(m_id, which_electrode);
                    }
                }
            }
        }
        // println!("which electrode = {:?}, hashmap = {:?}", which_electrode, which_electrode_each_node_and_mid_point_is_on);

        // Construct the optimal split based on how many edges are split and also record whether the new triangles are on the electrode boundary
        // if any of its vertices is on an electrode boundary, then that triangle is on the same electrode boundary so append it to the correct electrode_boundary_triangles[k].
        let mut new_triangles: Vec<[usize; 3]> = Vec::new();
        let mut new_triangle_on_which_electrode = Vec::new();
        match num_splits {
            1 => {
                // Split into 2 triangles
                if split_0 {
                    let m0 = edge_midpoints[0].unwrap();
                    let t1 = [nodes[0], m0, nodes[2]];
                    let t2 = [m0, nodes[1], nodes[2]];
                    new_triangle_on_which_electrode.push(get_electrode_for_triangle(&t1, &which_electrode_each_node_and_mid_point_is_on));
                    new_triangle_on_which_electrode.push(get_electrode_for_triangle(&t2, &which_electrode_each_node_and_mid_point_is_on));
                    new_triangles.push(t1);
                    new_triangles.push(t2);
                } else if split_1 {
                    let m1 = edge_midpoints[1].unwrap();
                    let t1 = [nodes[1], m1, nodes[0]];
                    let t2 = [m1, nodes[2], nodes[0]];
                    new_triangle_on_which_electrode.push(get_electrode_for_triangle(&t1, &which_electrode_each_node_and_mid_point_is_on));
                    new_triangle_on_which_electrode.push(get_electrode_for_triangle(&t2, &which_electrode_each_node_and_mid_point_is_on));
                    new_triangles.push(t1);
                    new_triangles.push(t2);
                } else {
                    let m2 = edge_midpoints[2].unwrap();
                    let t1 = [nodes[2], m2, nodes[1]];
                    let t2 = [m2, nodes[0], nodes[1]];
                    new_triangle_on_which_electrode.push(get_electrode_for_triangle(&t1, &which_electrode_each_node_and_mid_point_is_on));
                    new_triangle_on_which_electrode.push(get_electrode_for_triangle(&t2, &which_electrode_each_node_and_mid_point_is_on));
                    new_triangles.push(t1);
                    new_triangles.push(t2);
                }
            }
            2 => {
                // This should technically be unreachable due to the propagation loop,
                // but we leave it as a safeguard. If hit, do a 3-way split.
                if !split_0 {
                    let m1 = edge_midpoints[1].unwrap();
                    let m2 = edge_midpoints[2].unwrap();
                    let t1 = [nodes[1], m1, m2];
                    let t2 = [nodes[1], m2, nodes[0]];
                    let t3 = [m1, nodes[2], m2];
                    new_triangle_on_which_electrode.push(get_electrode_for_triangle(&t1, &which_electrode_each_node_and_mid_point_is_on));
                    new_triangle_on_which_electrode.push(get_electrode_for_triangle(&t2, &which_electrode_each_node_and_mid_point_is_on));
                    new_triangle_on_which_electrode.push(get_electrode_for_triangle(&t3, &which_electrode_each_node_and_mid_point_is_on));
                    new_triangles.push(t1);
                    new_triangles.push(t2);
                    new_triangles.push(t3);
                } else if !split_1 {
                    let m0 = edge_midpoints[0].unwrap();
                    let m2 = edge_midpoints[2].unwrap();
                    let t1 = [nodes[0], m0, m2];
                    let t2 = [nodes[0], m2, nodes[1]];
                    let t3 = [m0, nodes[2], m2];
                    new_triangle_on_which_electrode.push(get_electrode_for_triangle(&t1, &which_electrode_each_node_and_mid_point_is_on));
                    new_triangle_on_which_electrode.push(get_electrode_for_triangle(&t2, &which_electrode_each_node_and_mid_point_is_on));
                    new_triangle_on_which_electrode.push(get_electrode_for_triangle(&t3, &which_electrode_each_node_and_mid_point_is_on));
                    new_triangles.push(t1);
                    new_triangles.push(t2);
                    new_triangles.push(t3);
                } else {
                    let m0 = edge_midpoints[0].unwrap();
                    let m1 = edge_midpoints[1].unwrap();
                    let t1 = [nodes[1], m1, m0];
                    let t2 = [nodes[1], m0, nodes[2]];
                    let t3 = [m1, nodes[0], m0];
                    new_triangle_on_which_electrode.push(get_electrode_for_triangle(&t1, &which_electrode_each_node_and_mid_point_is_on));
                    new_triangle_on_which_electrode.push(get_electrode_for_triangle(&t2, &which_electrode_each_node_and_mid_point_is_on));
                    new_triangle_on_which_electrode.push(get_electrode_for_triangle(&t3, &which_electrode_each_node_and_mid_point_is_on));
                    new_triangles.push(t1);
                    new_triangles.push(t2);
                    new_triangles.push(t3);
                }
            }
            3 => {
                // Standard 1-to-4 split
                let m0 = edge_midpoints[0].unwrap();
                let m1 = edge_midpoints[1].unwrap();
                let m2 = edge_midpoints[2].unwrap();
                let t1 = [nodes[0], m0, m2];
                let t2 = [m0, nodes[1], m1];
                let t3 = [m2, m1, nodes[2]];
                let t4 = [m0, m1, m2];
                new_triangle_on_which_electrode.push(get_electrode_for_triangle(&t1, &which_electrode_each_node_and_mid_point_is_on));
                new_triangle_on_which_electrode.push(get_electrode_for_triangle(&t2, &which_electrode_each_node_and_mid_point_is_on));
                new_triangle_on_which_electrode.push(get_electrode_for_triangle(&t3, &which_electrode_each_node_and_mid_point_is_on));
                new_triangle_on_which_electrode.push(get_electrode_for_triangle(&t4, &which_electrode_each_node_and_mid_point_is_on));
                new_triangles.push(t1);
                new_triangles.push(t2);
                new_triangles.push(t3);
                new_triangles.push(t4);
            }
            _ => unreachable!(),
        }
        let number_of_new_triangles = new_triangles.len();

        // println!("updating structures");
        // --- Update Data Structures ---
        // Replace old triangle with first new one
        if new_triangle_on_which_electrode[0] == 0 {
            electrode_boundary_triangles[which_electrode].retain(|&x| x != triangle_id); // remove the element triangle_id as it is no longer on the boundary
        }
        let replacement_triangle = I1::from_vec(new_triangles[0].to_vec());
        array_of_triangles.slice_mut(s![triangle_id - 1, ..]).assign(&replacement_triangle);
        // add the other new triangles
        for i in 1..number_of_new_triangles {
            let new_triangle = I2::from_shape_vec((1, 3), new_triangles[i].to_vec()).expect("unable to create triangle");
            array_of_triangles = concatenate(Axis(0),&[array_of_triangles.view(), new_triangle.view()]).expect("cannot concatenate new triangles");

            if new_triangle_on_which_electrode[i] > 0 {
                electrode_boundary_triangles[new_triangle_on_which_electrode[i]].push(current_new_triangle_id);
            }

            interface.add_triangles(vec![current_new_triangle_id]);
            triangles_per_interface[interface_id].push(current_new_triangle_id);
            current_new_triangle_id += 1;
        }
    }

    // return info
    (array_of_nodes, array_of_triangles, electrode_boundary_nodes, electrode_boundary_triangles, nodes_per_interface, triangles_per_interface, interface)
}

fn get_electrode_for_triangle(node_ids: &[usize; 3], which_electrode_each_node_and_mid_point_is_on: &HashMap<usize, usize>) -> usize {
    // Count how many nodes belong to each electrode
    let mut electrode_counts: HashMap<usize, usize> = HashMap::new();

    for i in 0..3 {
        let node_id = node_ids[i];
        // Default to 0 (not on any electrode) if the node is not in the map
        let electrode = *which_electrode_each_node_and_mid_point_is_on
            .get(&node_id)
            .unwrap_or(&0);

        if electrode > 0 {
            *electrode_counts.entry(electrode).or_insert(0) += 1;
        }
    }

    // Collect all electrodes that this triangle lies on (>= 2 nodes on that electrode)
    let matching_electrodes: Vec<usize> = electrode_counts
        .into_iter()
        .filter(|&(_, count)| count >= 2)
        .map(|(electrode, _)| electrode)
        .collect();

    match matching_electrodes.len() {
        0 => 0, // Not on any electrode boundary
        1 => matching_electrodes[0], // Exactly one electrode, which is valid
        _ => panic!(
            "Triangle with nodes {:?} lies on multiple electrode boundaries: {:?}. This should not happen.",
            node_ids, matching_electrodes
        ),
    }
}

pub(crate) fn project_mid_points_to_boundary(mut mid_points: A2, interface_params: &A1, centers: &A1, interface_signed_distance: fn(f64, f64, f64, &A1, &A1) -> f64, distance_epsilon: f64, max_iter: usize) -> A2 {
    let tol = problem_inputs::constants::DISTANCE_TOL;

    let number_of_nodes = mid_points.shape()[0];

    let mut convergence_criteria = false;
    let mut current_iteration = 1;
    while convergence_criteria != true {
        let prev_nodes = mid_points.clone();
        // bring all points near the electrode boundary back to the interface, only moving in the orthogonal direction (with respect to their direction from the electrode boundary)
        let distance_from_interface = calculate_distance_from_interface(&mid_points, interface_params, centers, interface_signed_distance);
        // calculate numerical gradients
        let (distance_gradient_x, distance_gradient_y, distance_gradient_z) =
            calculate_distance_gradients(&mid_points, distance_epsilon, interface_params, centers, interface_signed_distance);
        let distance_gradient_l2_norm_squared = distance_gradient_x.mapv(|x| x.powi(2))
            + distance_gradient_y.mapv(|x| x.powi(2))
            + distance_gradient_z.mapv(|x| x.powi(2));

        // project back to interface boundary
        mid_points = mid_points - concatenate(Axis(1), &[
            (&distance_from_interface * distance_gradient_x / &distance_gradient_l2_norm_squared).to_shape((number_of_nodes, 1)).expect("unable to change shape").view(),
            (&distance_from_interface * distance_gradient_y / &distance_gradient_l2_norm_squared).to_shape((number_of_nodes, 1)).expect("unable to change shape").view(),
            (&distance_from_interface * distance_gradient_z / &distance_gradient_l2_norm_squared).to_shape((number_of_nodes, 1)).expect("unable to change shape").view()
        ]).unwrap();

        if (current_iteration >= max_iter) || (&mid_points - &prev_nodes).mapv(|v| v.powi(2)).sum_axis(Axis(1)).max().unwrap()< &tol {
            convergence_criteria = true;
        }
        current_iteration += 1;
    }
    mid_points
}

// add new midpoint unless it is already in the array of nodes
// return mid point ids in order of [m12, m23, m31]
fn record_mid_points(mid_points: A2, mut array_of_nodes: A2, node_id_before_refinement: usize, mut current_new_node_id: usize) -> (A2, Vec<usize>, usize, Vec<usize>) {
    let num_mid_points = mid_points.shape()[0];

    // Pre-extract the rows into an owned Vec for easy iteration
    let mut mid_points_vec = Vec::with_capacity(num_mid_points);
    for i in 0..num_mid_points {
        mid_points_vec.push(mid_points.slice(s![i, ..]).to_owned());
    }

    // Initialize tracking vectors dynamically
    let mut list_of_new_nodes = Vec::new();
    let mut mid_point_ids = vec![0; num_mid_points];
    let mut found_points = vec![false; num_mid_points];
    
    let tol = problem_inputs::constants::TOL_FOR_SIMILAR_NODES;

    // Check if the midpoints are already included in the existing nodes
    for row_iter in node_id_before_refinement..array_of_nodes.shape()[0] {
        let point = array_of_nodes.slice(s![row_iter, ..]).to_owned();
        
        for i in 0..num_mid_points {
            if !found_points[i] 
                && mid_points_vec[i].l2_dist(&point).expect("cannot calculate l2 distance") < tol 
            {
                mid_point_ids[i] = row_iter + 1;
                found_points[i] = true;
            }
        }
        
        // If all midpoints have been found, we can stop searching
        if found_points.iter().all(|&x| x) {
            break;
        }
    }

    // Add any midpoints that were not found as new nodes
    for i in 0..num_mid_points {
        if !found_points[i] {
            mid_point_ids[i] = current_new_node_id;
            
            let new_point = mid_points_vec[i].to_shape((1, 3)).expect("cannot change shape");
            array_of_nodes = concatenate(Axis(0), &[array_of_nodes.view(), new_point.view()])
                .expect("cannot concatenate new nodes");
                
            list_of_new_nodes.push(current_new_node_id);
            current_new_node_id += 1;
        }
    }

    (array_of_nodes, mid_point_ids, current_new_node_id, list_of_new_nodes)
}

