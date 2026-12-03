use core::f64;
use std::{collections::HashMap, f64::{consts::PI, INFINITY}};

use libm::sqrt;
use ndarray::{concatenate, s, Axis};
use ndarray_stats::{DeviationExt, QuantileExt};

use queues::{IsQueue, Queue};
use rayon::iter::{IntoParallelRefMutIterator, ParallelIterator};
use structures::{node::Node, triangle::Triangle, utils::{sort, unique_output_matrix}};
use problem_inputs::{
    distance_functions::{calculate_distance_from_interface, calculate_distance_gradients_analytically}, 
    electrode_boundary_specifications::{calculate_distance_from_electrode_boundary, calculate_distance_from_electrode_boundary_gradient, find_electrode_boundary_function}
};

use crate::{create_nodes::convert_arrays_to_nodes_and_triangles_only_one_interface, mk2t::mk2t, trisurfup::update_triangles, uniform::h_uniform, A1, A2, I1, I2};

// given all the nodes, find which nodes are on the boundary, and refine the triangles that contain them
pub(crate) fn find_electrode_boundary(mut array_of_nodes: A2, mut array_of_triangles: I2, list_of_nodes: HashMap<usize, Node>, list_of_triangles: HashMap<usize, Triangle>, number_of_nodes_on_electrode: Vec<usize>, 
        centers: &A1, interface_type: usize, interface_params: &A1, interface_signed_distance: fn(f64, f64, f64, &A1, &A1) -> f64, 
        interface_normal_function:fn(f64, f64, f64, &A1, &A1) -> A1, initial_edge_length: f64, electrode_boundary_location_value: &A1, electrodes_per_layer: &Vec<usize>, translations: &Vec<f64>) 
        -> (A2, I2, Vec<Vec<usize>>, Vec<Vec<usize>>) {
    let number_of_nodes = list_of_nodes.len();
    
    // println!("number of electrodes = {:?}", number_of_nodes_on_electrode.len());

    let number_of_electrode_boundaries = number_of_nodes_on_electrode.len();
    let number_of_nodes_on_electrode = I1::from_vec(number_of_nodes_on_electrode);
    let total_number_of_electrode_nodes = number_of_nodes_on_electrode.sum();
    let mut current_electrode_start = number_of_nodes - total_number_of_electrode_nodes + 1;

    // find which nodes are on the boundary
    let mut _boundary_nodes = Vec::new();
    let mut boundary_nodes_on_each_electrode = Vec::new();
    for electrode_iter in 0..number_of_electrode_boundaries { // iterate through the separate electrodes
        let number_of_nodes_on_current_electrode = number_of_nodes_on_electrode[electrode_iter];
        let mut temp = Vec::new();
        _boundary_nodes.push(current_electrode_start);
        let electrode_start = current_electrode_start;
        temp.push(current_electrode_start);
        for _ in 0..number_of_nodes_on_current_electrode - 1 { // iterate through the fixed nodes on the electrode
            let mut path = connect_nodes_with_weights(&list_of_nodes, current_electrode_start, current_electrode_start + 1).expect("unable to find path");
            _boundary_nodes.append(&mut path.clone());
            temp.append(&mut path);
            current_electrode_start += 1;
        }

        // connect last node to the start
        let mut path = connect_nodes_with_weights(&list_of_nodes, current_electrode_start, electrode_start).expect("unable to find path");
        path.pop();
        _boundary_nodes.append(&mut path.clone());
        temp.append(&mut path);
        
        // move to next electrode
        current_electrode_start += 1;
        boundary_nodes_on_each_electrode.push(temp);
    }

    // iterate through triangles and if they contain a node that is on the electrode boundary, label it as a triangle on the boundary (these actions do not move any of the nodes)
    (_boundary_nodes, boundary_nodes_on_each_electrode, _) = find_boundary_triangles(_boundary_nodes, boundary_nodes_on_each_electrode, &list_of_triangles);
    // this has removed some nodes from the boundary, so run it again to filter out the triangles that are no longer on the boundary
    (_boundary_nodes, boundary_nodes_on_each_electrode, _) = find_boundary_triangles(_boundary_nodes, boundary_nodes_on_each_electrode, &list_of_triangles);
    
    // println!("applying force");
    // now apply forces that force the electrode boundary to actually be on the user specified boundary ---------------------------------------------
    // iterate through the different layers
    let number_of_layers = electrodes_per_layer.len();
    let mut electrode_iter = 0;
    for j in 0..number_of_layers {
        let number_of_electrodes_on_current_layer = electrodes_per_layer[j];
        let angles = -A1::linspace(0.0, 2.0 * PI, number_of_electrodes_on_current_layer + 1);

        // iterate through the electrodes in this layer
        for i in 0..number_of_electrodes_on_current_layer {
            // println!("layer {:?}, electrode {:?}", j, i);
            let electrode_boundary_distance = find_electrode_boundary_function(interface_type, i+1);
            
            (array_of_nodes, array_of_triangles) = move_nodes_to_get_electrode_boundary(array_of_nodes, array_of_triangles, initial_edge_length, electrode_boundary_distance, centers, interface_params, interface_signed_distance, 
                interface_normal_function, &boundary_nodes_on_each_electrode[electrode_iter], &list_of_nodes, electrode_boundary_location_value, angles[i], -translations[j]);  // negative as it is moving it back
            electrode_iter += 1;
        }
    }

    // println!("finding which triangles are close to which nodes");
    // re-find which triangles are close to which nodes so we can find a path that connects the electrode points
    let (mut list_of_nodes, list_of_triangles) = convert_arrays_to_nodes_and_triangles_only_one_interface(&array_of_nodes, &array_of_triangles, interface_params, centers, interface_type);
    // find which triangles are close to which nodes
    let copy_of_nodes = list_of_nodes.clone();
    list_of_nodes.par_iter_mut().for_each(|(_node_id, node)| {
        for triangle_id in list_of_triangles.keys() {
            let triangle = list_of_triangles.get(triangle_id).expect("triangle not found in list of triangles");
            node.add_nearby_triangle_unmutable(triangle, 0.0005, &copy_of_nodes);
        }
    });

    // println!("finding full path");
    let mut boundary_nodes_on_each_electrode = find_full_electrode_boundary_path(&boundary_nodes_on_each_electrode, &list_of_nodes);
    let triangle_ids_on_each_electrode_boundary ;
    (_boundary_nodes, boundary_nodes_on_each_electrode, triangle_ids_on_each_electrode_boundary) = find_boundary_triangles(_boundary_nodes, boundary_nodes_on_each_electrode, &list_of_triangles);


    // crate::write_result_into_file(&array_of_nodes, "nodes.txt");
    // crate::temp_check_array(&array_of_triangles, "triangles.txt");

    // project electrode boundary nodes onto the electrode boundary
    let distance_epsilon = sqrt(2.22044604925031e-16) * initial_edge_length;
    let mut electrode_iter = 0;
    for j in 0..number_of_layers {
        let number_of_electrodes_on_current_layer = electrodes_per_layer[j];
        let angles = -A1::linspace(0.0, 2.0 * PI, number_of_electrodes_on_current_layer + 1);

        for i in 0..number_of_electrodes_on_current_layer {
            let electrode_boundary_distance = find_electrode_boundary_function(interface_type, i+1);
            array_of_nodes = project_electrode_boundary_nodes_onto_electrode_boundary(array_of_nodes, electrode_boundary_distance, electrode_boundary_location_value, angles[i], -translations[j], &boundary_nodes_on_each_electrode[electrode_iter], distance_epsilon);
            electrode_iter += 1;
        }
    }

    array_of_nodes = project_nodes_back_onto_interface(array_of_nodes, interface_params, centers, interface_signed_distance, distance_epsilon, 
        10, interface_normal_function);

    // crate::write_result_into_file(&array_of_nodes, "nodes.txt");
    // crate::temp_check_array(&array_of_triangles, "triangles.txt");

    (array_of_nodes, array_of_triangles, boundary_nodes_on_each_electrode, triangle_ids_on_each_electrode_boundary)
}

fn find_full_electrode_boundary_path(boundary_nodes_on_each_electrode: &Vec<Vec<usize>>, list_of_nodes: &HashMap<usize, Node>) -> Vec<Vec<usize>> {
    // find which nodes are on the boundary
    let mut new_boundary_nodes_on_each_electrode = Vec::new();

    let number_of_electrode_boundaries = boundary_nodes_on_each_electrode.len();
    for electrode_iter in 0..number_of_electrode_boundaries { // iterate through the separate electrodes
        let current_electrode_boundary_nodes = boundary_nodes_on_each_electrode[electrode_iter].clone();
        let number_of_nodes_on_current_electrode = current_electrode_boundary_nodes.len();
        let mut temp = Vec::new();
        temp.push(current_electrode_boundary_nodes[0]);
        for next_node_iter in 1..number_of_nodes_on_current_electrode { // iterate through the fixed nodes on the electrode
            let mut path = connect_nodes_with_weights(list_of_nodes, current_electrode_boundary_nodes[next_node_iter - 1], current_electrode_boundary_nodes[next_node_iter]).expect("unable to find path");
            temp.append(&mut path);
        }

        // connect last node to the start
        let mut path = connect_nodes_with_weights(&list_of_nodes, current_electrode_boundary_nodes[number_of_nodes_on_current_electrode - 1], current_electrode_boundary_nodes[0]).expect("unable to find path");
        path.pop();
        temp.append(&mut path);
        
        new_boundary_nodes_on_each_electrode.push(temp);
    }
    new_boundary_nodes_on_each_electrode
}

fn connect_nodes_with_weights(list_of_nodes: &HashMap<usize, Node>, start_node_id: usize, end_node_id: usize) -> Result<Vec<usize>, String> {
    // create priority queue
    let mut queue = Queue::new();
    let _ = queue.add(start_node_id);

    // store best path between start node and other nodes
    let mut distances = HashMap::new();
    distances.insert(start_node_id, 0.0);    

    let mut previous_nodes: HashMap<usize, usize> = HashMap::new();     // keeps track of which nodes lead to which nodes

    let mut current_node_id;
    while queue.size() != 0 {
        current_node_id = queue.remove().expect("queue is empty");
        // println!("current node: {:?}", current_node_id);

        // check if we have reached the end node
        if current_node_id == end_node_id {
            // println!("current_node_id: {:?}", current_node_id);

            // return the shortest path
            // println!("shortest path: {:?}", reconstruct_path(&previous_nodes, start_node_id, end_node_id));
            return Ok(reconstruct_path(&previous_nodes, start_node_id, end_node_id));
        }
        
        // explore the neighbors
        let neighboring_nodes = list_of_nodes.get(&current_node_id).expect("unable to find node").get_neighbors();
        // println!("neighbors: {:?}", neighboring_nodes);
        neighboring_nodes.into_iter().for_each(|neighbor_id| {
            // the cost is the distance between the current node to the neighbor + the distance from the start to the current node 
            let cost = cost_of_path(list_of_nodes, current_node_id, neighbor_id) + distances.get(&current_node_id).unwrap(); 

            // make keys symmetric
            let key = neighbor_id;

            // consider the new path if it is better than the previous one
            if distances.contains_key(&key) {
                if distances.get(&key).unwrap() > &cost {
                    // println!("found a better path to {:?} via {:?} with cost {:?}", neighbor_id, current_node_id, cost);
                    if let Some(x) = distances.get_mut(&key) {
                        *x = cost;
                    }
                    *previous_nodes.entry(neighbor_id).or_insert(0) = current_node_id;
                    queue.add(neighbor_id).expect("cannot add neighbor id");
                }
            } else {
                // println!("found a path to {:?} with cost {:?}", neighbor_id, cost);
                distances.insert(key, cost);
                *previous_nodes.entry(neighbor_id).or_insert(0) = current_node_id;
                queue.add(neighbor_id).expect("cannot add neighbor id");
            }
        });
        // println!("distances: {:?}", distances);
        // println!("queue: {:?}\n", queue);
    }

    Err(format!("no path could be found for start: {}, end: {}", start_node_id, end_node_id))
}

// cost of path is length
fn cost_of_path(list_of_nodes: &HashMap<usize, Node>, node_1_id: usize, node_2_id: usize) -> f64{
    let node_1 = list_of_nodes.get(&node_1_id).expect("cannot find node id").get_coordinate();
    let node_2 = list_of_nodes.get(&node_2_id).expect("cannot find node id").get_coordinate();
    node_1.l2_dist(&node_2).expect("cannot calculate l2 distance")
}

fn reconstruct_path(previous_nodes: &HashMap<usize, usize>, start_node_id: usize, end_node_id: usize) -> Vec<usize> {
    let mut path = Vec::new();
    let mut current_node_id = end_node_id;

    while current_node_id != start_node_id {
        path.insert(0, current_node_id);
        if previous_nodes.contains_key(&current_node_id) {
            current_node_id = *previous_nodes.get(&current_node_id).unwrap();
        } else {
            panic!("no path could be re-constructed");
        }
    }
    path // does not include start node id
}

// move nodes to define the electrode boundary
fn move_nodes_to_get_electrode_boundary(mut array_of_nodes: A2, mut array_of_triangles: I2, initial_edge_length: f64, electrode_boundary_distance_function: fn(f64, f64, f64, &A1, f64, f64) -> f64,
    centers: &A1, interface_params: &A1, interface_signed_distance: fn(f64, f64, f64, &A1, &A1) -> f64, 
    interface_normal_function:fn(f64, f64, f64, &A1, &A1) -> A1, list_of_electrode_boundary_nodes: &Vec<usize>, 
    list_of_nodes: &HashMap<usize, Node>, boundary_location_value: &A1, angle: f64, translation: f64) -> (A2, I2) {
    let f_scale = problem_inputs::constants::F_SCALE;
    let ttol = problem_inputs::constants::TTOL;
    let scaling_factor = problem_inputs::constants::SCALING_FACTOR;
    let distance_tol = problem_inputs::constants::DISTANCE_TOL;
    let distance_epsilon = sqrt(2.22044604925031e-16) * initial_edge_length;

    // first get desired lengths of edges
    let p_old = A2::from_elem((array_of_nodes.shape()[0], 3), INFINITY);
    let mut bars= I2::zeros((1,1)); // bad initiliazation
    // check for large movements
    if (&array_of_nodes - &p_old).mapv(|v| v.powi(2)).sum_axis(Axis(1)).mapv(|v| sqrt(v) / initial_edge_length).max().unwrap() > &ttol {

        // describe each bar by a unique pair of nodes
        bars = concatenate(Axis(0), &[
                array_of_triangles.slice(s![.., 1..]).view(),
                array_of_triangles.slice(s![..,..;-2]).view(),
                array_of_triangles.slice(s![.., ..2]).view(),]).expect("cannot concatenate");
        bars = sort(bars);
        bars = unique_output_matrix(&bars);
    }

    // plan to move mesh points based on bar lengths L and forces F
    let mut bar_vectors = A2::zeros((bars.shape()[0], 3));
    for k in 0..bars.shape()[0] {
        // iterate through rows of bars
        let temp: A1 = array_of_nodes.slice(s![bars[[k, 0]] - 1, ..]).to_owned()
            - array_of_nodes.slice(s![bars[[k, 1]] - 1, ..]);
        bar_vectors.slice_mut(s![k, ..]).assign(&temp);
    }
    let bar_lengths = bar_vectors.clone().mapv(|x| x.powi(2)).sum_axis(Axis(1)).mapv(|x| x.sqrt());

    // create nodes for h_bars
    let mut h_nodes = A2::zeros((bars.shape()[0], 3));
    for k in 0..bars.shape()[0] {
        // iterate through rows of bars
        let temp = array_of_nodes.slice(s![bars[[k, 0]] - 1, ..]).to_owned() + array_of_nodes.slice(s![bars[[k, 1]] - 1, ..]);
        h_nodes.slice_mut(s![k, ..]).assign(&(temp / 2.));
    }
    let h_bars = h_uniform(&h_nodes);

    let desired_lengths = f_scale * (bar_lengths.mapv(|x| x.powi(2)).sum() / h_bars.mapv(|x| x.powi(2)).sum() ).sqrt() * h_bars;
    let desired_length = desired_lengths[0];
    // println!("desired length: {:?}, from boundary: {:?}, {:?}", desired_length, boundary_location_z_val - desired_length / scaling_factor, boundary_location_z_val + desired_length / scaling_factor);

    let number_of_nodes = array_of_nodes.shape()[0];

    // move electrode boundary nodes ----------------------------------------------

    // calculate distance from electrode boundary
    // println!("angle = {:?}, translation = {:?}", angle, translation);
    let distance_from_electrode_boundary = calculate_distance_from_electrode_boundary(&array_of_nodes, electrode_boundary_distance_function, boundary_location_value, angle, translation);
    
    // calculate numerical gradients of electrode boundary distance function
    let (mut distance_gradient_x, mut distance_gradient_y, mut distance_gradient_z) = 
        calculate_distance_from_electrode_boundary_gradient(&array_of_nodes, distance_epsilon, electrode_boundary_distance_function, boundary_location_value, angle, translation);
    let distance_gradient_l2_norm_squared = distance_gradient_x.mapv(|x| x.powi(2))
        + distance_gradient_y.mapv(|x| x.powi(2))
        + distance_gradient_z.mapv(|x| x.powi(2));

    // move towards or away from the electrode boundary depending if the node is a boundary node or not
    let mut scaled_force = distance_from_electrode_boundary.clone();
    // for nodes on the boundary, the scaled force is just the distance so that after applying the force it will actually set on the electrode boundary

    // println!("changing scaled force");
    // println!("boundary nodes: {:?}", list_of_electrode_boundary_nodes);
    // for other nodes, the scaled force needs to be changed
    let mut rows_moved = Vec::new();
    for row_iter in 0..number_of_nodes {
        // iterate through all the nodes on the boundary of the interface
        if list_of_electrode_boundary_nodes.contains(&(row_iter + 1)) == false {
            // println!("node = {:?}, d = {:?}", row_iter + 1, scaled_force[row_iter]);
            // if the node is not on the electrode boundary, change its scaled force
            let d = scaled_force[row_iter];
            if d.abs() > desired_length / scaling_factor {
                // println!("not moving node");
                // if the boundary node is far away from the electrode boundary, do not move it
                scaled_force[row_iter] = 0.0;
            } else {
                // the node is very close to the boundary and needs to be moved away, but we need to check which direction it needs to move to not cause any intersections of edges
                rows_moved.push(row_iter + 1);
                // if row_iter == 200 - 1 {
                //     println!("d = {:?}", d);
                //     println!("point = [{:?}, {:?}, {:?}]", array_of_nodes[[row_iter, 0]], array_of_nodes[[row_iter, 1]], array_of_nodes[[row_iter, 2]]);
                //     println!("desired  length = {:?}, scaling factor = {:?}, {:?}", desired_length, scaling_factor, desired_length / scaling_factor);
                // }

                // find its closest neighbor that is on the boundary but needs to be moved onto the boundary
                let current_node = list_of_nodes.get(&(row_iter + 1)).expect("unable to find node");
                let neighbors = current_node.get_neighbors();
                // println!("node id: {:?}, neighbors: {:?}", row_iter + 1, neighbors);
                // println!("node: {:?}", current_node.get_coordinate());
                // println!("electrode boundary nodes: {:?}", list_of_boundary_nodes);

                let mut neighbor_on_boundary_found = Vec::new();
                let mut closest_neighbor_id = 0;
                let mut closest_distance = f64::MAX;        // initialize this to be large so the comparison will always be better. 
                
                // iterate over all neighbours
                for neighbor_id in neighbors {
                    // println!("current neighbor: {:?}, ", neighbor_id);
                    if list_of_electrode_boundary_nodes.contains(&neighbor_id) && scaled_force[neighbor_id - 1] != 0.0 {  // check if the neighbor is on the electrode boundary and needs to be moved
                        let current_point = array_of_nodes.slice(s![row_iter, ..]).to_owned();
                        let neighbor_point = array_of_nodes.slice(s![neighbor_id - 1, ..]).to_owned();
                        let distance = current_point.l2_dist(&neighbor_point).expect("unable to compute l2 distance");
                        if neighbor_on_boundary_found.len() == 0 {  // if the current list of neighbors empty, then it is the closet neighbor automatically
                            closest_neighbor_id = neighbor_id;
                            closest_distance = distance;
                        } else {    // if not check if this neighbor is closer than the previous closest neighbor
                            if distance < closest_distance {
                                closest_neighbor_id = neighbor_id;
                                closest_distance = distance;
                            }
                        }
                        neighbor_on_boundary_found.push(neighbor_id);
                    }
                }

                if neighbor_on_boundary_found.len() > 1 {
                    // println!("neighbors: {:?}", neighbor_on_boundary_found);
                    // println!("neighbor: {:?}", list_of_nodes.get(&closest_neighbor_id).unwrap().get_coordinate());
                    // if it has two neighbors that are on the boundary that both need to move in the same direction as the current point to get to the boundary, then the current point should not move away from the boundary
                    let neigbors_id = neighbor_on_boundary_found;
                    let neighbors_clone = neigbors_id.clone();
                    let mut condition = false;
                    let number_of_neighbors = neigbors_id.len();
                    for i in 0..number_of_neighbors {
                        let current_neighbor_id = neigbors_id[i];
                        let current_neighbor = list_of_nodes.get(&current_neighbor_id).expect("cannot find node");
                        for j in i..number_of_neighbors {
                            let compared_neighbor_id = neighbors_clone[j];
                            if current_neighbor.get_neighbors().contains(&compared_neighbor_id) { // if they are on the same triangle
                                // check if they both move more than the current point
                                if (d < scaled_force[compared_neighbor_id - 1]) && (d < scaled_force[current_neighbor_id]) {
                                    // check if all three points move in the same direction
                                    let dot_product_n1_n2 = distance_gradient_x[current_neighbor_id - 1] * distance_gradient_x[compared_neighbor_id - 1] 
                                        + distance_gradient_y[current_neighbor_id - 1] * distance_gradient_y[compared_neighbor_id - 1] 
                                        + distance_gradient_z[current_neighbor_id - 1] * distance_gradient_z[compared_neighbor_id - 1];
                                    let dot_product_p_n1 = distance_gradient_x[row_iter] * distance_gradient_x[current_neighbor_id - 1] 
                                        + distance_gradient_y[row_iter] * distance_gradient_y[current_neighbor_id - 1] 
                                        + distance_gradient_z[row_iter] * distance_gradient_z[current_neighbor_id - 1];
                                    let dot_product_p_n2 = distance_gradient_x[row_iter] * distance_gradient_x[compared_neighbor_id - 1] 
                                        + distance_gradient_y[row_iter] * distance_gradient_y[compared_neighbor_id - 1] 
                                        + distance_gradient_z[row_iter] * distance_gradient_z[compared_neighbor_id - 1];
                                    if (dot_product_n1_n2 > 0.0) && (dot_product_p_n1 > 0.0) && (dot_product_p_n2 > 0.0) {
                                        // they are moving in the same direction, so there will be an overlapping of edges, so the current point needs to be shifted across the boundary
                                        condition = true;
                                        break;
                                    }
                                }
                            }
                        }
                        if condition {
                            break;
                        }
                    }
                    // println!("condition = {:?}", condition);
                    if condition {
                        scaled_force[row_iter] = scaled_force[row_iter] + (desired_length / scaling_factor);
                    // first map it to the boundary, then move it away from the boundary in the opposite direction
                    } else {
                        scaled_force[row_iter] = scaled_force[row_iter] - (desired_length / scaling_factor);
                        // first map it to the boundary, then move it away form the boundary
                    }
                } else if d.abs() <= distance_tol {            // this was once a boundary point but is no longer one, so it needs to move away from it.
                    // println!("moving in the same direction as its closet neighbor");
                    // move it in the same direction as its closest neighbor that also needs to be moved
                    distance_gradient_x[row_iter] = distance_gradient_x[closest_neighbor_id - 1];
                    distance_gradient_y[row_iter] = distance_gradient_y[closest_neighbor_id - 1];
                    distance_gradient_z[row_iter] = distance_gradient_z[closest_neighbor_id - 1];
                    scaled_force[row_iter] = desired_length / scaling_factor;
                } else {
                    // if cannot find 2 neighboring node that are both boundary node, then move it based on its own location
                    // this is fine as it will not cause edges to cross each other
                    // if row_iter == 2187 {
                    //     println!("scaled force = {:?}", scaled_force[row_iter]);
                    // }
                    if scaled_force[row_iter] > 0.0 {   // always make the force smaller in norm
                        scaled_force[row_iter] = scaled_force[row_iter] - (desired_length / scaling_factor);
                    } else {
                        scaled_force[row_iter] = scaled_force[row_iter] + (desired_length / scaling_factor);
                    }
                    // if row_iter == 2187 {
                    //     println!("new force = {:?}", scaled_force[row_iter]);
                    // }
                    // first map it to the boundary, then move it away form the boundary by (desired length)/5
                } 

                // let f1 = scaled_force[row_iter] * distance_gradient_x[row_iter] / &distance_gradient_l2_norm_squared[row_iter];
                // let f2 = scaled_force[row_iter] * distance_gradient_y[row_iter] / &distance_gradient_l2_norm_squared[row_iter];
                // let f3 = scaled_force[row_iter] * distance_gradient_z[row_iter] / &distance_gradient_l2_norm_squared[row_iter];
                // println!("d: {:?}, row: {:?}", d, row_iter + 1);
                // println!("point: {:?}\ngrads: [{:?}, {:?}, {:?}]\tforces: [{:?}, {:?}, {:?}]", array_of_nodes.slice(s![row_iter, ..]), distance_gradient_x[row_iter], distance_gradient_y[row_iter], distance_gradient_z[row_iter], f1, f2, f3);
                // println!("new point: [{:?}, {:?}, {:?}]\n", array_of_nodes[[row_iter, 0]] - f1, array_of_nodes[[row_iter, 1]] - f2, array_of_nodes[[row_iter, 2]] - f3);
            }
        }
    }

    // println!("applying force");
    // apply the force
    array_of_nodes = array_of_nodes - concatenate(Axis(1), &[
        (&scaled_force * distance_gradient_x / &distance_gradient_l2_norm_squared).to_shape((number_of_nodes, 1)).expect("unable to change shape").view(),
        (&scaled_force * distance_gradient_y / &distance_gradient_l2_norm_squared).to_shape((number_of_nodes, 1)).expect("unable to change shape").view(),
        (&scaled_force * distance_gradient_z / &distance_gradient_l2_norm_squared).to_shape((number_of_nodes, 1)).expect("unable to change shape").view(),
    ]).unwrap();

    // crate::write_result_into_file(&array_of_nodes, "nodes0.txt");
    // crate::temp_check_array(&array_of_triangles, "triangles0.txt");
    // std::process::exit(0x0100);

    let distance_from_electrode_boundary = calculate_distance_from_electrode_boundary(&array_of_nodes, electrode_boundary_distance_function, boundary_location_value, angle, translation);

    // println!("projecting nodes back onto interface");
    // bring all points near the electrode boundary back to the interface, but then project back to electrode boundary
    array_of_nodes = project_nodes_back_onto_interface(array_of_nodes, interface_params, centers, interface_signed_distance, distance_epsilon, 
        10, interface_normal_function);

    // crate::write_result_into_file(&array_of_nodes, "nodes1.txt");
    // crate::temp_check_array(&array_of_triangles, "triangles1.txt");
    // std::process::exit(0x0100);

    // crate::write_result_into_file(&array_of_nodes, "nodes0.txt");
    // crate::temp_check_array(&array_of_triangles, "triangles0.txt");
    // std::process::exit(0x0100);

    // spread nodes out using distmesh
    // println!("spreading nodes out");
    (array_of_nodes, array_of_triangles) = spread_nodes_on_interface_via_distmesh(10, array_of_nodes, array_of_triangles, 
        initial_edge_length, &distance_from_electrode_boundary, scaling_factor, interface_params, centers, interface_signed_distance, interface_normal_function,
        distance_epsilon, electrode_boundary_distance_function, boundary_location_value, angle, translation, list_of_electrode_boundary_nodes);


    // bring all points near the electrode boundary back to the interface, only moving in the orthogonal direction (with respect to their direction from the electrode boundary)
    array_of_nodes = project_nodes_back_onto_interface(array_of_nodes, interface_params, centers, interface_signed_distance, distance_epsilon, 
        10, interface_normal_function);

    // println!("boundaryNodes = {:?};\nmovedRows = {:?};", list_of_electrode_boundary_nodes, rows_moved);

    // crate::write_result_into_file(&array_of_nodes, "nodes1.txt");
    // crate::temp_check_array(&array_of_triangles, "triangles1.txt");
    // std::process::exit(0x0100);

    // println!("boundaryNodes = {:?};\nmovedRows = {:?};", list_of_electrode_boundary_nodes, rows_moved);

    (array_of_nodes, array_of_triangles)
}

// project nodes back to the boundary of the interface
fn project_nodes_back_onto_interface(mut array_of_nodes: A2, interface_params: &A1, centers: &A1, interface_signed_distance: fn(f64, f64, f64, &A1, &A1) -> f64, 
    _distance_epsilon: f64, max_iter: usize,
    interface_normal_function: fn(f64, f64, f64, &A1, &A1) -> A1) -> A2 {
    let distance_tol = problem_inputs::constants::DISTANCE_TOL;

    // let number_of_nodes = array_of_nodes.shape()[0];

    let mut convergence_criteria = false;
    let mut current_iteration = 1;
    while convergence_criteria != true {
        let prev_nodes = array_of_nodes.clone();
        // bring all points near the electrode boundary back to the interface, only moving in the orthogonal direction (with respect to their direction from the electrode boundary)
        let distance_from_interface = calculate_distance_from_interface(&array_of_nodes, interface_params, centers, interface_signed_distance);
        // calculate numerical gradients
        let gradient = calculate_distance_gradients_analytically(&array_of_nodes, interface_params, centers, distance_from_interface.clone(), interface_normal_function);
        
        // let (distance_gradient_x, distance_gradient_y, distance_gradient_z) = calculate_distance_gradients(&array_of_nodes, distance_epsilon, interface_params, centers, interface_signed_distance);
        // let distance_gradient_l2_norm_squared = distance_gradient_x.mapv(|x| x.powi(2)) + distance_gradient_y.mapv(|x| x.powi(2)) + distance_gradient_z.mapv(|x| x.powi(2));
        // let distance_gradient_l2_norm = distance_gradient_l2_norm_squared.mapv(|x| x.sqrt());

        // distance from interface to 0 on the nodes far away from the electrode boundary
        // let mut rows_moved = Vec::new();
        // for row_iter in 0..number_of_nodes {
        //     if distance_from_electrode_boundary[row_iter].abs()> desired_length / scaling_factor {
        //         // these should not have been moved in the previous step
        //         // distance_from_interface[row_iter] = 0.0;
        //         gradient.slice_mut(s![row_iter, ..]).assign(&A1::zeros(3));
        //     } else {
        //         if list_of_electrode_boundary_nodes.contains(&(row_iter + 1)) == false {
        //             rows_moved.push(row_iter + 1);
        //         }
        //     }
        // }
        // println!("rows_moved = {:?};", rows_moved);

        // // get force vector
        // let mut force = concatenate(Axis(1), &[
        //     (&distance_from_interface * distance_gradient_x / &distance_gradient_l2_norm_squared).to_shape((number_of_nodes, 1)).expect("unable to change shape").view(),
        //     (&distance_from_interface * distance_gradient_y / &distance_gradient_l2_norm_squared).to_shape((number_of_nodes, 1)).expect("unable to change shape").view(),
        //     (&distance_from_interface * distance_gradient_z / &distance_gradient_l2_norm_squared).to_shape((number_of_nodes, 1)).expect("unable to change shape").view()
        // ]).unwrap();

        // // project away the force component that is orthogonal to the electrode boundary
        // for row_iter in 0..number_of_nodes {
        //     if distance_from_interface[row_iter] != 0.0 { // only need to change these
        //         if list_of_electrode_boundary_nodes.contains(&(row_iter + 1)) == false {    // the vector that points towards the electrode boundary is non-zero

        //         } else {    // the vector that points towards the electrode boundary is zero as it already lies on the electrode boundary

        //         }
        //     }
        // }

        // project back to interface boundary
        // let temp_array_of_nodes = &array_of_nodes - concatenate(Axis(1), &[
        //     (&distance_from_interface * distance_gradient_x / &distance_gradient_l2_norm_squared).to_shape((number_of_nodes, 1)).expect("unable to change shape").view(),
        //     (&distance_from_interface * distance_gradient_y / &distance_gradient_l2_norm_squared).to_shape((number_of_nodes, 1)).expect("unable to change shape").view(),
        //     (&distance_from_interface * distance_gradient_z / &distance_gradient_l2_norm_squared).to_shape((number_of_nodes, 1)).expect("unable to change shape").view()
        // ]).unwrap();
        let temp_array_of_nodes = array_of_nodes - &gradient;


        // // now calculate the new distance to electrode boundary and project away this movement
        // let mut new_distance_from_electrode_boundary = calculate_distance_from_electrode_boundary(&array_of_nodes, electrode_boundary_distance_function, boundary_location_value, angle);
    
        // // calculate numerical gradients of electrode boundary distance function
        // let (electrode_distance_gradient_x, electrode_distance_gradient_y, electrode_distance_gradient_z) = 
        //     calculate_distance_from_electrode_boundary_gradient(&array_of_nodes, distance_epsilon, electrode_boundary_distance_function, boundary_location_value, angle);
        // let electrode_distance_gradient_l2_norm_squared = electrode_distance_gradient_x.mapv(|x| x.powi(2))
        //     + electrode_distance_gradient_y.mapv(|x| x.powi(2))
        //     + electrode_distance_gradient_z.mapv(|x| x.powi(2));
        // // let electrode_distance_gradient_l2_norm = electrode_distance_gradient_l2_norm_squared.mapv(|x| x.sqrt());


        // for row_iter in 0..number_of_nodes {
        //     if list_of_electrode_boundary_nodes.contains(&(row_iter+1)) == true {
        //         // new_distance_from_electrode_boundary[row_iter] = distance_from_electrode_boundary[row_iter];
        //     } else {
        //         new_distance_from_electrode_boundary[row_iter] = 0.0;
        //     }
        // }

        array_of_nodes = temp_array_of_nodes;

        // array_of_nodes = temp_array_of_nodes - concatenate(Axis(1), &[
        //     (&new_distance_from_electrode_boundary * electrode_distance_gradient_x / &electrode_distance_gradient_l2_norm_squared).to_shape((number_of_nodes, 1)).expect("unable to change shape").view(),
        //     (&new_distance_from_electrode_boundary * electrode_distance_gradient_y / &electrode_distance_gradient_l2_norm_squared).to_shape((number_of_nodes, 1)).expect("unable to change shape").view(),
        //     (&new_distance_from_electrode_boundary * electrode_distance_gradient_z / &electrode_distance_gradient_l2_norm_squared).to_shape((number_of_nodes, 1)).expect("unable to change shape").view()
        // ]).unwrap();

        if (current_iteration >= max_iter) || (&array_of_nodes - &prev_nodes).mapv(|v| v.powi(2)).sum_axis(Axis(1)).max().unwrap()< &distance_tol {
            convergence_criteria = true;
        }
        current_iteration += 1;
    }
    // println!("iteration for projecting onto interface: {:?}", current_iteration);
    array_of_nodes
}

// spread the nodes out to make it more uniform
fn spread_nodes_on_interface_via_distmesh(max_iter: usize, mut array_of_nodes: A2, mut array_of_triangles: I2, initial_edge_length: f64, distance_from_electrode_boundary: &A1, scaling_factor: f64,
    interface_params: &A1, center: &A1, interface_signed_distance: fn(f64, f64, f64, &A1, &A1) -> f64, interface_normal_function:fn(f64, f64, f64, &A1, &A1) -> A1,
    distance_epsilon: f64, electrode_boundary_distance_function: fn(f64, f64, f64, &A1, f64, f64) -> f64, boundary_location_value: &A1, angle: f64, translation: f64, list_of_electrode_boundary_nodes: &Vec<usize>) -> (A2, I2) {
    // declare constants
    let distance_tol = problem_inputs::constants::DISTANCE_TOL;
    let ttol = problem_inputs::constants::TTOL;
    let f_scale = problem_inputs::constants::F_SCALE;
    let delta_t = problem_inputs::constants::DELTA_T;

    // connectivities (for trisurfupd)
    let (mut t2t, mut t2n) = mk2t(&array_of_triangles);

    let number_of_nodes = array_of_nodes.shape()[0]; // number of nodes

    let mut p_old = A2::from_elem((array_of_nodes.shape()[0], 3), INFINITY); // set to infinity for first iteration
    
    // iteration
    let mut current_iteration = 1;
    let convergence_criteria = false;
    let mut bars = I2::zeros((1, 1)); // bad initiliazation
    while convergence_criteria != true {
        let prev_nodes = array_of_nodes.clone();
        // check for large movements
        if (&array_of_nodes - &p_old).mapv(|v| v.powi(2)).sum_axis(Axis(1)).mapv(|v| sqrt(v) / initial_edge_length).max().unwrap() > &ttol {
            p_old = array_of_nodes.clone();  // save current positions
   
            // update triangles (This can change which nodes are on the electrode boundary)
            (array_of_triangles, t2t, t2n) = update_triangles(&array_of_nodes, array_of_triangles, t2t, t2n);

            // describe each bar by a unique pair of nodes
            bars = concatenate(Axis(0), &[array_of_triangles.slice(s![.., 1..]).view(), array_of_triangles.slice(s![..,..;-2]).view(), array_of_triangles.slice(s![.., ..2]).view()]).expect("cannot concatenate");
            bars = sort(bars);
            bars = unique_output_matrix(&bars);
        }

        // move mesh points based on bar lengths L and forces F
        let mut bar_vectors = A2::zeros((bars.shape()[0], 3));
        for k in 0..bars.shape()[0] {
            // iterate through rows of bars
            let temp: A1 = array_of_nodes.slice(s![bars[[k, 0]] - 1, ..]).to_owned()
                - array_of_nodes.slice(s![bars[[k, 1]] - 1, ..]);
            bar_vectors.slice_mut(s![k, ..]).assign(&temp);
        }
        let bar_lengths = bar_vectors
            .clone()
            .mapv(|x| x.powi(2))
            .sum_axis(Axis(1))
            .mapv(|x| x.sqrt());

        // create nodes for h_bars
        let mut h_nodes = A2::zeros((bars.shape()[0], 3));
        for k in 0..bars.shape()[0] {
            // iterate through rows of bars
            let temp = array_of_nodes.slice(s![bars[[k, 0]] - 1, ..]).to_owned()
                + array_of_nodes.slice(s![bars[[k, 1]] - 1, ..]);
            h_nodes.slice_mut(s![k, ..]).assign(&(temp / 2.));
        }
        let h_bars = h_uniform(&h_nodes);

        let desired_lengths = f_scale
            * (bar_lengths.mapv(|x| x.powi(2)).sum() / h_bars.mapv(|x| x.powi(2)).sum()).sqrt()
            * h_bars;
        let desired_length = desired_lengths[0];
        // println!("desired_length: {:?}", desired_length);

        // find maximum between (desired lengths - bar_lengths and 0.0)
        let bar_forces = (desired_lengths - &bar_lengths).mapv(|x| if x < 0.0 { 0.0 } else { x });

        // create bar forces as a vector
        let force_temp = (&bar_forces / &bar_lengths)
            .into_shape((bars.shape()[0], 1))
            .expect("cannot change shape");
        let force_vector = concatenate(
            Axis(1),
            &[force_temp.view(), force_temp.view(), force_temp.view()],
        )
        .expect("cannot concatenate")
            * bar_vectors;
        
        let x_index = concatenate(Axis(1), &[
            bars.slice(s![.., 0]).to_owned().into_shape((bars.shape()[0], 1)).unwrap().view(),
            bars.slice(s![.., 0]).to_owned().into_shape((bars.shape()[0], 1)).unwrap().view(), 
            bars.slice(s![.., 0]).to_owned().into_shape((bars.shape()[0], 1)).unwrap().view(), 
            bars.slice(s![.., 1]).to_owned().into_shape((bars.shape()[0], 1)).unwrap().view(), 
            bars.slice(s![.., 1]).to_owned().into_shape((bars.shape()[0], 1)).unwrap().view(), 
            bars.slice(s![.., 1]).to_owned().into_shape((bars.shape()[0], 1)).unwrap().view()
        ]).unwrap() - 1;
    
        let y_index = concatenate(Axis(1), &[
            I2::from_elem((bars.shape()[0], 1), 0).view(),
            I2::from_elem((bars.shape()[0], 1), 1).view(), 
            I2::from_elem((bars.shape()[0], 1), 2).view(), 
            I2::from_elem((bars.shape()[0], 1), 0).view(), 
            I2::from_elem((bars.shape()[0], 1), 1).view(),
            I2::from_elem((bars.shape()[0], 1), 2).view()
        ]).unwrap();
    
        let values = concatenate(Axis(1), &[force_vector.view(), (-1. * &force_vector).view()]).unwrap();
    
        // create forces
        let mut force_tot = A2::zeros((number_of_nodes, 3));
        (0..values.shape()[0]).into_iter().for_each(|index_1| {
            (0..values.shape()[1]).into_iter().for_each(|index_2| {
                force_tot[[x_index[[index_1, index_2]], y_index[[index_1, index_2]]]] +=
                    values[[index_1, index_2]];
            });
        });

        // make forces that are far away from the boundary zero
        for row_iter in 0..number_of_nodes {
            if distance_from_electrode_boundary[row_iter] > desired_length / scaling_factor {
                force_tot.slice_mut(s![row_iter, ..]).assign(&A1::zeros(3));
            }
        }

        // get force action
        let mut force_action = delta_t * force_tot.clone();

        for row_iter in 0..number_of_nodes {
            if list_of_electrode_boundary_nodes.contains(&(row_iter + 1)) == true { // the vector to the electrode boundary is zero
                // project it back to the electrode boundary in the next step using the distance function to the electrode boundary
            } else {    // the vector to the electrode boundary is non-zero, so you can project it away
                let mut temp_force_vector = force_action.slice(s![row_iter, ..]).to_owned();
                let temp_node = array_of_nodes.slice(s![row_iter, ..]).to_owned().to_shape((1, 3)).unwrap().to_owned();
                // get vector to the electrode boundary
                let (electrode_distance_gradient_x, electrode_distance_gradient_y, electrode_distance_gradient_z) = 
                    calculate_distance_from_electrode_boundary_gradient(&temp_node, distance_epsilon, electrode_boundary_distance_function, boundary_location_value, angle, translation);
                let e_x = electrode_distance_gradient_x[0];
                let e_y = electrode_distance_gradient_y[0];
                let e_z = electrode_distance_gradient_z[0];
                
                let electrode_distance_gradient_l2_norm = (e_x.powi(2) + e_y.powi(2) + e_z.powi(2)).sqrt();

                let mut electrode_distance_vector = A1::from_vec(vec![e_x, e_y, e_z]);
                electrode_distance_vector = electrode_distance_vector / electrode_distance_gradient_l2_norm;    // this is now a unit vector

                // if the force is in the same direction as the electrode distance vector, project away the component to stop it from moving closer to the boundary, otherwise there is no need to do anything
                let dot_product =  temp_force_vector.dot(&electrode_distance_vector);
                if dot_product > 0.0 {
                    // if row_iter == 2187 {
                    //     println!("node id = {:?}\nelectrode distance vector = {:?}\nforce vector: {:?}\ndot product = {:?}", row_iter + 1, electrode_distance_vector, temp_force_vector, dot_product);
                    // }
                    // project away this component using 1 step of gram schmidt 
                    let component = dot_product * electrode_distance_vector;
                    temp_force_vector = temp_force_vector - component;
                    // if row_iter == 2187 {
                    //     println!("new force = {:?}", temp_force_vector);
                    //     println!("node location = {:?}", array_of_nodes.slice(s![row_iter,..]));
                    // }
                    force_action.slice_mut(s![row_iter,..]).assign(&temp_force_vector);
                }

            }
        }

        // update node positions if they are relatively close to the boundary
        // array_of_nodes = array_of_nodes + delta_t * force_tot;
        array_of_nodes = array_of_nodes + force_action;

        // // now calculate the new distance to electrode boundary and project away this movement
        // let mut new_distance_from_electrode_boundary = calculate_distance_from_electrode_boundary(&array_of_nodes, electrode_boundary_distance_function, boundary_location_value, angle);
    
        // // calculate numerical gradients of electrode boundary distance function
        // let (electrode_distance_gradient_x, electrode_distance_gradient_y, electrode_distance_gradient_z) = 
        //     calculate_distance_from_electrode_boundary_gradient(&array_of_nodes, distance_epsilon, electrode_boundary_distance_function, boundary_location_value, angle);
        // let electrode_distance_gradient_l2_norm_squared = electrode_distance_gradient_x.mapv(|x| x.powi(2))
        //     + electrode_distance_gradient_y.mapv(|x| x.powi(2))
        //     + electrode_distance_gradient_z.mapv(|x| x.powi(2));

        // let electrode_distance_gradient_l2_norm = electrode_distance_gradient_l2_norm_squared.mapv(|x| x.sqrt());

        // for row_iter in 0..number_of_nodes {
        //     if list_of_electrode_boundary_nodes.contains(&(row_iter+1)) == true {
        //         // new_distance_from_electrode_boundary[row_iter] = distance_from_electrode_boundary[row_iter];
        //     } else {
        //         new_distance_from_electrode_boundary[row_iter] = 0.0;
        //     }
        // }

        // array_of_nodes = array_of_nodes - concatenate(Axis(1), &[
        //     (&new_distance_from_electrode_boundary * electrode_distance_gradient_x / &electrode_distance_gradient_l2_norm).to_shape((number_of_nodes, 1)).expect("unable to change shape").view(),
        //     (&new_distance_from_electrode_boundary * electrode_distance_gradient_y / &electrode_distance_gradient_l2_norm).to_shape((number_of_nodes, 1)).expect("unable to change shape").view(),
        //     (&new_distance_from_electrode_boundary * electrode_distance_gradient_z / &electrode_distance_gradient_l2_norm).to_shape((number_of_nodes, 1)).expect("unable to change shape").view()
        // ]).unwrap();
        
        
        // now project electrode boundary nodes to the electrode boundary
        array_of_nodes = project_electrode_boundary_nodes_onto_electrode_boundary(array_of_nodes, electrode_boundary_distance_function, boundary_location_value, angle, translation, list_of_electrode_boundary_nodes, distance_epsilon);
        
        // bring all points back to the interface -------------
        let distance_from_interface = calculate_distance_from_interface(&array_of_nodes, interface_params, center, interface_signed_distance);
          
        // calculate analytic gradients (which is just the normal vector of the distance functions)
        let mut gradient = calculate_distance_gradients_analytically(&array_of_nodes, interface_params, center, distance_from_interface.clone(), interface_normal_function);

        // project away direction that points towards electrode boundary
        for row_iter in 0..number_of_nodes {
            if list_of_electrode_boundary_nodes.contains(&(row_iter + 1)) == true { // the vector to the electrode boundary is zero
                // project it back to the electrode boundary in the next step using the distance function to the electrode boundary
            } else {    // the vector to the electrode boundary is non-zero, so you can project it away
                let mut temp_gradient = gradient.slice(s![row_iter, ..]).to_owned();
                let temp_node = array_of_nodes.slice(s![row_iter, ..]).to_owned().to_shape((1, 3)).unwrap().to_owned();
                // get vector to the electrode boundary
                let (electrode_distance_gradient_x, electrode_distance_gradient_y, electrode_distance_gradient_z) = 
                    calculate_distance_from_electrode_boundary_gradient(&temp_node, distance_epsilon, electrode_boundary_distance_function, boundary_location_value, angle, translation);
                let e_x = electrode_distance_gradient_x[0];
                let e_y = electrode_distance_gradient_y[0];
                let e_z = electrode_distance_gradient_z[0];
                
                let electrode_distance_gradient_l2_norm = (e_x.powi(2) + e_y.powi(2) + e_z.powi(2)).sqrt();

                let mut electrode_distance_vector = A1::from_vec(vec![e_x, e_y, e_z]);
                electrode_distance_vector = electrode_distance_vector / electrode_distance_gradient_l2_norm;    // this is now a unit vector

                // if the force is in the same direction as the electrode distance vector, project away the component to stop it from moving closer to the boundary, otherwise there is no need to do anything
                let dot_product =  temp_gradient.dot(&electrode_distance_vector);
                if dot_product != 0.0 {
                    // if row_iter == 2187 {
                    //     println!("node id = {:?}\nelectrode distance vector = {:?}\nforce vector: {:?}\ndot product = {:?}", row_iter + 1, electrode_distance_vector, temp_force_vector, dot_product);
                    // }
                    // project away this component using 1 step of gram schmidt 
                    let component = dot_product * electrode_distance_vector;
                    temp_gradient = temp_gradient - component;
                    // if row_iter == 2187 {
                    //     println!("new force = {:?}", temp_force_vector);
                    //     println!("node location = {:?}", array_of_nodes.slice(s![row_iter,..]));
                    // }
                    gradient.slice_mut(s![row_iter,..]).assign(&temp_gradient);
                }

            }
        }
        array_of_nodes = array_of_nodes - &gradient;

    // crate::write_result_into_file(&array_of_nodes, "nodes0.txt");
    // crate::temp_check_array(&array_of_triangles, "triangles0.txt");
    // std::process::exit(0x0100);

        

    // crate::write_result_into_file(&array_of_nodes, "nodes.txt");
    // crate::temp_check_array(&array_of_triangles, "triangles.txt");
    // std::process::exit(0x0100);

        // termination criterion: all nodes move less than DISTANCE_TOL or max iteration is reached
        if (current_iteration >= max_iter) || (&array_of_nodes - &prev_nodes).mapv(|v| v.powi(2)).sum_axis(Axis(1)).max().unwrap() < &distance_tol {
            break;
        }
        current_iteration += 1;
        // println!("iteration: {:?}", current_iteration);
    }
    (array_of_nodes, array_of_triangles)
}

fn project_electrode_boundary_nodes_onto_electrode_boundary(mut array_of_nodes: A2, electrode_boundary_distance_function: fn(f64, f64, f64, &A1, f64, f64) -> f64, boundary_location_value: &A1, angle: f64, translation: f64,
    list_of_electrode_boundary_nodes: &Vec<usize>, distance_epsilon: f64) -> A2 {
    
    let number_of_nodes = array_of_nodes.shape()[0];

    // now calculate the new distance to electrode boundary and project away this movement
    let mut new_distance_from_electrode_boundary = calculate_distance_from_electrode_boundary(&array_of_nodes, electrode_boundary_distance_function, boundary_location_value, angle, translation);

    // calculate numerical gradients of electrode boundary distance function
    let (electrode_distance_gradient_x, electrode_distance_gradient_y, electrode_distance_gradient_z) = 
        calculate_distance_from_electrode_boundary_gradient(&array_of_nodes, distance_epsilon, electrode_boundary_distance_function, boundary_location_value, angle, translation);
    let electrode_distance_gradient_l2_norm_squared = electrode_distance_gradient_x.mapv(|x| x.powi(2))
        + electrode_distance_gradient_y.mapv(|x| x.powi(2))
        + electrode_distance_gradient_z.mapv(|x| x.powi(2));

    let electrode_distance_gradient_l2_norm = electrode_distance_gradient_l2_norm_squared.mapv(|x| x.sqrt());

    for row_iter in 0..number_of_nodes {
        if list_of_electrode_boundary_nodes.contains(&(row_iter+1)) == true {
            // new_distance_from_electrode_boundary[row_iter] = distance_from_electrode_boundary[row_iter];
        } else {
            new_distance_from_electrode_boundary[row_iter] = 0.0;
        }
    }

    array_of_nodes = array_of_nodes - concatenate(Axis(1), &[
        (&new_distance_from_electrode_boundary * electrode_distance_gradient_x / &electrode_distance_gradient_l2_norm).to_shape((number_of_nodes, 1)).expect("unable to change shape").view(),
        (&new_distance_from_electrode_boundary * electrode_distance_gradient_y / &electrode_distance_gradient_l2_norm).to_shape((number_of_nodes, 1)).expect("unable to change shape").view(),
        (&new_distance_from_electrode_boundary * electrode_distance_gradient_z / &electrode_distance_gradient_l2_norm).to_shape((number_of_nodes, 1)).expect("unable to change shape").view()
    ]).unwrap();

    array_of_nodes
}

// find which triangles are on the boundary while pruning for the shortest path along the electrode boundary
fn find_boundary_triangles(mut boundary_nodes: Vec<usize>, mut boundary_nodes_on_each_electrode: Vec<Vec<usize>>, list_of_triangles: &HashMap<usize, Triangle>) -> (Vec<usize>, Vec<Vec<usize>>, Vec<Vec<usize>>) {
    let mut triangle_ids_on_each_boundary = Vec::new();
    let number_of_electrodes = boundary_nodes_on_each_electrode.len();
    for _ in 0..number_of_electrodes {
        triangle_ids_on_each_boundary.push(Vec::new());
    }

    // println!("boundary nodes: {:?}", boundary_nodes);
    // println!("boundary nodes on each electrode = {:?}", boundary_nodes_on_each_electrode);

    // iterate over triangles
    list_of_triangles.iter().for_each(|(triangle_id, triangle)| {
        let node_ids = triangle.get_nodes();
        let mut nodes_on_boundary = 0;

        for i in 0..3 { // iterate through all nodes in the triangle
            for j in 0..number_of_electrodes { // check all boundaries
                if boundary_nodes_on_each_electrode[j].contains(&node_ids[i]) {
                    nodes_on_boundary += 1;
                    // println!("node {:?} is on electrode {:?}, nodes on boundary = {:?}", node_ids[i], j, nodes_on_boundary);
                    

                    if triangle_ids_on_each_boundary[j].contains(triangle_id) == false {
                        triangle_ids_on_each_boundary[j].push(*triangle_id);    // add this triangle to the list of triangles on this boundary if it is not already on it 
                    }

                    break; // no need to check other boundaries (assuming that the electrodes are not very close to each other), or that there is enough triangles to make them disjoint
                }
            }
        }

        if nodes_on_boundary == 3 {
            // remove the middle node in the boundary path
            let mut number_of_nodes_on_each_electrode = Vec::new();
            let mut number_of_nodes_until_last_electrode = 0;
            for k in &boundary_nodes_on_each_electrode {
                number_of_nodes_on_each_electrode.push(k.len());
                number_of_nodes_until_last_electrode += k.len();
            }
            number_of_nodes_until_last_electrode -= number_of_nodes_on_each_electrode.last().unwrap();

            for i in 0..boundary_nodes.len() {  // iterate over all boundary nodes
                if node_ids.contains(&boundary_nodes[i]) {  // if the boundary node is in this triangle
                    // find which electrode we are dealing with
                    let mut counter = 0;
                    let mut electrode = 0;
                    let mut counter2 = number_of_nodes_on_each_electrode[0];
                    for k in 0..boundary_nodes_on_each_electrode.len() {
                        if i < counter2 {
                            break;
                        } else {
                            counter += number_of_nodes_on_each_electrode[k];
                            counter2 += number_of_nodes_on_each_electrode[k+1];
                            electrode += 1;
                        }
                    }
                    
                    // now we know which electrode we are on, find the other nodes
                    let next_node;
                    let next_next_node;
                    if i == counter2 - 2 {
                        next_node = i + 1;
                        next_next_node = counter;
                    } else if i == counter2 - 1 {
                        next_node = counter;
                        next_next_node = counter + 1;
                    } else {
                        next_node = i + 1;
                        next_next_node = i + 2;
                    }

                    if node_ids.contains(&boundary_nodes[next_node]) && node_ids.contains(&boundary_nodes[next_next_node]) {
                        boundary_nodes_on_each_electrode[electrode].remove(next_node - counter);
                        boundary_nodes.remove(next_node);
                        number_of_nodes_on_each_electrode[electrode] -= 1;                     
                        break;
                    } else {
                        continue;
                    }

                }
            }
        }
    });

    // now iterate through the boundary nodes to remove redundant paths
    let boundary_nodes_on_each_electrode_copy = boundary_nodes_on_each_electrode.clone();
    // iter over each boundary
    for electrode_iter in 0..boundary_nodes_on_each_electrode_copy.len() {
        let boundary_nodes_on_current_electrode = boundary_nodes_on_each_electrode_copy[electrode_iter].clone();
        // iter through the path
        let mut boundary_nodes_on_current_electrode_final_version = boundary_nodes_on_current_electrode.clone();
        // println!("initial = {:?}", boundary_nodes_on_current_electrode_final_version);
        let mut finalized = false;
        while finalized == false {
            let mut found_duplicate = false;

            for i in 0..boundary_nodes_on_current_electrode_final_version.len() {
                let current = boundary_nodes_on_current_electrode_final_version[i];
                // check if this point appears again in the path
                let (appears_again, id_where_it_appears_again) = check_for_duplicate(current, &boundary_nodes_on_current_electrode_final_version, i+1);
                // if current == 1561 {
                //     println!("current = {:?}, loc = {:?}, appears again = {:?}, where it appears again = {:?}", current, i, appears_again, id_where_it_appears_again);
                // }
                if appears_again {
                    // println!("current = {:?}, loc = {:?}, appears again = {:?}, where it appears again = {:?}", current, i, appears_again, id_where_it_appears_again);
                    
                    // delete the path that is between the two points 
                    let mut first_half = boundary_nodes_on_current_electrode_final_version[..=i].to_vec();
                    let second_half = boundary_nodes_on_current_electrode_final_version[id_where_it_appears_again+1..].to_vec();
                    // println!("first half = {:?}\nsecond half = {:?}", first_half, second_half);
                    
                    first_half.extend(second_half);
                    boundary_nodes_on_current_electrode_final_version = first_half;

                    // println!("final = {:?}", boundary_nodes_on_current_electrode_final_version);
                    found_duplicate = true;
                    break;
                }
            }
            // check if we need to restart
            finalized = !found_duplicate;
        }
        // println!("final = {:?}", boundary_nodes_on_current_electrode_final_version);
        boundary_nodes_on_each_electrode[electrode_iter] = boundary_nodes_on_current_electrode_final_version;
    }

    // update boundary nodes
    boundary_nodes = Vec::new();
    for i in 0..boundary_nodes_on_each_electrode.len() {
        boundary_nodes.extend(boundary_nodes_on_each_electrode[i].clone());
    }


    (boundary_nodes, boundary_nodes_on_each_electrode, triangle_ids_on_each_boundary)
}

fn check_for_duplicate(a: usize, v: &Vec<usize>, start: usize) -> (bool, usize) {
    for i in start..v.len() {
        if v[i] == a {
            return (true, i);
        }
    }
    return (false, 0);
}