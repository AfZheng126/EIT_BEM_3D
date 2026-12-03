use std::collections::HashMap;

use ndarray::{s, Axis};
use ndarray_stats::DeviationExt;

use structures::{node::Node, triangle::Triangle, utils::cross_product};
use crate::{A1, A2, I1, I2};

use problem_inputs::{distance_functions::find_normal_function, geometric_properties::find_shape_operator_function};

// triangles is a vector of 3x3 matrices
pub fn create_array_of_nodes_and_triangles(triangles: Vec<A2>) -> (A2, I2) {
    // keep track of unique nodes
    let mut list_of_node_coordinates = Vec::new();
    
    let mut current_node_id = 1;
    let mut current_triangle_id = 1;

    let mut list_of_nodes = Vec::new();
    let mut list_of_triangles = Vec::new();

    for k in 0..triangles.len() {
        let triangle = triangles.get(k).unwrap();

        let mut node_index = Vec::new();
        for i in 0..3 {
            let vertex = triangle.index_axis(Axis(1), i).to_owned();
            // check if node is new
            // round vertex to get rid of floating point errors
            let vertex = vertex.mapv(|v| (v * 1e10).round() / 1e10);
            if list_of_node_coordinates.contains(&vertex) == false {
                list_of_nodes.push(vec![vertex[0], vertex[1], vertex[2]]);
                node_index.push(current_node_id);                
                list_of_node_coordinates.push(vertex.clone());
                current_node_id += 1;
            } else {
                let temp = list_of_node_coordinates.clone().iter().position(|value| value == vertex).unwrap();
                node_index.push(temp + 1);
            }
        }
        // skip triangles that are lines or dots
        if (node_index[0] != node_index[1]) && (node_index[0] != node_index[2]) && (node_index[1] != node_index[2]){
            list_of_triangles.push(node_index);
            current_triangle_id += 1;
        }
    }

    // convert vectors to arrays
    let mut resulting_nodes = A2::zeros((current_node_id - 1, 3));
    for i in 0.. current_node_id - 1 {
        resulting_nodes.slice_mut(s![i,..]).assign(&A1::from_vec(list_of_nodes.get(i).expect("cannot find index in list of nodes").to_vec()));
    }

    let mut resulting_triangles = I2::zeros((current_triangle_id - 1, 3));
    for i in 0.. current_triangle_id - 1 {
        resulting_triangles.slice_mut(s![i,..]).assign(&I1::from_vec(list_of_triangles.get(i).unwrap().to_vec()));
    }
    (resulting_nodes, resulting_triangles)
}


pub fn convert_arrays_to_nodes_and_triangles(array_of_nodes: &A2, array_of_triangles: &I2, interface_params: &Vec<A1>, center: &Vec<A1>, interface_type: &Vec<usize>, nodes_per_interface: &Vec<Vec<usize>>) -> (HashMap<usize, Node>, HashMap<usize, Triangle>) {
    // construct Nodes
    let mut list_of_nodes = HashMap::new();

    // iterate through each interface
    for i in 0..nodes_per_interface.len() {
        let interface_normal_function = find_normal_function(interface_type[i]); // if you can't find it, use finite differences to approximate the normal in each direction. 
        let shape_operator_function = find_shape_operator_function(interface_type[i]);
        nodes_per_interface[i].clone().into_iter().for_each(|id| {
            let vertex = array_of_nodes.slice(s![id - 1, ..]).to_owned();
            let normal_vector = interface_normal_function(vertex[0], vertex[1], vertex[2], interface_params.get(i).unwrap(), center.get(i).unwrap());
            let shape_operator = shape_operator_function(&vertex, interface_params.get(i).unwrap(), center.get(i).unwrap());
            list_of_nodes.insert(id, Node::new_from_array(id, &vertex, &normal_vector, Some(shape_operator))); 
        });
    }

    // construct Triangles
    let mut list_of_triangles = HashMap::new();
    (0..array_of_triangles.shape()[0]).into_iter().for_each(|id| {
        let nodes = vec![array_of_triangles[[id, 0]], array_of_triangles[[id, 1]], array_of_triangles[[id, 2]]];
        // find triangle_normal
        let normal1 = list_of_nodes.get(&nodes[0]).expect("node not found").get_normal_vector();
        let normal2 = list_of_nodes.get(&nodes[1]).expect("node not found").get_normal_vector();
        let normal3 = list_of_nodes.get(&nodes[2]).expect("node not found").get_normal_vector();
        let average_normal = (normal1 + normal2 + normal3) / 3.;

        let node1 = list_of_nodes.get(&nodes[0]).unwrap().get_coordinate();
        let node2 = list_of_nodes.get(&nodes[1]).unwrap().get_coordinate();
        let node3 = list_of_nodes.get(&nodes[2]).unwrap().get_coordinate();
        
        let d1 = node2 - &node1;
        let d2 = node3 - &node1;
        
        let cross = cross_product(&d1, &d2);
        let norm = cross.l2_dist(&A1::zeros(3)).expect("could not compute l2 normal for triangle normal");

        let triangle_normal;
        let direction = cross.dot(&average_normal);
        if direction < 0.0 {
            triangle_normal = -1.0/norm * cross;
        } else {
            triangle_normal = 1.0/norm * cross;
        }

        list_of_triangles.insert(id + 1, Triangle::new(id + 1, nodes, triangle_normal, norm / 2.));
    });


    (list_of_nodes, list_of_triangles)
}

pub fn convert_arrays_to_nodes_and_triangles_only_one_interface(array_of_nodes: &A2, array_of_triangles: &I2, interface_params: &A1, center: &A1, interface_type: usize) -> (HashMap<usize, Node>, HashMap<usize, Triangle>) {
    // construct Nodes
    let mut list_of_nodes = HashMap::new();
    let interface_normal_function = find_normal_function(interface_type);
    let shape_operator_function = find_shape_operator_function(interface_type);
    (0..array_of_nodes.shape()[0]).into_iter().for_each(|row_iter| {
        let id = row_iter + 1;
        let vertex = array_of_nodes.slice(s![row_iter, ..]).to_owned();
        let normal_vector = interface_normal_function(vertex[0], vertex[1], vertex[2], interface_params, center);
        let shape_operator = shape_operator_function(&vertex, interface_params, center);
        list_of_nodes.insert(id, Node::new_from_array(id, &vertex, &normal_vector, Some(shape_operator))); 
    });
    

    // construct Triangles
    let mut list_of_triangles = HashMap::new();
    (0..array_of_triangles.shape()[0]).into_iter().for_each(|id| {
        let nodes = vec![array_of_triangles[[id, 0]], array_of_triangles[[id, 1]], array_of_triangles[[id, 2]]];
        // find triangle_normal
        let normal1 = list_of_nodes.get(&nodes[0]).expect("node not found").get_normal_vector();
        let normal2 = list_of_nodes.get(&nodes[1]).expect("node not found").get_normal_vector();
        let normal3 = list_of_nodes.get(&nodes[2]).expect("node not found").get_normal_vector();
        let average_normal = (normal1 + normal2 + normal3) / 3.;

        let node1 = list_of_nodes.get(&nodes[0]).unwrap().get_coordinate();
        let node2 = list_of_nodes.get(&nodes[1]).unwrap().get_coordinate();
        let node3 = list_of_nodes.get(&nodes[2]).unwrap().get_coordinate();
        
        let d1 = node2 - &node1;
        let d2 = node3 - &node1;
        
        let cross = cross_product(&d1, &d2);
        let norm = cross.l2_dist(&A1::zeros(3)).expect("could not compute l2 normal for triangle normal");

        let triangle_normal;
        let direction = cross.dot(&average_normal);
        if direction < 0.0 {
            triangle_normal = -1.0/norm * cross;
        } else {
            triangle_normal = 1.0/norm * cross;
        }

        list_of_triangles.insert(id + 1, Triangle::new(id + 1, nodes, triangle_normal, norm / 2.));
    });


    (list_of_nodes, list_of_triangles)
}