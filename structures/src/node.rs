use std::{collections::HashMap, sync::Mutex};

use dual_numbers::{dual_matrix_to_real, dual_vector_to_real};
use ndarray::Axis;
use ndarray_stats::QuantileExt;

use crate::{D2, node_dual::NodeDual, utils::get_rotational_matrix};

use super::{triangle::Triangle, A1, A2};

#[derive(Clone, Debug)]
pub struct Node {
    id: usize, 
    coordinate: A1,
    normal_vector: A1,
    second_fundamental_form: Option<A2>,
    nearby_triangles: Vec<usize>,
    on_electrode: u8,    // 0 if not on it, 1, 2, ... if it is on electrode i
    neighbors: Vec<usize>,  // neighboring nodes
}

impl Node {
    // intitialization functions
    pub fn new(id: usize, coordinate: &Vec<f64>, normal_vector: &Vec<f64>) -> Node {
        Node {id, coordinate: A1::from_vec(coordinate.to_vec()), normal_vector: A1::from_vec(normal_vector.to_vec()), second_fundamental_form: None, nearby_triangles: Vec::new(), on_electrode: 0, neighbors: Vec::new()}
    }
    
    // takes the shape operator and computes the second fundamental form from it. 
    pub fn new_from_array(id: usize, coordinate: &A1, normal_vector: &A1, shape_operator: Option<A2>) -> Node {
        let mut node = Node {id, coordinate: coordinate.to_owned(), normal_vector: normal_vector.to_owned(), second_fundamental_form: None, nearby_triangles: Vec::new(), on_electrode: 0, neighbors: Vec::new()};
        if shape_operator.is_some() {
            node.set_second_fundamental_form_from_shape_operator(shape_operator.expect("shape operator not here"));
        }
        node
    }

    pub fn new_from_dual(node: NodeDual) -> Node {
        let id = node.get_id();
        let coordinate = dual_vector_to_real(&node.get_coordinate());
        let normal_vector = dual_vector_to_real(&node.get_normal_vector());
        let second_fundamental_form_dual = node.get_second_fundamental_form();
        let second_fundamental_form;
        if second_fundamental_form_dual == D2::zeros((1, 1)) {
            second_fundamental_form = None;
        } else {
            second_fundamental_form = Some(dual_matrix_to_real(&second_fundamental_form_dual));
        }

        Node {id, coordinate, normal_vector, second_fundamental_form, nearby_triangles: node.get_near_by_triangles(), on_electrode: node.on_electrode(), neighbors: node.get_neighbors()}
    }

    pub fn get_id(&self) -> usize {
        self.id
    }

    pub fn set_coordinate(&mut self, new_coordinate: A1) {
        self.coordinate = new_coordinate;
    }

    pub fn set_id(&mut self, new_id: usize) {
        self.id = new_id;
    }

    pub fn get_neighbors(&self) -> Vec<usize> {
        self.neighbors.clone()
    }

    pub fn clear_neighbors(&mut self) {
        self.neighbors = Vec::new();
    }

    pub fn get_second_fundamental_form(&self) -> A2 {
        if self.second_fundamental_form.is_some() {
            self.second_fundamental_form.clone().unwrap()
        } else {
            A2::zeros((3, 3))       // should be panic here
        }
    }

    // create second fundamental form from shape operator
    pub fn set_second_fundamental_form_from_shape_operator(&mut self, shape_operator: A2) {
        let rotational_matrix = get_rotational_matrix(&self.normal_vector);

        let temp = shape_operator.dot(&rotational_matrix);  // SR
        let temp = rotational_matrix.t().dot(&temp); // R^TSR
        let mut second_fundamental_form = A2::zeros((2, 2));
        second_fundamental_form[[0, 0]] = temp[[0, 0]];
        second_fundamental_form[[0, 1]] = temp[[0, 1]];
        second_fundamental_form[[1, 0]] = temp[[1, 0]];
        second_fundamental_form[[1, 1]] = temp[[1, 1]];
        
        self.second_fundamental_form = Some(second_fundamental_form);
    }

    pub fn set_second_fundamental_form(&mut self, second_fundamental_form: A2) {
        self.second_fundamental_form = Some(second_fundamental_form);
    }

    pub fn add_nearby_triangle(&mut self, triangle: &Triangle, param: f64, list_of_nodes: &HashMap<usize, Mutex<Node>>) -> bool {
        if self.nearby_triangles.contains(&triangle.get_id()) {     // if the triangle is already included in nearby triangles, do nothing
            return true;
        } else if triangle.get_nodes().contains(&self.get_id()) {   // if the triangle contains the node, add it to nearby triangles and also add its vertices as neighbors
            self.nearby_triangles.push(triangle.get_id());
            for node_id in triangle.get_nodes() {
                if (node_id != self.get_id()) && (self.get_neighbors().contains(&node_id) == false) {
                    self.neighbors.push(node_id);
                }
            }
            return true;
        }else {
            let d = triangle.get_dist(&self.get_coordinate(), list_of_nodes);

            let binding = (&d * &d).sum_axis(Axis(0));
            let val = binding.min().unwrap();
            if val.powf(1.5) < param {
                self.nearby_triangles.push(triangle.get_id());
                return true;
            } else {
                return false;
            }
        }
    }

    pub fn add_nearby_triangle_unmutable(&mut self, triangle: &Triangle, param: f64, list_of_nodes: &HashMap<usize, Node>) -> bool {
        if self.nearby_triangles.contains(&triangle.get_id()) {
            return true;
        } else if triangle.get_nodes().contains(&self.get_id()) {
            self.nearby_triangles.push(triangle.get_id());
            for node_id in triangle.get_nodes() {
                if (node_id != self.get_id()) && (self.get_neighbors().contains(&node_id) == false) {
                    self.neighbors.push(node_id);
                }
            }
            return true;
        }else {
            let d = triangle.unmutable_get_dist(&self.get_coordinate(), list_of_nodes);

            let binding = (&d * &d).sum_axis(Axis(1));
            let val = binding.min().unwrap();
            if val.powf(1.5) < param {
                self.nearby_triangles.push(triangle.get_id());
                return true;
            } else {
                return false;
            }
        }
    }

    pub fn get_coordinate(&self) -> A1 {
        self.coordinate.clone()
    }

    pub fn get_normal_vector(&self) -> A1 {
        self.normal_vector.clone()
    }

    pub fn set_normal_vector(&mut self, normal_vector: A1) {
        self.normal_vector = normal_vector;
    }

    pub fn close_to(&self, triangle: &Triangle) -> bool {
        self.nearby_triangles.contains(&triangle.get_id())
    }

    pub fn get_near_by_triangles(&self) -> Vec<usize> {
        self.nearby_triangles.to_owned()
    }

    pub fn add_near_by_triangles(&mut self, triangle: &Triangle, list_of_nodes: &HashMap<usize, Node>) {
        let n1 = list_of_nodes.get(&triangle.get_nodes()[0]).unwrap();
        let n2 = list_of_nodes.get(&triangle.get_nodes()[1]).unwrap();
        let n3 = list_of_nodes.get(&triangle.get_nodes()[2]).unwrap();

        for id in n1.get_near_by_triangles() {
            if self.nearby_triangles.contains(&id) == false {
                self.nearby_triangles.push(id);
            }
        }
        for id in n2.get_near_by_triangles() {
            if self.nearby_triangles.contains(&id) == false {
                self.nearby_triangles.push(id);
            }
        }
        for id in n3.get_near_by_triangles() {
            if self.nearby_triangles.contains(&id) == false {
                self.nearby_triangles.push(id);
            }
        }
    }

    pub fn set_on_electrode(&mut self, on_electrode: u8) {
        self.on_electrode = on_electrode;
    }

    pub fn on_electrode(&self) -> u8 {
        self.on_electrode
    }
}