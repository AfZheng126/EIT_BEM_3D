use std::{collections::HashMap, sync::Mutex};

use dual_numbers::{dot_product, dual::Dual, dual_cross_product, dual_l2_norm, matrix_multiply, real_matrix_to_dual, real_vector_to_dual};
use ndarray::Axis;
use ndarray_stats::QuantileExt;
use num_complex::ComplexFloat;

use crate::{A1, A2, node::Node};

use super::{triangle_dual::TriangleDual, D1, D2};

#[derive(Clone, Debug)]
pub struct NodeDual {
    id: usize, 
    coordinate: D1,
    normal_vector: D1,
    second_fundamental_form: Option<D2>,
    nearby_triangles: Vec<usize>,
    on_electrode: u8,    // 0 if not on it, 1, 2, ... if it is on electrode i
    neighbors: Vec<usize>,  // neighboring nodes
}

impl NodeDual {
    // intitialization functions
    pub fn new(id: usize, coordinate: D1, normal_vector: D1) -> NodeDual {
        NodeDual {id, coordinate, normal_vector, second_fundamental_form: None, nearby_triangles: Vec::new(), on_electrode: 0, neighbors: Vec::new()}
    }

    pub fn new_from_real(node: Node) -> NodeDual {
        let id = node.get_id();
        let coordinate = real_vector_to_dual(&node.get_coordinate());
        let normal_vector = real_vector_to_dual(&node.get_normal_vector());
        let second_fundamental_form = node.get_second_fundamental_form();
        let second_fundamental_form_dual;
        if second_fundamental_form == A2::zeros((1, 1)) {
            second_fundamental_form_dual = None;
        } else {
            second_fundamental_form_dual = Some(real_matrix_to_dual(&second_fundamental_form));
        }

        NodeDual {id, coordinate, normal_vector, second_fundamental_form: second_fundamental_form_dual, nearby_triangles: node.get_near_by_triangles(), on_electrode: node.on_electrode(), neighbors: node.get_neighbors()}
    }
    
    // takes the shape operator and computes the second fundamental form from it. 
    pub fn new_from_array(id: usize, coordinate: &A1, normal_vector: &A1, shape_operator: Option<A2>) -> NodeDual {
        let mut node = NodeDual {id, coordinate: real_vector_to_dual(coordinate), normal_vector: real_vector_to_dual(normal_vector), second_fundamental_form: None, nearby_triangles: Vec::new(), on_electrode: 0, neighbors: Vec::new()};
        if shape_operator.is_some() {
            let shape_operator = shape_operator.expect("shape operator not here");
            node.set_second_fundamental_form_from_shape_operator(real_matrix_to_dual(&shape_operator));
        }
        node
    }

    pub fn dual_new_from_array(id: usize, coordinate: D1, normal_vector: D1, shape_operator: Option<D2>) -> NodeDual {
        let mut node = NodeDual {id, coordinate, normal_vector, second_fundamental_form: None, nearby_triangles: Vec::new(), on_electrode: 0, neighbors: Vec::new()};
        if shape_operator.is_some() {
            node.set_second_fundamental_form_from_shape_operator(shape_operator.expect("shape operator not here"));
        }
        node
    }

    pub fn set_coordinate(&mut self, new_coordinate: D1) {
        self.coordinate = new_coordinate;
    }

    pub fn get_id(&self) -> usize {
        self.id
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


    pub fn get_second_fundamental_form(&self) -> D2 {
        if self.second_fundamental_form.is_some() {
            self.second_fundamental_form.clone().unwrap()
        } else {
            D2::zeros((1, 1))
        }
    }

    // create second fundamental form from shape operator
    pub fn set_second_fundamental_form_from_shape_operator(&mut self, shape_operator: D2) {
        let rotational_matrix = get_rotational_matrix(&self.normal_vector);

        let temp = matrix_multiply(&shape_operator, &rotational_matrix);  // SR
        let temp = matrix_multiply(&rotational_matrix.t().to_owned(), &temp);
        let mut second_fundamental_form = D2::zeros((2, 2));
        second_fundamental_form[[0, 0]] = temp[[0, 0]].clone();
        second_fundamental_form[[0, 1]] = temp[[0, 1]].clone();
        second_fundamental_form[[1, 0]] = temp[[1, 0]].clone();
        second_fundamental_form[[1, 1]] = temp[[1, 1]].clone();
        
        self.second_fundamental_form = Some(second_fundamental_form);
    }

    pub fn set_second_fundamental_form(&mut self, second_fundamental_form: D2) {
        self.second_fundamental_form = Some(second_fundamental_form);
    }

    pub fn add_nearby_triangle(&mut self, triangle: &TriangleDual, param: f64, list_of_nodes: &HashMap<usize, Mutex<NodeDual>>) -> bool {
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
        } else {
            let d = triangle.get_dist(&self.get_coordinate(), list_of_nodes);

            let binding = (&d * &d).sum_axis(Axis(0));
            let val = binding.min().unwrap();

            if val.get_value().abs().powf(1.5) < param {
                self.nearby_triangles.push(triangle.get_id());
                return true;
            } else {
                return false;
            }
        }
    }

    pub fn add_nearby_triangle_unmutable(&mut self, triangle: &TriangleDual, param: f64, list_of_nodes: &HashMap<usize, NodeDual>) -> bool {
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
            if val.get_value().abs().powf(1.5) < param {
                self.nearby_triangles.push(triangle.get_id());
                return true;
            } else {
                return false;
            }
        }
    }

    pub fn get_coordinate(&self) -> D1 {
        self.coordinate.clone()
    }

    pub fn get_normal_vector(&self) -> D1 {
        self.normal_vector.clone()
    }

    pub fn set_normal_vector(&mut self, normal_vector: D1) {
        self.normal_vector = normal_vector;
    }

    pub fn close_to(&self, triangle: &TriangleDual) -> bool {
        self.nearby_triangles.contains(&triangle.get_id())
    }

    pub fn get_near_by_triangles(&self) -> Vec<usize> {
        self.nearby_triangles.to_owned()
    }

    pub fn add_near_by_triangles(&mut self, triangle: &TriangleDual, list_of_nodes: &HashMap<usize, NodeDual>) {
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

// utils

fn get_rotational_matrix(normal_x: &D1) -> D2 {
    // find the rotation matrix that makes n(x) equal to [0, 0, 1]
    let final_normal = D1::from_vec(vec![Dual::zero(), Dual::zero(), Dual::one()]);
    let mut v = dual_cross_product(&normal_x, &final_normal);
    let angle = dot_product(normal_x, &final_normal);

    if dual_l2_norm(&v).get_value().re != 0.0 {
        let norm_of_v = dual_l2_norm(&v);
        v = v / norm_of_v;
    }
    let skew_v = skew_symmetric(&v);
    let v_as_2d_array = v.into_shape((1, 3)).unwrap();
    let rotation_matrix = D2::eye(3) * angle.cos() - matrix_multiply(&v_as_2d_array.t().to_owned(), &v_as_2d_array) * (angle.cos() - 1.0) + skew_v * angle.sin();
    rotation_matrix
}

fn skew_symmetric(v: &D1) -> D2 {
    D2::from_shape_vec((3, 3), vec![Dual::zero(), -v[2].clone(), v[1].clone(), v[2].clone(), Dual::zero(), -v[0].clone(), -v[1].clone(), v[0].clone(), Dual::zero()]).expect("couldn't create matrix")
}