use std::collections::HashMap;

use dual_numbers::dual::Dual;
use ndarray::prelude::*;
use num_complex::Complex64;

use crate::{node::Node, node_dual::NodeDual, triangle::Triangle, triangle_dual::TriangleDual};

// public 
pub mod node;
pub mod triangle;
pub mod utils;
pub mod interface;
pub mod pattern;

pub mod node_dual;
pub mod triangle_dual;

pub type C1 = Array1<Complex64>;
pub type C2 = Array2<Complex64>;
pub type C3 = Array3<Complex64>;

pub type A1 = Array1<f64>;
pub type A2 = Array2<f64>;
pub type A3 = Array3<f64>;

pub type I1 = Array1<usize>;
pub type I2 = Array2<usize>;

pub type D1 = Array1<Dual>;
pub type D2 = Array2<Dual>;
pub type D3 = Array3<Dual>;

// convert list of Node to list of NodeDual (only for outer interface)
pub fn nodes_to_node_duals(list_of_nodes: HashMap<usize, Node>) -> HashMap<usize, NodeDual> {
    let mut dual_list_of_nodes = HashMap::new();

    list_of_nodes.iter().for_each(|(node_id, node)| {

        let node_dual = NodeDual::new_from_real(node.clone());
        dual_list_of_nodes.insert(*node_id, node_dual);
    });
    dual_list_of_nodes
}

// convert list of Node to list of NodeDual
pub fn node_duals_to_node(list_of_nodes: HashMap<usize, NodeDual>) -> HashMap<usize, Node> {
    let mut dual_list_of_nodes = HashMap::new();

    list_of_nodes.iter().for_each(|(node_id, node)| {

        let node_dual = Node::new_from_dual(node.clone());
        dual_list_of_nodes.insert(*node_id, node_dual);
    });
    dual_list_of_nodes
}

// convert list of Triangle to list of TriangleDual (only for outer interface)
pub fn triangles_to_triangle_duals(list_of_triangles: HashMap<usize, Triangle>) -> HashMap<usize, TriangleDual> {
    let mut dual_list_of_nodes = HashMap::new();

    list_of_triangles.iter().for_each(|(triangle_id, triangle)| {

        let node_dual = TriangleDual::new_from_real(triangle.clone());
        dual_list_of_nodes.insert(*triangle_id, node_dual);
    });
    dual_list_of_nodes
}

// convert list of TriangleDual to list of Triangle
pub fn triangle_duals_to_triangles(list_of_triangles: HashMap<usize, TriangleDual>) -> HashMap<usize, Triangle> {
    let mut dual_list_of_nodes = HashMap::new();

    list_of_triangles.iter().for_each(|(triangle_id, triangle)| {

        let node_dual = Triangle::new_from_dual(triangle.clone());
        dual_list_of_nodes.insert(*triangle_id, node_dual);
    });
    dual_list_of_nodes
}