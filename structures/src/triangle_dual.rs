use std::{collections::HashMap, sync::Mutex};

use dual_numbers::{dot_product, dual::Dual, dual_l2_norm, real_vector_to_dual};
use ndarray::{concatenate, s, Axis};
use num_complex::Complex64;
use crate::{A1, triangle::Triangle};

use super::{node_dual::NodeDual, D1, D2};

#[derive(Clone)]
pub struct TriangleDual {
    /*
    id: id of triangle (unique)
    nodes: list of id of 3 nodes in this triangle
    triangle_normal: normal vector of the triangle
    area: area of triangle
    on_electrode_boundary: if the triangle intersects the boundary of an electrode
     */
    id: usize,
    nodes: Vec<usize>,
    triangle_normal: D1,
    area: Dual,
    on_electrode: u8, // 0 if not on it, otherwise it is which electrode it is on
}

impl TriangleDual {
    pub fn new(id: usize, nodes: Vec<usize>, triangle_normal: A1, area: f64) -> TriangleDual {
        TriangleDual { id, nodes, triangle_normal: real_vector_to_dual(&triangle_normal), area: Dual::constant(Complex64::new(area, 0.0)), on_electrode: 0}
    }

    pub fn new_from_real(triangle: Triangle) -> TriangleDual {
        let triangle_normal = real_vector_to_dual(&triangle.get_normal_vector());
        let area = Dual::constant(Complex64::new(triangle.get_area(), 0.0));

        TriangleDual { id: triangle.get_id(), nodes: triangle.get_nodes(), triangle_normal, area, on_electrode: triangle.on_electrode()}
    }

    pub fn dual_new(id: usize, nodes: Vec<usize>, triangle_normal: D1, area: Dual) -> TriangleDual {
        TriangleDual { id, nodes, triangle_normal, area , on_electrode: 0}
    }

    pub fn get_area(&self) -> Dual {
        self.area.clone()
    }

    pub fn get_id(&self) -> usize {
        self.id
    }

    pub fn get_normal_vector(&self) -> D1 {
        self.triangle_normal.clone()
    }

    pub fn get_nodes(&self) -> Vec<usize> {
        self.nodes.to_vec()
    }

    pub fn set_nodes(&mut self, new_nodes: Vec<usize>) {
        self.nodes = new_nodes;
    }

    // get the coordinates of the nodes of the triangles. Each row is a different node.
    pub fn unmutable_get_coordinates(&self, all_nodes: &HashMap<usize, NodeDual>) -> D2 {
        let u1 = all_nodes.get(&self.nodes[0]).unwrap().get_coordinate();
        let u1 = u1.into_shape((1, 3)).unwrap();
        
        let u2 = all_nodes.get(&self.nodes[1]).unwrap().get_coordinate();
        let u2 = u2.into_shape((1, 3)).unwrap();

        let u3 = all_nodes.get(&self.nodes[2]).unwrap().get_coordinate();
        let u3 = u3.into_shape((1, 3)).unwrap();
        
        concatenate(Axis(0), &[u1.view(), u2.view(), u3.view()]).unwrap()
    }

    // get the distances between a node and the nodes of the triangle. 
    // each row is the difference between x and a node of the triangle.
    pub fn get_dist(&self, node: &D1, list_of_nodes: &HashMap<usize, Mutex<NodeDual>>) -> D2 {        
        let u1 = list_of_nodes.get(&self.nodes[0]).unwrap().lock().unwrap();
        let d1 = (node - u1.get_coordinate()).into_shape((1, 3)).unwrap();
        drop(u1);

        let u2 = list_of_nodes.get(&self.nodes[1]).unwrap().lock().unwrap();
        let d2 = (node - u2.get_coordinate()).into_shape((1, 3)).unwrap();
        drop(u2);

        let u3 = list_of_nodes.get(&self.nodes[2]).unwrap().lock().unwrap();
        let d3 = (node - u3.get_coordinate()).into_shape((1, 3)).unwrap();
        drop(u3);
        
        concatenate(Axis(0), &[d1.view(), d2.view(), d3.view()]).unwrap()
    }

    // each row is the difference between v and a vertex of the triangle
    pub fn unmutable_get_dist(&self, v: &D1, list_of_nodes: &HashMap<usize, NodeDual>) -> D2 {

        let u1 = list_of_nodes.get(&self.nodes[0]).unwrap().get_coordinate();
        let d1 = (v - u1.clone()).into_shape((1, 3)).unwrap();
        
        let u2 = list_of_nodes.get(&self.nodes[1]).unwrap().get_coordinate();
        let d2 = (v - u2).into_shape((1, 3)).unwrap();

        let u3 = list_of_nodes.get(&self.nodes[2]).unwrap().get_coordinate();
        let d3 = (v - u3).into_shape((1, 3)).unwrap();
        
        let dist = concatenate(Axis(0), &[d1.view(), d2.view(), d3.view()]).unwrap();
        dist
    }

    // check if the triangle has a node as a vertex
    pub fn contains_node(&self, node_id: usize) -> bool {
        self.nodes.contains(&node_id)
    }

    pub fn set_id(&mut self, new_id: usize) {
        self.id = new_id;
    }

    // code for CEM model
    pub fn set_if_on_electrode(&mut self, on_electrode: u8) {
        self.on_electrode = on_electrode;
    }

    pub fn on_electrode(&self) -> u8 {
        self.on_electrode
    }

    // get the centroid and the normal vector of the centroid (calculated as the average of the normal vectors at the vertices)
    pub fn get_centroid(&self, list_of_nodes: &HashMap<usize, NodeDual>) -> (D1, D1) {
        let n1 = list_of_nodes.get(&self.nodes[0]).unwrap();
        let n2 = list_of_nodes.get(&self.nodes[1]).unwrap();
        let n3 = list_of_nodes.get(&self.nodes[2]).unwrap();

        let v1 = n1.get_coordinate();
        let v2 = n2.get_coordinate();
        let v3 = n3.get_coordinate();

        let normal1 = n1.get_normal_vector();
        let normal2 = n2.get_normal_vector();
        let normal3 = n3.get_normal_vector();
        
        ( (v1 + v2 + v3) / 3. , (normal1 + normal2 + normal3) / 3.)
    }

    // get the midpoints of the edges and project them onto the interface
    pub fn get_points_for_refinement_array_version(&self, array_of_nodes: &D2) -> D2 {
        // get vertices of triangle
        let vertices = self.get_nodes();
        let vertex1 = array_of_nodes.slice(s![vertices[0] - 1,..]).to_owned();
        let vertex2 = array_of_nodes.slice(s![vertices[1] - 1,..]).to_owned();
        let vertex3 = array_of_nodes.slice(s![vertices[2] - 1,..]).to_owned();

        // find their midpoints
        let m12 = (&vertex1 + &vertex2) / 2.;
        let m23 = (&vertex2 + &vertex3) / 2.;
        let m31 = (&vertex3 + &vertex1) / 2.;

        let mut mid_point_array = D2::zeros((3, 3));
        mid_point_array.slice_mut(s![0,..]).assign(&m12);
        mid_point_array.slice_mut(s![1,..]).assign(&m23);
        mid_point_array.slice_mut(s![2,..]).assign(&m31);

        mid_point_array
    }

    // get incident angle at a specific vertex (specified by the node)
    // used to estimate the normal vector at a node
    // returns a Dual number which should only have a real part. 
    pub fn get_incident_angle(&self, node: &NodeDual, list_of_nodes: &HashMap<usize, NodeDual>) -> Dual {
        // make sure that the node is a vertex of this triangle
        if self.contains_node(node.get_id()) == false {
            panic!("This node is not in the triangle");
        }

        let mut nodes = self.nodes.clone();
        let a = node.get_coordinate();
        nodes.retain(|&x| x!= node.get_id());   // remove the node_id that is already accounted for
        let b = list_of_nodes.get(&nodes[0]).expect("unable to find node").get_coordinate();
        let c = list_of_nodes.get(&nodes[1]).expect("unable to find node").get_coordinate();
        
        let ab = b - &a;
        let ac = c - &a;
        let dot_product = dot_product(&ab, &ac);
        let norm_ab = dual_l2_norm(&ab);
        let norm_ac = dual_l2_norm(&ac);
        let cos_theta = dot_product / (norm_ab * norm_ac);
        let theta = cos_theta.acos();
        theta
    }
    
}