use std::{collections::HashMap, println};

use ndarray::{concatenate, s, Axis};
use num_complex::Complex64;
use rayon::iter::{IndexedParallelIterator, IntoParallelIterator, IntoParallelRefIterator, ParallelIterator};

use crate::{A1, A2, D2, I2, node::Node, node_dual::NodeDual, triangle::Triangle, triangle_dual::TriangleDual};


#[derive(Clone)]
pub struct Interface {
    /*
    id: id of interface (unique)
    triangles: id of triangles in interface
    child_interfaces: vector of child interfaces,
    electrical_conductivity: sigma value in this interface,
    nodes: vector of id of nodes in this interface,
    number_of_nodes: number of nodes in this interface,
    */
    id: usize,
    triangles: Vec<usize>,
    child_interfaces: Vec<Interface>,
    electrical_conductivity: Complex64,
    nodes: Vec<usize>
}

impl Interface {
    pub fn new(id: usize, electrical_conductivity: Complex64) -> Interface {
        Interface {id, triangles: Vec::new(), child_interfaces: Vec::new(), electrical_conductivity, nodes: Vec::new() }
    }

    pub fn get_id(&self) -> usize {
        self.id
    }

    pub fn set_id(&mut self, new_id: usize) {
        self.id = new_id;
    }

    pub fn get_number_of_total_nodes(&self) -> usize{
        let mut number_of_nodes = self.nodes.len();
        for interface in &self.child_interfaces {
            number_of_nodes += interface.get_number_of_total_nodes();
        }
        number_of_nodes
    }

    pub fn get_number_of_nodes(&self) -> usize {
        self.nodes.len()
    }

    pub fn get_number_of_total_triangles(&self) -> usize {
        let mut number_of_triangles = self.triangles.len();
        for interface in &self.child_interfaces {
            number_of_triangles += interface.get_number_of_total_triangles();
        }
        number_of_triangles
    }

    pub fn get_number_of_triangles(&self) -> usize {
        self.triangles.len()
    }

    pub fn get_nodes(&self) -> Vec<usize> {
        self.nodes.clone()
    }

    pub fn set_nodes(&mut self, new_nodes: Vec<usize>) {
        self.nodes = new_nodes;
    }

    pub fn set_electrical_conductivity(&mut self, new_electric_conductivity: Complex64) {
        self.electrical_conductivity = new_electric_conductivity;
    }

    pub fn get_electrical_conductivity(&self) -> Complex64 {
        self.electrical_conductivity
    }

    pub fn get_children(&self) -> Vec<Interface> {
        self.child_interfaces.clone()
    }

    // get id of all nodes in interface and its children
    pub fn get_all_nodes(&self) -> Vec<usize> {
        let mut nodes = self.get_nodes();
        for interface in &self.child_interfaces {
            let mut v = interface.get_all_nodes();
            nodes.append(&mut v);
        }
        nodes
    }

    // functions for getting triangles
    pub fn get_triangles(&self) -> Vec<usize> {
        self.triangles.clone()
    }

    pub fn set_triangles(&mut self, new_triangles: Vec<usize>) {
        self.triangles = new_triangles;
    }

    pub fn get_all_triangles(&self) -> Vec<usize> {
        let mut triangles = self.get_triangles();
        for interface in &self.child_interfaces {
            let mut v = interface.get_all_triangles();
            triangles.append(&mut v);
        }
        triangles
    }

    // get a copy of an interface within its descendents and the id of its parent
    pub fn get_interface(&self, id: usize, parent: usize) -> (Interface, usize) {
        if self.id == id {
            return (self.clone(), parent);
        } else {
            for child in self.child_interfaces.clone() {
                if child.contains_inner_interface(id) {
                    let (resulting_interface, parent_id) = child.get_interface(id, self.get_id());
                    return (resulting_interface, parent_id);
                }
            }
            // panic!("This interface does not contain the inner interface")
            return (self.clone(), 0);
        }
    }

    // add triangle to interface if it not in it already
    pub fn add_triangle(&mut self, triangle_id: usize, triangle_nodes: Vec<usize>) -> bool {
        if self.triangles.contains(&triangle_id) {
            return false;
        }
        else {
            self.triangles.push(triangle_id);
            for node_id in triangle_nodes {
                if self.nodes.contains(&node_id) == false {
                    self.nodes.push(node_id);
                }
            }
            return true;
        }
    }

    // recursively add an interface to the correct parrent
    pub fn add_child_interface(&mut self, parent_interface: usize, interface: Interface) -> bool {
        if self.id == parent_interface {
            self.child_interfaces.push(interface);
            return true;
        } else {
            for child in &mut self.child_interfaces {
                if child.add_child_interface(parent_interface, interface.clone()) {
                    return true;
                }                
            }
            return false;
        }
    }

    // update all node/triangle information and also return the full arrays of nodes/triangles and list of nodes/triangles (done recursively)
    pub fn helper_recursive_function(&mut self, start_node_id: usize, start_triangle_id: usize, collection_of_nodes_and_triangles: &HashMap<usize, (A2, I2, HashMap<usize, Node>, HashMap<usize, Triangle>)>, 
        array_of_nodes: A2, array_of_triangles: I2, list_of_nodes: HashMap<usize, Node>, list_of_triangles: HashMap<usize, Triangle>, new_electric_conductivity: Complex64, new_id: usize) -> (A2, I2, HashMap<usize, Node>, HashMap<usize, Triangle>, usize, usize) {

        let (nodes, mut triangles, list_nodes, list_triangles) = collection_of_nodes_and_triangles.get(&self.get_id()).expect("this interface id is not recorded").to_owned();
        
        // get what each node/triangle id needs to be shifted by
        let min_node_id = list_nodes.keys().into_iter().min().unwrap().to_owned();
        let min_triangle_id = list_triangles.keys().into_iter().min().unwrap().to_owned();
        
        let number_of_nodes = nodes.shape()[0];
        let number_of_triangles = triangles.shape()[0];
        
        // create nodes and triangle ids
        let node_ids: Vec<usize> = (start_node_id..start_node_id + number_of_nodes).collect();
        let triangle_ids: Vec<usize> = (start_triangle_id..start_triangle_id + number_of_triangles).collect();
                
        // rename nodes/triangles in the interfaces
        self.set_nodes(node_ids);
        self.set_triangles(triangle_ids);

        // rename nodes in array of triangles
        triangles += start_node_id;
        triangles -= min_node_id;

        // rename nodes in the HashMaps
        // let mut temp_list_of_nodes = HashMap::new();
        // list_nodes.into_iter().for_each(|(old_node_id, old_node)| {
        //     let new_node_id = old_node_id + start_node_id - min_node_id;
        //     let mut new_node = old_node.clone();
        //     new_node.set_id(new_node_id);

        //     temp_list_of_nodes.insert(new_node_id, new_node);
        // });
        let temp_list_of_nodes: HashMap<usize, Node> = list_nodes.into_par_iter().map(|(old_node_id, old_node)| {
            let new_node_id = old_node_id + start_node_id - min_node_id;
            let mut new_node = old_node;
            new_node.set_id(new_node_id);
            (new_node_id, new_node)
        }).collect();

        // rename triangles in the HashMaps
        let temp_list_of_triangles: HashMap<usize, Triangle> = list_triangles.into_par_iter().map(|(old_triangle_id, old_triangle)| {
            let new_triangle_id = old_triangle_id + start_triangle_id - min_triangle_id;
            let mut new_triangle = old_triangle;
            let old_nodes = new_triangle.get_nodes();
            let new_nodes = [
                old_nodes[0] + start_node_id - min_node_id,
                old_nodes[1] + start_node_id - min_node_id,
                old_nodes[2] + start_node_id - min_node_id,
            ];
            new_triangle.set_nodes(new_nodes.to_vec());
            new_triangle.set_id(new_triangle_id);
            (new_triangle_id, new_triangle)
        }).collect();
        // let mut temp_list_of_triangles = HashMap::new();
        // for (old_triangle_id, old_triangle) in list_triangles {
        //     let new_triangle_id = old_triangle_id + start_triangle_id - min_triangle_id;
        //     let mut new_triangle = old_triangle.clone();
        //     let old_nodes = new_triangle.get_nodes();
        //     let new_nodes = vec![old_nodes[0] + start_node_id - min_node_id, old_nodes[1] + start_node_id - min_node_id, old_nodes[2] + start_node_id - min_node_id];
        //     new_triangle.set_nodes(new_nodes);
        //     new_triangle.set_id(new_triangle_id);

        //     temp_list_of_triangles.insert(new_triangle_id, new_triangle);
        // }

        // update constants
        let mut new_start_node_id = start_node_id + number_of_nodes;
        let mut new_start_triangle_id = start_triangle_id + number_of_triangles;

        // now update arrays
        let mut new_array_of_nodes;
        let mut new_array_of_triangles;
        let mut new_list_of_nodes;
        let mut new_list_of_triangles;
        if self.get_id() == 0 {
            new_array_of_nodes = nodes;
            new_array_of_triangles = triangles;
            new_list_of_nodes = temp_list_of_nodes;
            new_list_of_triangles = temp_list_of_triangles;
        } else {
            new_array_of_nodes = concatenate(Axis(0), &[array_of_nodes.view(), nodes.view()]).expect("cannot concatenate nodes");
            new_array_of_triangles = concatenate(Axis(0), &[array_of_triangles.view(), triangles.view()]).expect("cannot concatenate triangles");
            new_list_of_nodes = list_of_nodes;
            new_list_of_nodes.extend(temp_list_of_nodes);

            new_list_of_triangles = list_of_triangles;
            new_list_of_triangles.extend(temp_list_of_triangles);
        }

        // change electrical conductivity
        if self.id == new_id {
            self.electrical_conductivity = new_electric_conductivity;
        }

        // now go through children
        for child in &mut self.child_interfaces {
            (new_array_of_nodes, new_array_of_triangles, new_list_of_nodes, new_list_of_triangles, new_start_node_id, new_start_triangle_id) = child.helper_recursive_function(new_start_node_id, new_start_triangle_id, 
                collection_of_nodes_and_triangles, new_array_of_nodes.clone(), new_array_of_triangles.clone(), new_list_of_nodes.clone(), new_list_of_triangles.clone(), new_electric_conductivity, new_id);
            // child = &mut new_child;
        }
        
        return (new_array_of_nodes, new_array_of_triangles, new_list_of_nodes, new_list_of_triangles, new_start_node_id, new_start_triangle_id);
    }

    // update all node/triangle information and also return the full arrays of nodes/triangles and list of nodes/triangles (done recursively)
    pub fn helper_recursive_function_dual(&mut self, start_node_id: usize, start_triangle_id: usize, collection_of_nodes_and_triangles: &HashMap<usize, (D2, I2, HashMap<usize, NodeDual>, HashMap<usize, TriangleDual>)>, 
        array_of_nodes: D2, array_of_triangles: I2, list_of_nodes: HashMap<usize, NodeDual>, list_of_triangles: HashMap<usize, TriangleDual>, new_electric_conductivity: Complex64, new_id: usize) 
        -> (D2, I2, HashMap<usize, NodeDual>, HashMap<usize, TriangleDual>, usize, usize) {

        let (nodes, mut triangles, list_nodes, list_triangles) = collection_of_nodes_and_triangles.get(&self.get_id()).expect("this interface id is not recorded").to_owned();
        
        // get what each node/triangle id needs to be shifted by
        let min_node_id = list_nodes.keys().into_iter().min().unwrap().to_owned();
        let min_triangle_id = list_triangles.keys().into_iter().min().unwrap().to_owned();
        
        let number_of_nodes = nodes.shape()[0];
        let number_of_triangles = triangles.shape()[0];
        
        // create nodes and triangle ids
        let node_ids: Vec<usize> = (start_node_id..start_node_id + number_of_nodes).collect();
        let triangle_ids: Vec<usize> = (start_triangle_id..start_triangle_id + number_of_triangles).collect();
                
        // rename nodes/triangles in the interfaces
        self.set_nodes(node_ids);
        self.set_triangles(triangle_ids);

        // rename nodes in array of triangles
        triangles += start_node_id;
        triangles -= min_node_id;

        // rename nodes in the HashMaps
        let temp_list_of_nodes: HashMap<usize, NodeDual> = list_nodes.into_par_iter().map(|(old_node_id, old_node)| {
            let new_node_id = old_node_id + start_node_id - min_node_id;
            let mut new_node = old_node;
            new_node.set_id(new_node_id);
            (new_node_id, new_node)
        }).collect();

        // rename triangles in the HashMaps
        let temp_list_of_triangles: HashMap<usize, TriangleDual> = list_triangles.into_par_iter().map(|(old_triangle_id, old_triangle)| {
            let new_triangle_id = old_triangle_id + start_triangle_id - min_triangle_id;
            let mut new_triangle = old_triangle;
            let old_nodes = new_triangle.get_nodes();
            let new_nodes = [
                old_nodes[0] + start_node_id - min_node_id,
                old_nodes[1] + start_node_id - min_node_id,
                old_nodes[2] + start_node_id - min_node_id,
            ];
            new_triangle.set_nodes(new_nodes.to_vec());
            new_triangle.set_id(new_triangle_id);
            (new_triangle_id, new_triangle)
        }).collect();

        // update constants
        let mut new_start_node_id = start_node_id + number_of_nodes;
        let mut new_start_triangle_id = start_triangle_id + number_of_triangles;

        // now update arrays
        let mut new_array_of_nodes;
        let mut new_array_of_triangles;
        let mut new_list_of_nodes;
        let mut new_list_of_triangles;
        if self.get_id() == 0 {
            new_array_of_nodes = nodes;
            new_array_of_triangles = triangles;
            new_list_of_nodes = temp_list_of_nodes;
            new_list_of_triangles = temp_list_of_triangles;
        } else {
            new_array_of_nodes = concatenate(Axis(0), &[array_of_nodes.view(), nodes.view()]).expect("cannot concatenate nodes");
            new_array_of_triangles = concatenate(Axis(0), &[array_of_triangles.view(), triangles.view()]).expect("cannot concatenate triangles");
            new_list_of_nodes = list_of_nodes;
            new_list_of_nodes.extend(temp_list_of_nodes);

            new_list_of_triangles = list_of_triangles;
            new_list_of_triangles.extend(temp_list_of_triangles);
        }

        // change electrical conductivity
        if self.id == new_id {
            self.electrical_conductivity = new_electric_conductivity;
        }

        // now go through children
        for child in &mut self.child_interfaces {
            (new_array_of_nodes, new_array_of_triangles, new_list_of_nodes, new_list_of_triangles, new_start_node_id, new_start_triangle_id) = child.helper_recursive_function_dual(new_start_node_id, new_start_triangle_id, 
                collection_of_nodes_and_triangles, new_array_of_nodes.clone(), new_array_of_triangles.clone(), new_list_of_nodes.clone(), new_list_of_triangles.clone(), new_electric_conductivity, new_id);
            // child = &mut new_child;
        }
        
        return (new_array_of_nodes, new_array_of_triangles, new_list_of_nodes, new_list_of_triangles, new_start_node_id, new_start_triangle_id);
    }

    // update all conductivities recursively
    pub fn update_all_conductivities(&mut self, conductivities: &Vec<Complex64>) {

        let new_conductivity = conductivities[self.id];
        self.electrical_conductivity = new_conductivity;

        // now go through children
        for child in &mut self.child_interfaces {
            child.update_all_conductivities(conductivities);
        }
    }

    pub fn add_nodes(&mut self, nodes: Vec<usize>) {
        for node_id in nodes {
            if self.nodes.contains(&node_id) == false {
                self.nodes.push(node_id);
            }
        }
    }

    pub fn add_triangles(&mut self, triangles: Vec<usize>) {
        for triangle_id in triangles {
            if self.triangles.contains(&triangle_id) == false {
                self.triangles.push(triangle_id);
            }
        }
    }

    // check if an interface contains an inner interface based on id. 
    pub fn contains_inner_interface(&self, interface_id: usize) -> bool {
        // the interface contains itself
        if self.id == interface_id {
            return true;
        }
        
        let children = self.get_children();
        for child in children {
            let result = child.contains_inner_interface(interface_id);
            if result == true {
                return true;
            }
        }

        // if none of the children contains the interface id, return false 
        return false;
    }

    // create array_of_nodes/array_of_triangles for each inner interface
    pub fn create_array_of_nodes_and_triangles_for_each_interface(&self, array_of_nodes: &A2, array_of_triangles: &I2, list_of_nodes: &HashMap<usize, Node>, list_of_triangles: &HashMap<usize, Triangle>) -> HashMap<usize, (A2, I2, HashMap<usize, Node>, HashMap<usize, Triangle>)> {
        let children = self.get_children();

        let mut index_of_nodes_and_triangles = HashMap::new();
        
        // find all nodes and triangles corresponding to this interface
        let mut nodes_ids = self.get_nodes();
        // order the nodes
        nodes_ids.sort();
        // assuming that the interface has at least some nodes
        let min_node_id = nodes_ids.iter().min().unwrap().to_owned(); 
        // I am assuming that all the nodes of the same interface are ordered together. Otherwise this becomes a huge pain (we would have to create a map from old ids to new ids and change the triangles according to this) 
        let triangle_ids = self.get_triangles();

        // ---- pre-size, then fill in parallel (no concatenate) ----
        let mut interface_array_of_nodes = A2::zeros((nodes_ids.len(), 3));
        interface_array_of_nodes.axis_iter_mut(Axis(0)).into_par_iter().zip(nodes_ids.par_iter()).for_each(|(mut row, &node_id)| {
                let node = list_of_nodes.get(&node_id).expect("unable to find node");
                row.assign(&node.get_coordinate());
            });

        let interface_list_of_nodes: HashMap<usize, Node> = nodes_ids.par_iter().enumerate().map(|(i, &node_id)| {
            let counter = i + 1;
            let mut node = list_of_nodes.get(&node_id).expect("unable to find node").clone();
            node.set_id(counter);
            (counter, node)
        }).collect();

        let mut interface_array_of_triangles = I2::zeros((triangle_ids.len(), 3));
        interface_array_of_triangles.axis_iter_mut(Axis(0)).into_par_iter().zip(triangle_ids.par_iter()).for_each(|(mut row, &triangle_id)| {
            let src = array_of_triangles.slice(s![triangle_id - 1, ..]);
            for i in 0..3 {
                row[i] = src[i] - min_node_id + 1;
            }
        });

        let interface_list_of_triangles: HashMap<usize, Triangle> = triangle_ids.par_iter().enumerate().map(|(i, &triangle_id)| {
            let counter = i + 1;
            let mut triangle = list_of_triangles.get(&triangle_id).expect("unable to find triangle").clone();

            let src = array_of_triangles.slice(s![triangle_id - 1, ..]);
            let n0 = src[0] - min_node_id + 1;
            let n1 = src[1] - min_node_id + 1;
            let n2 = src[2] - min_node_id + 1;

            triangle.set_id(counter);
            triangle.set_nodes(vec![n0, n1, n2]);
            (counter, triangle)
        }).collect();

        // let mut interface_array_of_nodes = A2::zeros((0, 3));
        // let mut interface_array_of_triangles = I2::zeros((0, 3));
        // let mut interface_list_of_nodes = HashMap::new();
        // let mut interface_list_of_triangles = HashMap::new();

        // let mut counter = 1;
        // for node_id in nodes_ids {
        //     let mut node = list_of_nodes.get(&node_id).expect("unable to find node").to_owned();
        //     let coordinate = node.get_coordinate();
        //     let coordinate = coordinate.insert_axis(Axis(0));

        //     node.set_id(counter);   // change the node id

        //     interface_list_of_nodes.insert(counter, node);
        //     interface_array_of_nodes = concatenate(Axis(0), &[interface_array_of_nodes.view(), coordinate.view()]).expect("unable to concatenate nodes");
        //     counter += 1;
        // }

        // let mut counter = 1;
        // for triangle_id in triangle_ids {
        //     let mut triangle = list_of_triangles.get(&triangle_id).expect("unable to find trianlge").to_owned();
        //     let mut nodes = array_of_triangles.slice(s![triangle_id - 1,..]).to_owned();
            
        //     // rename the node ids
        //     for i in 0..3 {
        //         nodes[i] = nodes[i] - min_node_id + 1; 
        //     }

        //     triangle.set_id(counter);
        //     triangle.set_nodes(vec![nodes[0], nodes[1], nodes[2]]);
        //     let nodes = nodes.insert_axis(Axis(0));

        //     interface_list_of_triangles.insert(counter, triangle);
        //     interface_array_of_triangles = concatenate(Axis(0), &[interface_array_of_triangles.view(), nodes.view()]).expect("unable to concatenate nodes");
        //     counter += 1;
        // }

        // now everything is ordered, add it to the index
        index_of_nodes_and_triangles.insert(self.get_id(), (interface_array_of_nodes, interface_array_of_triangles, interface_list_of_nodes, interface_list_of_triangles));

        // recursive step into the children
        for child in children {
            let child_index_of_nodes_and_triangles = child.create_array_of_nodes_and_triangles_for_each_interface(array_of_nodes, array_of_triangles, list_of_nodes, list_of_triangles);
            
            // add these to the main HashMaps
            for (interface_id, interface_nodes_and_triangles) in child_index_of_nodes_and_triangles {
                index_of_nodes_and_triangles.insert(interface_id, interface_nodes_and_triangles);
            }
        }

        return index_of_nodes_and_triangles;
    }

    // create array_of_nodes/array_of_triangles for each inner interface
    pub fn create_array_of_nodes_and_triangles_for_each_interface_dual(&self, array_of_nodes: &D2, array_of_triangles: &I2, list_of_nodes: &HashMap<usize, NodeDual>, list_of_triangles: &HashMap<usize, TriangleDual>) 
        -> HashMap<usize, (D2, I2, HashMap<usize, NodeDual>, HashMap<usize, TriangleDual>)> {
        let children = self.get_children();

        let mut index_of_nodes_and_triangles = HashMap::new();
        
        // find all nodes and triangles corresponding to this interface
        let mut nodes_ids = self.get_nodes();
        // order the nodes
        nodes_ids.sort();

        // assuming that the interface has at least some nodes
        let min_node_id = nodes_ids.iter().min().unwrap().to_owned(); 
        // I am assuming that all the nodes of the same interface are ordered together. Otherwise this becomes a huge pain (we would have to create a map from old ids to new ids and change the triangles according to this)
        
        let triangle_ids = self.get_triangles();

        let mut interface_array_of_nodes = D2::zeros((0, 3));
        let mut interface_array_of_triangles = I2::zeros((0, 3));
        let mut interface_list_of_nodes = HashMap::new();
        let mut interface_list_of_triangles = HashMap::new();

        let mut counter = 1;
        for node_id in nodes_ids {
            let mut node = list_of_nodes.get(&node_id).expect("unable to find node").to_owned();
            let coordinate = node.get_coordinate();
            let coordinate = coordinate.insert_axis(Axis(0));

            node.set_id(counter);   // change the node id

            interface_list_of_nodes.insert(counter, node);
            interface_array_of_nodes = concatenate(Axis(0), &[interface_array_of_nodes.view(), coordinate.view()]).expect("unable to concatenate nodes");
            counter += 1;
        }

        let mut counter = 1;
        for triangle_id in triangle_ids {
            let mut triangle = list_of_triangles.get(&triangle_id).expect("unable to find trianlge").to_owned();
            let mut nodes = array_of_triangles.slice(s![triangle_id - 1,..]).to_owned();
            
            // rename the node ids
            for i in 0..3 {
                nodes[i] = nodes[i] - min_node_id + 1; 
            }

            triangle.set_id(counter);
            triangle.set_nodes(vec![nodes[0], nodes[1], nodes[2]]);
            let nodes = nodes.insert_axis(Axis(0));

            interface_list_of_triangles.insert(counter, triangle);
            interface_array_of_triangles = concatenate(Axis(0), &[interface_array_of_triangles.view(), nodes.view()]).expect("unable to concatenate nodes");
            counter += 1;
        }

        // now everything is ordered, add it to the index
        index_of_nodes_and_triangles.insert(self.get_id(), (interface_array_of_nodes, interface_array_of_triangles, interface_list_of_nodes, interface_list_of_triangles));

        // recursive step into the children
        for child in children {
            let child_index_of_nodes_and_triangles = child.create_array_of_nodes_and_triangles_for_each_interface_dual(array_of_nodes, array_of_triangles, list_of_nodes, list_of_triangles);
            
            // add these to the main HashMaps
            for (interface_id, interface_nodes_and_triangles) in child_index_of_nodes_and_triangles {
                index_of_nodes_and_triangles.insert(interface_id, interface_nodes_and_triangles);
            }
        }

        return index_of_nodes_and_triangles;
    }

    // shift all node and triangle ids in this interface when adding this interface to another interface's child
    pub fn shift_all_node_and_triangle_ids(&mut self, shift_nodes_by: usize, shift_triangles_by: usize) {
        let nodes = self.get_nodes();
        let mut new_nodes = Vec::new();
        for i in nodes {
            new_nodes.push(i + shift_nodes_by);
        }

        let triangles = self.get_triangles();
        let mut new_triangles = Vec::new();
        for i in triangles {
            new_triangles.push(i + shift_triangles_by);
        }

        self.set_nodes(new_nodes);
        self.set_triangles(new_triangles);

        // now do the same thing for all children interfaces
        let mut children = self.get_children();
        children.iter_mut().for_each(|child| {
            child.shift_all_node_and_triangle_ids(shift_nodes_by, shift_triangles_by);
        });
        self.child_interfaces = children;
    }

    pub fn calculate_surface_area_of_electrodes(&self, number_of_electrodes: usize, list_of_triangles: &HashMap<usize, Triangle>) -> A1 {
        if self.id != 0 {
            return A1::from_vec(vec![0.0]);
        }
        
        let electrode_areas_m = std::sync::Mutex::new(A1::zeros(number_of_electrodes));
        // go through triangles 
        self.get_triangles().into_par_iter().for_each(|triangle_id| {
            let current_triangle = list_of_triangles.get(&triangle_id).expect("cannot find triangle");
            let current_electrode = current_triangle.on_electrode() as usize;
            if current_electrode != 0 {
                let area = current_triangle.get_area();

                let mut electrode_areas_temp = electrode_areas_m.lock().expect("is on an electrode is being used somewhere else.");
                electrode_areas_temp[current_electrode - 1] += area;
                drop(electrode_areas_temp);
            }
        });
        let electrode_areas = electrode_areas_m.into_inner().unwrap();
        return electrode_areas;
    }

    pub fn print_mesh_data(&self, layer: usize) -> (Vec<Vec<usize>>, Vec<Vec<usize>>, Vec<Complex64>) {
        if layer == 0 {
            println!("Total nodes: {:?}, total triangles: {:?}", self.get_number_of_total_nodes(), self.get_number_of_total_triangles());
        }
        
        let mut number_of_nodes = Vec::new();
        let mut number_of_triangles = Vec::new();
        let mut electrical_conductivities = Vec::new();

        print!("{}", "\t".repeat(layer));
        let c = self.get_electrical_conductivity();
        println!("Interface {:?}: number of nodes: {:?}, number of triangles: {:?}, conductivity: {:?} + {:?}i", self.get_id(), self.get_number_of_nodes(), self.get_number_of_triangles(), c.re, c.im);
        number_of_nodes.push(self.get_nodes());
        number_of_triangles.push(self.get_triangles());
        electrical_conductivities.push(self.get_electrical_conductivity());

        let children = self.get_children();
        for child in children {
            let (nodes, triangles, conductivity) = child.print_mesh_data(layer + 1);
            number_of_nodes.extend(nodes);
            number_of_triangles.extend(triangles);
            electrical_conductivities.extend(conductivity);
        }
        (number_of_nodes, number_of_triangles, electrical_conductivities)
    }
}