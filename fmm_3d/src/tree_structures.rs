use std::{collections::{HashMap, HashSet}, f64::consts::PI, sync::Mutex};

use libm::{cos, sin};
use ndarray_stats::DeviationExt;
use num_complex::Complex64;
use rayon::iter::{IntoParallelIterator, ParallelIterator};
use structures::{interface::Interface, node::Node, triangle::Triangle, A1, A2, C1, C2};

use crate::{
    apply_matrix::write_result_into_file_4, compute_legendre::{calculate_a_factor, calculate_j_factor_l2l, calculate_j_factor_m2l, calculate_j_factor_m2m, 
        compute_multipole_and_multipole_normal_derivative_for_source, compute_multipole_for_source, compute_multipole_for_target, 
        compute_normalized_associated_legendre_functions_and_derivatives, compute_spherical_harmonics, 
        convert_to_required_spherical_coordinates, convert_to_spherical_coordinates}, function_evaluations::evaluate_near_interaction};

#[derive(Clone, Debug)]
pub struct Tree {
    boxes: HashMap<usize, TreeBox>, // Map of IDs to boxes
    levels: Vec<Vec<usize>>,        // List of boxes at each level
    next_id: usize,                 // Counter to generate unique IDs
    root_edge_length: f64,          // edge length of the root box 
    interface_boxes: HashMap<usize, HashMap<usize, TreeBox>>, // Map of interface IDs to its own collection of boxes that contains only the nodes of that interface
}

impl Tree {
    // Constructor for Tree
    pub(crate) fn new(root_edge_length: f64) -> Self {
        Tree {
            boxes: HashMap::new(),
            levels: Vec::new(),
            next_id: 0,
            root_edge_length,
            interface_boxes: HashMap::new()
        }
    }

    fn get_root_edge_length(&self) -> f64 {
        self.root_edge_length
    }

    // Add a root box
    pub fn add_root(&mut self, list_of_nodes: &HashMap<usize, Node>, list_of_triangles: &HashMap<usize, Triangle>) {
        let id = self.next_id;
        self.next_id += 1;

        let mut root = TreeBox::new(id, None, self.root_edge_length, Vec::new());
        for (_, triangle) in list_of_triangles {
            root.add_triangle_root(triangle);
        }

        root.compute_integral_weights_for_each_node(list_of_nodes, list_of_triangles);

        root.add_near_box(id);
        self.boxes.insert(id, root);
        self.levels.push(vec![id]);
    }

    // Refine level 
    pub fn refine_level(&mut self, level: usize, list_of_nodes: &HashMap<usize, Node>, list_of_triangles: &HashMap<usize, Triangle>) -> bool {
        
        let boxes_in_level = self.get_level(level);
        if boxes_in_level.len() == 0 {
            return false;
        }
        let mut new_level_ids = Vec::new(); // IDs in new refinement level of tree

        let mut list_of_boxes = self.get_boxes(); // get copy of boxes

        // iterate over all boxes in current level
        boxes_in_level.iter().for_each(|current_box_id| {
            let current_box = list_of_boxes.get_mut(current_box_id).expect("box does not exist");

            // check if we should refine this box
            if current_box.should_refine(list_of_nodes, list_of_triangles) {
                // refine the box into smaller boxes that are in the next refinement level
                let mut new_children_ids = self.refine_box(current_box, list_of_nodes, list_of_triangles);
                new_level_ids.append(&mut new_children_ids);
            }
        });

        // add new refinment level ids into tree
        self.levels.push(new_level_ids);

        // now update the new boxes with who is their neighbor and interaction lists
        self.update_relations_on_level(level + 1);
        return true;
    }

    pub fn get_boxes(&self) -> HashMap<usize, TreeBox> {
        self.boxes.clone()
    }

    pub fn get_interface_boxes(&self) -> HashMap<usize, HashMap<usize, TreeBox>> {
        self.interface_boxes.clone()
    }

    pub fn get_level(&self, level: usize) -> Vec<usize> {
        self.levels.get(level).expect("level not found").clone()
    }

    pub fn number_of_levels(&self) -> usize {
        self.levels.len()
    }

    pub fn updated_boxes_for_all_interfaces_from_other_tree(&mut self, other_tree: &Tree) {
        self.interface_boxes = other_tree.interface_boxes.clone();
    }

    pub fn display_tree(&self) -> A2 {
        let all_boxes = self.get_boxes();
        let mut data = A2::zeros((self.boxes.len(), 5));
        for i in 0..self.number_of_levels() {
            let boxes = self.get_level(i);
            println!("\nlevel: {:?}, {:?} boxes", i, boxes.len());
            for box_id in boxes {
                let current_box = all_boxes.get(&box_id).expect("cannot find box");
                // current_box.display_box();
                data[[box_id, 0]] = box_id as f64;
                let center =  current_box.calculate_center(self.get_root_edge_length());
                data[[box_id, 1]] = center[0];
                data[[box_id, 2]] = center[1];
                data[[box_id, 3]] = center[2];
                data[[box_id, 4]] = current_box.get_edge_length();
            }
        }
        println!("full tree done");
        data
    }

    fn refine_box(&mut self, parent: &TreeBox, list_of_nodes: &HashMap<usize, Node>, list_of_triangles: &HashMap<usize, Triangle>) -> Vec<usize> {
        // assuming that we have already checked that the box should be refined

        // first split coordinates
        let edge_length = parent.get_edge_length();
        let parent_location_vector = parent.get_location_vector();

        let children_location_vectors = create_oct_tree_coordinates(&parent_location_vector);
        // now create children boxes
        let mut new_id = self.next_id;
        let parent_id = parent.get_id();
        let mut new_children = Vec::new();

        for i in 0..8 {
            let child_box = TreeBox::new(new_id, Some(parent_id), edge_length / 2.0, children_location_vectors[i].clone());
            new_children.push(child_box);
            new_id += 1;
        }

        // now assign triangles to a unique child box
        let mut nodes_to_assign = parent.get_nodes().clone();
        let mut triangles_assigned = parent.get_triangles().clone();
        let triangles = parent.get_triangles();

        triangles.iter().for_each(|triangle_id| {
            let current_triangle = list_of_triangles.get(triangle_id).expect("triangle not found");
            // go through each child box to see which one contains the centroid of the triangle
            let (trianlge_centroid, _) = current_triangle.get_centroid(list_of_nodes);

            let mut found = false;
            for i in 0..8 {
                if new_children[i].check_if_point_is_in_box(&trianlge_centroid, self.root_edge_length) {
                    new_children[i].add_triangle(current_triangle.get_id());
                    triangles_assigned.retain(|&x| x != *triangle_id);
                    
                    let current_triangle_nodes = current_triangle.get_nodes();
                    for node_id in current_triangle_nodes {
                        if nodes_to_assign.contains(&node_id) {
                            new_children[i].add_node(node_id);
                            // if nodes_to_assign.contains(&node_id) == false {
                            //     println!("node: {:?}, triangle: {:?}", node_id, triangle_id);
                            //     panic!("node was already assigned");
                            // }
                            nodes_to_assign.retain(|&x| x != node_id);
                        }
                    }
                    
                    found = true;
                    break;
                }
            }
            if found == false {
                panic!("centroid was not in any child box.")
            }
        });

        // remove children that do not contain any triangles
        let mut new_children_to_be_added = Vec::new();
        let mut new_children_id = Vec::new();
        let mut new_id = self.next_id;

        for i in 0..8 {
            if new_children[i].number_of_triangles() > 0 {
                let mut child = new_children[i].clone();
                child.change_id(new_id);
                // now update adjoint weights
                child.compute_integral_weights_for_each_node(list_of_nodes, list_of_triangles);
                new_children_to_be_added.push(child);
                new_children_id.push(new_id);
                new_id += 1;
            }
        }
        let number_of_new_children = new_children_to_be_added.len();

        // now add boxes to Tree
        let mut new_id = self.next_id;
        for i in 0..number_of_new_children {
            
            self.boxes.insert(new_id, new_children_to_be_added[i].clone());
            new_id += 1;
        }

        // change the parent Box in the Tree (cannot do this at the same time as adding the boxes due to mutability restrictions)
        let parent_box = self.boxes.get_mut(&parent_id).expect("could not find parent");
        let mut new_id = self.next_id;
        for _ in 0..number_of_new_children {
            parent_box.add_children(new_id);
            new_id += 1;
        }
        self.next_id = new_id;

        new_children_id
    }
    
    fn update_relations_on_level(&mut self, level: usize) {
        let boxes_in_level = self.get_level(level);
        let list_of_boxes = self.get_boxes();
        let root_edge_length = self.get_root_edge_length();

        // first iterate through boxes to find their near neigbhours  // This can be optimized 
        boxes_in_level.iter().for_each(|box_id| {
            let current_box = self.boxes.get_mut(box_id).expect("cannot find box");

            // first check boxes in the same level
            for other_id in &boxes_in_level {
                let other_box = list_of_boxes.get(other_id).expect("unable to find box");
                if current_box.is_near_me(other_box, root_edge_length) {
                    current_box.add_near_box(*other_id);
                }
            }

            // in 3D, every box should have at most 27 near neightbours
            if current_box.get_near_neighbors().len() > 27 {
                println!("boxes in level: {:?}", boxes_in_level);
                println!("current box: {:?} in level: {:?}", box_id, level);
                println!("near neighbours: {:?}", current_box.get_near_neighbors());
                panic!("box has too many near neighbours");
            }

            // now check boxes that are near neighbors of its parent that were not refined (these can be neigbors)
            let parent_id = current_box.get_parent_id();
            let parent_box = list_of_boxes.get(&parent_id).expect("unable to find parent box");
            let parent_near_neighbors = parent_box.get_near_neighbors();
            for parent_neighbor_id in parent_near_neighbors {
                let parent_neighbor_box = list_of_boxes.get(&parent_neighbor_id).expect("unable to find box");
                if parent_neighbor_box.get_children().len() == 0 {
                    if current_box.is_near_me(parent_neighbor_box, self.root_edge_length) {
                        current_box.add_near_box(parent_neighbor_id); // this also makes the children of the current box check this unrefined box in the future
                    } else {
                        // as it is no longer a near neighbor, it has become an box that the current multipole needs to interact with
                        current_box.add_to_interaction_list(parent_neighbor_id);
                    }
                }
            }

        });

        // now get interaction list by looking at children of parent's near neighbors and removing their own near neighbors
        boxes_in_level.iter().for_each(|box_id| {
            let current_box = self.boxes.get_mut(box_id).expect("cannot find box");
            let parent_box = list_of_boxes.get(&current_box.get_parent_id()).expect("cannot find parent");
            let parent_neighbors = parent_box.get_near_neighbors();
            
            let mut entire_interaction_list = current_box.get_interaction_list();
            for parent_neighbor in parent_neighbors { // iterate through all parent neighbors
                let temp_box_children = list_of_boxes.get(&parent_neighbor).expect("cannot find box").get_children();
                for child in temp_box_children {
                    if entire_interaction_list.contains(&child) == false { // add it to the list of children if it has not alreay been added
                        entire_interaction_list.push(child);
                    }
                }
            }

            // remove current box near neighbors
            let near_neighbors: HashSet<usize> = current_box.get_near_neighbors().into_iter().collect();
            entire_interaction_list.retain(|x| !near_neighbors.contains(x));

            current_box.assign_interaction_list(entire_interaction_list);
        });
    }

    fn create_boxes_for_all_interfaces(&mut self, parent_interface: &Interface) {

        let children_interfaces = parent_interface.get_children();

        if children_interfaces.len() != 0 {
            for child in children_interfaces {
                self.create_boxes_for_all_interfaces(&child);
            }
        }

        self.create_boxes_for_interface(parent_interface);
    }

    pub fn create_boxes_for_interface(&mut self, interface: &Interface) {
        let interface_id = interface.get_id();

        // clone the tree's boxes
        let mut interface_boxes = self.get_boxes();

        interface_boxes.iter_mut().for_each(|(_, current_box)| {
            
            // remove all multipole information from it
            current_box.clear_info();

            // remove all nodes that are not in the interface
            current_box.remove_nodes_and_triangles_not_in_interface(interface);
        });


        // add the new collection of boxes to the tree structure
        self.interface_boxes.insert(interface_id, interface_boxes);
    }

    fn get_boxes_for_interface(&self, interface_id: usize) -> HashMap<usize, TreeBox> {
        let interface_boxes = self.interface_boxes.get(&interface_id).expect("boxes for this interface does not exist");
        return interface_boxes.clone();
    }

    // code for FMM ------------------------------------------------------------------------

    // upward pass: create multipole expansion from the finest level to the coarsest level
    pub fn upward_pass(&mut self, list_of_nodes: &HashMap<usize, Node>, list_of_triangles: &HashMap<usize, Triangle>, gamma: &C1, p: usize) {
        // println!("starting upward pass to calculate all multipoles");
        let boxes = self.get_boxes();
        let boxes_m = Mutex::new(boxes);

        // iterate through the levels
        (0..self.number_of_levels()).rev().for_each(|level| {
            // println!("level: {:?} ---------------", level);
            let boxes_in_level = self.get_level(level);
 
            boxes_in_level.into_iter().for_each(|box_id| {
                let boxes_temp = boxes_m.lock().expect("final vals is being used somewhere else");
                let mut current_box = boxes_temp.get(&box_id).expect("unable to find box").clone();
                drop(boxes_temp);

                if current_box.get_number_of_children() == 0 {
                    // create multipole expansion 
                    current_box.create_multipole_green(list_of_nodes, list_of_triangles, gamma, p);
                } else {
                    // create multipole expansion using the multipole expansion of its children
                    let children_ids = current_box.get_children();
                    let mut children = Vec::new();

                    let boxes_temp = boxes_m.lock().expect("final vals is being used somewhere else");
                    for child_id in children_ids {
                        let child_box = boxes_temp.get(&child_id).expect("unable to find box").clone();
                        children.push(child_box);
                    }
                    drop(boxes_temp);

                    // now compute multipole 
                    // println!("creating multipole from children");
                    current_box.create_multipole_green_from_children(list_of_nodes, list_of_triangles, &children, p);
                }

                // update box
                let mut boxes_temp = boxes_m.lock().expect("final vals is being used somewhere else");
                boxes_temp.insert(box_id, current_box);
                drop(boxes_temp);

            });
        });
        let final_boxes = boxes_m.into_inner().unwrap();
        self.boxes = final_boxes;
        // println!("upward pass is done");
    }

    // only uses multipole expansion, not local expansion, complexity is O(N)
    pub fn downward_pass(&self, list_of_nodes: &HashMap<usize, Node>, list_of_triangles: &HashMap<usize, Triangle>, gamma: &C1, p: usize) -> (C1, C1) {
        // println!("starting downward pass");
        let number_of_nodes = list_of_nodes.len();
        let boxes = self.get_boxes();

        let green_vals_m = Mutex::new(C1::zeros(number_of_nodes));
        let kernal_vals_m = Mutex::new(C1::zeros(number_of_nodes));

        // let green_vals_m2 = Mutex::new(C1::zeros(number_of_nodes));
        // let kernal_vals_m2 = Mutex::new(C1::zeros(number_of_nodes));

        // let temp = self.get_boxes();
        // let mut temp_boxes = HashMap::new();
        // temp_boxes.insert(25, temp.get(&25).unwrap().to_owned());        

        // iterate over all boxes
        boxes.clone().into_par_iter().for_each(|(_, current_box)| {
            // println!("box {:?}\n interaction list = {:?}", current_box.get_id(), current_box.get_interaction_list());
            // evaluate fmm interactions
            if current_box.get_interaction_list().len() != 0 {
                // evaluate multipole at all boxes in interaction list
                current_box.get_interaction_list().into_iter().for_each(|other_box_id: usize| {
                    let other_box = boxes.get(&other_box_id).expect("unable to find box");
                    // println!("nodes to consider = {:?}", other_box.get_nodes());
                    // evaluate multipole at all nodes in this other box
                    // println!("far away interaction between {:?} and {:?}", current_box.get_id(), other_box_id);
                    other_box.get_nodes().into_iter().for_each(|node_id| {
                        let node = list_of_nodes.get(node_id).expect("unable to find node");
                        let (green_val, kernal_val) = current_box.evaluate_green_and_gradient_at_x_multipole_expansion(&node.get_coordinate(), &node.get_normal_vector(), list_of_nodes, list_of_triangles, p);

                        // update_values
                        let mut green_vals_temp = green_vals_m.lock().expect("green vals is being used somewhere else");
                        green_vals_temp[*node_id - 1] += green_val;
                        drop(green_vals_temp);
                        let mut kernal_vals_temp = kernal_vals_m.lock().expect("kernal vals is being used somewhere else");
                        kernal_vals_temp[*node_id - 1] += kernal_val;
                        drop(kernal_vals_temp);
                    });

                    // println!("close interaction between {:?} and {:?}", current_box.get_id(), other_box_id);
                    // let own_triangles = current_box.get_triangles();
                    // own_triangles.into_iter().for_each(|triangle_id| {
                    //     let triangle = list_of_triangles.get(triangle_id).expect("unable to find triangle");
                    //     let triangle_nodes = triangle.get_nodes();
                    //     // current_box.get_near_neighbors().into_iter().for_each(|other_box_id| {
                    //         // let other_box = boxes.get(&other_box_id).expect("unable to find box");
                    //     other_box.get_nodes().into_iter().for_each(|node_id| {
                    //         let x = list_of_nodes.get(node_id).expect("unable to find node");

                    //                 // println!("near evaluation");
                    //         let (kernal_gamma_weights, green_gamma_weights) = evaluate_near_interaction(&x, triangle, list_of_nodes);

                    //                 // update values
                    //         let mut green_vals_temp2 = green_vals_m2.lock().expect("final vals is being used somewhere else");
                    //         green_vals_temp2[node_id - 1] = green_vals_temp2[node_id - 1] 
                    //             + green_gamma_weights[[0, 0]] * gamma[triangle_nodes[0] - 1] 
                    //             + green_gamma_weights[[0, 1]] * gamma[triangle_nodes[1] - 1] 
                    //             + green_gamma_weights[[0, 2]] * gamma[triangle_nodes[2] - 1];
                    //         drop(green_vals_temp2);
                    //         let mut kernal_vals_temp2 = kernal_vals_m2.lock().expect("final vals is being used somewhere else");
                    //         kernal_vals_temp2[node_id - 1] = kernal_vals_temp2[node_id - 1] 
                    //             + kernal_gamma_weights[[0, 0]] * gamma[triangle_nodes[0] - 1] 
                    //             + kernal_gamma_weights[[0, 1]] * gamma[triangle_nodes[1] - 1] 
                    //             + kernal_gamma_weights[[0, 2]] * gamma[triangle_nodes[2] - 1];
                    //         drop(kernal_vals_temp2);
                    //     });
                    //     // });
                    // });
                });
            }
            
            // if the box has no children, then compute near interactions
            if current_box.get_children().len() == 0 {
                let own_triangles = current_box.get_triangles();
                own_triangles.into_par_iter().for_each(|triangle_id| {
                    let triangle = list_of_triangles.get(triangle_id).expect("unable to find triangle");
                    let triangle_nodes = triangle.get_nodes();
                    current_box.get_near_neighbors().into_iter().for_each(|other_box_id| {
                        let other_box = boxes.get(&other_box_id).expect("unable to find box");
                        other_box.get_nodes().into_iter().for_each(|node_id| {
                            let x = list_of_nodes.get(node_id).expect("unable to find node");

                            // println!("near evaluation");
                            let (kernal_gamma_weights, green_gamma_weights) = evaluate_near_interaction(&x, triangle, list_of_nodes);

                            // update values
                            let mut green_vals_temp = green_vals_m.lock().expect("final vals is being used somewhere else");
                            green_vals_temp[node_id - 1] = green_vals_temp[node_id - 1] 
                                + green_gamma_weights[[0, 0]] * gamma[triangle_nodes[0] - 1] 
                                + green_gamma_weights[[0, 1]] * gamma[triangle_nodes[1] - 1] 
                                + green_gamma_weights[[0, 2]] * gamma[triangle_nodes[2] - 1];
                            drop(green_vals_temp);
                            let mut kernal_vals_temp = kernal_vals_m.lock().expect("final vals is being used somewhere else");
                            kernal_vals_temp[node_id - 1] = kernal_vals_temp[node_id - 1] 
                                + kernal_gamma_weights[[0, 0]] * gamma[triangle_nodes[0] - 1] 
                                + kernal_gamma_weights[[0, 1]] * gamma[triangle_nodes[1] - 1] 
                                + kernal_gamma_weights[[0, 2]] * gamma[triangle_nodes[2] - 1];
                            drop(kernal_vals_temp);
                        });
                    });
                });
            }
        });

        let green_vals = green_vals_m.into_inner().unwrap();
        let kernal_vals = kernal_vals_m.into_inner().unwrap();
        // let green_vals2 = green_vals_m2.into_inner().unwrap();
        // let kernal_vals2 = kernal_vals_m2.into_inner().unwrap();

        // write_result_into_file_4(&green_vals, "green.txt");
        // write_result_into_file_4(&kernal_vals, "kernal.txt");
        // write_result_into_file_4(&green_vals2, "green2.txt");
        // write_result_into_file_4(&kernal_vals2, "kernal2.txt");
        // std::process::exit(0x0100);
        
        // println!("done downward pass");
        (kernal_vals, green_vals)
    }

    // recursive function that does upward pass for all interfaces 
    pub fn upward_pass_for_all_interfaces_individually(&mut self, list_of_nodes: &HashMap<usize, Node>, list_of_triangles: &HashMap<usize, Triangle>, gamma: &C1, p: usize, parent_interface: &Interface) {
        // first create all boxes if the parent is the root 
        if parent_interface.get_id() == 0 {
            self.create_boxes_for_all_interfaces(parent_interface);

            // for (interface_id, boxes) in &self.interface_boxes {
            //     println!("interface = {:?}: boxes = {:?}", interface_id, boxes.keys());

            //     for (_box_id, b) in boxes {
            //         b.display_box();
            //     }
            // }
        }

        // upward pass for the parent interface (base case)
        self.upward_pass_for_interface(list_of_nodes, list_of_triangles, gamma, p, parent_interface);

        // upward pass for the children recursively
        for child in parent_interface.get_children() {
            self.upward_pass_for_all_interfaces_individually(list_of_nodes, list_of_triangles, gamma, p, &child);
        }
    }

    // upward pass: create multipole expansion from the finest level to the coarsest level for a specific interface
    pub fn upward_pass_for_interface(&mut self, list_of_nodes: &HashMap<usize, Node>, list_of_triangles: &HashMap<usize, Triangle>, gamma: &C1, p: usize, interface: &Interface) {
        // println!("starting upward pass to calculate all multipoles");
        let boxes = self.get_boxes_for_interface(interface.get_id());
        let boxes_m = Mutex::new(boxes);

        // iterate through the levels
        (0..self.number_of_levels()).rev().for_each(|level| {
            // println!("level: {:?} ---------------", level);
            let boxes_in_level = self.get_level(level);
 
            boxes_in_level.into_iter().for_each(|box_id| {
                let boxes_temp = boxes_m.lock().expect("final vals is being used somewhere else");
                let mut current_box = boxes_temp.get(&box_id).expect("unable to find box").clone();
                drop(boxes_temp);

                // if the current box has no triangles (and hence no nodes), do not create its multipole
                if current_box.get_number_of_triangles() == 0 {
                    return;
                }

                if current_box.get_number_of_children() == 0 {
                    // create multipole expansion 
                    current_box.create_multipole_green(list_of_nodes, list_of_triangles, gamma, p);
                } else {
                    // create multipole expansion using the multipole expansion of its children
                    let children_ids = current_box.get_children();
                    let mut children = Vec::new();

                    let boxes_temp = boxes_m.lock().expect("final vals is being used somewhere else");
                    for child_id in children_ids {
                        let child_box = boxes_temp.get(&child_id).expect("unable to find box").clone();
                        // only consider this child if it is non-empty
                        if child_box.get_number_of_triangles() != 0 {
                            children.push(child_box);
                        }
                    }
                    drop(boxes_temp);

                    // now compute multipole 
                    // println!("creating multipole from children");
                    current_box.create_multipole_green_from_children(list_of_nodes, list_of_triangles, &children, p);
                }

                // update box
                let mut boxes_temp = boxes_m.lock().expect("final vals is being used somewhere else");
                boxes_temp.insert(box_id, current_box);
                drop(boxes_temp);

            });
        });

        let final_boxes = boxes_m.into_inner().unwrap();
        self.interface_boxes.insert(interface.get_id(), final_boxes);
    }

    // performs the downward pass that computes the contributions of interface_1 to the nodes on interface_2
    // interface_1 is the source, interface_2 is the target
    pub fn downward_pass_between_interfaces(&mut self, list_of_nodes: &HashMap<usize, Node>, list_of_triangles: &HashMap<usize, Triangle>, gamma: &C1, p: usize, interface_1: &Interface, interface_2: &Interface) -> (C1, C1) {

        let number_of_nodes = list_of_nodes.len();

        // get the boxes for interface_1, which are the same boxes of the overall tree, but with only nodes belonging to interface_1
        let boxes_1 = self.get_boxes_for_interface(interface_1.get_id());
        // get the boxes for interface_2, which are the same boxes of the overall tree, but with only nodes belonging to interface_2
        let boxes_2 = self.get_boxes_for_interface(interface_2.get_id());

        let green_vals_m = Mutex::new(C1::zeros(number_of_nodes));
        let kernal_vals_m = Mutex::new(C1::zeros(number_of_nodes));

        // iterate over all boxes of interface_1
        boxes_1.clone().into_par_iter().for_each(|(_, current_box)| {
            // if the current box has no triangles (which also then implies it has no nodes), then the box does not contribute
            if current_box.get_number_of_triangles() == 0 {
                return;
            }

            // evaluate fmm interactions
            if current_box.get_interaction_list().len() != 0 {
                // evaluate multipole at all boxes in interaction list
                current_box.get_interaction_list().into_iter().for_each(|other_box_id: usize| {
                    let other_box = boxes_2.get(&other_box_id).expect("unable to find box");
                    // println!("nodes to consider = {:?}", other_box.get_nodes());
                    // evaluate multipole at all nodes in this other box
                    // println!("far away interaction between {:?} and {:?}", current_box.get_id(), other_box_id);
                    other_box.get_nodes().into_iter().for_each(|node_id| {
                        let node = list_of_nodes.get(node_id).expect("unable to find node");
                        let (green_val, kernal_val) = current_box.evaluate_green_and_gradient_at_x_multipole_expansion(&node.get_coordinate(), &node.get_normal_vector(), list_of_nodes, list_of_triangles, p);

                        // update_values
                        let mut green_vals_temp = green_vals_m.lock().expect("green vals is being used somewhere else");
                        green_vals_temp[*node_id - 1] += green_val;
                        drop(green_vals_temp);
                        let mut kernal_vals_temp = kernal_vals_m.lock().expect("kernal vals is being used somewhere else");
                        kernal_vals_temp[*node_id - 1] += kernal_val;
                        drop(kernal_vals_temp);
                    });
                });
            }
            
            // if the box has no children, then compute near interactions
            if current_box.get_children().len() == 0 {
                let own_triangles = current_box.get_triangles();
                own_triangles.into_par_iter().for_each(|triangle_id| {
                    let triangle = list_of_triangles.get(triangle_id).expect("unable to find triangle");
                    let triangle_nodes = triangle.get_nodes();
                    current_box.get_near_neighbors().into_iter().for_each(|other_box_id| {
                        let other_box = boxes_2.get(&other_box_id).expect("unable to find box");
                        other_box.get_nodes().into_iter().for_each(|node_id| {
                            let x = list_of_nodes.get(node_id).expect("unable to find node");

                            // println!("near evaluation");
                            let (kernal_gamma_weights, green_gamma_weights) = evaluate_near_interaction(&x, triangle, list_of_nodes);

                            // update values
                            let mut green_vals_temp = green_vals_m.lock().expect("final vals is being used somewhere else");
                            green_vals_temp[node_id - 1] = green_vals_temp[node_id - 1] 
                                + green_gamma_weights[[0, 0]] * gamma[triangle_nodes[0] - 1] 
                                + green_gamma_weights[[0, 1]] * gamma[triangle_nodes[1] - 1] 
                                + green_gamma_weights[[0, 2]] * gamma[triangle_nodes[2] - 1];
                            drop(green_vals_temp);
                            let mut kernal_vals_temp = kernal_vals_m.lock().expect("final vals is being used somewhere else");
                            kernal_vals_temp[node_id - 1] = kernal_vals_temp[node_id - 1] 
                                + kernal_gamma_weights[[0, 0]] * gamma[triangle_nodes[0] - 1] 
                                + kernal_gamma_weights[[0, 1]] * gamma[triangle_nodes[1] - 1] 
                                + kernal_gamma_weights[[0, 2]] * gamma[triangle_nodes[2] - 1];
                            drop(kernal_vals_temp);
                        });
                    });
                });
            }
        });
        
        let green_vals = green_vals_m.into_inner().unwrap();
        let kernal_vals = kernal_vals_m.into_inner().unwrap();

        (kernal_vals, green_vals)
    }

    // downward pass but also with adjoint computation
    pub fn downward_pass_adjoint(&self, list_of_nodes: &HashMap<usize, Node>, list_of_triangles: &HashMap<usize, Triangle>, gamma_green: &C1, gamma_kernal: &C1, 
        p: usize) -> (C1, C1) {
        // println!("starting downward pass");
        let number_of_nodes = list_of_nodes.len();
        let boxes = self.get_boxes();

        let adjoint_green_vals_m = Mutex::new(C1::zeros(number_of_nodes));
        let adjoint_kernal_vals_m = Mutex::new(C1::zeros(number_of_nodes));
        
        // iterate over all boxes
        boxes.clone().into_par_iter().for_each(|(_, current_box)| {
            // evaluate fmm interactions
            if current_box.get_interaction_list().len() != 0 && current_box.nodes.len() != 0 {  // skip evaluation of multipoles if it has no nodes
                // evaluate multipole at all boxes in interaction list
                let mut current_box = current_box.clone();
                current_box.create_multipoles_adjoint(list_of_nodes, gamma_green, gamma_kernal, p);
                current_box.get_interaction_list().into_iter().for_each(|other_box_id: usize| {
                    let other_box = boxes.get(&other_box_id).expect("unable to find box");
                    // evaluate multipole at all sources (triangles) in the other box
                    let other_adjoint_weights = &other_box.adjoint_weights_for_each_node;
                    other_adjoint_weights.into_iter().for_each(|(node_id, weight)| {  // iterate over the nodes y which belong in the triangle sources (basically iterating over triangles)
                        let node = list_of_nodes.get(node_id).expect("unable to find node");
                        let (adjoint_green_val, adjoint_kernal_val) = current_box.evaluate_y_at_multipoles_in_adjoint(&node.get_coordinate(), list_of_nodes, list_of_triangles, p);

                        // update adjoint values
                        let mut adjoint_green_vals_temp = adjoint_green_vals_m.lock().expect("green vals is being used somewhere else");
                        adjoint_green_vals_temp[*node_id - 1] += weight * adjoint_green_val;
                        drop(adjoint_green_vals_temp);
                        let mut adjoint_kernal_vals_temp = adjoint_kernal_vals_m.lock().expect("kernal vals is being used somewhere else");
                        adjoint_kernal_vals_temp[*node_id - 1] += weight * adjoint_kernal_val;
                        drop(adjoint_kernal_vals_temp);
                    });
                });
            }
            
            // if the box has no children, then compute near interactions
            if current_box.get_children().len() == 0 {
                let own_nodes = current_box.get_nodes();    // these are the sources
                own_nodes.into_iter().for_each(|node_id| {  // will skip this if the box has no nodes
                    let source = list_of_nodes.get(node_id).expect("unable to find node");
                    current_box.get_near_neighbors().into_iter().for_each(|other_box_id| {
                        let other_box = boxes.get(&other_box_id).expect("unable to find box");
                        other_box.get_triangles().into_par_iter().for_each(|triangle_id| {  // iterate over the target triangles
                            let triangle = list_of_triangles.get(triangle_id).expect("unable to find triangle");
                            let triangle_nodes = triangle.get_nodes();
                            let (kernal_gamma_weights, green_gamma_weights) = evaluate_near_interaction(&source, triangle, list_of_nodes);

                            // update values
                            // for adjoint, you change the y nodes
                            for i in 0..3 {
                                let triangle_node_id = triangle_nodes[i];
                                let mut adjoint_green_vals_temp = adjoint_green_vals_m.lock().expect("final vals is being used somewhere else");
                                adjoint_green_vals_temp[triangle_node_id - 1] += green_gamma_weights[[0, i]] * gamma_green[node_id - 1];
                                drop(adjoint_green_vals_temp);

                                let mut adjoint_kernal_vals_temp = adjoint_kernal_vals_m.lock().expect("final vals is being used somewhere else");
                                adjoint_kernal_vals_temp[triangle_node_id - 1] += kernal_gamma_weights[[0, i]] * gamma_kernal[node_id - 1];
                                drop(adjoint_kernal_vals_temp);
                            }
                        });
                    });
                });
            }
        });

        let adjoint_green_vals = adjoint_green_vals_m.into_inner().unwrap();
        let adjoint_kernal_vals = adjoint_kernal_vals_m.into_inner().unwrap();
        // println!("done downward pass");
        (adjoint_kernal_vals, adjoint_green_vals)
    }

    // downward pass but also with adjoint computation
    pub fn downward_pass_adjoint_test(&self, list_of_nodes: &HashMap<usize, Node>, list_of_triangles: &HashMap<usize, Triangle>, gamma_green: &C1, gamma_kernal: &C1, 
        p: usize) -> (C1, C1, C2) {
        // println!("starting downward pass");
        let number_of_nodes = list_of_nodes.len();
        let boxes = self.get_boxes();
        let number_of_boxes = boxes.len();

        let adjoint_green_vals_m = Mutex::new(C1::zeros(number_of_nodes));
        let adjoint_kernal_vals_m = Mutex::new(C1::zeros(number_of_nodes));
        let adjoint_green_vals_m2 = Mutex::new(C1::zeros(number_of_nodes));
        let adjoint_kernal_vals_m2 = Mutex::new(C1::zeros(number_of_nodes));


        let test_m = Mutex::new(C2::zeros((boxes.len() + number_of_nodes, 4)));

        let mut temp_boxes = HashMap::new();
        // temp_boxes.insert(25, boxes.get(&25).unwrap().to_owned());
        // temp_boxes.insert(28, boxes.get(&28).unwrap().to_owned());
        temp_boxes.insert(27, boxes.get(&27).unwrap().to_owned());
        // temp_boxes.insert(31, boxes.get(&31).unwrap().to_owned());
        // // temp_boxes.insert(32, boxes.get(&32).unwrap().to_owned());
        // // temp_boxes.insert(35, boxes.get(&35).unwrap().to_owned());
        // // temp_boxes.insert(36, boxes.get(&36).unwrap().to_owned());
        //// temp_boxes.insert(39, boxes.get(&39).unwrap().to_owned());
        // // temp_boxes.insert(40, boxes.get(&40).unwrap().to_owned());
        // let mut test_val = 0.0;
        
        // iterate over all boxes
        boxes.clone().into_iter().for_each(|(_, current_box)| {
            let mut current_box = current_box.clone();
            current_box.clear_info();
            // evaluate fmm interactions
            if current_box.get_interaction_list().len() != 0 && current_box.nodes.len() > 0 {  // skip evaluation of multipoles if it has no nodes
                // evaluate multipole at all boxes in interaction list
                // current_box.get_nodes().into_iter().for_each(|node_id| {
                //     let source = list_of_nodes.get(node_id).expect("unable to find node");
                //     current_box.get_interaction_list().into_iter().for_each(|other_box_id: usize| {
                //         let other_box = boxes.get(&other_box_id).expect("unable to find box");
                //         // evaluate multipole at all sources (triangles) in the other box
                //         other_box.get_triangles().into_iter().for_each(|triangle_id| {
                //             let triangle = list_of_triangles.get(triangle_id).expect("unable to find triangle");
                //             let triangle_nodes = triangle.get_nodes();
                //             let (kernal_gamma_weights, green_gamma_weights) = evaluate_near_interaction(&source, triangle, list_of_nodes);

                //             // update values
                //             // for adjoint, you change the y nodes
                //             for i in 0..3 {
                //                 let triangle_node_id = triangle_nodes[i];
                //                 let mut adjoint_green_vals_temp = adjoint_green_vals_m.lock().expect("final vals is being used somewhere else");
                //                 adjoint_green_vals_temp[triangle_node_id - 1] += green_gamma_weights[[0, i]] * gamma_green[node_id - 1];
                //                 drop(adjoint_green_vals_temp);

                //                 let mut adjoint_kernal_vals_temp = adjoint_kernal_vals_m.lock().expect("final vals is being used somewhere else");
                //                 adjoint_kernal_vals_temp[triangle_node_id - 1] += kernal_gamma_weights[[0, i]] * gamma_kernal[node_id - 1];
                //                 drop(adjoint_kernal_vals_temp);

                //                 if triangle_node_id == 1755 {
                //                     let mut test_temp = test_m.lock().unwrap();
                //                     if test_temp[[current_box.get_id(), 0]] == Complex64::new(1.0, 0.0) {
                //                         test_temp[[current_box.get_id(), 0]] = Complex64::new(3.0, 0.0);
                //                     }
                //                     test_temp[[current_box.get_id(), 3]] += green_gamma_weights[[0, i]] * gamma_green[node_id - 1];

                //                     test_temp[[number_of_boxes + node_id - 1, 1]] += Complex64::new(1.0, 0.0); 


                //                     drop(test_temp);
                //                 }
                //             }
                //         });
                //     });
                // });
                if current_box.get_nodes().len() > 1 {  // more than one node, so you can form multipoles
                    // println!("interaction list of {:?} = {:?}", current_box.get_id(), current_box.get_interaction_list());
                    // let center = current_box.get_center_of_all_nodes_adjoint(list_of_nodes);
                    // println!("center = {:?}", center);
                    current_box.get_interaction_list().into_iter().for_each(|other_box_id: usize| {
                        if other_box_id == 25 {
                            println!("interaction between {:?} and {:?}", current_box.get_id(), other_box_id);
                            current_box.create_multipoles_adjoint(list_of_nodes, gamma_green, gamma_kernal, p);
                            let other_box = boxes.get(&other_box_id).expect("unable to find box");
                            // evaluate multipole at all sources (triangles) in the other box
                            let other_adjoint_weights = &other_box.adjoint_weights_for_each_node;
                            // println!("n = {:?}", other_adjoint_weights.keys());
                            other_adjoint_weights.into_iter().for_each(|(node_id, weight)| {  // iterate over the nodes y which belong in the triangle sources (basically iterating over triangles)
                                let node = list_of_nodes.get(node_id).expect("unable to find node");
                                let (adjoint_green_val, adjoint_kernal_val) = current_box.evaluate_y_at_multipoles_in_adjoint(&node.get_coordinate(), list_of_nodes, list_of_triangles, p);

                                if adjoint_green_val.is_nan() {
                                    println!("current box = {:?}, num nodes = {:?}\nmultipoles = {:?}", current_box.get_id(), current_box.get_nodes().len(), current_box.adjoint_multipoles.clone().unwrap());
                                    panic!("This should not happen");
                                }

                                if *node_id >= 2037 && *node_id <= 2040 {
                                    println!("weight = {:?}, node id = {:?}, adjoint green = {:?}", weight, node_id, adjoint_green_val);
                                }

                                // update adjoint values
                                let mut adjoint_green_vals_temp = adjoint_green_vals_m.lock().expect("green vals is being used somewhere else");
                                adjoint_green_vals_temp[*node_id - 1] += weight * adjoint_green_val;
                                drop(adjoint_green_vals_temp);
                                let mut adjoint_kernal_vals_temp = adjoint_kernal_vals_m.lock().expect("kernal vals is being used somewhere else");
                                adjoint_kernal_vals_temp[*node_id - 1] += weight * adjoint_kernal_val;
                                drop(adjoint_kernal_vals_temp);
                            });

                            // let other_triangles = other_box.get_triangles();
                            // for t_id in other_triangles {
                            //     let triangle = list_of_triangles.get(t_id).unwrap();
                            //     let n_id = triangle.get_nodes();
                            //     if n_id.contains(&2037) {
                            //         let n1 = list_of_nodes.get(&n_id[0]).unwrap().get_coordinate();
                            //         let n2 = list_of_nodes.get(&n_id[1]).unwrap().get_coordinate();
                            //         let n3 = list_of_nodes.get(&n_id[2]).unwrap().get_coordinate();

                            //         let area = triangle.get_area();
                            //         let d1 = n2 - &n1;
                            //         let d2 = n3 - &n1;
                                    
                            //         let cross = structures::utils::cross_product(&d1, &d2);
                            //         let norm = cross.l2_dist(&A1::zeros(3)).expect("could not compute l2 normal for triangle normal");
                            //         println!("stored area = {:?}, computed area = {:?}", area, norm / 2.0);
                            //         test_val += norm / 2.0;
                            //     }
                            // }

                            // println!("2037 weight = {:?}", test_val / 3.0);


                            // evaluate multipole at all sources (triangles) in the other box
                            let own_nodes = current_box.get_nodes();
                            own_nodes.into_iter().for_each(|node_id| {
                                let source = list_of_nodes.get(node_id).expect("unable to find node");
                                other_box.get_triangles().into_iter().for_each(|triangle_id| {
                                    let triangle = list_of_triangles.get(triangle_id).expect("unable to find triangle");
                                    let triangle_nodes = triangle.get_nodes();
                                    let (kernal_gamma_weights, green_gamma_weights) = evaluate_near_interaction(source, triangle, list_of_nodes);

                                    // update values
                                    // for adjoint, you change the y nodes
                                    for i in 0..3 {
                                        let triangle_node_id = triangle_nodes[i];
                                        let mut adjoint_green_vals_temp = adjoint_green_vals_m2.lock().expect("final vals is being used somewhere else");
                                        adjoint_green_vals_temp[triangle_node_id - 1] += green_gamma_weights[[0, i]] * gamma_green[node_id - 1];
                                        drop(adjoint_green_vals_temp);

                                        let mut adjoint_kernal_vals_temp = adjoint_kernal_vals_m2.lock().expect("final vals is being used somewhere else");
                                        adjoint_kernal_vals_temp[triangle_node_id - 1] += kernal_gamma_weights[[0, i]] * gamma_kernal[node_id - 1];
                                        drop(adjoint_kernal_vals_temp);
                                    }
                                });
                            });
                        }
                    });
                } else {
                    // only one node, so do everything analytically
                    let only_node = current_box.get_nodes()[0];
                    let source = list_of_nodes.get(&only_node).expect("unable to find node");
                    current_box.get_interaction_list().into_iter().for_each(|other_box_id: usize| {
                        let other_box = boxes.get(&other_box_id).expect("unable to find box");
                        // evaluate multipole at all sources (triangles) in the other box
                        other_box.get_triangles().into_iter().for_each(|triangle_id| {
                            let triangle = list_of_triangles.get(triangle_id).expect("unable to find triangle");
                            let triangle_nodes = triangle.get_nodes();
                            let (kernal_gamma_weights, green_gamma_weights) = evaluate_near_interaction(&source, triangle, list_of_nodes);

                            // update values
                            // for adjoint, you change the y nodes
                            for i in 0..3 {
                                let triangle_node_id = triangle_nodes[i];
                                let mut adjoint_green_vals_temp = adjoint_green_vals_m.lock().expect("final vals is being used somewhere else");
                                adjoint_green_vals_temp[triangle_node_id - 1] += green_gamma_weights[[0, i]] * gamma_green[only_node - 1];
                                drop(adjoint_green_vals_temp);

                                let mut adjoint_kernal_vals_temp = adjoint_kernal_vals_m.lock().expect("final vals is being used somewhere else");
                                adjoint_kernal_vals_temp[triangle_node_id - 1] += kernal_gamma_weights[[0, i]] * gamma_kernal[only_node - 1];
                                drop(adjoint_kernal_vals_temp);

                                if triangle_node_id == 1755 {
                                    let mut test_temp = test_m.lock().unwrap();
                                    if test_temp[[current_box.get_id(), 0]] == Complex64::new(1.0, 0.0) {
                                        test_temp[[current_box.get_id(), 0]] = Complex64::new(3.0, 0.0);
                                    }
                                    test_temp[[current_box.get_id(), 3]] += green_gamma_weights[[0, i]] * gamma_green[only_node - 1];

                                    test_temp[[number_of_boxes + only_node - 1, 1]] += Complex64::new(1.0, 0.0); 


                                    drop(test_temp);
                                }
                            }
                        });
                    });
                }
            }
            
            // if the box has no children, then compute near interactions
            // if current_box.get_children().len() == 0 {
            //     let own_nodes = current_box.get_nodes();    // these are the sources
            //     own_nodes.into_iter().for_each(|node_id| {  // will skip this if the box has no nodes
            //         let source = list_of_nodes.get(node_id).expect("unable to find node");
            //         current_box.get_near_neighbors().into_iter().for_each(|other_box_id| {
            //             let other_box = boxes.get(&other_box_id).expect("unable to find box");
            //             other_box.get_triangles().into_par_iter().for_each(|triangle_id| {  // iterate over the target triangles
            //                 let triangle = list_of_triangles.get(triangle_id).expect("unable to find triangle");
            //                 let triangle_nodes = triangle.get_nodes();
            //                 let (kernal_gamma_weights, green_gamma_weights) = evaluate_near_interaction(&source, triangle, list_of_nodes);

            //                 // update values
            //                 // for adjoint, you change the y nodes
            //                 for i in 0..3 {
            //                     let triangle_node_id = triangle_nodes[i];
            //                     let mut adjoint_green_vals_temp = adjoint_green_vals_m.lock().expect("final vals is being used somewhere else");
            //                     adjoint_green_vals_temp[triangle_node_id - 1] += green_gamma_weights[[0, i]] * gamma_green[node_id - 1];
            //                     drop(adjoint_green_vals_temp);

            //                     let mut adjoint_kernal_vals_temp = adjoint_kernal_vals_m.lock().expect("final vals is being used somewhere else");
            //                     adjoint_kernal_vals_temp[triangle_node_id - 1] += kernal_gamma_weights[[0, i]] * gamma_kernal[node_id - 1];
            //                     drop(adjoint_kernal_vals_temp);

            //                     if triangle_node_id == 1755 {
            //                         let mut test_temp = test_m.lock().unwrap();
            //                         if test_temp[[current_box.get_id(), 0]] == Complex64::new(1.0, 0.0) {
            //                             test_temp[[current_box.get_id(), 0]] = Complex64::new(3.0, 0.0);
            //                         }
            //                         test_temp[[current_box.get_id(), 3]] += green_gamma_weights[[0, i]] * gamma_green[node_id - 1];

            //                         test_temp[[number_of_boxes + node_id - 1, 1]] += Complex64::new(1.0, 0.0); 


            //                         drop(test_temp);
            //                     }
            //                 }
            //             });
            //         });
            //     });
            // }
        });

        let adjoint_green_vals = adjoint_green_vals_m.into_inner().unwrap();
        let adjoint_kernal_vals = adjoint_kernal_vals_m.into_inner().unwrap();
        let adjoint_green_vals2 = adjoint_green_vals_m2.into_inner().unwrap();
        let adjoint_kernal_vals2 = adjoint_kernal_vals_m2.into_inner().unwrap();

        write_result_into_file_4(&adjoint_green_vals, "green.txt");
        write_result_into_file_4(&adjoint_kernal_vals, "kernal.txt");
        write_result_into_file_4(&adjoint_green_vals2, "green2.txt");
        write_result_into_file_4(&adjoint_kernal_vals2, "kernal2.txt");
        // std::process::exit(0x0100);

        let test_vec = test_m.into_inner().unwrap();
        // println!("done downward pass");
        (adjoint_kernal_vals, adjoint_green_vals, test_vec)
    }

    // upward pass: create multipole expansion from the finest level to the coarsest level
    pub fn upward_pass_with_adjoint(&mut self, list_of_nodes: &HashMap<usize, Node>, _list_of_triangles: &HashMap<usize, Triangle>, gamma_green: &C1, gamma_kernal: &C1, p: usize) {
        // println!("starting upward pass to calculate all multipoles");
        let boxes = self.get_boxes();
        let boxes_m = Mutex::new(boxes);

        // iterate through the levels
        (0..self.number_of_levels()).rev().for_each(|level| {
            // println!("level: {:?} ---------------", level);
            let boxes_in_level = self.get_level(level);
 
            boxes_in_level.into_par_iter().for_each(|box_id| {
                let boxes_temp = boxes_m.lock().expect("final vals is being used somewhere else");
                let mut current_box = boxes_temp.get(&box_id).expect("unable to find box").clone();
                drop(boxes_temp);

                // if a root node, create multipoles
                if current_box.get_number_of_children() == 0 {
                    // create multipole expansions
                    current_box.create_multipoles_adjoint(list_of_nodes, gamma_green, gamma_kernal, p);
                } else {
                    // create multipole expansion using the multipole expansion of its children
                    let children_ids = current_box.get_children();
                    let mut children = Vec::new();

                    let boxes_temp = boxes_m.lock().expect("final vals is being used somewhere else");
                    for child_id in children_ids {
                        let child_box = boxes_temp.get(&child_id).expect("unable to find box").clone();
                        if child_box.nodes.len() > 0 {  // no multipoles in children that have no nodes
                            children.push(child_box);
                        }
                    }
                    drop(boxes_temp);

                    // now compute multipoles
                    current_box.create_adjoint_multipoles_from_children(list_of_nodes, &children, p);
                }

                // update box
                let mut boxes_temp = boxes_m.lock().expect("final vals is being used somewhere else");
                boxes_temp.insert(box_id, current_box);
                drop(boxes_temp);

            });
        });
        let final_boxes = boxes_m.into_inner().unwrap();
        self.boxes = final_boxes;
    }


    // only uses multipole expansion, not local expansion, complexity is O(N)
    pub fn downward_pass_timing_test(&self, list_of_nodes: &HashMap<usize, Node>, list_of_triangles: &HashMap<usize, Triangle>, gamma: &C1, p: usize) -> (C1, C1, C2) {
        // println!("starting downward pass");
        let number_of_nodes = list_of_nodes.len();
        let boxes = self.get_boxes();

        let green_vals_m = Mutex::new(C1::zeros(number_of_nodes));
        let kernal_vals_m = Mutex::new(C1::zeros(number_of_nodes));

        let num_boxes = self.get_boxes().len();
        // let num_triangles = list_of_triangles.len();
        let num_nodes = list_of_nodes.len();
        let tester = C2::zeros((num_nodes * num_boxes, 4));
        let tester_m = Mutex::new(tester);

        // iterate over the levels
        (0..self.number_of_levels()).into_iter().for_each(|level| {
            println!("level: {:?} ---------------", level);
            let boxes_in_level = self.get_level(level);
            // let t = boxes.get(&boxes_in_level[0]).unwrap();
            // println!("edge length: {:?}", t.get_edge_length());
            println!("boxes in level: {:?}", boxes_in_level);
            // iterate over boxes in level
            boxes_in_level.into_par_iter().for_each(|box_id| {
                let current_box = boxes.get(&box_id).expect("unable to find box");
                let time = std::time::Instant::now();
                if current_box.get_interaction_list().len() != 0 {
                    // evaluate multipole at all boxes in interaction list
                    current_box.get_interaction_list().into_iter().for_each(|other_box_id: usize| {
                        let other_box = boxes.get(&other_box_id).expect("unable to find box");
                        // evaluate multipole at all nodes in this other box
                        for node_id in other_box.get_nodes() {  // iter over the nodes in the other box
                            let node = list_of_nodes.get(node_id).expect("unable to find node");
                            let (green_val, kernal_val) = current_box.evaluate_green_and_gradient_at_x_multipole_expansion(&node.get_coordinate(), &node.get_normal_vector(), list_of_nodes, list_of_triangles, p);

                            // let mut tester_temp = tester_m.lock().unwrap();
                            // let row_iter = (node_id - 1) * num_boxes + box_id;
                            // tester_temp[[row_iter, 0]] = *node_id as f64;
                            // tester_temp[[row_iter, 1]] = box_id as f64;
                            // tester_temp[[row_iter, 2]] = green_val;
                            // tester_temp[[row_iter, 3]] = kernal_val;
                            // drop(tester_temp);

                            // update_values
                            let mut green_vals_temp = green_vals_m.lock().expect("green vals is being used somewhere else");
                            green_vals_temp[*node_id - 1] = green_vals_temp[*node_id - 1] + green_val;
                            drop(green_vals_temp);
                            let mut kernal_vals_temp = kernal_vals_m.lock().expect("kernal vals is being used somewhere else");
                            kernal_vals_temp[*node_id - 1] = kernal_vals_temp[*node_id - 1] + kernal_val;
                            drop(kernal_vals_temp);
                        }
                    });
                }
                let multipole_time = time.elapsed();

                // if the box has no children, then compute near interactions
                if current_box.get_children().len() == 0 {
                    let time = std::time::Instant::now();
                    let own_triangles = current_box.get_triangles();
                    let num_own_triangles = own_triangles.len();
                    let num_nodes_to_interact_m = Mutex::new(Vec::new());
                    // iterate over triangles
                    own_triangles.into_par_iter().for_each(|triangle_id| {
                        let triangle = list_of_triangles.get(triangle_id).expect("unable to find triangle");
                        let triangle_nodes = triangle.get_nodes();

                        current_box.get_near_neighbors().into_par_iter().for_each(|other_box_id| {
                            let other_box = boxes.get(&other_box_id).expect("unable to find box");

                            if *triangle_id == own_triangles[0] {
                                let mut num_nodes_to_interact_temp = num_nodes_to_interact_m.lock().unwrap();
                                for other_node_id in other_box.get_nodes() {
                                    if num_nodes_to_interact_temp.contains(other_node_id) == false {
                                        num_nodes_to_interact_temp.push(*other_node_id);
                                    } else {
                                        println!("box: {:?}, other box: {:?}, other box nodes: {:?}", box_id, other_box_id, other_box.get_nodes());
                                        println!("node {:?} is repeated", other_node_id);
                                        panic!("this should not happen");
                                    }
                                }
                                if num_nodes_to_interact_temp.len() > list_of_nodes.len() {
                                    println!("near neighbors: {:?}", current_box.get_near_neighbors());
                                    println!("other box nodes: {:?}", other_box.get_nodes());
                                    panic!("something is wrong");
                                }
                                drop(num_nodes_to_interact_temp);
                            }

                            other_box.get_nodes().into_par_iter().for_each(|node_id| {
                                let x = list_of_nodes.get(node_id).expect("unable to find node");
                                let (kernal_gamma_weights, green_gamma_weights) = evaluate_near_interaction(&x, triangle, list_of_nodes);

                                // update values
                                let mut green_vals_temp = green_vals_m.lock().expect("final vals is being used somewhere else");
                                green_vals_temp[node_id - 1] = green_vals_temp[node_id - 1] 
                                    + green_gamma_weights[[0, 0]] * gamma[triangle_nodes[0] - 1] 
                                    + green_gamma_weights[[0, 1]] * gamma[triangle_nodes[1] - 1] 
                                    + green_gamma_weights[[0, 2]] * gamma[triangle_nodes[2] - 1];
                                drop(green_vals_temp);
                                let mut kernal_vals_temp = kernal_vals_m.lock().expect("final vals is being used somewhere else");
                                kernal_vals_temp[node_id - 1] = kernal_vals_temp[node_id - 1] 
                                    + kernal_gamma_weights[[0, 0]] * gamma[triangle_nodes[0] - 1] 
                                    + kernal_gamma_weights[[0, 1]] * gamma[triangle_nodes[1] - 1] 
                                    + kernal_gamma_weights[[0, 2]] * gamma[triangle_nodes[2] - 1];
                                drop(kernal_vals_temp);
                            });
                        });
                    });
                    let near_interaction_time = time.elapsed();
                    let num_nodes_to_interact = num_nodes_to_interact_m.into_inner().unwrap();
                    println!("box: {:?}, multipole time: {:?}, near interactions: {:?}, triangles: {:?}, nodes: {:?}", box_id, multipole_time, near_interaction_time, num_own_triangles, num_nodes_to_interact.len());
                }
            });
        });
        let green_vals = green_vals_m.into_inner().unwrap();
        let kernal_vals = kernal_vals_m.into_inner().unwrap();
        let tester = tester_m.into_inner().unwrap();

        (kernal_vals, green_vals, tester)
    }

    // downward pass with local expansions
    pub fn downward_pass_local_expansions(&mut self, list_of_nodes: &HashMap<usize, Node>, list_of_triangles: &HashMap<usize, Triangle>, gamma: &A1, p: usize) -> (A1, A1) {
        let number_of_nodes = list_of_nodes.len();
        let boxes = self.get_boxes();
        let boxes_clone = boxes.clone();
        let boxes_m = Mutex::new(boxes);

        // initiate variables
        let green_vals_m = Mutex::new(A1::zeros(number_of_nodes));
        let kernal_vals_m = Mutex::new(A1::zeros(number_of_nodes));        
        
        // iterate over the levels
        for level in 0..self.number_of_levels() {
            println!("level: {:?} --------------------------------", level);
            let boxes_in_level = self.get_level(level);

            // iterate over boxes in level
            boxes_in_level.into_par_iter().for_each(|box_id| {
                let boxes_temp = boxes_m.lock().expect("final vals is being used somewhere else");
                let mut current_box = boxes_temp.get(&box_id).expect("unable to find box").clone();
                drop(boxes_temp);

                // if it has a parent, translate its local expansion
                if box_id != 0 {    // only the root does not have a parent
                    let boxes_temp = boxes_m.lock().expect("final vals is being used somewhere else");
                    let parent = boxes_temp.get(&current_box.get_parent_id()).expect("cannot find parent").clone();
                    drop(boxes_temp);

                    // use the L2L operator to translate the local expansion to the current box
                    current_box.local_to_local_translation(&parent, list_of_nodes, list_of_triangles, p);
                }

                // compute multipole to local translation if this box's interaction list is non-empty
                if current_box.get_interaction_list().len() != 0 {
                    current_box.get_interaction_list().into_iter().for_each(|other_box_id: usize| {
                        // convert multipole expansion to local expansion at each box in its interaction list and add it to the total local expansion
                        let boxes_temp = boxes_m.lock().expect("final vals is being used somewhere else");
                        let other_box = boxes_temp.get(&other_box_id).expect("unable to find box").clone();
                        drop(boxes_temp);
                        // convert the multipole expansion of the other box into a local expansion centered around x_c
                        current_box.moment_to_local_translation(&other_box, list_of_nodes, list_of_triangles, p);
                    });
                }

                // if the box has no children, then compute near interactions and evaluate the local expansions
                if current_box.get_children().len() == 0 {
                    // compute near interations
                    // let time = std::time::Instant::now();
                    let own_triangles = current_box.get_triangles();
                    own_triangles.into_par_iter().for_each(|triangle_id| {
                        let triangle = list_of_triangles.get(triangle_id).expect("unable to find triangle");
                        let triangle_nodes = triangle.get_nodes();
                        current_box.get_near_neighbors().into_par_iter().for_each(|other_box_id| {
                            let other_box = boxes_clone.get(&other_box_id).expect("unable to find box");

                            other_box.get_nodes().into_par_iter().for_each(|node_id| {
                                let x = list_of_nodes.get(node_id).expect("unable to find node");
                                let (kernal_gamma_weights, green_gamma_weights) = evaluate_near_interaction(&x, triangle, list_of_nodes);

                                // update values
                                let mut green_vals_temp = green_vals_m.lock().expect("final vals is being used somewhere else");
                                green_vals_temp[node_id - 1] = green_vals_temp[node_id - 1] 
                                    + green_gamma_weights[[0, 0]] * gamma[triangle_nodes[0] - 1] 
                                    + green_gamma_weights[[0, 1]] * gamma[triangle_nodes[1] - 1] 
                                    + green_gamma_weights[[0, 2]] * gamma[triangle_nodes[2] - 1];
                                drop(green_vals_temp);
                                let mut kernal_vals_temp = kernal_vals_m.lock().expect("final vals is being used somewhere else");
                                kernal_vals_temp[node_id - 1] = kernal_vals_temp[node_id - 1] 
                                    + kernal_gamma_weights[[0, 0]] * gamma[triangle_nodes[0] - 1] 
                                    + kernal_gamma_weights[[0, 1]] * gamma[triangle_nodes[1] - 1] 
                                    + kernal_gamma_weights[[0, 2]] * gamma[triangle_nodes[2] - 1];
                                drop(kernal_vals_temp);
                            });
                        });
                    });
                    // let near_time = time.elapsed();

                    // compute local expansions
                    // let time = std::time::Instant::now();
                    let own_nodes = current_box.get_nodes();
                    own_nodes.into_par_iter().for_each(|node_id| {
                        let node = list_of_nodes.get(node_id).expect("unable to find node");
                        let (green_val, kernal_val) = current_box.evaluate_green_and_gradient_at_x_for_local_expansion(&node.get_coordinate(), &node.get_normal_vector(), list_of_nodes, list_of_triangles, p);

                        // update_values
                        let mut green_vals_temp = green_vals_m.lock().expect("green vals is being used somewhere else");
                        green_vals_temp[*node_id - 1] = green_vals_temp[*node_id - 1] + green_val;
                        drop(green_vals_temp);
                        let mut kernal_vals_temp = kernal_vals_m.lock().expect("kernal vals is being used somewhere else");
                        kernal_vals_temp[*node_id - 1] = kernal_vals_temp[*node_id - 1] + kernal_val;
                        drop(kernal_vals_temp);
                    });
                    // let local_time = time.elapsed();
                    // println!("nodes in box to evaluate: {:?}, near interaction time: {:?}, local expansion time: {:?}", current_box.get_nodes().len(), near_time, local_time);
                }

                // update box
                let mut boxes_temp = boxes_m.lock().expect("final vals is being used somewhere else");
                boxes_temp.insert(box_id, current_box);
                drop(boxes_temp);
            });
        }
        let green_vals = green_vals_m.into_inner().unwrap();
        let kernal_vals = kernal_vals_m.into_inner().unwrap();

        (kernal_vals, green_vals)
    }

    // Tree algorithm, no need for upward pass, complexity is O(N logN)
    // returns both the kernal and the green values, but doesn't add them together
    pub fn downward_pass_v3(&self, list_of_nodes: &HashMap<usize, Node>, list_of_triangles: &HashMap<usize, Triangle>, gamma: &C1, p: usize) -> (C1, C1) {

        let number_of_nodes = list_of_nodes.len();
        let boxes = self.get_boxes();

        let green_vals_m = Mutex::new(C1::zeros(number_of_nodes));
        let kernal_vals_m = Mutex::new(C1::zeros(number_of_nodes));

        // iterate over the levels
        (0..self.number_of_levels()).into_iter().for_each(|level| {
            // println!("level: {:?} ---------------", level);
            let boxes_in_level = self.get_level(level);
            
            // iterate over boxes in level
            boxes_in_level.into_par_iter().for_each(|box_id| {
                let mut current_box = boxes.get(&box_id).expect("unable to find box").clone();
                if current_box.get_interaction_list().len() != 0 {
                    current_box.create_multipole_green(list_of_nodes, list_of_triangles, gamma, p);
                    // evaluate multipole at all boxes in interaction list
                    current_box.get_interaction_list().into_iter().for_each(|other_box_id: usize| {
                        // evaluate multipole at all nodes in this other box
                        let other_box = boxes.get(&other_box_id).expect("unable to find box");
                        let other_node_ids = other_box.get_nodes().clone();
                        for node_id in other_node_ids {  // iter over the nodes in the other box
                            let node = list_of_nodes.get(&node_id).expect("unable to find node");
                            let x = node.get_coordinate();  // x are the nodes in other boxes
                            let normal = node.get_normal_vector();
                            let (green_val, kernal_val) = current_box.evaluate_green_and_gradient_at_x_multipole_expansion(&x, &normal, list_of_nodes, list_of_triangles, p);
                            
                            // update values
                            let mut green_vals_temp = green_vals_m.lock().expect("final vals is being used somewhere else");
                            green_vals_temp[node_id - 1] = green_vals_temp[node_id - 1] + green_val;
                            drop(green_vals_temp);
                            let mut kernal_vals_temp = kernal_vals_m.lock().expect("final vals is being used somewhere else");
                            kernal_vals_temp[node_id - 1] = kernal_vals_temp[node_id - 1] + kernal_val;
                            drop(kernal_vals_temp);
                        }
                    });
                }

                // if the box has no children, then compute near interactions
                if current_box.get_children().len() == 0 {
                    let own_triangles = current_box.get_triangles();
                    current_box.get_near_neighbors().into_iter().for_each(|other_box_id| {
                        let other_box = boxes.get(&other_box_id).expect("unable to find box");
                        for node_id in other_box.get_nodes() {
                            let x = list_of_nodes.get(node_id).expect("unable to find node");

                            // iterate over triangles
                            for triangle_id in own_triangles {
                                let triangle = list_of_triangles.get(triangle_id).expect("unable to find triangle");
                                let triangle_nodes = triangle.get_nodes();

                                let (kernal_gamma_weights, green_gamma_weights) = evaluate_near_interaction(x, triangle, list_of_nodes);
                                // update values
                                let mut green_vals_temp = green_vals_m.lock().expect("final vals is being used somewhere else");
                                green_vals_temp[*node_id - 1] = green_vals_temp[*node_id - 1] 
                                    + green_gamma_weights[[0, 0]] * gamma[triangle_nodes[0] - 1] 
                                    + green_gamma_weights[[0, 1]] * gamma[triangle_nodes[1] - 1] 
                                    + green_gamma_weights[[0, 2]] * gamma[triangle_nodes[2] - 1];
                                drop(green_vals_temp);

                                let mut kernal_vals_temp = kernal_vals_m.lock().expect("final vals is being used somewhere else");
                                kernal_vals_temp[*node_id - 1] = kernal_vals_temp[*node_id - 1] 
                                    + kernal_gamma_weights[[0, 0]] * gamma[triangle_nodes[0] - 1] 
                                    + kernal_gamma_weights[[0, 1]] * gamma[triangle_nodes[1] - 1] 
                                    + kernal_gamma_weights[[0, 2]] * gamma[triangle_nodes[2] - 1];
                                drop(kernal_vals_temp);
                            }
                        }
                    });
                }
            });
        });
        let green_vals = green_vals_m.into_inner().unwrap();
        let kernal_vals = kernal_vals_m.into_inner().unwrap();

        // println!("done downward pass");
        (kernal_vals, green_vals)
    }

    // only uses multipole expansion, not local expansion, complexity is O(N log N)
    pub fn downward_pass_for_evaluation_points(&self, list_of_nodes: &HashMap<usize, Node>, list_of_triangles: &HashMap<usize, Triangle>, evaluation_nodes: Vec<Node>, gamma: &C1, 
        p: usize) -> (C1, C1) {
        let mut boxes = self.get_boxes();
        let number_of_evalution_points = evaluation_nodes.len();
        println!("number of evaluation points = {:?}", number_of_evalution_points);

        let green_vals_m = Mutex::new(C1::zeros(number_of_evalution_points));
        let kernal_vals_m = Mutex::new(C1::zeros(number_of_evalution_points));
        let mut done = vec![false; number_of_evalution_points]; // keeps track of which evaluation nodes are finished decending the tree

        // iterate over the levels
        println!("number of levels = {:?}", self.number_of_levels());
        (0..self.number_of_levels()).into_iter().for_each(|level| {
            println!("level = {:?}", level);
            let boxes_in_level = self.get_level(level);

            let mut found = vec![false; number_of_evalution_points];
            // first find which boxes the evaluation points belong in by iterating through the boxes in this level
            boxes_in_level.clone().into_iter().for_each(|box_id| {
                // iterate through the evaluation nodes 
                for i in 0..number_of_evalution_points {
                    if done[i] | found[i] {
                        continue;
                    }
                    
                    // check if the evaluation point is in this box
                    let node = evaluation_nodes[i].clone();
                    let current_box = boxes.get_mut(&box_id).expect("unable to find box");
                    if current_box.check_if_point_is_in_box(&node.get_coordinate(), self.root_edge_length) {
                        // println!("found in box {:?}", box_id);
                        current_box.add_evaluation_node(node);
                        found[i] = true;
                        if current_box.get_number_of_children() == 0 {
                            done[i] = true;
                        }
                    }
                }
            });
            // now, all evaluation points that belong in an existing box has been added to the tree

            // println!("sorting done");
            // evaluate the multipoles in this level
            // iterate over boxes in level
            boxes_in_level.into_par_iter().for_each(|box_id| {
                let current_box = boxes.get(&box_id).expect("unable to find box");
                // println!("current box: {:?}, {:?}", current_box.get_id(), current_box.get_center_of_all_nodes(list_of_nodes, list_of_triangles));
                // evaluate multipole at all boxes in interaction list
                if current_box.get_interaction_list().len() != 0 {
                    current_box.get_interaction_list().into_iter().for_each(|other_box_id: usize| {
                        let other_box = boxes.get(&other_box_id).expect("unable to find box");
                        // evaluate multipole at all evaluation nodes in the other box
                        other_box.get_evaluation_nodes().into_iter().for_each(|node| {
                            // println!("multipole - otherbox: {:?}", other_box_id);
                            let node_id = node.get_id();
                            let x = node.get_coordinate();  // x are the nodes in other boxes
                            let normal = node.get_normal_vector();
                            let (green_val, kernal_val) = current_box.evaluate_green_and_gradient_at_x_multipole_expansion(&x, &normal, list_of_nodes, list_of_triangles, p);

                            // update_values
                            let mut green_vals_temp = green_vals_m.lock().expect("final vals is being used somewhere else");
                            green_vals_temp[node_id - list_of_nodes.len() - 1] = green_vals_temp[node_id - list_of_nodes.len() - 1] + green_val;
                            drop(green_vals_temp);
                            let mut kernal_vals_temp = kernal_vals_m.lock().expect("final vals is being used somewhere else");
                            kernal_vals_temp[node_id - list_of_nodes.len() - 1] = kernal_vals_temp[node_id - list_of_nodes.len() - 1] + kernal_val;
                            drop(kernal_vals_temp);
                        });
                    });
                }

                // println!("near interactions");
                // let mut testing = vec![0.0; list_of_triangles.len()];
                // if the box has no children, then compute near interactions
                if current_box.get_children().len() == 0 {
                    let own_triangles = current_box.get_triangles();
                    // println!("near neighbors: {:?}", current_box.get_near_neighbors());
                    current_box.get_near_neighbors().into_iter().for_each(|other_box_id| {
                        let other_box = boxes.get(&other_box_id).expect("unable to find box");
                        for x in other_box.get_evaluation_nodes() {
                            let node_id = x.get_id();
                            // println!("near interaction - other box: {:?}", other_box_id);
                            // iterate over triangles
                            own_triangles.into_par_iter().for_each(|triangle_id| {
                                let triangle = list_of_triangles.get(triangle_id).expect("unable to find triangle");
                                let triangle_nodes = triangle.get_nodes();

                                let (kernal_gamma_weights, green_gamma_weights) = evaluate_near_interaction(&x, triangle, list_of_nodes);
                                // update values
                                let mut green_vals_temp = green_vals_m.lock().expect("final vals is being used somewhere else");
                                green_vals_temp[node_id - list_of_nodes.len() - 1] = green_vals_temp[node_id - list_of_nodes.len() - 1] 
                                    + green_gamma_weights[[0, 0]] * gamma[triangle_nodes[0] - 1] 
                                    + green_gamma_weights[[0, 1]] * gamma[triangle_nodes[1] - 1] 
                                    + green_gamma_weights[[0, 2]] * gamma[triangle_nodes[2] - 1];
                                drop(green_vals_temp);
                                let mut kernal_vals_temp = kernal_vals_m.lock().expect("final vals is being used somewhere else");
                                kernal_vals_temp[node_id - list_of_nodes.len() - 1] = kernal_vals_temp[node_id - list_of_nodes.len() - 1] 
                                    + kernal_gamma_weights[[0, 0]] * gamma[triangle_nodes[0] - 1] 
                                    + kernal_gamma_weights[[0, 1]] * gamma[triangle_nodes[1] - 1] 
                                    + kernal_gamma_weights[[0, 2]] * gamma[triangle_nodes[2] - 1];
                                drop(kernal_vals_temp);
                            });
                        }
                    });
                }
                // println!("dealing with nodes not in the current tree");

                // deal with the evaluation nodes that are not in the current tree
                // the node is either very far away from the nodes in the tree (in the case of the 0-level) or the box it should be in was not created due to adaptive refinement of the boxes
                // for these, just evaluate them independently for each box
                for i in 0..number_of_evalution_points {
                    // if the node is already considered done (it is either outside the entire tree, or it is part of a leaf box that was not refined), skip it as it was already evaluated at a previous level
                    if done[i] {
                        continue;
                    }
                    // if not done, then check if it was found. If it was found, then it is in a box in the current level and was accounted for in the previous box-to-box interactions
                    if found[i] {
                        continue;
                    }

                    // the node is not done (so still needs to be evaluted) or not found (not in the current tree)
                    let evaluation_node = evaluation_nodes[i].clone();
                    let x = evaluation_node.get_coordinate();

                    if level == 0 {
                        // println!("far away from entire tree");
                        // the node is considered far away from every triangle (because hopefully the geometric shape is near the center and far away from the boundary of the coarsest box)
                        let node_id = i;
                        let normal = evaluation_node.get_normal_vector();
                        let (green_val, kernal_val) = current_box.evaluate_green_and_gradient_at_x_multipole_expansion(&x, &normal, list_of_nodes, list_of_triangles, p);
                        // update_values
                        let mut green_vals_temp = green_vals_m.lock().expect("final vals is being used somewhere else");
                        green_vals_temp[node_id - list_of_nodes.len() - 1] = green_vals_temp[node_id - list_of_nodes.len() - 1] + green_val;
                        drop(green_vals_temp);
                        let mut kernal_vals_temp = kernal_vals_m.lock().expect("final vals is being used somewhere else");
                        kernal_vals_temp[node_id - list_of_nodes.len() - 1] = kernal_vals_temp[node_id - list_of_nodes.len() - 1] + kernal_val;
                        drop(kernal_vals_temp);
                    } else {
                        // now we need to check if the evaluation node is near or far away from the current box, and if it was already evaluated in a previous level
                        // if it is in the parent box or the neighbors of the parent box, then it has not been evaluated in a previous level
                        let parent_box = boxes.get(&current_box.get_parent_id()).expect("cannot find parent box");
                        let parent_neighbors = parent_box.get_near_neighbors();
                        let mut evaluate_this_point = false;
                        for neighbor_id in parent_neighbors {
                            let parent_neighbor = boxes.get(&neighbor_id).expect("unable to find box");
                            if parent_neighbor.check_if_point_is_in_box(&x, self.root_edge_length) {
                                evaluate_this_point = true;
                                break;
                            }
                        }
                        // the point was in the interaction list, we could also check if it is close by or not, so we know to use analytic method or to use multipole
                        if evaluate_this_point {
                            let box_center = current_box.get_center_of_all_nodes(list_of_nodes, list_of_triangles);
                            let distance_between_box_and_evaluation_node = evaluation_node.get_coordinate().l2_dist(&box_center).expect("unable to calcualte l2 dist");
                            if distance_between_box_and_evaluation_node > 2.0 * current_box.get_edge_length() {
                                // the evaluation node is sufficiently far away to use multipoles

                                let node_id = evaluation_node.get_id();
                                let (green_val, kernal_val) = current_box.evaluate_green_and_gradient_at_x_multipole_expansion(&evaluation_node.get_coordinate(), &evaluation_node.get_normal_vector(), list_of_nodes, list_of_triangles, p);

                                // update_values
                                let mut green_vals_temp = green_vals_m.lock().expect("final vals is being used somewhere else");
                                green_vals_temp[node_id - list_of_nodes.len() - 1] = green_vals_temp[node_id - list_of_nodes.len() - 1] + green_val;
                                drop(green_vals_temp);
                                let mut kernal_vals_temp = kernal_vals_m.lock().expect("final vals is being used somewhere else");
                                kernal_vals_temp[node_id - list_of_nodes.len() - 1] = kernal_vals_temp[node_id - list_of_nodes.len() - 1] + kernal_val;
                                drop(kernal_vals_temp);
                            } else {
                                // since the evaluation node is relatively close to the box, use analytic methods
                                let node_id = evaluation_node.get_id();
                                let own_triangles = current_box.get_triangles();
                                own_triangles.into_par_iter().for_each(|triangle_id| {
                                    let triangle = list_of_triangles.get(triangle_id).expect("unable to find triangle");
                                    let triangle_nodes = triangle.get_nodes();
    
                                    let (kernal_gamma_weights, green_gamma_weights) = evaluate_near_interaction(&evaluation_node, triangle, list_of_nodes);
                                    // update values
                                    let mut green_vals_temp = green_vals_m.lock().expect("final vals is being used somewhere else");
                                    green_vals_temp[node_id - list_of_nodes.len() - 1] = green_vals_temp[node_id - list_of_nodes.len() - 1] 
                                        + green_gamma_weights[[0, 0]] * gamma[triangle_nodes[0] - 1] 
                                        + green_gamma_weights[[0, 1]] * gamma[triangle_nodes[1] - 1] 
                                        + green_gamma_weights[[0, 2]] * gamma[triangle_nodes[2] - 1];
                                    drop(green_vals_temp);
                                    let mut kernal_vals_temp = kernal_vals_m.lock().expect("final vals is being used somewhere else");
                                    kernal_vals_temp[node_id - list_of_nodes.len() - 1] = kernal_vals_temp[node_id - list_of_nodes.len() - 1] 
                                        + kernal_gamma_weights[[0, 0]] * gamma[triangle_nodes[0] - 1] 
                                        + kernal_gamma_weights[[0, 1]] * gamma[triangle_nodes[1] - 1] 
                                        + kernal_gamma_weights[[0, 2]] * gamma[triangle_nodes[2] - 1];
                                    drop(kernal_vals_temp);
                                });
                            }
                        }
                    }
                }
                // now all interactions of this box with evaluation nodes are done
            });


            // after all boxes at this level has been iterated through, all the evaluation points that were not found were evaluated, so they are all considered done
            for i in 0..number_of_evalution_points {
                if found[i] == false {
                    done[i] = true;
                }
            }
        });

        // return final values
        let green_vals = green_vals_m.into_inner().unwrap();
        let kernal_vals = kernal_vals_m.into_inner().unwrap();

        (kernal_vals, green_vals)
    }

    // clear data of all multipoles and local expansions
    pub fn clear_data(&mut self) {
        let mut boxes = self.boxes.clone();

        for id in self.boxes.keys() {
            let current_box = boxes.get_mut(id).expect("unable to find box");
            current_box.clear_info();
        }
        self.boxes = boxes;
    }
}

fn create_oct_tree_coordinates(parent_location_vector: &Vec<u8>) -> Vec<Vec<u8>> {
    let mut children_location_vectors = Vec::new();
    let mut location_counter = 0;
    for _ in 0..2 {
        for _ in 0..2 {
            for _ in 0..2 {
                let mut child_location_vector = parent_location_vector.clone();
                child_location_vector.push(location_counter);
                location_counter += 1;
                children_location_vectors.push(child_location_vector);
            }
        }
    }
    children_location_vectors
}

#[derive(Clone, Debug)]
pub struct TreeBox {
    id: usize,
    parent: Option<usize>,
    children: Vec<usize>,
    triangles: Vec<usize>,
    nodes: Vec<usize>,
    nodes_to_evaluate: Option<Vec<Node>>,   // Nodes that are in the box that do not contribute to the multipole, but we want to evalute int G or int K at
    near_neighbors: Vec<usize>,             // boxes that the current box is touching
    interaction_list: Vec<usize>,           // boxes whose nodes interact with the current box via fmm
    location_vector: Vec<u8>,               // location of the box, 
    // instructions of where it is in the oct-tree 0: -X-Y-Z, 1: -X-Y+Z, 2: -X+Y-Z, 3: -X+Y+Z, 4: +X-Y-Z, 5: +X-Y+Z, 6: +X+Y-Z, 7: +X+Y+Z. For the 0th level, it is an empty vector
    edge_length: f64,
    multipoles: Option<Vec<Vec<Complex64>>>, // a list of all the multipoles M_{n, m}(y_c)
    adjoint_multipoles: Option<Vec<Vec<Complex64>>>,
    adjoint_gradient_multipoles: Option<Vec<Vec<Complex64>>>,
    local_expansions: Option<Vec<Vec<Complex64>>>, // < <L_{n, m}(x_L) over m> over n>
    adjoint_weights_for_each_node: HashMap<usize, f64>,
}

impl TreeBox {
    // Constructor for Box
    pub fn new(id: usize, parent: Option<usize>, edge_length: f64, location_vector: Vec<u8>) -> TreeBox {
        TreeBox {
            id,
            parent,
            children: Vec::new(),
            triangles: Vec::new(),
            nodes: Vec::new(),
            nodes_to_evaluate: None,
            near_neighbors: Vec::new(),
            interaction_list: Vec::new(),
            location_vector,
            edge_length,
            multipoles: None,
            adjoint_multipoles: None,
            adjoint_gradient_multipoles: None,
            local_expansions: None,
            adjoint_weights_for_each_node: HashMap::new()
        }
    }

    pub fn display_box(&self) {
        let center = self.calculate_center(3.0);
        println!("Box id: {:?}, level: {:?}\n\tparent: {:?}, children: {:?}, triangles: {:?}, nodes: {:?}, location: {:?}, nearby: {:?}, interaction list: {:?}\n\tcenter: [{:?}, {:?}, {:?}]", 
            self.id, self.location_vector.len(), self.parent, self.children, self.triangles.len(), self.nodes.len(), 
            self.location_vector, self.near_neighbors, self.interaction_list, center[0], center[1], center[2]);
    }

    pub fn print_multipoles(&self, p: usize) {
        for n_iter in 0..=p {
            let n = n_iter as i8;
            for m in -n..=n {
                let multipole = self.get_multipole(n, m);
                println!("n = {:?}, m = {:?}\n\tval\n\t{:?}", n, m, multipole);
            }
        }
    }

    fn change_id(&mut self, new_id: usize) {
        self.id = new_id
    }

    // check if a Box should be refined
    fn should_refine(&self, _list_of_nodes: &HashMap<usize, Node>, _list_of_triangles: &HashMap<usize, Triangle>) -> bool {
        // a box should be refined if there are too many triangles in it, unless the triangles are all very close to each other. 
        if self.triangles.len() > problem_inputs::constants::MIN_ELEMENTS_PER_BOX {
            // // check if all the triangles are extremely close to each other
            // let mut max_centroid_distance = 0.0;
            // let num_triangles = self.triangles.len();
            // let triangles_in_box = self.triangles.clone();
            // for i in 0..num_triangles {
            //     let (current_triangle_centroid, _) = list_of_triangles.get(&triangles_in_box[i]).expect("unable to find triangle").get_centroid(list_of_nodes);
            //     for j in i..num_triangles {
            //         let (other_triangle_centroid, _) = list_of_triangles.get(&triangles_in_box[j]).expect("unable to find triangle").get_centroid(list_of_nodes);
            //         let distance = current_triangle_centroid.l2_dist(&other_triangle_centroid).expect("unable to compute l2 distance");
            //         if distance > max_centroid_distance {
            //             max_centroid_distance = distance;
            //         }
            //     }
            // }
            // if max_centroid_distance > problem_inputs::constants::MIN_CENTROID_DISTANCE {
            //     return true;
            // } else {
            //     return false;
            // }
            return true;
        } else {
            return false;
        }
    }

    fn check_if_point_is_in_box(&self, point: &A1, mut root_edge_length: f64) -> bool {
        let location_vector = self.get_location_vector();
        if location_vector.len() == 0 {
            return true;
        } else {
            let mut center = A1::from_vec(vec![0.0, 0.0, 0.0]);
            for loc in location_vector {
                match loc {
                    0 => {
                        if point[0] > center[0] || point[1] > center[1] || point[2] > center[2] {
                            return false;
                        }
                    }, 1 => {
                        if point[0] > center[0] || point[1] > center[1] || point[2] <= center[2] {
                            return false;
                        }
                    }, 2 => {
                        if point[0] > center[0] || point[1] <= center[1] || point[2] > center[2] {
                            return false;
                        }
                    }, 3 => {
                        if point[0] > center[0] || point[1] <= center[1] || point[2] <= center[2] {
                            return false;
                        }
                    }, 4 => {
                        if point[0] <= center[0] || point[1] > center[1] || point[2] > center[2] {
                            return false;
                        }
                    }, 5 => {
                        if point[0] <= center[0] || point[1] > center[1] || point[2] <= center[2] {
                            return false;
                        }
                    }, 6 => {
                        if point[0] <= center[0] || point[1] <= center[1] || point[2] > center[2] {
                            return false;
                        }
                    }, 7 => {
                        if point[0] <= center[0] || point[1] <= center[1] || point[2] <= center[2] {
                            return false;
                        }
                    }, _ => {
                        panic!("something is wrong");
                    }
                }
                root_edge_length = root_edge_length / 2.0;  // edge length in current level

                center = update_center(center, root_edge_length / 2.0, loc);
            }
        }
        return true;
    }

    fn add_triangle_root(&mut self, triangle: &Triangle) {
        self.triangles.push(triangle.get_id());
        let nodes_ids = triangle.get_nodes();
        for node_id in nodes_ids {
            if self.nodes.contains(&node_id) == false {
                self.nodes.push(node_id);
            }
        }
    }

    pub fn add_triangle(&mut self, triangle_id: usize) {
        self.triangles.push(triangle_id);
    }

    pub fn add_node(&mut self, node_id: usize) {
        self.nodes.push(node_id);
    }

    pub fn add_children(&mut self, child_id: usize) {
        self.children.push(child_id);
    }

    fn get_id(&self) -> usize {
        self.id
    }

    fn get_edge_length(&self) -> f64 {
        self.edge_length
    }

    fn get_nodes(&self) -> &Vec<usize> {
        &self.nodes
    }

    fn get_number_of_triangles(&self) -> usize {
        self.triangles.len()
    }

    fn remove_nodes_and_triangles_not_in_interface(&mut self, interface: &Interface) {
        // remove all nodes in the box that are not in the interface
        let interface_nodes = interface.get_nodes();

        let mut new_nodes = Vec::new();
        for node_id in self.get_nodes() {
            if interface_nodes.contains(node_id) {
                new_nodes.push(*node_id);
            }
        }
        self.nodes = new_nodes;

        // remove all triangles in the box that are not in the interface
        let interface_triangles = interface.get_triangles();
        let mut new_triangles = Vec::new();
        for triangle_id in self.get_triangles() {
            if interface_triangles.contains(triangle_id) {
                new_triangles.push(*triangle_id);
            }
        }
        self.triangles = new_triangles;
    }

    pub fn get_triangles(&self) -> &Vec<usize> {
        &self.triangles
    }

    pub fn number_of_triangles(&self) -> usize {
        self.triangles.len()
    }

    // if they touch, then they are near neighbors
    fn is_near_me(&self, other_box: &TreeBox, root_edge_length: f64) -> bool {
        // two boxes are nearby if they share a boundary point

        let other_center = other_box.calculate_center(root_edge_length);
        let my_center = self.calculate_center(root_edge_length);
        // difference in centers
        let diff = &my_center - &other_center;

        // minimum distance required for cubes to not touch
        let min_distance = self.get_edge_length() / 2.0 + other_box.get_edge_length() / 2.0;
        let mut touching = false;
        let mut max_val = 0.0;
        // check all directions
        for i in 0..3 {
            if diff[i].abs() >= max_val {  
                max_val = diff[i].abs();
            }
        }
        if max_val <= min_distance {
            touching = true;        // This could be unstable due to the equality case
        }

        // if self.id == 25 {
        //     println!("other center: {:?}\ndiff = {:?}\nmin distance = {:?}\nresult: {:?}", other_center, diff, min_distance, touching);
        // }

        return touching;
    }

    fn calculate_center(&self, mut initial_edge_length: f64) -> A1 {
        // assuming that the root box was at the origin
        let mut center = A1::from_vec(vec![0.0, 0.0, 0.0]);
        let location_vector = self.get_location_vector();

        if location_vector.len() == 0 {
            return A1::zeros(3);
        } else {
            for loc in location_vector {
                // this is now the edge length in the current level
                initial_edge_length = initial_edge_length / 2.0;

                // to update the center, you need to use half of the current edge length
                center = update_center(center, initial_edge_length / 2.0, loc);
            }
        }
        center
    }

    fn add_near_box(&mut self, other_box_id: usize) {
        self.near_neighbors.push(other_box_id);
    }

    fn get_parent_id(&self) -> usize {
        if Some(self.parent).is_some() {
            self.parent.unwrap()
        } else {
            return 0;
        }
    }

    fn get_near_neighbors(&self) -> Vec<usize> {
        self.near_neighbors.clone()
    }

    fn get_children(&self) -> Vec<usize> {
        self.children.clone()
    }

    fn get_number_of_children(&self) -> usize {
        self.children.len()
    }

    fn get_location_vector(&self) -> Vec<u8> {
        self.location_vector.clone()
    }

    fn get_interaction_list(&self) -> Vec<usize> {
        self.interaction_list.clone()
    }

    fn add_to_interaction_list(&mut self, box_id: usize) {
        if self.interaction_list.contains(&box_id) == false {
            self.interaction_list.push(box_id);
        } else {
            panic!("a near neighbor was in the interaction list previously") // this should not happen
        }
    }

    fn assign_interaction_list(&mut self, interaction_list: Vec<usize>) {
        self.interaction_list = interaction_list;
    }

    fn compute_integral_weights_for_each_node(&mut self, _list_of_nodes: &HashMap<usize, Node>, list_of_triangles: &HashMap<usize, Triangle>) {

        for triangle_id in &self.triangles {
            let triangle = list_of_triangles.get(triangle_id).expect("unable to find triangle");
            let triangle_nodes = triangle.get_nodes();
            for node_id in triangle_nodes {
                if self.adjoint_weights_for_each_node.contains_key(&node_id) {
                    let val = self.adjoint_weights_for_each_node.get(&node_id).unwrap();
                    let new_val = val + triangle.get_area() / 3.0;  // jacobian is 2.0 * area, 3p quadrature has integral weight 1/6.
                    self.adjoint_weights_for_each_node.insert(node_id, new_val);
                } else {
                    self.adjoint_weights_for_each_node.insert(node_id, triangle.get_area() / 3.0);
                }
            }
        }

        // for node_id in self.nodes.clone() {
        //     let node = list_of_nodes.get(&node_id).expect("unable to find node");
        //     let mut weight = 0.0;
        //     for triangle_id in node.get_near_by_triangles() {
        //         if self.triangles.contains(&triangle_id) == false {
        //             continue;
        //         }
        //         let triangle = list_of_triangles.get(&triangle_id).expect("unable to find triangle");
        //         if triangle.contains_node(node_id) {
        //             // compute weight
        //             weight += triangle.get_area() / 3.0;  // jacobian is 2.0 * area, 3p quadrature weight is 1/6 
        //         }
        //     }
        //     self.adjoint_weights_for_each_node.insert(node_id, weight);
        // }
    }

    pub fn get_local_expansions(&self) -> Option<Vec<Vec<Complex64>>> {
        self.local_expansions.clone()
    }

    // outputs a n by m matrix whose entries are M_{n, m}(y_c), also works for boxes that have zero nodes inside of it
    pub fn create_multipole_green(&mut self, list_of_nodes: &HashMap<usize, Node>, list_of_triangles: &HashMap<usize, Triangle>, gamma: &C1, p: usize) {
        // get center of all nodes in the box
        let y_center = self.get_center_of_all_nodes(list_of_nodes, list_of_triangles);
        // println!("y center = {:?}", y_center);

        // let mut multipoles = create_empty_multipole_vector(p);
        // // iterate over all sources which are triangles
        // for triangle_id in &self.triangles { // iterate over all triangles
        //     println!("triangle = {:?}", triangle_id);
            
        //     let triangle = list_of_triangles.get(triangle_id).expect("unable to find triangle");
        //     let triangle_nodes = triangle.get_nodes();
        //     let node_1 = list_of_nodes.get(&triangle_nodes[0]).expect("unable to find node").get_coordinate();
        //     let node_2 = list_of_nodes.get(&triangle_nodes[1]).expect("unable to find node").get_coordinate();
        //     let node_3 = list_of_nodes.get(&triangle_nodes[2]).expect("unable to find node").get_coordinate();

        //     let jacobian = 2.0 * triangle.get_area();

        //     let m_1 = compute_multipole_for_source(&(&node_1 - &y_center), p);  // Y_n^{-m} r^n
        //     let m_2 = compute_multipole_for_source(&(&node_2 - &y_center), p);  // Y_n^{-m} r^n
        //     let m_3 = compute_multipole_for_source(&(&node_3 - &y_center), p);  // Y_n^{-m} r^n

        //     // display_multipole(&m_1);
        //     // display_multipole(&m_2);
        //     // display_multipole(&m_3);
            
        //     for n_iter in 0..=p {
        //         let n = n_iter as i8;
        //         for m in -n..=n {
        //             let shifted_m = (m + n) as usize;
        //             // using 3 point quadrature, so the weights are 1/6
        //             multipoles[n_iter][shifted_m] += jacobian 
        //                 * (m_1[n_iter][shifted_m] * gamma[triangle_nodes[0] - 1]
        //                  + m_2[n_iter][shifted_m] * gamma[triangle_nodes[1] - 1]
        //                  + m_3[n_iter][shifted_m] * gamma[triangle_nodes[2] - 1]) / 6.0;
        //         }
        //     }
        // }

        let mut multipoles = create_empty_multipole_vector(p);
        // iterate over all sources y in box
        for (node_id, node_weight) in &self.adjoint_weights_for_each_node {
            let node = list_of_nodes.get(node_id).expect("unable to find node");

            let m_1 = compute_multipole_for_source(&(node.get_coordinate() - &y_center), p);
            for n_iter in 0..=p {
                let n = n_iter as i8;
                for m in -n..=n {
                    let shifted_m = (m + n) as usize;
                    multipoles[n_iter][shifted_m] += m_1[n_iter][shifted_m] * gamma[node_id - 1] * node_weight;
                }
            }
        }
        self.multipoles = Some(multipoles);
    }

    // M2M of multipoles from the children to the parent. It also works if the children's multipoles is just zeros. 
    pub fn create_multipole_green_from_children(&mut self, list_of_nodes: &HashMap<usize, Node>, list_of_triangles: &HashMap<usize, Triangle>, children: &Vec<TreeBox>, p: usize) {
        let mut multipoles = create_empty_multipole_vector(p);
        // let mut errors = create_empty_multipole_vector(p);

        if self.get_number_of_children() == 1 { // this can indeed happen for certain geometries of meshes
            self.multipoles = children[0].multipoles.clone();
        } else {
            // get center of all nodes in the box
            let y_center = self.get_center_of_all_nodes(list_of_nodes, list_of_triangles);
            // let y_center = self.calculate_center(edge_length);
            // println!("y_center = {:?}", y_center);

            for child in children {
                let child_center = child.get_center_of_all_nodes(list_of_nodes, list_of_triangles);
                let child_moments = child.multipoles.clone().expect("child multipoles is not initialized");
                // println!("begining M2M");
                let translated_moments = moment_to_moment_translation(child_moments, &child_center, &y_center, p);
                // let translated_moments = child.moment_to_moment_translation( &y_center, list_of_nodes, list_of_triangles, p);
                for n_iter in 0..=p {
                    let n = n_iter as i8;
                    for m in -n..=n {
                        let shifted_m = (m + n) as usize;
                        multipoles[n_iter][shifted_m] += translated_moments[n_iter][shifted_m];
                    }
                }
            }
            // println!("multipoles from child: {:?}\n", multipoles);
            self.multipoles = Some(multipoles);
        }
    }

    pub fn get_multipole(&self, n: i8, m: i8) -> Complex64 {
        if m.abs() > n {
            return Complex64::new(0.0, 0.0);
        } else {
            // first make m be from 0 to 2n
            let shifted_m = (m + n) as usize;
            let temp = &self.multipoles;

            let val;
            if Some(temp).is_some() {
                val = temp.clone().unwrap()[n as usize][shifted_m];
            } else {
                panic!("this box has no information of its multipoles")
            }
            return val;
        }
    }

    // calculate sum_Delta int_Delta G(x, y)gamma(y) dy and sum_Delta int_Delta K(x, y)gamma(y) dy when multipoles are already computed. 
    pub fn evaluate_green_and_gradient_at_x_multipole_expansion(&self, x: &A1, normal: &A1, list_of_nodes: &HashMap<usize, Node>, list_of_triangles: &HashMap<usize, Triangle>, p: usize) -> (Complex64, Complex64) {
        let mut green = Complex64::new(0.0, 0.0);
        let y_center = self.get_center_of_all_nodes(list_of_nodes, list_of_triangles);

        let diff = x - &y_center;
        let (r, theta, phi) = convert_to_spherical_coordinates(&diff);
        let cos_theta = cos(theta);
        let sin_theta = sin(theta);
        let cos_phi = cos(phi);
        let sin_phi = sin(phi);
        let d = 1.0 / r;

        let mut frder = vec![0.0; p + 1]; // stores the -(n+1) / r^{n+2} terms from n=0 to n=p
        let mut fr = vec![0.0; p + 2];    // stores the 1 / r^{n+1} terms from n=0 to n=p+1 
        fr[0] = d;      // 1/r
        fr[1] = fr[0] * d;  // 1/r^2

        for i in 2..=p + 1 {
            fr[i] = fr[i - 1] * d;  // 1/r^{n+1}
        }

        for i in 0..p {
            frder[i] = -(i as f64 + 1.0) * fr[i+1]; // -(n+1)/r^{n+2}
        }

        // compute the associated legendre functions and their derivatives (we still need to multiply by sin(theta) in the chain rule)
        let (normalized_alf, normalized_alf_derivative) = compute_normalized_associated_legendre_functions_and_derivatives(p, cos_theta);
        let multipole_for_target = compute_multipole_for_target(&diff, p);  // this contains the 1/r^(n+1) terms

        // compute gradient in spherical coordinates
        // u = sum_n sum_m M_n^m * Y_n^m(theta, phi) / r^{n+1}, where (x-y_c) = (r, theta, phi) in spherical coordinates

        // we iterate through n and m
        // At n=0, m=0, we have that partial derivatives in angles are zero as Y_0^0/r = 1.0/r 
        // let u_theta = Complex64::new(0.0, 0.0);
        // let u_phi = Complex64::new(0.0, 0.0);
        // let u_r = self.get_multipole(0, 0) * frder[0];  // u_r = -(0 + 1) / r^{2}
        // green += multipole_for_target[0][0] * self.get_multipole(0, 0);

        // // make them mutex for parallel looping
        // let u_theta_m = Mutex::new(u_theta);
        // let u_phi_m = Mutex::new(u_phi);
        // let u_r_m = Mutex::new(u_r);
        // let green_m = Mutex::new(green);

        // // Main loop over multipole terms
        // let number_of_terms = (p + 1).pow(2);
        // (2..=number_of_terms).into_iter().for_each(|k_iter| {
        //     let n = (sqrt(k_iter as f64) - 1.0).ceil() as i8;
        //     let m  = (k_iter as i8) - n.pow(2) - n - 1;
            
        //     let n_iter = n as usize;
        //     let m_abs = m.abs() as usize;
        //     let multipole = self.get_multipole(n, m);

        //      // green
        //     let shifted_m = (m + n) as usize;
        //     let mut green_temp = green_m.lock().expect("green is being used elsewhere");
        //     *green_temp += multipole_for_target[n_iter][shifted_m] * multipole;
        //     drop(green_temp);

        //     // kernal
        //     let ephi_term = Complex64::new(cos(m as f64 * phi), sin(m as f64 * phi)); // e^{im phi}

        //     let mut u_r_temp = u_r_m.lock().expect("u_r being used elsewhere");
        //     *u_r_temp += multipole * normalized_alf[n_iter][m_abs] * ephi_term * frder[n_iter];           // M_n^m * [-(n+1) * P_n^|m| e^{im phi} / r^{n+2}]
        //     drop(u_r_temp);

        //     let mut u_theta_temp = u_theta_m.lock().expect("u_theta being used elsewhere");
        //     *u_theta_temp += multipole * (-sin_theta * normalized_alf_derivative[n_iter][m_abs] * ephi_term * fr[n_iter] );       // M_n^m * [-sin(theta) * e^{im phi} * dP_n^|m|/dcos(theta) / r^{n+1}]
        //     drop(u_theta_temp);

        //     let mut u_phi_temp = u_phi_m.lock().expect("u_phi being used elsewhere");
        //     *u_phi_temp += multipole * Complex64::new(0.0, m as f64) * normalized_alf[n_iter][m_abs] * ephi_term * fr[n_iter];      // M_n^m * [im P_n^|m| e^{im phi} / r^{n+1}]
        //     drop(u_phi_temp);
        // });
        // let u_r = u_r_m.into_inner().unwrap();
        // let u_theta = u_theta_m.into_inner().unwrap();
        // let u_phi = u_phi_m.into_inner().unwrap();
        // let green = green_m.into_inner().unwrap();
        

        // At n=0, m=0, we have that partial derivatives in angles are zero as Y_0^0/r = 1.0/r 
        let mut u_theta = Complex64::new(0.0, 0.0);
        let mut u_phi = Complex64::new(0.0, 0.0);
        let mut u_r = self.get_multipole(0, 0) * frder[0];  // u_r = -(0 + 1) / r^{2}
        green += multipole_for_target[0][0] * self.get_multipole(0, 0);
        
        // Main loop over multipole terms
        for n_iter in 1..=p {
            // contribution to u_theta is   M_n^m * [-sin(theta) * e^{im phi} * dP_n^m/dcos(theta) / r^{n+1}] <- the P_n^m are already normalized correctly
            // contribution to u_phi is     M_n^m * [im P_n^m e^{im phi} / r^{n+1}]
            // contribution to u_r is       M_n^m * [-(n+1) * P_n^m e^{im phi} / r^{n+2}]

            let n = n_iter as i8;
            // when m = 0, Y_n^0 = P_n^0(cos(\theta)), so 
            // u_r += self.get_multipole(n, 0) * frder[n_iter] * normalized_alf[n_iter][0];     // u_r += [-(n+1) * P_n^m e^{im phi} / r^{n+2}] = [-(n+1) * P_n^m / r^{n+2}]
            // u_theta += self.get_multipole(n, 0) * (-fr[n_iter] * normalized_alf_derivative[n_iter][0] * sin_theta); // u_theta += M_n^m * [dP_n^m/dcos(theta) / r^{n+1} * -sin(theta)] 

            for m in -n..=n {
                let m_abs = m.abs() as usize;
                let multipole = self.get_multipole(n, m);

                // green
                let shifted_m = (m + n) as usize;
                green += multipole_for_target[n_iter][shifted_m] * multipole;

                // kernal
                let ephi_term = Complex64::new(cos(m as f64 * phi), sin(m as f64 * phi)); // e^{im phi}

                u_r += multipole * normalized_alf[n_iter][m_abs] * ephi_term * frder[n_iter];           // M_n^m * [-(n+1) * P_n^|m| e^{im phi} / r^{n+2}]
                u_theta += multipole * (-sin_theta * normalized_alf_derivative[n_iter][m_abs] * ephi_term * fr[n_iter] );       // M_n^m * [-sin(theta) * e^{im phi} * dP_n^|m|/dcos(theta) / r^{n+1}]
                u_phi += multipole * Complex64::new(0.0, m as f64) * normalized_alf[n_iter][m_abs] * ephi_term * fr[n_iter];      // M_n^m * [im P_n^|m| e^{im phi} / r^{n+1}]

                // u_r += multipole * normalized_alf[n_iter][m_abs] * ephi_term * frder[n_iter] / ((2 * n_iter + 1) as f64).sqrt();           // M_n^m * [-(n+1) * P_n^|m| e^{im phi} / r^{n+2}]
                // u_theta += multipole * (-sin_theta * normalized_alf_derivative[n_iter][m_abs] * ephi_term * fr[n_iter] ) / ((2 * n_iter + 1) as f64).sqrt();       // M_n^m * [-sin(theta) * e^{im phi} * dP_n^|m|/dcos(theta) / r^{n+1}]
                // u_phi += multipole * Complex64::new(0.0, m as f64) * normalized_alf[n_iter][m_abs] * ephi_term * fr[n_iter] / ((2 * n_iter + 1) as f64).sqrt();      // M_n^m * [im P_n^|m| e^{im phi} / r^{n+1}]
            }
        }

        // compute coefficients for spherical to cartesian gradients
        let r_x = sin_theta * cos_phi;
        let theta_x = cos_theta * cos_phi / r;
        let phi_x = -sin_phi / (r*sin_theta);

        let r_y = sin_theta * sin_phi;
        let theta_y = cos_theta * sin_phi / r;
        let phi_y = cos_phi / (r*sin_theta);

        let r_z = cos_theta;
        let theta_z = -sin_theta / r;
        let phi_z = 0.0;

        // Combine spherical components into Cartesian gradient
        let grad_x = u_r * r_x + u_theta * theta_x + u_phi * phi_x;
        let grad_y = u_r * r_y + u_theta * theta_y + u_phi * phi_y;
        let grad_z = u_r * r_z + u_theta * theta_z + u_phi * phi_z;

        // compute dot product between gradient and normal
        // let kernal = grad_x.re * normal[0] + grad_y.re * normal[1] + grad_z.re * normal[2];
        let kernal = grad_x * normal[0] + grad_y * normal[1] + grad_z * normal[2];

        // negative sign because Greengard uses G = 1/(4 pi |x-y|) but we use G = -1/(4 pi |x-y|)
        // return (- green.re / (4.0 * PI), - kernal / (4.0 * PI));
        return (- green / (4.0 * PI), - kernal / (4.0 * PI));
    }   

    pub(crate) fn get_center_of_all_nodes(&self, list_of_nodes: &HashMap<usize, Node>, list_of_triangles: &HashMap<usize, Triangle>) -> A1 {
        let nodes = &self.nodes;
        let number_of_nodes = nodes.len();
        let mut center = A1::zeros(3);

        if number_of_nodes <= self.triangles.len() { // center cannot be zero or a point, as then we cannot calculate the spherical harmonics
            for triangle_id in &self.triangles {
                let (triangle_centroid, _) = list_of_triangles.get(triangle_id).expect("cannot find triangle").get_centroid(list_of_nodes);
                center = center + triangle_centroid;
            }
            return center / (self.triangles.len() as f64);
        }

        for node_id in nodes {
            let node = list_of_nodes.get(&node_id).expect("could not find node");
            let node_center = node.get_coordinate();
            center = center + node_center;
        }

        center = center / (number_of_nodes as f64);

        center
    }

    pub(crate) fn get_center_of_all_nodes_adjoint(&self, list_of_nodes: &HashMap<usize, Node>) -> A1 {
        let nodes_to_check = &self.nodes;
        let number_of_nodes = nodes_to_check.len();
        let mut center = A1::zeros(3);

        if number_of_nodes == 1 {   // use center of nodes you need to consider as targets
            for (node_id, _weight) in &self.adjoint_weights_for_each_node {
                let node = list_of_nodes.get(node_id).expect("cannot find node").get_coordinate();
                center = center + node;
            }
            return center / (self.adjoint_weights_for_each_node.len() as f64); 
        }

        for node_id in nodes_to_check {
            let node = list_of_nodes.get(&node_id).expect("could not find node");
            let node_center = node.get_coordinate();
            center = center + node_center;
        }

        center = center / (number_of_nodes as f64);

        center
    }

    // translate the moments of another box to a local expansion and adds it to this box 
    pub fn moment_to_local_translation(&mut self, other_box: &TreeBox, list_of_nodes: &HashMap<usize, Node>, list_of_triangles: &HashMap<usize, Triangle>, p: usize) {
        let own_local_expansion = self.get_local_expansions();
        let mut new_local_expansions;
        if own_local_expansion.is_none() {
            new_local_expansions = create_empty_multipole_vector(p);
        } else {
            new_local_expansions = own_local_expansion.unwrap();
        }
        
        let x_center = self.get_center_of_all_nodes(list_of_nodes, list_of_triangles);
        let y_center = other_box.get_center_of_all_nodes(list_of_nodes, list_of_triangles);

        let diff = y_center - x_center;
        let (r, cos_theta, phi) = convert_to_required_spherical_coordinates(&diff);
        // println!("r = {:?}, cos_theta: {:?}, phi: {:?}", r, cos_theta, phi);

        // computes spherical harmonics Y_n^m(theta, phi)
        let spherical_harmonics = compute_spherical_harmonics(cos_theta, phi, 2 * p);
        // iterate to create local expansion
        for j_iter in 0..=p {
            let j = j_iter as i8;
            // let mut expansions_for_j = Vec::new();

            for k in -j..=j {
                let mut val_for_k = Complex64::new(0.0, 0.0);
                for n_prime_iter in 0..=p {
                    let n = n_prime_iter as i8;
                    for m in -n..=n {
                        if (m - k).abs() > (j + n).abs() {
                            // adding zero so skip
                            continue;
                        }

                        let old_moment = other_box.get_multipole(n, m);    
                        let scale = calculate_j_factor_m2l(n, k, m) * calculate_a_factor(n, m) * calculate_a_factor(j, k) / calculate_a_factor(j + n, m - k);   // short course on fmm
                        
                        let required_subscript = (j + n) as usize;
                        let required_superscript = (m - k) as usize + required_subscript;
                        let val = spherical_harmonics[required_subscript][required_superscript] / r.powi((j + n + 1) as i32);
                        
                        // if j_iter == 0 {
                        //     println!("old moment = {:?}\nscale = {:?}\nval = {:?}, to add: {:?}", old_moment, scale, val, old_moment * scale * val);
                        // }

                        val_for_k += old_moment * scale * val;
                        // if j_iter == 0 {
                        //     println!("n: {:?}, m: {:?}, val: {:?}", n, m, val_for_k);
                        // }
                    }
                }
                // update value
                let shifted_k = (j + k) as usize;
                new_local_expansions[j_iter][shifted_k] = new_local_expansions[j_iter][shifted_k] + val_for_k;
                // expansions_for_j.push(val_for_k);
            }
            // new_local_expansions.push(expansions_for_j);
            // if j_iter == 0 {
            //     println!("new local expansions = {:?}", new_local_expansions);
            // }
        }
        self.local_expansions = Some(new_local_expansions);
    }

    // translates the local expansion of the parent to the center of the child
    fn local_to_local_translation(&mut self, parent_box: &TreeBox, list_of_nodes: &HashMap<usize, Node>, list_of_triangles: &HashMap<usize, Triangle>, p: usize) {
        
        let parent_local_expansions_temp = parent_box.get_local_expansions();
        if parent_box.get_number_of_children() == 1 { // this can indeed happen for certain geometries of meshes
            self.local_expansions = parent_local_expansions_temp;
        } else {
            // if the parent doesn't have a local expansion, create a empty one 
            let parent_local_expansions;
            if parent_local_expansions_temp.is_none() {
                parent_local_expansions = create_empty_multipole_vector(p);
            } else {
                parent_local_expansions = parent_local_expansions_temp.unwrap();
            }

            let new_x_c = self.get_center_of_all_nodes(list_of_nodes, list_of_triangles);   // x'_c
            let old_x_c = parent_box.get_center_of_all_nodes(list_of_nodes, list_of_triangles); // x_c
            let diff = old_x_c - new_x_c;   // old - new
            let (r, cos_theta, phi) = convert_to_required_spherical_coordinates(&diff);
            let spherical_harmonics = compute_spherical_harmonics(cos_theta, phi, 2 * p);   // Y_n^m(theta, phi)

            let mut new_local_expansion = Vec::new();
            for j_iter in 0..=p {            // iterate to calculate all L_n^m
                let j = j_iter as i8;
                let mut local_expansion_for_j = Vec::new();
                for k in -j..=j {
                    let mut val_for_k = Complex64::new(0.0, 0.0);
                    for n in j..=(p as i8) {    // iterate to calculate just a L_n^m 
                        let n_iter = n as usize;
                        for m in -n..=n {
                            let m_shifted = (m + n) as usize;

                            let old_local_expansion = parent_local_expansions[n_iter][m_shifted];

                            if (m - k).abs() > (n - j).abs() {
                                // In this case, A_{n' - n}^{m' - m} = 0, so there is no contribution
                                continue;
                            }
                            // let scale = calculate_j_factor_l2l(n_prime - n, m_prime - m, m_prime) * calculate_a_factor(n_prime - n, m_prime - m); // the other two factors cancel out
                            let scale = calculate_j_factor_l2l(j, n, k, m) * calculate_a_factor(n - j, m - k) * calculate_a_factor(j, k) / calculate_a_factor(n, m); // short course on fmm

                            
                            let required_n = (n - j) as usize;
                            let required_m = (m - k) as usize + required_n;
                            let val = spherical_harmonics[required_n][required_m] * r.powi((n - j) as i32);   // Y_{n' - n}^{m'-m} r^{n' - n}

                            val_for_k += old_local_expansion * scale * val; 
                        }
                    }
                    local_expansion_for_j.push(val_for_k);
                }
                new_local_expansion.push(local_expansion_for_j);
            }
            self.local_expansions = Some(new_local_expansion);
        }
    }

    // calculate sum_Delta int_Delta G(x, y)gamma(y) dy and sum_Delta int_Delta K(x, y)gamma(y) dy when multipoles are already computed. 
    pub fn evaluate_green_and_gradient_at_x_for_local_expansion(&self, x: &A1, normal: &A1, list_of_nodes: &HashMap<usize, Node>, list_of_triangles: &HashMap<usize, Triangle>, p: usize) -> (f64, f64) {
        
        let local_expansions_temp = self.local_expansions.clone();
        // if there are no local expansions, return (0.0, 0.0)
        let local_expansions;
        if local_expansions_temp.is_none() {
            return (0.0, 0.0);
        } else {
            local_expansions = local_expansions_temp.unwrap();
        }
        
        let mut green = Complex64::new(0.0, 0.0);
        let x_center = self.get_center_of_all_nodes(list_of_nodes, list_of_triangles);

        let diff = x - &x_center;
        let (r, theta, phi) = convert_to_spherical_coordinates(&diff);
        let cos_theta = cos(theta);
        let sin_theta = sin(theta);
        let cos_phi = cos(phi);
        let sin_phi = sin(phi);

        // The terms to differentiate are Y_n^m(theta, phi) r^n
        let mut radius_derivative_terms = vec![0.0; p + 1];     // stores the n * r^{n-1} terms from n=0 to n=p
        let mut radius_terms = vec![0.0; p + 1];                // stores teh r^n terms from n=0 to n=p
        radius_terms[0] = 1.0;
        radius_derivative_terms[0] = 0.0;
        for i in 1..=p {
            radius_terms[i] = radius_terms[i-1] * r;
            radius_derivative_terms[i] = radius_terms[i-1] * (i as f64);
        }

        // compute the associated legendre functions and their derivatives (we still need to multiply by sin(theta) in the chain rule)
        let (normalized_alf, normalized_alf_derivative) = compute_normalized_associated_legendre_functions_and_derivatives(p, cos_theta);
        let spherical_harmonic_for_target = compute_spherical_harmonics(cos_theta, phi, p);  // Y_n^m(theta, phi)  (Does not have the r^n terms)

        // compute gradient in spherical coordinates
        // u = sum_n sum_m M_n^m * L_n^m Y_n^m(theta, phi) r^n, where (x-x_c) = (r, theta, phi) in spherical coordinates

        // we iterate through n and m
        // At n=0, m=0, we have that partial derivatives in angles are zero as Y_0^0 * r^0 = 1.0 
        let mut u_theta = Complex64::new(0.0, 0.0);
        let mut u_phi = Complex64::new(0.0, 0.0);
        let mut u_r = Complex64::new(0.0, 0.0);
        green += local_expansions[0][0] * spherical_harmonic_for_target[0][0] * radius_terms[0];

        // Main loop over multipole terms
        for n_iter in 1..=p {
            // contribution to u_theta is   L_n^m * [-sin(theta) * e^{im phi} * dP_n^m/dcos(theta) * r^n] <- the P_n^m are already normalized correctly
            // contribution to u_phi is     L_n^m * [im P_n^m e^{im phi} * r^n]
            // contribution to u_r is       L_n^m * [n * P_n^m e^{im phi} * r^{n-1}]

            let n = n_iter as i8;

            for m in -n..=n {
                let m_abs = m.abs() as usize;
                let shifted_m = (m + n) as usize;

                let local_expansion = local_expansions[n_iter][shifted_m];

                // green
                green += local_expansion * spherical_harmonic_for_target[n_iter][shifted_m] * radius_terms[n_iter];

                // kernal
                let ephi_term = Complex64::new(cos(m as f64 * phi), sin(m as f64 * phi)); // e^{im phi}

                u_r += local_expansion * normalized_alf[n_iter][m_abs] * ephi_term * radius_derivative_terms[n_iter];           // M_n^m * [-(n+1) * P_n^|m| e^{im phi} / r^{n+2}]
                u_theta += local_expansion * (-sin_theta * normalized_alf_derivative[n_iter][m_abs] * ephi_term * radius_terms[n_iter] );       // M_n^m * [-sin(theta) * e^{im phi} * dP_n^|m|/dcos(theta) / r^{n+1}]
                u_phi += local_expansion * Complex64::new(0.0, m as f64) * normalized_alf[n_iter][m_abs] * ephi_term * radius_terms[n_iter];      // M_n^m * [im P_n^|m| e^{im phi} / r^{n+1}]

                // u_r += multipole * normalized_alf[n_iter][m_abs] * ephi_term * frder[n_iter] / ((2 * n_iter + 1) as f64).sqrt();           // M_n^m * [-(n+1) * P_n^|m| e^{im phi} / r^{n+2}]
                // u_theta += multipole * (-sin_theta * normalized_alf_derivative[n_iter][m_abs] * ephi_term * fr[n_iter] ) / ((2 * n_iter + 1) as f64).sqrt();       // M_n^m * [-sin(theta) * e^{im phi} * dP_n^|m|/dcos(theta) / r^{n+1}]
                // u_phi += multipole * Complex64::new(0.0, m as f64) * normalized_alf[n_iter][m_abs] * ephi_term * fr[n_iter] / ((2 * n_iter + 1) as f64).sqrt();      // M_n^m * [im P_n^|m| e^{im phi} / r^{n+1}]
            }
        }

        // compute coefficients for spherical to cartesian gradients
        let r_x = sin_theta * cos_phi;
        let theta_x = cos_theta * cos_phi / r;
        let phi_x = -sin_phi / (r*sin_theta);

        let r_y = sin_theta * sin_phi;
        let theta_y = cos_theta * sin_phi / r;
        let phi_y = cos_phi / (r*sin_theta);

        let r_z = cos_theta;
        let theta_z = -sin_theta / r;
        let phi_z = 0.0;

        // Combine spherical components into Cartesian gradient
        let grad_x = u_r * r_x + u_theta * theta_x + u_phi * phi_x;
        let grad_y = u_r * r_y + u_theta * theta_y + u_phi * phi_y;
        let grad_z = u_r * r_z + u_theta * theta_z + u_phi * phi_z;

        // compute dot product between gradient and normal
        let kernal = grad_x.re * normal[0] + grad_y.re * normal[1] + grad_z.re * normal[2];

        // negative sign because Greengard uses G = 1/(4 pi |x-y|) but we use G = -1/(4 pi |x-y|)
        return (- green.re / (4.0 * PI), - kernal / (4.0 * PI));
    }

    // add new evaluation node (I will assume that the node has not already been added)
    fn add_evaluation_node(&mut self, new_evaluation_node: Node) {
        if self.nodes_to_evaluate.is_some() {
            let mut nodes = self.nodes_to_evaluate.clone().unwrap();
            nodes.push(new_evaluation_node);
            self.nodes_to_evaluate = Some(nodes);
        } else {
            self.nodes_to_evaluate = Some(vec![new_evaluation_node]);            
        }
    }

    fn get_evaluation_nodes(&self) -> Vec<Node> {
        if self.nodes_to_evaluate.is_some() {
            self.nodes_to_evaluate.clone().unwrap()
        } else {
            Vec::new()
        }
    }


    // code for applying the adjoint ------------------------------

    // creates a n by m matrix whose entries are M_{n, m}(x_c)
    // also creates the multipoles for the normal derivatives
    pub fn create_multipoles_adjoint(&mut self, list_of_nodes: &HashMap<usize, Node>, gamma_green: &C1, gamma_kernal: &C1, p: usize) {
        let mut multipoles = create_empty_multipole_vector(p);
        let mut grad_multipoles = create_empty_multipole_vector(p);

        // if this box has no nodes (which can happen as it will at least have triangles), then the multipoles are zero as it has no sources. 
        // in the downward pass, it will skip evaluation at multipoles as the target has no sources to interact with. 
        // still need to initialize it as it might be the children of some parent box, so its contribution is zero and not NaN. 
        if self.nodes.len() == 0 {
            self.adjoint_multipoles = Some(multipoles);
            self.adjoint_gradient_multipoles = Some(grad_multipoles);
            return;
        }

        // get center of all nodes in the box
        let x_center = self.get_center_of_all_nodes_adjoint(list_of_nodes);

        // iterate over all sources which are x in current box
        for node_id in &self.nodes {
            let node = list_of_nodes.get(node_id).expect("unable to find node");
            let node_location = node.get_coordinate();
            let (source_multipoles, grad_source_multipoles) = compute_multipole_and_multipole_normal_derivative_for_source(&(&node_location - &x_center), &node.get_normal_vector(), p);
            // display_multipole(&m_1);
            
            for n_iter in 0..=p {
                let n = n_iter as i8;
                for m in -n..=n {
                    let shifted_m = (m + n) as usize;
                    // in adjoint, the sources are point charges with charge gamma, no integral quadrature weights
                    multipoles[n_iter][shifted_m] += source_multipoles[n_iter][shifted_m] * gamma_green[node_id - 1];
                    grad_multipoles[n_iter][shifted_m] += grad_source_multipoles[n_iter][shifted_m] * gamma_kernal[node_id - 1];
                }
            }
        }
        self.adjoint_multipoles = Some(multipoles);
        self.adjoint_gradient_multipoles = Some(grad_multipoles);
    }

    pub fn get_adjoint_multipoles(&self, n: i8, m: i8) -> (Complex64, Complex64) {
        if m.abs() > n {
            return (Complex64::new(0.0, 0.0), Complex64::new(0.0, 0.0));
        } else {
            // first make m be from 0 to 2n
            let shifted_m = (m + n) as usize;
            let temp = &self.adjoint_multipoles;

            let val;
            if Some(temp).is_some() {
                val = temp.clone().unwrap()[n as usize][shifted_m];
            } else {
                panic!("this box has no information of its adjoint multipoles")
            }

            let temp = &self.adjoint_gradient_multipoles;
            let val2;
            if Some(temp).is_some() {
                val2 = temp.clone().unwrap()[n as usize][shifted_m];
            } else {
                panic!("this box has no information of its adjoint multipoles")
            }

            return (val, val2);
        }
    }

    // perform moment to moment translation on adjoint multipoles
    pub fn create_adjoint_multipoles_from_children(&mut self, list_of_nodes: &HashMap<usize, Node>, children: &Vec<TreeBox>, p: usize) {
        let mut adjoint_multipoles = create_empty_multipole_vector(p);
        let mut adjoint_gradient_multipoles = create_empty_multipole_vector(p);
        
        if self.get_number_of_children() == 1 { // this can indeed happen for certain geometries of meshes
            self.adjoint_multipoles = children[0].adjoint_multipoles.clone();
            self.adjoint_gradient_multipoles = children[0].adjoint_gradient_multipoles.clone();
        } else {
            // get center of all nodes in the box
            let y_center = self.get_center_of_all_nodes_adjoint(list_of_nodes);
            // let y_center = self.calculate_center(edge_length);

            // println!("number of children: {:?}", children.len());
            for child in children {
                let child_center = child.get_center_of_all_nodes_adjoint(list_of_nodes);
                let child_adjoint_multipoles = child.adjoint_multipoles.clone().expect("child adjoint multipoles is not initialized");
                let child_adjoint_gradienet_multipoles = child.adjoint_gradient_multipoles.clone().expect("child adjoint gradient multipoles is not initialized");

                let translated_adjoint_moments = moment_to_moment_translation(child_adjoint_multipoles, &child_center, &y_center, p);
                let translated_adjoint_gradient_moments = moment_to_moment_translation(child_adjoint_gradienet_multipoles, &child_center, &y_center, p);
                
                // println!("moments to add: {:?}", translated_moments);
                for n_iter in 0..=p {
                    let n = n_iter as i8;
                    for m in -n..=n {
                        let shifted_m = (m + n) as usize;
                        adjoint_multipoles[n_iter][shifted_m] += translated_adjoint_moments[n_iter][shifted_m];
                        adjoint_gradient_multipoles[n_iter][shifted_m] += translated_adjoint_gradient_moments[n_iter][shifted_m];
                    }
                }
            }
            // println!("multipoles from child: {:?}\n", multipoles);
            self.adjoint_multipoles = Some(adjoint_multipoles);
            self.adjoint_gradient_multipoles = Some(adjoint_gradient_multipoles);
        }
    }

    // evaluate int K(x, y) gamma dx and int G(x, y) gamma dx, does not have the constant for y yet
    pub fn evaluate_y_at_multipoles_in_adjoint(&self, y: &A1, list_of_nodes: &HashMap<usize, Node>, list_of_triangles: &HashMap<usize, Triangle>, p: usize) -> (Complex64, Complex64) {
        let mut adjoint_green = Complex64::new(0.0, 0.0);
        let mut adjoint_kernal = Complex64::new(0.0, 0.0);

        let x_center = self.get_center_of_all_nodes(list_of_nodes, list_of_triangles);
        let diff = y - x_center;

        // compute multipole at target
        let multipole_for_target = compute_multipole_for_target(&diff, p);  // this contains the 1/r^(n+1) terms

        // Main loop over multipole terms
        for n_iter in 0..=p {
            let n = n_iter as i8;
            for m in -n..=n {
                let (multipole, gradient_multipole) = self.get_adjoint_multipoles(n, m);
                let shifted_m = (m + n) as usize;

                // green
                adjoint_green += multipole_for_target[n_iter][shifted_m] * multipole;

                // kernal
                adjoint_kernal += multipole_for_target[n_iter][shifted_m] * gradient_multipole;
            }
        }

        // (- adjoint_green.re / (4.0 * PI), - adjoint_kernal.re / (4.0 * PI))
        (- adjoint_green / (4.0 * PI), - adjoint_kernal / (4.0 * PI))
    }

    // clear data for the next iteration of gmres
    pub(crate) fn clear_info(&mut self) {
        self.multipoles = None;
        self.local_expansions = None;
        self.nodes_to_evaluate = None;
        self.adjoint_multipoles = None;
        self.adjoint_gradient_multipoles = None;
    }
}

fn update_center(mut center: A1, edge_length: f64, loc: u8) -> A1 {
    match loc {
        0 => {
            center[0] -= edge_length;
            center[1] -= edge_length;
            center[2] -= edge_length;
        }, 1 => {
            center[0] -= edge_length;
            center[1] -= edge_length;
            center[2] += edge_length;
        }, 2 => {
            center[0] -= edge_length;
            center[1] += edge_length;
            center[2] -= edge_length;
        }, 3 => {
            center[0] -= edge_length;
            center[1] += edge_length;
            center[2] += edge_length;
        }, 4 => {
            center[0] += edge_length;
            center[1] -= edge_length;
            center[2] -= edge_length;
        }, 5 => {
            center[0] += edge_length;
            center[1] -= edge_length;
            center[2] += edge_length;
        }, 6 => {
            center[0] += edge_length;
            center[1] += edge_length;
            center[2] -= edge_length;
        }, 7 => {
            center[0] += edge_length;
            center[1] += edge_length;
            center[2] += edge_length;
        }, _ => {
            panic!("something is wrong");
        }
    }
    center
}

fn create_empty_multipole_vector(p: usize) -> Vec<Vec<Complex64>> {
    let mut multipoles = Vec::new();
    for i in 0..=p { // iterate over the different Legendre polynomial degrees
        let mut multipoles_for_n = Vec::new();
        let n = i as i8;
        for _ in -n..=n {
            let val_for_m = Complex64::new(0.0, 0.0);
            multipoles_for_n.push(val_for_m);
        }
        multipoles.push(multipoles_for_n);
    }
    multipoles
}

pub fn create_tree_structure(list_of_nodes: &HashMap<usize, Node>, list_of_triangles: &HashMap<usize, Triangle>) -> Tree {
    // first create tree structure
    let box_size = problem_inputs::constants::INITIAL_BOX_SIZE;

    let mut tree = Tree::new(box_size * 2.0);
    tree.add_root(list_of_nodes, list_of_triangles);

    // now refine the tree
    let mut can_still_refine;
    let number_of_tree_refinements = problem_inputs::constants::NUMBER_OF_TREE_REFINEMENTS;
    for i in 0..number_of_tree_refinements {
        can_still_refine = tree.refine_level(i, list_of_nodes, list_of_triangles);
        if can_still_refine == false {
            break;
        }
    }
    // println!("tree created with {:?} levels", tree.number_of_levels());

    tree
}

// translations

fn moment_to_moment_translation(old_moments: Vec<Vec<Complex64>>, old_center: &A1, new_center: &A1, p: usize) -> Vec<Vec<Complex64>> {
    let mut new_moments = Vec::new();
    let diff = old_center - new_center;   // old - new
    // println!("diff = {:?}", diff);

    // if the centers are identical (like if the parent only has one child) then just return the child's moments
    if diff.l2_dist(&A1::zeros(3)).expect("cannot compute l2 norm") < problem_inputs::constants::CLOSENESS_TOLERANCE {
        return old_moments;
    }

    // computes rho^n Y_n^{-m}(alpha, beta) * r^n 
    let moment_between_old_and_new_center = compute_multipole_for_source(&diff, p);

    for n_iter in 0..=p {
        let n = n_iter as i8;
        let mut moments_for_n = Vec::new();

        for m in -n..=n {
            let mut val_for_m = Complex64::new(0.0, 0.0);
            for n_prime_iter in 0..=n_iter {
                // println!("n_prime_iter = {:?}", n_prime_iter);
                let n_prime = n_prime_iter as i8;
                for m_prime in -n_prime..=n_prime {
                    if (m - m_prime).abs() > (n - n_prime).abs() {
                        continue;
                    }

                    let shifted_old_m = (n - n_prime + m - m_prime) as usize;
                    let old_moment = old_moments[(n - n_prime) as usize][shifted_old_m];
                    // println!("n = {:?}, m = {:?}, n' = {:?}, m' = {:?}\nold moment = {:?}", n, m, n_prime, m_prime, old_moment);
                    
                    // println!("scales = {:?}", calculate_j_factor_m2m(m, m_prime));
                    // println!("{:?}", calculate_a_factor(n_prime, m_prime));
                    // println!("{:?}", calculate_a_factor(n - n_prime, m - m_prime));
                    // println!("{:?}", calculate_a_factor(n, m));
                    let scale = calculate_j_factor_m2m(m, m_prime) * calculate_a_factor(n_prime, m_prime) * calculate_a_factor(n - n_prime, m - m_prime) / calculate_a_factor(n, m);
                    // the -m is already handled when computing moment for source
                    let shifted_m_prime = (m_prime + n_prime) as usize;
                    let val = moment_between_old_and_new_center[n_prime_iter][shifted_m_prime];

                    val_for_m += old_moment * scale * val;
                }
            }
            moments_for_n.push(val_for_m);
        }
        new_moments.push(moments_for_n);
    }
    new_moments
}