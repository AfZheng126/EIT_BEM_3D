use std::{collections::HashMap, fs, sync::Mutex};

use gaussian_elimination::guassian_elimination_real::gaussian_elimination_real;
use linear_system_solver::solve_least_squares;
use ndarray::s;
use ndarray_stats::DeviationExt;
use num_complex::Complex64;
use problem_inputs::problem_inputs::ProblemInputs;
use rayon::iter::{IntoParallelIterator, IntoParallelRefMutIterator, ParallelIterator};
use structures::{A2, I2, interface::Interface, node::Node, triangle::Triangle, utils::{cross_product, get_rotational_matrix}};

use crate::A1;

// create triangles by reading data
pub fn create_interface_from_file(directory: &str, problem_inputs: &ProblemInputs) -> (HashMap<usize, Node>, HashMap<usize, Triangle>, Interface, A2, I2, Vec<Vec<usize>>, Vec<Vec<usize>>) {
    // always have a Hashmap of all nodes and triangles
    // everything else just reference their ids
    let closeness_tol = problem_inputs::constants::CLOSENESS_TOLERANCE;
    
    let node_file_path = directory.to_string() + "/node_location_data.txt";
    let triangle_file_path = directory.to_string() + "/triangle_data.txt";
    let nodes_per_interface_file_path = directory.to_string() + "/nodes_per_interface.txt";
    let triangles_per_interface_file_path = directory.to_string() + "/triangles_per_interface.txt";
    let node_normal_file_path = directory.to_string() + "/node_normals.txt";

    println!("Reading data from files");
    
    // get electrical conductivities
    let electrial_conductivities = problem_inputs.get_electrical_conductivities();
    
    // get interface data (nodes per interface)
    let interface_node_data: String = fs::read_to_string(nodes_per_interface_file_path).expect("number of nodes per interface file is missing");
    let nodes_per_interface:Vec<usize> = interface_node_data.split("\n").map(|v| v.trim().parse().unwrap()).collect();
    let number_of_interfaces = nodes_per_interface.len();

    // get interface data (triangles per interface)
    let interface_triangle_data: String = fs::read_to_string(triangles_per_interface_file_path).expect("number of triangles per interface file is missing");
    let triangles_per_interface:Vec<usize> = interface_triangle_data.split("\n").map(|v| v.trim().parse().unwrap()).collect();

    // read node data:
    let node_locations = fs::read_to_string(node_file_path).expect("node location file is missing");
    let node_data: Vec<Vec<f64>> = node_locations.split("\n").map(|v| {
        let loc:Vec<f64> = v.split_whitespace().map(|u| u.parse().unwrap()).collect();
        loc
    }).collect();
    let node_normals = fs::read_to_string(node_normal_file_path).expect("node normals file is missing");
    let node_normals_data: Vec<Vec<f64>> = node_normals.split("\n").map(|v| {
        let loc:Vec<f64> = v.split_whitespace().map(|u| u.parse().unwrap()).collect();
        loc
    }).collect();
    let number_of_nodes = node_data.len();

    // create nodes
    let mut list_of_nodes = HashMap::new();
    let mut array_of_nodes = A2::zeros((number_of_nodes, 3));
    for node_number in 1..number_of_nodes+1 {
        let current_node = Node::new(node_number, &node_data[node_number - 1], &node_normals_data[node_number - 1]);
        list_of_nodes.insert(node_number, current_node);
        array_of_nodes[[node_number - 1, 0]] = node_data[node_number - 1][0];
        array_of_nodes[[node_number - 1, 1]] = node_data[node_number - 1][1];
        array_of_nodes[[node_number - 1, 2]] = node_data[node_number - 1][2];
    }

    // read triangle data
    let node_of_triangles = fs::read_to_string(triangle_file_path).expect("triangle file is missing");
    let triangle_data: Vec<Vec<usize>> = node_of_triangles.split("\n").map(|v| {
        let loc:Vec<usize> = v.split_whitespace().map(|u| u.parse().unwrap()).collect();
        loc
    }).collect();      
    
    let number_of_triangles = triangle_data.len();
    let list_of_nodes_clone = list_of_nodes.clone();

    // create all triangles
    let mut list_of_triangles = HashMap::new();
    let mut array_of_triangles = I2::zeros((number_of_triangles, 3));
    (1..number_of_triangles + 1).into_iter().for_each(|triangle_id|{
        let triangle_nodes = triangle_data.get(triangle_id - 1).expect("could not find triangle id");
        let area = area(&triangle_nodes, &list_of_nodes_clone);
        let triangle_normal_vector = get_triangle_normal(triangle_nodes, &node_normals_data, &node_data);

        // create instance of triangle
        let current_triangle = Triangle::new(triangle_id, triangle_nodes.to_vec(), triangle_normal_vector, area);
        
        // see which nodes this triangle is close to
        for node_number in 1..number_of_nodes + 1 {
            let v = list_of_nodes.get_mut(&node_number).unwrap();
            v.add_nearby_triangle_unmutable(&current_triangle, closeness_tol, &list_of_nodes_clone);
        }
        list_of_triangles.insert(triangle_id, current_triangle);

        array_of_triangles[[triangle_id - 1, 0]] = triangle_nodes[0];
        array_of_triangles[[triangle_id - 1, 1]] = triangle_nodes[1];
        array_of_triangles[[triangle_id - 1, 2]] = triangle_nodes[2];
        
    });

    // construct parent interface
    let mut parent_interface = Interface::new(0, electrial_conductivities[0]);
    let mut current_triangle_id = 1;
    (1..triangles_per_interface[0] + 1).into_iter().for_each(|_x|{
        let triangle_nodes = list_of_triangles.get(&current_triangle_id).unwrap().get_nodes();
        parent_interface.add_triangle(current_triangle_id, triangle_nodes);
        current_triangle_id += 1;
    });

    // construct other interfaces
    for interface_num in 1..number_of_interfaces {
        let mut current_interface = Interface::new(interface_num, electrial_conductivities[interface_num]);

        // add all triangles to current interface
        (1..triangles_per_interface[interface_num] + 1).into_iter().for_each(|_x|{
            let triangle_nodes = list_of_triangles.get(&current_triangle_id).expect("triangle id missing").get_nodes();
            current_interface.add_triangle(current_triangle_id, triangle_nodes);
            current_triangle_id += 1;
        });
        parent_interface.add_child_interface(0, current_interface);
    }

    println!("Finished reading data from code.");

    (list_of_nodes, list_of_triangles, parent_interface, array_of_nodes, array_of_triangles, Vec::new(), Vec::new())
}

// create triangles by reading data with approximation of shape operator
pub fn create_interface_from_file_no_normals_and_approximate_second_fundamental_form(directory: &str, problem_inputs: &ProblemInputs) 
    -> (HashMap<usize, Node>, HashMap<usize, Triangle>, Interface, A2, I2, Vec<Vec<usize>>) {
    // always have a Hashmap of all nodes and triangles
    // everything else just reference their ids
    let closeness_tol = problem_inputs::constants::CLOSENESS_TOLERANCE;
    
    let node_file_path = directory.to_string() + "/nodes.txt";
    let triangle_file_path = directory.to_string() + "/triangles.txt";
    let nodes_per_interface_file_path = directory.to_string() + "/nodes_per_interface.txt";
    let triangles_per_interface_file_path = directory.to_string() + "/triangles_per_interface.txt";
    let node_electrode_file_path = directory.to_string() + "/nodes_on_electrode.txt";
    let triangle_electrode_file_path = directory.to_string() + "/triangles_on_electrode.txt";

    println!("Reading data from files");
    
    // get electrical conductivities
    let electrial_conductivities = problem_inputs.get_electrical_conductivities();
    
    // get interface data (nodes per interface)
    let interface_node_data: String = fs::read_to_string(nodes_per_interface_file_path).expect("number of nodes per interface file is missing");
    let nodes_per_interface:Vec<usize> = interface_node_data.split("\n").map(|v| v.trim().parse().unwrap()).collect();
    let number_of_interfaces = nodes_per_interface.len();

    // get interface data (triangles per interface)
    let interface_triangle_data: String = fs::read_to_string(triangles_per_interface_file_path).expect("number of triangles per interface file is missing");
    let triangles_per_interface:Vec<usize> = interface_triangle_data.split("\n").map(|v| v.trim().parse().unwrap()).collect();

    // read node data:
    let node_locations = fs::read_to_string(node_file_path).expect("node location file is missing");
    let node_data: Vec<Vec<f64>> = node_locations.split("\n").map(|v| {
        let loc:Vec<f64> = v.split_whitespace().map(|u| u.parse().unwrap()).collect();
        loc
    }).collect();
    let number_of_nodes = node_data.len();
    // which electrode the node is on
    let electrode_nodes = fs::read_to_string(node_electrode_file_path).expect("node electrode file is missing");
    let node_electrode_data: Vec<Vec<usize>> = electrode_nodes.split("\n").map(|v| {
        let loc:Vec<usize> = v.split_whitespace().map(|u| u.parse().unwrap()).collect();
        loc
    }).collect();

    // read triangle data
    let node_of_triangles = fs::read_to_string(triangle_file_path).expect("triangle file is missing");
    let triangle_data: Vec<Vec<usize>> = node_of_triangles.split("\n").map(|v| {
        let loc:Vec<usize> = v.split_whitespace().map(|u| u.parse().unwrap()).collect();
        loc
    }).collect();
    // which electrode the triangle is on
    let electrode_triangles = fs::read_to_string(triangle_electrode_file_path).expect("node electrode file is missing");
    let triangle_electrode_data: Vec<Vec<usize>> = electrode_triangles.split("\n").map(|v| {
        let loc:Vec<usize> = v.split_whitespace().map(|u| u.parse().unwrap()).collect();
        loc
    }).collect();
    
    // -------------------------- All data now read so now begin organizing it into the structures --------------------------------------

    let mut node_ids_per_interface = Vec::new();
    for i in 0..number_of_interfaces {
        let v:Vec<usize>;
        if i == 0 {
            v = (1..=nodes_per_interface[i]).collect();
        } else {
            v = (nodes_per_interface[i-1]+1..=nodes_per_interface[i-1] + nodes_per_interface[i]).collect();
        }
        node_ids_per_interface.push(v);
    }

    // create hashmaps for each nodes/electrodes are on each electrode
    let mut nodes_on_each_electrode: HashMap<usize, u8> = HashMap::new();
    // println!("node electrode data: {:?}, {:?}", node_electrode_data, node_electrode_data.len());
    for pair in node_electrode_data {
        if pair.len() == 0 {
            break;
        }
        let node_id = pair[0];
        let electrode_id = pair[1] as u8;
        nodes_on_each_electrode.insert(node_id, electrode_id);
    }
    let mut triangles_on_each_electrode: HashMap<usize, u8> = HashMap::new();
    for pair in triangle_electrode_data {
        if pair.len() == 0 {
            break;
        }
        let triangle_id = pair[0];
        let electrode_id = pair[1] as u8;
        triangles_on_each_electrode.insert(triangle_id, electrode_id);
    }

    // create array of nodes
    let array_of_nodes_m = Mutex::new(A2::zeros((number_of_nodes, 3)));
    (0..number_of_nodes).into_par_iter().for_each(|node_number| {
        let mut array_of_nodes_temp = array_of_nodes_m.lock().expect("array of nodes being used somewhere else");
        array_of_nodes_temp[[node_number, 0]] = node_data[node_number][0];
        array_of_nodes_temp[[node_number, 1]] = node_data[node_number][1];
        array_of_nodes_temp[[node_number, 2]] = node_data[node_number][2];
        drop(array_of_nodes_temp);
    });
    let array_of_nodes = array_of_nodes_m.into_inner().unwrap();
    
    // create array and list of triangles
    let number_of_triangles = triangle_data.len();
    let triangles_each_node_is_on: HashMap<usize, Vec<usize>> = HashMap::new();
    let triangles_each_node_is_on_m = Mutex::new(triangles_each_node_is_on);
    let list_of_triangles_m = Mutex::new(HashMap::new());
    let array_of_triangles_m = Mutex::new(I2::zeros((number_of_triangles, 3)));

    (1..number_of_triangles + 1).into_par_iter().for_each(|triangle_id|{
        let triangle_nodes = triangle_data.get(triangle_id - 1).expect("could not find triangle id");
        // get the coordinates of the nodes
        let node_a = array_of_nodes.slice(s![triangle_nodes[0] - 1,..]).to_owned();
        let node_b = array_of_nodes.slice(s![triangle_nodes[1] - 1,..]).to_owned();
        let node_c = array_of_nodes.slice(s![triangle_nodes[2] - 1,..]).to_owned();
        let (area, triangle_normal_vector) = area_and_normal_with_arrays(&node_a, &node_b, &node_c);

        // create instance of triangle
        let mut current_triangle = Triangle::new(triangle_id, triangle_nodes.to_vec(), triangle_normal_vector, area);
        let mut triangles_each_node_is_on_temp = triangles_each_node_is_on_m.lock().expect("triangles each node is on is being used somewhere else");
        for node_id in triangle_nodes {
            if triangles_each_node_is_on_temp.contains_key(node_id) {
                let mut temp: Vec<usize> = triangles_each_node_is_on_temp[node_id].clone();
                if temp.contains(&triangle_id) == false {
                    temp.push(triangle_id);
                    triangles_each_node_is_on_temp.insert(*node_id, temp);
                }
            } else {
                triangles_each_node_is_on_temp.insert(*node_id, vec![triangle_id]);
            }
        }
        drop(triangles_each_node_is_on_temp);

        // set the triangle as off or on an electrode
        if triangles_on_each_electrode.contains_key(&triangle_id) {
            current_triangle.set_if_on_electrode(*triangles_on_each_electrode.get(&triangle_id).unwrap());
        }

        // update structures
        let mut array_of_triangles_temp = array_of_triangles_m.lock().expect("array of triangles is being used somewhere else");
        array_of_triangles_temp[[triangle_id - 1, 0]] = triangle_nodes[0];
        array_of_triangles_temp[[triangle_id - 1, 1]] = triangle_nodes[1];
        array_of_triangles_temp[[triangle_id - 1, 2]] = triangle_nodes[2];
        drop(array_of_triangles_temp);

        let mut list_of_triangles_temp = list_of_triangles_m.lock().expect("list of triangles is being used somewhere else");
        list_of_triangles_temp.insert(triangle_id, current_triangle);
        drop(list_of_triangles_temp);
    });
    let triangles_each_node_is_on = triangles_each_node_is_on_m.into_inner().unwrap();
    let array_of_triangles = array_of_triangles_m.into_inner().unwrap();
    let list_of_triangles = list_of_triangles_m.into_inner().unwrap();

    // create list of nodes just to record coordinate locations
    let list_of_nodes_m = Mutex::new(HashMap::new());
    (1..number_of_nodes+1).into_par_iter().for_each(|node_id| {
        let coordinate = A1::from_vec(node_data[node_id - 1].clone());
        let mut current_node = Node::new_from_array(node_id, &coordinate, &A1::zeros(3), None);
        // set the node as off or on an electrode
        if nodes_on_each_electrode.contains_key(&node_id) {
            current_node.set_on_electrode(*nodes_on_each_electrode.get(&node_id).unwrap());
        }

        let mut list_of_nodes_temp = list_of_nodes_m.lock().expect("list of nodes is being used elsewhere");
        list_of_nodes_temp.insert(node_id, current_node);
        drop(list_of_nodes_temp);
    });
    let mut list_of_nodes = list_of_nodes_m.into_inner().unwrap();

    // iterate through the nodes again to find which triangles it is close to and to approximate normals
    // let shape_tester = A2::zeros((1, 1));
    let list_of_nodes_clone = list_of_nodes.clone();
    list_of_nodes.par_iter_mut().for_each(|(node_id, current_node)| {
        // see which triangles this node  is close to
        for triangle_id in 1..number_of_triangles + 1 {
            let triangle = list_of_triangles.get(&triangle_id).unwrap();
            current_node.add_nearby_triangle_unmutable(&triangle, closeness_tol, &list_of_nodes_clone);
        }

        // approximate the normal vector
        let mut approximate_node_normal = A1::zeros(3);
        let triangles_to_check = triangles_each_node_is_on.get(&node_id).unwrap();
        for triangle_id in triangles_to_check {
            let triangle_temp =  list_of_triangles.get(triangle_id).expect("unable to find triangle");
            let triangle_normal = triangle_temp.get_normal_vector();
            // find the angle of the triangle at the vertex
            let incident_angle = triangle_temp.get_incident_angle(current_node, &list_of_nodes_clone);
            approximate_node_normal = approximate_node_normal + incident_angle * triangle_normal;
        }

        let norm = approximate_node_normal.l2_dist(&A1::zeros(3)).expect("unable to compute l2 norm");
        approximate_node_normal = approximate_node_normal / norm;

        current_node.set_normal_vector(approximate_node_normal);
    });

    let list_of_nodes_clone = list_of_nodes.clone();
    list_of_nodes.par_iter_mut().for_each(|(node_id, current_node)| {
        // see which triangles this node  is close to
        for triangle_id in 1..number_of_triangles + 1 {
            let triangle = list_of_triangles.get(&triangle_id).unwrap();
            current_node.add_nearby_triangle_unmutable(&triangle, closeness_tol, &list_of_nodes_clone);
        }

        // now approximate second fundamental form
        let mut neighboring_nodes = Vec::new();
        let nearby_triangles = current_node.get_near_by_triangles();
        for test_triangle_id in &nearby_triangles {
            let test_triangle = list_of_triangles.get(test_triangle_id).expect("unable to find triangle");
            let temp_nodes = test_triangle.get_nodes();
            for temp_node_id in temp_nodes {
                if (temp_node_id != *node_id) && (neighboring_nodes.contains(&temp_node_id) == false) {
                    neighboring_nodes.push(temp_node_id);
                }
            }
        }

        let x = current_node.get_coordinate();
        let nx = current_node.get_normal_vector();

        // find the rotation matrix that makes n(x) equal to [0, 0, 1]
        let rotation_matrix = get_rotational_matrix(&nx);
        
        // construct overdetermined linear system
        let num_equations = neighboring_nodes.len();
        let mut matrix = A2::zeros((num_equations, 5));
        let mut b = A1::zeros(num_equations);
        for i in 0..num_equations {
            let neighbor_node = list_of_nodes_clone.get(&neighboring_nodes[i]).expect("unable to find node");
            let mut other_x = neighbor_node.get_coordinate();
            // translate the node
            other_x = other_x - &x;
            // rotate the node
            other_x = rotation_matrix.dot(&other_x);
            matrix[[i, 0]] = other_x[0] * other_x[0]; // x^2
            matrix[[i, 1]] = other_x[1] * other_x[1]; // y^2
            matrix[[i, 2]] = other_x[0] * other_x[1]; // xy
            matrix[[i, 3]] = other_x[0]; // x
            matrix[[i, 4]] = other_x[1]; // y
            b[i] = other_x[2];  // z
        }
        
        let s;
        if num_equations > 5 {  // over determined system so use least squares
            s = solve_least_squares(matrix, b);
        } else if num_equations == 5 {  // square system so use gaussian elimination
            s = gaussian_elimination_real(matrix, b);
        } else {
            // expand neighboring nodes to also consider the nodes that neighbor the neighboring nodes
            let mut bigger_neighboring_nodes = neighboring_nodes.clone();
            for neighbor_id in neighboring_nodes {
                let neighbor = list_of_nodes_clone.get(&neighbor_id).expect("cannot find neighboring node");
                let nearby_nodes = neighbor.get_neighbors();
                for neighbor_neighbor_id in nearby_nodes {
                    if bigger_neighboring_nodes.contains(&neighbor_neighbor_id) == false {
                        bigger_neighboring_nodes.push(neighbor_neighbor_id);
                    }
                }
            }

            let num_equations = bigger_neighboring_nodes.len();
            let mut matrix = A2::zeros((num_equations, 5));
            let mut b = A1::zeros(num_equations);
            for i in 0..num_equations {
                let neighbor_node = list_of_nodes_clone.get(&bigger_neighboring_nodes[i]).expect("unable to find node");
                let mut other_x = neighbor_node.get_coordinate();
                // translate the node
                other_x = other_x - &x;
                // rotate the node
                other_x = rotation_matrix.dot(&other_x);
                matrix[[i, 0]] = other_x[0] * other_x[0]; // x^2
                matrix[[i, 1]] = other_x[1] * other_x[1]; // y^2
                matrix[[i, 2]] = other_x[0] * other_x[1]; // xy
                matrix[[i, 3]] = other_x[0]; // x
                matrix[[i, 4]] = other_x[1]; // y
                b[i] = other_x[2];  // z
            }

            if num_equations > 5 {  // over determined system so use least squares
                s = solve_least_squares(matrix, b);
            } else if num_equations == 5 {  // square system so use gaussian elimination
                s = gaussian_elimination_real(matrix, b);
            } else {
                println!("node id: {:?}", node_id);
                println!("nearby triangles: {:?}", nearby_triangles);
                println!("neighbors: {:?}", bigger_neighboring_nodes);
                panic!("something is wrong");
            }
        }

        // shape_tester.slice_mut(s![node_id - 1, ..]).assign(&s);
        let second_fundamental_form = A2::from_shape_vec((2, 2), vec![2.0 * s[0], s[2], s[2], 2.0 * s[1]]).expect("wrong dimensions when creating second fundamental form");
        current_node.set_second_fundamental_form(second_fundamental_form);
    });
    
    // construct parent interface
    let mut parent_interface = Interface::new(0, electrial_conductivities[0]);
    let mut current_triangle_id = 1;
    (1..triangles_per_interface[0] + 1).into_iter().for_each(|_x|{
        let triangle_nodes = list_of_triangles.get(&current_triangle_id).unwrap().get_nodes();
        parent_interface.add_triangle(current_triangle_id, triangle_nodes);
        current_triangle_id += 1;
    });

    // construct other interfaces
    for interface_num in 1..number_of_interfaces {
        let mut current_interface = Interface::new(interface_num, electrial_conductivities[interface_num]);

        // add all triangles to current interface
        (1..triangles_per_interface[interface_num] + 1).into_iter().for_each(|_x|{
            let triangle_nodes = list_of_triangles.get(&current_triangle_id).expect("triangle id missing").get_nodes();
            current_interface.add_triangle(current_triangle_id, triangle_nodes);
            current_triangle_id += 1;
        });
        parent_interface.add_child_interface(0, current_interface);
    }

    println!("Finished reading data from code.");

    (list_of_nodes, list_of_triangles, parent_interface, array_of_nodes, array_of_triangles, node_ids_per_interface)
}

pub fn create_an_interface_from_file_and_approximate_second_fundamental_form(directory: &str, electric_conductivity: Complex64, interface_id: usize) -> (HashMap<usize, Node>, HashMap<usize, Triangle>, A2, I2, Interface) {
    let node_file_path = directory.to_string() + "/nodes.txt";
    let triangle_file_path = directory.to_string() + "/triangles.txt";
    
    // read node data:
    let node_locations = fs::read_to_string(node_file_path).expect("node location file is missing");
    let node_data: Vec<Vec<f64>> = node_locations.split("\n").map(|v| {
        let loc:Vec<f64> = v.split_whitespace().map(|u| u.parse().unwrap()).collect();
        loc
    }).collect();
    let number_of_nodes = node_data.len();

    // read triangle data
    let node_of_triangles = fs::read_to_string(triangle_file_path).expect("triangle file is missing");
    let triangle_data: Vec<Vec<usize>> = node_of_triangles.split("\n").map(|v| {
        let loc:Vec<usize> = v.split_whitespace().map(|u| u.parse().unwrap()).collect();
        loc
    }).collect();
    let number_of_triangles = triangle_data.len();

    // create array of nodes
    let array_of_nodes_m = Mutex::new(A2::zeros((number_of_nodes, 3)));
    (0..number_of_nodes).into_par_iter().for_each(|node_number| {
        let mut array_of_nodes_temp = array_of_nodes_m.lock().expect("array of nodes being used somewhere else");
        array_of_nodes_temp[[node_number, 0]] = node_data[node_number][0];
        array_of_nodes_temp[[node_number, 1]] = node_data[node_number][1];
        array_of_nodes_temp[[node_number, 2]] = node_data[node_number][2];
        drop(array_of_nodes_temp);
    });
    let array_of_nodes = array_of_nodes_m.into_inner().unwrap();

    let array_of_triangles_m = Mutex::new(I2::zeros((number_of_triangles, 3)));

    (1..number_of_triangles + 1).into_par_iter().for_each(|triangle_id|{
        let triangle_nodes = triangle_data.get(triangle_id - 1).expect("could not find triangle id");

        // update structures
        let mut array_of_triangles_temp = array_of_triangles_m.lock().expect("array of triangles is being used somewhere else");
        array_of_triangles_temp[[triangle_id - 1, 0]] = triangle_nodes[0];
        array_of_triangles_temp[[triangle_id - 1, 1]] = triangle_nodes[1];
        array_of_triangles_temp[[triangle_id - 1, 2]] = triangle_nodes[2];
        drop(array_of_triangles_temp);
    });
    let array_of_triangles = array_of_triangles_m.into_inner().unwrap();

    let (list_of_nodes, list_of_triangles, interface) = create_an_interface_from_array_of_nodes_no_normals_and_approximate_second_fundamental_form(&array_of_nodes, &array_of_triangles, electric_conductivity, interface_id);

    (list_of_nodes, list_of_triangles, array_of_nodes, array_of_triangles, interface)
}

// code to create a single interface using only array of nodes/triangles data (only for interfaces without electrodes)
pub fn create_an_interface_from_array_of_nodes_no_normals_and_approximate_second_fundamental_form(array_of_nodes: &A2, array_of_triangles: &I2, electric_conductivity: Complex64, interface_id: usize) -> (HashMap<usize, Node>, HashMap<usize, Triangle>, Interface) {
    // always have a Hashmap of all nodes and triangles
    // everything else just reference their ids
    let closeness_tol = problem_inputs::constants::CLOSENESS_TOLERANCE;
    
    let number_of_nodes = array_of_nodes.shape()[0];
    let number_of_triangles = array_of_triangles.shape()[0];

    // create array and list of triangles
    let triangles_each_node_is_on: HashMap<usize, Vec<usize>> = HashMap::new();
    let triangles_each_node_is_on_m = Mutex::new(triangles_each_node_is_on);
    let list_of_triangles_m = Mutex::new(HashMap::new());

    (1..number_of_triangles + 1).into_par_iter().for_each(|triangle_id|{
        let triangle_nodes = array_of_triangles.slice(s![triangle_id - 1, ..]);
        // get the coordinates of the nodes
        let node_a = array_of_nodes.slice(s![triangle_nodes[0] - 1,..]).to_owned();
        let node_b = array_of_nodes.slice(s![triangle_nodes[1] - 1,..]).to_owned();
        let node_c = array_of_nodes.slice(s![triangle_nodes[2] - 1,..]).to_owned();
        let (area, triangle_normal_vector) = area_and_normal_with_arrays(&node_a, &node_b, &node_c);

        // create instance of triangle
        let current_triangle = Triangle::new(triangle_id, triangle_nodes.to_vec(), triangle_normal_vector, area);
        let mut triangles_each_node_is_on_temp = triangles_each_node_is_on_m.lock().expect("triangles each node is on is being used somewhere else");
        for node_id in triangle_nodes {
            if triangles_each_node_is_on_temp.contains_key(node_id) {
                let mut temp: Vec<usize> = triangles_each_node_is_on_temp[node_id].clone();
                if temp.contains(&triangle_id) == false {
                    temp.push(triangle_id);
                    triangles_each_node_is_on_temp.insert(*node_id, temp);
                }
            } else {
                triangles_each_node_is_on_temp.insert(*node_id, vec![triangle_id]);
            }
        }
        drop(triangles_each_node_is_on_temp);


        // update structures
        let mut list_of_triangles_temp = list_of_triangles_m.lock().expect("list of triangles is being used somewhere else");
        list_of_triangles_temp.insert(triangle_id, current_triangle);
        drop(list_of_triangles_temp);
    });

    let triangles_each_node_is_on = triangles_each_node_is_on_m.into_inner().unwrap();
    let list_of_triangles = list_of_triangles_m.into_inner().unwrap();

    // create list of nodes just to record coordinate locations
    let list_of_nodes_m = Mutex::new(HashMap::new());
    (1..number_of_nodes+1).into_par_iter().for_each(|node_id| {
        let coordinate =array_of_nodes.slice(s![node_id - 1, ..]).to_owned();
        let current_node = Node::new_from_array(node_id, &coordinate, &A1::zeros(3), None);

        // update list of nodes
        let mut list_of_nodes_temp = list_of_nodes_m.lock().expect("list of nodes is being used elsewhere");
        list_of_nodes_temp.insert(node_id, current_node);
        drop(list_of_nodes_temp);
    });
    let mut list_of_nodes = list_of_nodes_m.into_inner().unwrap();

    // iterate through the nodes again to find which triangles it is close to and to approximate normals
    let list_of_nodes_clone = list_of_nodes.clone();
    list_of_nodes.par_iter_mut().for_each(|(node_id, current_node)| {
        // see which triangles this node  is close to
        for triangle_id in 1..number_of_triangles + 1 {
            let triangle = list_of_triangles.get(&triangle_id).unwrap();
            current_node.add_nearby_triangle_unmutable(&triangle, closeness_tol, &list_of_nodes_clone);
        }

        // approximate the normal vector
        let mut approximate_node_normal = A1::zeros(3);
        let triangles_to_check = triangles_each_node_is_on.get(&node_id).expect("this is somehow not on any triangle");
        for triangle_id in triangles_to_check {
            let triangle_temp =  list_of_triangles.get(triangle_id).expect("unable to find triangle");
            let triangle_normal = triangle_temp.get_normal_vector();
            // find the angle of the triangle at the vertex
            let incident_angle = triangle_temp.get_incident_angle(current_node, &list_of_nodes_clone);
            approximate_node_normal = approximate_node_normal + incident_angle * triangle_normal;
        }

        let norm = approximate_node_normal.l2_dist(&A1::zeros(3)).expect("unable to compute l2 norm");
        approximate_node_normal = approximate_node_normal / norm;

        current_node.set_normal_vector(approximate_node_normal);

    });

    // now approximate second fundamental form
    let list_of_nodes_clone = list_of_nodes.clone();
    list_of_nodes.par_iter_mut().for_each(|(node_id, current_node)| {
        let nearby_triangles = current_node.get_near_by_triangles();
        
        // the 1-ring
        let mut neighbouring_nodes = current_node.get_neighbors();
        // let neighbouring_nodes = expand_nearby_triangles(*node_id, &neighbouring_nodes, &list_of_nodes_clone);
        
        let x  = current_node.get_coordinate();
        let nx = current_node.get_normal_vector();
        let rotation_matrix = get_rotational_matrix(&nx);
        
        // try the 1-ring first
        let mut attempt = fit_second_fundamental_form(*node_id, &x, &rotation_matrix, &neighbouring_nodes, &list_of_nodes_clone);

        // see how crowded the 1-ring is 
        let _mean_dist = mean_neighbor_distance(&x, &rotation_matrix, &neighbouring_nodes, &list_of_nodes_clone);

        let needs_expansion = match &attempt {
            None => true,
            Some((second_fundamental_form, _min_dist)) => { second_fundamental_form.iter().map(|x| x.abs()).fold(0.0_f64, f64::max) > 500.0}
            // (*min_dist < 0.1 * mean_dist) &&
        };
        if needs_expansion {
            neighbouring_nodes = expand_nearby_neighbours(*node_id, &neighbouring_nodes, &list_of_nodes_clone);

            if let Some((_second_fundamental_form, min_dist)) = fit_second_fundamental_form(*node_id,
                &x, &rotation_matrix, &neighbouring_nodes, &list_of_nodes_clone) {
                attempt = Some((_second_fundamental_form, min_dist));
            }
        }

        let needs_expansion = match &attempt {
            None => true,
            Some((second_fundamental_form, _min_dist)) => {second_fundamental_form.iter().map(|x| x.abs()).fold(0.0_f64, f64::max) > 500.0},
        };
        if needs_expansion {
            neighbouring_nodes = expand_nearby_neighbours(*node_id, &neighbouring_nodes, &list_of_nodes_clone);

            if let Some((_second_fundamental_form, min_dist)) = fit_second_fundamental_form(*node_id,
                &x, &rotation_matrix, &neighbouring_nodes, &list_of_nodes_clone) {
                attempt = Some((_second_fundamental_form, min_dist));
            }
        }

        let needs_expansion = match &attempt {
            None => true,
            Some((second_fundamental_form, _min_dist)) => {second_fundamental_form.iter().map(|x| x.abs()).fold(0.0_f64, f64::max) > 500.0},
        };
        if needs_expansion {
            neighbouring_nodes = expand_nearby_triangles(*node_id, &neighbouring_nodes, &list_of_nodes_clone, &list_of_triangles);

            if let Some((second_fundamental_form, min_dist)) = fit_second_fundamental_form(*node_id,
                &x, &rotation_matrix, &neighbouring_nodes, &list_of_nodes_clone) {
                attempt = Some((second_fundamental_form, min_dist));
            }
        }
        let fit = match attempt {
            Some(r) => r,
            None => {
                println!("node id: {:?}", node_id);
                println!("nearby triangles: {:?}", nearby_triangles);
                println!("neighbors: {:?}", neighbouring_nodes);
                panic!("unable to fit second fundamental form even after expansion");
            }
        };

        let second_fundamental_form = fit.0;

        let max_value = second_fundamental_form.iter().map(|x| x.abs()).fold(0.0_f64, f64::max);
        if max_value > 10000.0 {
            println!("WARNING: second fundamental form max |value| = {:e}, node = {:?}", max_value, node_id);
            println!("second fundamental form = {:?}", second_fundamental_form);
        }
        
        current_node.set_second_fundamental_form(second_fundamental_form);
    });
    // construct interface
    let mut interface = Interface::new(interface_id, electric_conductivity);
    let mut current_triangle_id = 1;
    (1..number_of_triangles + 1).into_iter().for_each(|_x|{
        let triangle_nodes = list_of_triangles.get(&current_triangle_id).unwrap().get_nodes();
        interface.add_triangle(current_triangle_id, triangle_nodes);
        current_triangle_id += 1;
    });

    (list_of_nodes, list_of_triangles, interface)
}

fn expand_nearby_neighbours(node_id: usize, neighbouring_nodes: &Vec<usize>, list_of_nodes: &HashMap<usize, Node>) -> Vec<usize> {
    let original_neighbours = list_of_nodes.get(&node_id).expect("cannot find node").get_neighbors();
    let mut bigger_neighboring_nodes = Vec::new();
    for neighbour_id in neighbouring_nodes {
        let neighbour = list_of_nodes.get(&neighbour_id).expect("cannot find neighboring node");
        for neighbour_neighbour_id in neighbour.get_neighbors() {
            if neighbour_neighbour_id != node_id && !bigger_neighboring_nodes.contains(&neighbour_neighbour_id) && !original_neighbours.contains(&neighbour_neighbour_id){
                bigger_neighboring_nodes.push(neighbour_neighbour_id);
            }
        }
    }
    bigger_neighboring_nodes
}

fn expand_nearby_triangles(node_id: usize, neighbouring_nodes: &Vec<usize>, list_of_nodes: &HashMap<usize, Node>, list_of_triangles: &HashMap<usize, Triangle>) -> Vec<usize> {
    let mut bigger_neighboring_nodes = neighbouring_nodes.to_vec();
    for neighbour_id in neighbouring_nodes {
        let neighbour = list_of_nodes.get(&neighbour_id).expect("cannot find neighboring node");
        for triangle_id in neighbour.get_near_by_triangles() {
            let triangle = list_of_triangles.get(&triangle_id).expect("unable to find triangle");
            for nid in triangle.get_nodes() {
                if nid != node_id && !bigger_neighboring_nodes.contains(&nid) {
                    bigger_neighboring_nodes.push(nid);
                }
            }  
        }
    }
    bigger_neighboring_nodes
}

/// Mean distance from the current node to its neighbors, measured in the
/// rotated frame. Used to decide if the 1-ring is pathologically crowded.
fn mean_neighbor_distance(x: &A1, rotation_matrix: &A2, neighbors: &Vec<usize>, list_of_nodes: &HashMap<usize, Node>) -> f64 {
    if neighbors.is_empty() {
        return f64::INFINITY;
    }
    let mut sum = 0.0;
    for nid in neighbors {
        let p = list_of_nodes.get(nid).expect("unable to find node").get_coordinate() - x;
        let p = rotation_matrix.dot(&p);
        sum += (p[0] * p[0] + p[1] * p[1] + p[2] * p[2]).sqrt();
    }
    sum / neighbors.len() as f64
}

/// Fit z = a*x^2 + b*y^2 + c*x*y + d*x + e*y to the neighbors of the node,
/// after translating by `x` and rotating so the normal is +z.
///
/// Returns `None` if fewer than 5 neighbors are available (underdetermined).
///
/// The fit is non-dimensionalized by the closest-neighbor distance `h`, which
/// avoids the catastrophic blow-up of the coefficients when the local mesh is
/// very dense. The result is returned in physical units.
fn fit_second_fundamental_form(_node_id: usize, x: &A1, rotation_matrix: &A2, neighbors: &Vec<usize>, list_of_nodes: &HashMap<usize, Node>) -> Option<(A2, f64)> {
    let num_equations = neighbors.len();
    if num_equations < 5 {
        return None;
    }

    // First pass: collect rotated coordinates and find the closest neighbor.
    let mut local_pts = Vec::new();
    let mut min_dist_sq = f64::INFINITY;
    for nid in neighbors {
        let neighbor_node = list_of_nodes.get(nid).expect("unable to find node");
        let mut other_x = neighbor_node.get_coordinate() - x; // translate
        other_x = rotation_matrix.dot(&other_x);               // rotate
        let d2 = other_x[0] * other_x[0]
               + other_x[1] * other_x[1]
               + other_x[2] * other_x[2];
        if d2 < min_dist_sq {
            min_dist_sq = d2;
        }
        local_pts.push(other_x);
    }
    let min_dist = min_dist_sq.sqrt().max(f64::MIN_POSITIVE);
    // Characteristic length for non-dimensionalization.
    let h = min_dist;

    // Build the non-dimensional system: u = x/h, v = y/h, w = z/h.
    // w = a*u^2 + b*v^2 + c*u*v + d*u + e*v.
    let mut matrix = A2::zeros((num_equations, 5));
    let mut b      = A1::zeros(num_equations);
    for (i, p) in local_pts.iter().enumerate() {
        let u = p[0] / h;
        let v = p[1] / h;
        let w = p[2] / h;
        matrix[[i, 0]] = u * u; // x^2
        matrix[[i, 1]] = v * v; // y^2
        matrix[[i, 2]] = u * v; // xy
        matrix[[i, 3]] = u;     // x
        matrix[[i, 4]] = v;     // y
        b[i] = w;               // z
    }

    // if node_id == 3453 {
    //     println!("{:?}, matrix = {:?}\n b = {:?}\n, h = {:?}", node_id, matrix, b, h);
    // }

    let s_scaled = if num_equations > 5 {
        // overdetermined system: least squares
        solve_least_squares(matrix, b)
    } else {
        // square system: gaussian elimination
        gaussian_elimination_real(matrix, b)
    };

    // Un-scale back to physical units. Curvature coefficients scale as 1/h;
    // the linear (gradient) terms do not.
    let mut s = A1::zeros(5);
    s[0] = s_scaled[0] / h;
    s[1] = s_scaled[1] / h;
    s[2] = s_scaled[2] / h;
    s[3] = s_scaled[3]; 
    s[4] = s_scaled[4]; 

    // if node_id == 183 || node_id == 7441 {
    //     println!("{:?}, {:?}, h = {:?}, s = {:?}", node_id, neighbors, h, s);
    // }

    let second_fundamental_form = A2::from_shape_vec((2, 2), vec![2.0 * s[0], s[2], s[2], 2.0 * s[1]]).expect("wrong dimensions when creating second fundamental form");

    Some((second_fundamental_form, min_dist))
}

// functions used when reading mesh from file ------------------------------------------------
fn area(nodes: &Vec<usize>, list_of_nodes: &HashMap<usize, Node>) -> f64 {
    let v0 = list_of_nodes.get(&nodes[0]).unwrap();
    let v1 = list_of_nodes.get(&nodes[1]).unwrap();
    let v2 = list_of_nodes.get(&nodes[2]).unwrap();

    let a = v1.get_coordinate() - v0.get_coordinate();
    let b = v2.get_coordinate() - v0.get_coordinate();
    let c = cross_product(&a, &b);
    let val = c.l2_dist(&A1::zeros(3)).unwrap();
    val/2.
}

// We assume that the order of the nodes are so that the normal is outward pointing.
// Without information of the node normals, we have no way of checking if this is true. 
fn area_and_normal_with_arrays(a: &A1, b: &A1, c: &A1) -> (f64, A1) {
    let ab = b - a;
    let ac = c - a;
    let normal = cross_product(&ab, &ac);   // not sure whether to use (ac, ab) or (ab, ac)
    let normal_norm = normal.l2_dist(&A1::zeros(3)).unwrap();
    let area = normal_norm / 2.;
    let normal_vector = normal / normal_norm;
    (area, normal_vector)
}

fn get_triangle_normal(triangle_nodes: &Vec<usize>, node_normals_data: &Vec<Vec<f64>>, node_data: &Vec<Vec<f64>>) -> A1 {
    // find triangle normal (use average of node normals to determine direction)
    let normal1 = A1::from_vec(node_normals_data[triangle_nodes[0] - 1].to_vec());
    let normal2 = A1::from_vec(node_normals_data[triangle_nodes[1] - 1].to_vec());
    let normal3 = A1::from_vec(node_normals_data[triangle_nodes[2] - 1].to_vec());
    let average_normal = (normal1 + normal2 + normal3) / 3.;
    
    let node1 = A1::from_vec(node_data[triangle_nodes[0] - 1].to_vec());
    let node2 = A1::from_vec(node_data[triangle_nodes[1] - 1].to_vec());
    let node3 = A1::from_vec(node_data[triangle_nodes[2] - 1].to_vec());

    let d1 = node2 - &node1;
    let d2 = node3 - &node1;

    let cross = cross_product(&d1, &d2);
    let norm = cross.l2_dist(&A1::zeros(3)).expect("could not compute l2 normal for triangle normal");
    
    let direction = cross.dot(&average_normal);
    if direction < 0.0 {
        return -1.0/norm * cross;
    } else {
        return 1.0/norm * cross;
    }
}

pub fn read_evaluation_nodes(folder_name: String, grad: usize, starting_node_id: usize) -> Vec<Node> {
    let mut evaluation_nodes = Vec::new();

    let evaluation_nodes_file_path = folder_name + "/evaluation_nodes.txt";
    
    let node_locations = std::fs::read_to_string(evaluation_nodes_file_path).expect("node location file is missing");
    let node_data: Vec<Vec<f64>> = node_locations.split("\n").map(|v| {
        let loc:Vec<f64> = v.split_whitespace().map(|u| u.parse().unwrap()).collect();
        loc
    }).collect();
    let number_of_nodes = node_data.len();

    // create list of nodes just to record coordinate locations
    (1..number_of_nodes+1).into_iter().for_each(|node_id| {
        let coordinate = A1::from_vec(node_data[node_id - 1].clone());
        let normal_vector;
        if grad == 1 {
            normal_vector = A1::from_vec(vec![1.0, 0.0, 0.0]);
        } else if grad == 2 {
            normal_vector = A1::from_vec(vec![0.0, 1.0, 0.0]);
        } else if grad == 3 {
            normal_vector = A1::from_vec(vec![0.0, 0.0, 1.0]);
        } else {
            normal_vector = A1::from_vec(vec![0.0, 0.0, 0.0]);            
        }

        let current_node = Node::new_from_array(starting_node_id + node_id, &coordinate, &normal_vector, None);

        evaluation_nodes.push(current_node);
    });

    evaluation_nodes 
}

pub fn create_boundary_from_file(directory: &str, interface_id: usize, interface_ceter: &A1, interface_params: &A1, interface_type: usize, electric_conductivity: Complex64) 
    -> (HashMap<usize, Node>, HashMap<usize, Triangle>, Interface, A2, I2) {
    
    let node_file_path = directory.to_string() + "/nodes.txt";
    let triangle_file_path = directory.to_string() + "/triangles.txt";
    let node_electrode_file_path = directory.to_string() + "/nodes_on_electrode.txt";
    let triangle_electrode_file_path = directory.to_string() + "/triangles_on_electrode.txt";

    println!("Reading data from files");

    // read node data:
    let node_locations = fs::read_to_string(node_file_path).expect("node location file is missing");
    let node_data: Vec<Vec<f64>> = node_locations.split("\n").map(|v| {
        let loc:Vec<f64> = v.split_whitespace().map(|u| u.parse().unwrap()).collect();
        loc
    }).collect();
    let number_of_nodes = node_data.len();
    // which electrode the node is on
    let electrode_nodes = fs::read_to_string(node_electrode_file_path).expect("node electrode file is missing");
    let node_electrode_data: Vec<Vec<usize>> = electrode_nodes.split("\n").map(|v| {
        let loc:Vec<usize> = v.split_whitespace().map(|u| u.parse().unwrap()).collect();
        loc
    }).collect();

    // read triangle data
    let node_of_triangles = fs::read_to_string(triangle_file_path).expect("triangle file is missing");
    let triangle_data: Vec<Vec<usize>> = node_of_triangles.split("\n").map(|v| {
        let loc:Vec<usize> = v.split_whitespace().map(|u| u.parse().unwrap()).collect();
        loc
    }).collect();
    // which electrode the triangle is on
    let electrode_triangles = fs::read_to_string(triangle_electrode_file_path).expect("node electrode file is missing");
    let triangle_electrode_data: Vec<Vec<usize>> = electrode_triangles.split("\n").map(|v| {
        let loc:Vec<usize> = v.split_whitespace().map(|u| u.parse().unwrap()).collect();
        loc
    }).collect();

    // -------------------------- All data now read so now begin organizing it into the structures --------------------------------------

    // create hashmaps for each nodes/electrodes are on each electrode
    let mut nodes_on_each_electrode: HashMap<usize, u8> = HashMap::new();
    // println!("node electrode data: {:?}, {:?}", node_electrode_data, node_electrode_data.len());
    for pair in node_electrode_data {
        if pair.len() == 0 {
            break;
        }
        let node_id = pair[0];
        let electrode_id = pair[1] as u8;
        nodes_on_each_electrode.insert(node_id, electrode_id);
    }
    let mut triangles_on_each_electrode: HashMap<usize, u8> = HashMap::new();
    for pair in triangle_electrode_data {
        if pair.len() == 0 {
            break;
        }
        let triangle_id = pair[0];
        let electrode_id = pair[1] as u8;
        triangles_on_each_electrode.insert(triangle_id, electrode_id);
    }

    // create array of nodes
    let array_of_nodes_m = Mutex::new(A2::zeros((number_of_nodes, 3)));
    (0..number_of_nodes).into_par_iter().for_each(|node_number| {
        let mut array_of_nodes_temp = array_of_nodes_m.lock().expect("array of nodes being used somewhere else");
        array_of_nodes_temp[[node_number, 0]] = node_data[node_number][0];
        array_of_nodes_temp[[node_number, 1]] = node_data[node_number][1];
        array_of_nodes_temp[[node_number, 2]] = node_data[node_number][2];
        drop(array_of_nodes_temp);
    });
    let array_of_nodes = array_of_nodes_m.into_inner().unwrap();
    
    // create array and list of triangles
    let number_of_triangles = triangle_data.len();
    let triangles_each_node_is_on: HashMap<usize, Vec<usize>> = HashMap::new();
    let triangles_each_node_is_on_m = Mutex::new(triangles_each_node_is_on);
    let list_of_triangles_m = Mutex::new(HashMap::new());
    let array_of_triangles_m = Mutex::new(I2::zeros((number_of_triangles, 3)));

    (1..number_of_triangles + 1).into_par_iter().for_each(|triangle_id|{
        let triangle_nodes = triangle_data.get(triangle_id - 1).expect("could not find triangle id");
        // get the coordinates of the nodes
        let node_a = array_of_nodes.slice(s![triangle_nodes[0] - 1,..]).to_owned();
        let node_b = array_of_nodes.slice(s![triangle_nodes[1] - 1,..]).to_owned();
        let node_c = array_of_nodes.slice(s![triangle_nodes[2] - 1,..]).to_owned();
        let (area, triangle_normal_vector) = area_and_normal_with_arrays(&node_a, &node_b, &node_c);

        // create instance of triangle
        let mut current_triangle = Triangle::new(triangle_id, triangle_nodes.to_vec(), triangle_normal_vector, area);
        let mut triangles_each_node_is_on_temp = triangles_each_node_is_on_m.lock().expect("triangles each node is on is being used somewhere else");
        for node_id in triangle_nodes {
            if triangles_each_node_is_on_temp.contains_key(node_id) {
                let mut temp: Vec<usize> = triangles_each_node_is_on_temp[node_id].clone();
                if temp.contains(&triangle_id) == false {
                    temp.push(triangle_id);
                    triangles_each_node_is_on_temp.insert(*node_id, temp);
                }
            } else {
                triangles_each_node_is_on_temp.insert(*node_id, vec![triangle_id]);
            }
        }
        drop(triangles_each_node_is_on_temp);

        // set the triangle as off or on an electrode
        if triangles_on_each_electrode.contains_key(&triangle_id) {
            current_triangle.set_if_on_electrode(*triangles_on_each_electrode.get(&triangle_id).unwrap());
        }

        // update structures
        let mut array_of_triangles_temp = array_of_triangles_m.lock().expect("array of triangles is being used somewhere else");
        array_of_triangles_temp[[triangle_id - 1, 0]] = triangle_nodes[0];
        array_of_triangles_temp[[triangle_id - 1, 1]] = triangle_nodes[1];
        array_of_triangles_temp[[triangle_id - 1, 2]] = triangle_nodes[2];
        drop(array_of_triangles_temp);

        let mut list_of_triangles_temp = list_of_triangles_m.lock().expect("list of triangles is being used somewhere else");
        list_of_triangles_temp.insert(triangle_id, current_triangle);
        drop(list_of_triangles_temp);
    });
    let array_of_triangles = array_of_triangles_m.into_inner().unwrap();
    let list_of_triangles = list_of_triangles_m.into_inner().unwrap();

    // create list of nodes just to record coordinate locations

    // first get geometric information function
    let shape_operator_function = problem_inputs::geometric_properties::find_shape_operator_function(interface_type);
    let interface_normal_function = problem_inputs::distance_functions::find_normal_function(interface_type);

    let list_of_nodes_m = Mutex::new(HashMap::new());
    (1..number_of_nodes+1).into_par_iter().for_each(|node_id| {
        let coordinate = A1::from_vec(node_data[node_id - 1].clone());

        // compute normal and shape operator at this location
        let normal_vector = interface_normal_function(coordinate[0], coordinate[1], coordinate[2], interface_params, interface_ceter);
        let shape_operator = shape_operator_function(&coordinate, interface_params, interface_ceter);


        let mut current_node = Node::new_from_array(node_id, &coordinate, &normal_vector, Some(shape_operator));
        // set the node as off or on an electrode
        if nodes_on_each_electrode.contains_key(&node_id) {
            current_node.set_on_electrode(*nodes_on_each_electrode.get(&node_id).unwrap());
        }

        let mut list_of_nodes_temp = list_of_nodes_m.lock().expect("list of nodes is being used elsewhere");
        list_of_nodes_temp.insert(node_id, current_node);
        drop(list_of_nodes_temp);
    });
    let list_of_nodes = list_of_nodes_m.into_inner().unwrap();

    // construct interface
    let mut parent_interface = Interface::new(interface_id, electric_conductivity);
    let mut current_triangle_id = 1;
    (1..number_of_triangles + 1).into_iter().for_each(|_x|{
        let triangle_nodes = list_of_triangles.get(&current_triangle_id).unwrap().get_nodes();
        parent_interface.add_triangle(current_triangle_id, triangle_nodes);
        current_triangle_id += 1;
    });

    (list_of_nodes, list_of_triangles, parent_interface, array_of_nodes, array_of_triangles)
}