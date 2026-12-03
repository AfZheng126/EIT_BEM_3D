use std::{collections::HashMap, fs::File, io::Write};

use structures::{A1, A2, C1, C2, I2, node::Node, triangle::Triangle};

pub fn write_result_into_file(matrix: &A2, result_file_path: &str) {
    let mut file = File::create(result_file_path).expect("unable to create file");
    let mut result_string = "".to_string();
    
    let a = matrix.shape();
    for i in 0..a[0] {
        for j in 0..a[1] {
            let data = matrix[[i, j]].to_string();
            result_string.push_str(&data);
            result_string.push_str("\t");
        }
        if i < a[0] - 1 {
            result_string.push_str("\n");
        }
    }
    file.write_all(result_string.as_bytes()).expect("Unable to write result");
}

pub fn write_result_into_file_2(vector: &A1, result_file_path: &str) {
    let mut file = File::create(result_file_path).expect("unable to create file");
    let mut result_string = "".to_string();
    
    let a = vector.dim();
    for i in 0..a {
        let data = vector[i].to_string();
        result_string.push_str(&data);
        result_string.push_str("\n");
    }
    file.write_all(result_string.as_bytes()).expect("Unable to write result");
}

pub fn write_result_into_file_3(matrix: &C2, result_file_path: &str) {
    let mut file = File::create(result_file_path).expect("unable to create file");
    let mut result_string = "".to_string();
    
    let a = matrix.shape();
    for i in 0..a[0] {
        for j in 0..a[1] {
            let data;
            if matrix[[i, j]].im != 0.0 {
                data = matrix[[i, j]].to_string();
            } else {
                data = matrix[[i, j]].re.to_string();
            }

            // let data = matrix[[i, j]].to_string();
            result_string.push_str(&data);
            result_string.push_str("\t");
        }
        if i < a[0] - 1 {
            result_string.push_str("\n");
        }
    }
    file.write_all(result_string.as_bytes()).expect("Unable to write result");
}

pub fn write_result_into_file_4(vector: &C1, result_file_path: &str) {
    let mut file = File::create(result_file_path).expect("unable to create file");
    let mut result_string = "".to_string();
    
    let a = vector.dim();
    for i in 0..a {
        let data;
            if vector[i].im != 0.0 {
                data = vector[i].to_string();
            } else {
                data = vector[i].re.to_string();
            }
        result_string.push_str(&data);
        result_string.push_str("\n");
    }
    file.write_all(result_string.as_bytes()).expect("Unable to write result");
}

pub fn write_mesh_data(list_of_nodes: &HashMap<usize, Node>, list_of_triangles: &HashMap<usize, Triangle>, ending_name: String) {
    let node_file_name = "concentric_sphere_data/mesh_data/nodes_".to_owned() + &ending_name + ".txt";
    let triangle_file_name = "concentric_sphere_data/mesh_data/triangles_".to_owned() + &ending_name + ".txt";
    let mut file = File::create(node_file_name).expect("unable to create file");
    let mut result_string = "".to_string();
    for node_id in 1..list_of_nodes.len() + 1 {
        let coordinates = list_of_nodes.get(&node_id).unwrap().get_coordinate();
        let n = coordinates.dim();
        for i in 0..n {
            let data = coordinates[i].to_string();
            result_string.push_str(&data);
            result_string.push_str("\t");
        }
        result_string.push_str("\n");
    }
    file.write_all(result_string.as_bytes()).expect("unable to write result");

    let mut file = File::create(triangle_file_name).expect("unable to create file");
    let mut result_string = "".to_string();
    for triangle_id in 1..list_of_triangles.len() + 1 {
        let coordinates = list_of_triangles.get(&triangle_id).unwrap().get_nodes();
        let n = coordinates.len();
        for i in 0..n {
            let data = coordinates[i].to_string();
            result_string.push_str(&data);
            result_string.push_str("\t");
        }
        result_string.push_str("\n");
    }
    file.write_all(result_string.as_bytes()).expect("unable to write result");
}

pub fn write_normal_data(list_of_nodes: &HashMap<usize, Node>, path_name: &str) {

    let mut normals = A2::zeros((list_of_nodes.len(), 3));

    for id in 0..list_of_nodes.len() {
        let normal = list_of_nodes.get(&(id+1)).unwrap().get_normal_vector();
        normals[[id, 0]] = normal[0];
        normals[[id, 1]] = normal[1];
        normals[[id, 2]] = normal[2];
    }

    write_result_into_file(&normals, path_name);
}

pub fn check_nodes_and_triangles(list_of_nodes: &HashMap<usize, Node>, list_of_triangles: &HashMap<usize, Triangle>, folder_name: String) {
    let mut node_checker = Vec::new();
    list_of_nodes.into_iter().for_each(|(node_id, node)| {
        if node.on_electrode() != 0 {
            node_checker.push(*node_id);
            node_checker.push(node.on_electrode() as usize);
            
        }
    });

    let mut triangle_checker = Vec::new();
    list_of_triangles.into_iter().for_each(|(triangle_id, triangle)| {
        if triangle.on_electrode() != 0 {
            triangle_checker.push(*triangle_id);
            triangle_checker.push(triangle.on_electrode() as usize);
        }
    });

    let number_of_electrode_nodes = node_checker.len() / 2;
    let node_checker = I2::from_shape_vec((number_of_electrode_nodes, 2), node_checker).expect("dimensions don't match in check nodes");

    let number_of_electrode_triangles = triangle_checker.len() / 2;
    let triangle_checker = I2::from_shape_vec((number_of_electrode_triangles, 2), triangle_checker).expect("dimensions don't match in check nodes");

    temp_check_array(&node_checker, &(folder_name.clone() + "nodes_on_electrode.txt"));
    temp_check_array(&triangle_checker, &(folder_name + "triangles_on_electrode.txt"));
}

pub fn temp_check_array(a: &I2, path_name: &str) {
    let mut file = std::fs::File::create(path_name).expect("unable to create file");
    let mut result_string = "".to_string();

    let number_of_rows = a.shape()[0];
    for row in 0..number_of_rows {
        for column in 0..a.shape()[1] {
            let data = a[[row, column]].to_string();
            result_string.push_str(&data);
            if column < 2 {
                result_string.push_str("\t");
            }
        }
        if row < number_of_rows - 1 {
            result_string.push_str("\n");
        }
    }
    std::io::Write::write_all(&mut file, result_string.as_bytes()).expect("unable to write result");
}