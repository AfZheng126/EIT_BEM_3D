use std::f64::INFINITY;
use libm::sqrt;
use ndarray::{concatenate, s, Axis, Zip};
use ndarray_stats::QuantileExt;
use structures::utils::{nd_grid, sort, unique_output_matrix};

use crate::{create_nodes::create_array_of_nodes_and_triangles, distance_functions::{calculate_distance_from_interface, calculate_distance_gradients, find_pseudo_distance_function}, A1, A2, A3, I2};
use crate::{marching_cubes::marching_cubes, mk2t::mk2t, trisurfup::update_triangles, uniform::h_uniform};


pub(crate) fn distance_mesh (initial_edge_length: f64, bounding_box: A2, interface_params: &A1, center: &A1, interface_type: usize) -> (A2, I2) {
    // first declare constants
    const MAX_ITERATION: usize = 10000;
    let distance_tol = problem_inputs::constants::DISTANCE_TOL;
    let ttol = problem_inputs::constants::TTOL;
    let f_scale = problem_inputs::constants::F_SCALE;
    let delta_t = problem_inputs::constants::DELTA_T;
    let distance_epsilon = sqrt(2.22044604925031e-16) * initial_edge_length;

    // get the correct interface type
    let interface_signed_distance = find_pseudo_distance_function(interface_type);

    // create initial distribution in bounding box
    let x = A1::range(bounding_box[[0, 0]], bounding_box[[1, 0]], initial_edge_length);
    let y = A1::range(bounding_box[[0, 1]], bounding_box[[1, 1]], initial_edge_length);
    let z = A1::range(bounding_box[[0, 2]], bounding_box[[1, 2]], initial_edge_length);

    let (x_vals, y_vals, z_vals, voxel_vals) = generate_grid(x, y, z, interface_params, center, interface_signed_distance);

    // create isosurface
    // each column represents a node
    let triangles = marching_cubes(x_vals, y_vals, z_vals, voxel_vals, 0.0);

    // create nodes and triangles
    let (mut list_of_nodes, mut list_of_triangles) = create_array_of_nodes_and_triangles(triangles);
    //let (mut list_of_nodes, mut list_of_triangles) = read_data();
    // temp_check_array_2(&list_of_nodes, "nodes.txt");
    // temp_check_array(&list_of_triangles, "triangles.txt");

    // connectivities (for trisurfupd)
    let (mut t2t, mut t2n) = mk2t(&list_of_triangles);

    let n = list_of_nodes.shape()[0];           // number of nodes 
    let mut p_old = A2::from_elem((list_of_nodes.shape()[0], 3), INFINITY);   // set to infinity for first iteration

    // iteration
    let mut current_iteration = 1;
    let convergence_criteria = false;
    let mut bars= I2::zeros((1,1)); // bad initiliazation
    while convergence_criteria != true {
        let prev_nodes = list_of_nodes.clone();
        // retriangulation
        // check for large movements
        if (&list_of_nodes - &p_old).mapv(|v| v.powi(2)).sum_axis(Axis(1)).mapv(|v| sqrt(v) / initial_edge_length).max().unwrap() > &ttol {
            p_old = list_of_nodes.clone();  // save current positions
            
            // update triangles
            (list_of_triangles, t2t, t2n) = update_triangles(&list_of_nodes, list_of_triangles, t2t, t2n);

            // describe each bar by a unique pair of nodes
            bars = concatenate(Axis(0), &[
                list_of_triangles.slice(s![.., 1..]).view(), 
                list_of_triangles.slice(s![..,..;-2]).view(),
                list_of_triangles.slice(s![..,..2]).view()
            ]).expect("cannot concatenate");

            bars = sort(bars);
            bars = unique_output_matrix(&bars);
        }
        
        // move mesh points based on bar lengths L and forces F
        let mut bar_vectors = A2::zeros((bars.shape()[0], 3));
        for k in 0..bars.shape()[0] { // iterate through rows of bars
            let temp = list_of_nodes.slice(s![bars[[k, 0]] - 1, ..]).to_owned() - list_of_nodes.slice(s![bars[[k, 1]] - 1, ..]); 
            bar_vectors.slice_mut(s![k, ..]).assign(&temp);
        }
        let bar_lengths = bar_vectors.clone().mapv(|x| x.powi(2)).sum_axis(Axis(1)).mapv(|x| x.sqrt());

        // create nodes for h_bars
        let mut h_nodes = A2::zeros((bars.shape()[0], 3));
        for k in 0..bars.shape()[0] { // iterate through rows of bars
            let temp = list_of_nodes.slice(s![bars[[k, 0]] - 1, ..]).to_owned() + list_of_nodes.slice(s![bars[[k, 1]] - 1, ..]); 
            h_nodes.slice_mut(s![k, ..]).assign(&(temp / 2.));
        }
        let h_bars = h_uniform(&h_nodes);

        let desired_lengths = f_scale * (bar_lengths.mapv(|x| x.powi(2)).sum() / h_bars.mapv(|x| x.powi(2)).sum() ).sqrt() * h_bars;

        // find maximum between (desired lengths - bar_lengths and 0.0)
        let bar_forces = (desired_lengths - &bar_lengths).mapv(|x| {
            if x < 0.0 {
                0.0
            } else {
                x
            }
        });
        
        // create bar forces as a vector
        let force_temp = (&bar_forces / &bar_lengths).into_shape((bars.shape()[0], 1)).expect("cannot change shape");
        let force_vector = 
            concatenate(Axis(1), &[force_temp.view(), force_temp.view(), force_temp.view()]).expect("cannot concatenate")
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
        //temp_check_array_2(&values, "values.txt");

        // create forces
        let mut force_tot = A2::zeros((n, 3));
        (0..values.shape()[0]).into_iter().for_each(|index_1| {
            (0..values.shape()[1]).into_iter().for_each(|index_2|{
                force_tot[[x_index[[index_1, index_2]], y_index[[index_1, index_2]]]] += values[[index_1, index_2]];
            });
        });

        // update node positions
        list_of_nodes = list_of_nodes + delta_t * force_tot;


        // bring all points back to the boundary
        let distance_from_interface = calculate_distance_from_interface(&list_of_nodes, interface_params, center, interface_signed_distance);
        
        // calculate numerical gradients
        let (distance_gradient_x, distance_gradient_y, distance_gradient_z) = calculate_distance_gradients(&list_of_nodes, distance_epsilon, interface_params, center, interface_signed_distance);

        let distance_gradient_l2_norm_squared = distance_gradient_x.mapv(|x| x.powi(2)) + distance_gradient_y.mapv(|x| x.powi(2)) + distance_gradient_z.mapv(|x| x.powi(2));
        // project back to boundary
        list_of_nodes = list_of_nodes - concatenate(Axis(1), &[
            (&distance_from_interface * distance_gradient_x / &distance_gradient_l2_norm_squared).to_shape((n, 1)).expect("unable to change shape").view(),
            (&distance_from_interface * distance_gradient_y / &distance_gradient_l2_norm_squared).to_shape((n, 1)).expect("unable to change shape").view(),
            (&distance_from_interface * distance_gradient_z / &distance_gradient_l2_norm_squared).to_shape((n, 1)).expect("unable to change shape").view()
        ]).unwrap();

        // termination criterion: all nodes move less than DISTANCE_TOL or max iteration is reached
        if (current_iteration >= MAX_ITERATION) || (&list_of_nodes - prev_nodes).mapv(|v| v.powi(2)).sum_axis(Axis(1)).max().unwrap() < &distance_tol {
            // let t = (&list_of_nodes - prev_nodes.clone()).mapv(|v| v.powi(2)).sum_axis(Axis(1)).max().unwrap().to_owned();
            // println!("final iteration: {:}, tol: {:?}", &current_iteration, &t);
            break;
        }
        current_iteration += 1;
    }


    (list_of_nodes, list_of_triangles)
}

// generate a grid of voxels
fn generate_grid(x: A1, y: A1, z: A1, interface_params: &A1, center: &A1, interface_signed_distance: fn(f64, f64, f64, &A1, &A1) -> f64) -> (A3, A3, A3, A3) {
    let n = x.dim();
    let (x_vals, y_vals, z_vals) = nd_grid(x, y, z);
    
    let mut voxel_values = A3::zeros((n, n, n));
    Zip::from(&mut voxel_values).and(&x_vals).and(&y_vals).and(&z_vals).for_each(|k, x, y, z| {
        *k = interface_signed_distance(*x, *y, *z, interface_params, center);
    });

    (x_vals, y_vals, z_vals, voxel_values)
}

/*
pub(crate) fn temp_check_vec(a: &Vec<A2>) {
    let mut file = std::fs::File::create("temp_triangles.txt").expect("unable to create file");
    let mut result_string = "".to_string();
    for row in 0..a.len() {
        result_string.push_str("--------------\n");
        let triangle = a.get(row).unwrap();
        let n = 3;
        for i in 0..n {
            let node = triangle.index_axis(Axis(1), i).to_owned();
            for k in 0..n {
                let data = node[k].to_string();
                result_string.push_str(&data);
                result_string.push_str("\t");
            }
            result_string.push_str("\n");
        }
        result_string.push_str("\n");
    }
    std::io::Write::write_all(&mut file, result_string.as_bytes()).expect("unable to write result");
}

pub(crate) fn temp_check_array(a: &I2, path_name: &str) {
    let mut file = std::fs::File::create(path_name).expect("unable to create file");
    let mut result_string = "".to_string();
    for row in 0..a.shape()[0] {
        for column in 0..a.shape()[1] {
            let data = a[[row, column]].to_string();
            result_string.push_str(&data);
            result_string.push_str("\t");
        }
        result_string.push_str("\n");
    }
    std::io::Write::write_all(&mut file, result_string.as_bytes()).expect("unable to write result");
}

pub(crate) fn temp_check_array_2(a: &A2, path_name: &str) {
    let mut file = std::fs::File::create(path_name).expect("unable to create file");
    let mut result_string = "".to_string();
    for row in 0..a.shape()[0] {
        for column in 0..a.shape()[1] {
            let data = a[[row, column]].to_string();
            result_string.push_str(&data);
            result_string.push_str("\t");
        }
        result_string.push_str("\n");
    }
    std::io::Write::write_all(&mut file, result_string.as_bytes()).expect("unable to write result");
}

fn read_data() -> (A2, I2) {
    let node_file_path = "mesh_test_data/nodes.txt";
    let node_locations = std::fs::read_to_string(node_file_path).expect("node location file is missing");
    let node_data: Vec<Vec<f64>> = node_locations.split("\n").map(|v| {
        let loc:Vec<f64> = v.split_whitespace().map(|u| u.parse().unwrap()).collect();
        loc
    }).collect();

    let mut nodes = A2::zeros((node_data.len(), 3));
    (0..node_data.len()).into_iter().for_each(|k| {
        nodes.slice_mut(s![k,..]).assign(&A1::from_vec(node_data.get(k).unwrap().to_vec()));
    });

    let triangle_file_path = "mesh_test_data/triangles.txt";
    let node_of_triangles = std::fs::read_to_string(triangle_file_path).expect("triangle file is missing");
    let triangle_data: Vec<Vec<usize>> = node_of_triangles.split("\n").map(|v| {
        let loc:Vec<usize> = v.split_whitespace().map(|u| u.parse().unwrap()).collect();
        loc
    }).collect();    

    let mut triangles = I2::zeros((triangle_data.len(), 3));
    (0..triangle_data.len()).into_iter().for_each(|k| {
        triangles.slice_mut(s![k,..]).assign(&I1::from_vec(triangle_data.get(k).unwrap().to_vec()));
    });

    (nodes, triangles)
}

*/