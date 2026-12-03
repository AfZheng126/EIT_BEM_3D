use std::f64::INFINITY;
use libm::sqrt;
use ndarray::{concatenate, s, Axis, Zip};
use ndarray_stats::{DeviationExt, QuantileExt};
use structures::utils::{cross_product, nd_grid, sort, unique_output_matrix};

use problem_inputs::distance_functions::{calculate_distance_from_interface, calculate_distance_gradients_analytically, find_normal_function, find_pseudo_distance_function};
use crate::{create_nodes::create_array_of_nodes_and_triangles, marching_cubes::marching_cubes, mk2t::mk2t, trisurfup::update_triangles, uniform::h_uniform, A1, A2, A3, I2};

pub(crate) fn distance_mesh(initial_edge_length: f64, bounding_box: A2, interface_params: &A1, center: &A1, interface_type: usize, fixed_points: &A2) -> (A2, I2) {
    let max_iterations = problem_inputs::constants::MAX_ITERATION;

    // get the correct interface type
    let interface_signed_distance = find_pseudo_distance_function(interface_type);
    let interface_normal_function = find_normal_function(interface_type);

    // create initial distribution in bounding box
    let x = A1::range(bounding_box[[0, 0]], bounding_box[[1, 0]], initial_edge_length);
    let y = A1::range(bounding_box[[0, 1]], bounding_box[[1, 1]], initial_edge_length);
    let z = A1::range(bounding_box[[0, 2]], bounding_box[[1, 2]], initial_edge_length);
    
    let number_of_fixed_points = fixed_points.shape()[0];

    let (x_vals, y_vals, z_vals, voxel_vals) = generate_grid(x, y, z, interface_params, center, interface_signed_distance);

    // create isosurface
    // each column represents a node
    let triangles = marching_cubes(x_vals, y_vals, z_vals, voxel_vals, 0.0);

    // create nodes and triangles
    let (mut array_of_nodes, mut array_of_triangles) = create_array_of_nodes_and_triangles(triangles);

    // run a few iterations to spread out nodes
    let fixed_rows:Vec<usize> = Vec::new();
    (array_of_nodes, array_of_triangles) = spread_nodes_via_distmesh(50, array_of_nodes, array_of_triangles, initial_edge_length, fixed_rows, interface_params, center, interface_signed_distance, interface_normal_function);

    // println!("nodes before electrode boundary: {:?}", array_of_nodes.shape()[0]);
    // crate::write_result_into_file(&array_of_nodes, "nodes0.txt");
    // crate::temp_check_array(&array_of_triangles, "triangles0.txt");
    // std::process::exit(0x0100);

    // add fixed points into list of nodes and triangles
    let (mut list_of_nodes, mut list_of_triangles) = add_fixed_points(array_of_nodes, array_of_triangles, fixed_points);

    let n = list_of_nodes.shape()[0];
    let mut fixed_rows = Vec::new();
    for j in 0..number_of_fixed_points {
        fixed_rows.push(n - number_of_fixed_points + j);
    }

    // crate::write_result_into_file(&list_of_nodes, "nodes1.txt");
    // crate::temp_check_array(&list_of_triangles, "triangles1.txt");
    // std::process::exit(0x0100);
    
    // now run iteration to spread the nodes out
    (list_of_nodes, list_of_triangles) = spread_nodes_via_distmesh(max_iterations, list_of_nodes, list_of_triangles, initial_edge_length, fixed_rows, interface_params, center, interface_signed_distance, interface_normal_function);

    // crate::write_result_into_file(&list_of_nodes, "nodes2.txt");
    // crate::temp_check_array(&list_of_triangles, "triangles2.txt");
    // // println!("fixed rows: {:?}", fixed_rows);
    // std::process::exit(0x0100);

    (list_of_nodes, list_of_triangles)
}

// generate a grid of voxels
fn generate_grid(x: A1, y: A1, z: A1, interface_params: &A1, center: &A1, interface_signed_distance: fn(f64, f64, f64, &A1, &A1) -> f64) -> (A3, A3, A3, A3) {
    let nx = x.dim();
    let ny = y.dim();
    let nz = z.dim();
    
    let (x_vals, y_vals, z_vals) = nd_grid(x, y, z);
    
    let mut voxel_values = A3::zeros((nx, ny, nz));
    Zip::from(&mut voxel_values).and(&x_vals).and(&y_vals).and(&z_vals).for_each(|k, x, y, z| {
        *k = interface_signed_distance(*x, *y, *z, interface_params, center);
    });

    (x_vals, y_vals, z_vals, voxel_values)
}

fn spread_nodes_via_distmesh(max_iter: usize, mut array_of_nodes: A2, mut array_of_triangles: I2, initial_edge_length: f64, fixed_rows: Vec<usize>, interface_params: &A1, center: &A1, 
    interface_signed_distance: fn(f64, f64, f64, &A1, &A1) -> f64, interface_normal_function: fn(f64, f64, f64, &A1, &A1) -> A1) -> (A2, I2) {
    // declare constants
    let distance_tol = problem_inputs::constants::DISTANCE_TOL;
    let ttol = problem_inputs::constants::TTOL;
    let f_scale = problem_inputs::constants::F_SCALE;
    let delta_t = problem_inputs::constants::DELTA_T;
    // let distance_epsilon = sqrt(2.22044604925031e-16) * initial_edge_length;

    // connectivities (for trisurfupd)
    let (mut t2t, mut t2n) = mk2t(&array_of_triangles);

    let number_of_nodes = array_of_nodes.shape()[0];           // number of nodes 
    let mut p_old = A2::from_elem((array_of_nodes.shape()[0], 3), INFINITY);   // set to infinity for first iteration


    // iteration
    let mut current_iteration = 1;
    let convergence_criteria = false;
    let mut bars= I2::zeros((1,1)); // bad initiliazation
    while convergence_criteria != true {
        let prev_nodes = array_of_nodes.clone();
        // retriangulation
        // check for large movements
        if (&array_of_nodes - &p_old).mapv(|v| v.powi(2)).sum_axis(Axis(1)).mapv(|v| sqrt(v) / initial_edge_length).max().unwrap() > &ttol {
            p_old = array_of_nodes.clone();  // save current positions
              
            // update triangles
            (array_of_triangles, t2t, t2n) = update_triangles(&array_of_nodes, array_of_triangles, t2t, t2n);
   
            // describe each bar by a unique pair of nodes
            bars = concatenate(Axis(0), &[
                array_of_triangles.slice(s![.., 1..]).view(), 
                array_of_triangles.slice(s![..,..;-2]).view(),
                array_of_triangles.slice(s![..,..2]).view()
            ]).expect("cannot concatenate");
    
            bars = sort(bars);
            bars = unique_output_matrix(&bars);
        }
            
        // move mesh points based on bar lengths L and forces F
        let mut bar_vectors = A2::zeros((bars.shape()[0], 3));
        for k in 0..bars.shape()[0] { // iterate through rows of bars
            let temp = array_of_nodes.slice(s![bars[[k, 0]] - 1, ..]).to_owned() - array_of_nodes.slice(s![bars[[k, 1]] - 1, ..]); 
            bar_vectors.slice_mut(s![k, ..]).assign(&temp);
        }
        let bar_lengths = bar_vectors.clone().mapv(|x| x.powi(2)).sum_axis(Axis(1)).mapv(|x| x.sqrt());
    
        // create nodes for h_bars
        let mut h_nodes = A2::zeros((bars.shape()[0], 3));
        for k in 0..bars.shape()[0] { // iterate through rows of bars
            let temp = array_of_nodes.slice(s![bars[[k, 0]] - 1, ..]).to_owned() + array_of_nodes.slice(s![bars[[k, 1]] - 1, ..]); 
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
        let mut force_tot = A2::zeros((number_of_nodes, 3));
        (0..values.shape()[0]).into_iter().for_each(|index_1| {
            (0..values.shape()[1]).into_iter().for_each(|index_2|{
                force_tot[[x_index[[index_1, index_2]], y_index[[index_1, index_2]]]] += values[[index_1, index_2]];
            });
        });
    
        // change force for fixed nodes to zero
        if fixed_rows.len() != 0 {
            for row_iter in fixed_rows.clone() {
                force_tot.slice_mut(s![row_iter, ..]).assign(&A1::zeros(3));
            }
        }
    
        // update node positions
        array_of_nodes = array_of_nodes + delta_t * force_tot;
    
    
        // bring all points back to the boundary
        let distance_from_interface = calculate_distance_from_interface(&array_of_nodes, interface_params, center, interface_signed_distance);
          
        // calculate analytic gradients (which is just the normal vector of the distance functions)
        let gradient = calculate_distance_gradients_analytically(&array_of_nodes, interface_params, center, distance_from_interface.clone(), interface_normal_function);        
        // project back to boundary
        let old_nodes = array_of_nodes.clone();
        array_of_nodes = array_of_nodes - &gradient;

        
        // // calculate numerical gradients
        // let (distance_gradient_x, distance_gradient_y, distance_gradient_z) = calculate_distance_gradients(&array_of_nodes, distance_epsilon, interface_params, center, interface_signed_distance);
        // let distance_gradient_l2_norm_squared = distance_gradient_x.mapv(|x| x.powi(2)) + distance_gradient_y.mapv(|x| x.powi(2)) + distance_gradient_z.mapv(|x| x.powi(2));

        // // project back to boundary
        // array_of_nodes = array_of_nodes - concatenate(Axis(1), &[
        //     (&distance_from_interface * distance_gradient_x / &distance_gradient_l2_norm_squared).to_shape((number_of_nodes, 1)).expect("unable to change shape").view(),
        //     (&distance_from_interface * distance_gradient_y / &distance_gradient_l2_norm_squared).to_shape((number_of_nodes, 1)).expect("unable to change shape").view(),
        //     (&distance_from_interface * distance_gradient_z / &distance_gradient_l2_norm_squared).to_shape((number_of_nodes, 1)).expect("unable to change shape").view()
        // ]).unwrap();
        
        // for i in 0..array_of_nodes.shape()[0] {
        //     if (array_of_nodes[[i, 0]].abs() > 5.0) | (array_of_nodes[[i, 1]].abs() > 5.0) | (array_of_nodes[[i, 2]].abs() > 5.0) {
        //         println!("distance from interface: {:?}", distance_from_interface[i]);
        //         println!("grad x: {:?}, grad y: {:?}, grad z: {:?}, point: [{:?}, {:?}, {:?}]", gradient[[i, 0]], gradient[[i, 1]], gradient[[i, 2]], old_nodes[[i, 0]], old_nodes[[i, 1]], old_nodes[[i, 2]]);
        //         panic!("this should not happen")
        //     }
        // }
        let temp = (&array_of_nodes - &prev_nodes).mapv(|v| v.abs()).sum_axis(Axis(1));
        for i in 0..temp.shape()[0] {
            let t = temp[i];
            // println!("i: {:?}, t: {:?}", i, t);
            if t.is_nan() {
                println!("distance from interface: {:?}", distance_from_interface[i]);
                println!("grad x: {:?}, grad y: {:?}, grad z: {:?}, point: [{:?}, {:?}, {:?}]", gradient[[i, 0]], gradient[[i, 1]], gradient[[i, 2]], old_nodes[[i, 0]], old_nodes[[i, 1]], old_nodes[[i, 2]]);
                panic!("this should not happen")
            }
        }

        // termination criterion: all nodes move less than DISTANCE_TOL or max iteration is reached
        if (current_iteration >= max_iter) || (&array_of_nodes - prev_nodes).mapv(|v| v.powi(2)).sum_axis(Axis(1)).max().unwrap() < &distance_tol {
            // let t = (&list_of_nodes - prev_nodes.clone()).mapv(|v| v.powi(2)).sum_axis(Axis(1)).max().unwrap().to_owned();
            break;
        }
        current_iteration += 1;
    }

    (array_of_nodes, array_of_triangles)
}

fn add_fixed_points(mut array_of_nodes: A2, mut array_of_triangles: I2, fixed_points: &A2) -> (A2, I2) {
    
    let number_of_fixed_points = fixed_points.shape()[0];
    let mut number_of_triangles = array_of_triangles.shape()[0];
    
    for i in 0..number_of_fixed_points {
        let mut fixed_node = fixed_points.slice(s![i,..]).to_owned();

        let mut potential_triangles = Vec::new();
        let mut potential_distances = Vec::new();
        let mut potential_triangle_centroid = Vec::new();
        let mut potential_error_triangles = Vec::new();
        let mut potential_error_distances = Vec::new();
        let mut potential_error_triangle_centroid = Vec::new();

        let mut smallest_projection_difference = 100.0;
        let mut smallest_projection_difference_id = 0;

        // iterate through the triangles to see which one it lies on
        for triangle_iter in 0..number_of_triangles {
            // get the vertices of the triangle
            let vertex1 = array_of_nodes.slice(s![array_of_triangles[[triangle_iter, 0]] - 1, ..]).to_owned();
            let vertex2 = array_of_nodes.slice(s![array_of_triangles[[triangle_iter, 1]] - 1, ..]).to_owned();
            let vertex3 = array_of_nodes.slice(s![array_of_triangles[[triangle_iter, 2]] - 1, ..]).to_owned();

            // compute vectors from the triangle's vertices
            let line12 = &vertex2 - &vertex1;
            let line13 = &vertex3 - &vertex1;

            // compute the normal vector to the plane
            let mut normal_vector = cross_product(&line12, &line13);

            // check if the normal is zero
            if normal_vector == A1::zeros(3) {
                panic!("the vertices of the triangle are collinear, so there is no interior")
            }
            // normalize the normal vector
            let norm = normal_vector.l2_dist(&A1::zeros(3)).unwrap();
            normal_vector = normal_vector / norm;

            // project point onto the plane
            let point_to_vertex_1 = &fixed_node - &vertex1;
            let distance: f64 = normal_vector.dot(&point_to_vertex_1);
            let projected_point = &fixed_node - distance * &normal_vector;
            
            let d = fixed_node.l2_dist(&projected_point).unwrap();

            // check if the projected point is in the triangle
            let (is_in_triangle, _area_difference) = is_point_in_triangle(&projected_point, &vertex1, &vertex2, &vertex3);

            if is_in_triangle {
                if d.abs() < 1.0 {
                    // if i == 38 {
                    //     println!("in triangle, area differnce: {:?}", area_difference);
                    // }
                    potential_triangles.push(triangle_iter);
                    potential_distances.push(d.abs());
                    potential_triangle_centroid.push( (vertex1 + vertex2 + vertex3)/3. );
                }
            } else {
                // if fixed node x and y values are between the min and max of the vertices, it should be inside the triangle
                let x_vals = vec![vertex1[0], vertex2[0], vertex3[0]];
                let y_vals = vec![vertex1[1], vertex2[1], vertex3[1]];
                let z_vals = vec![vertex1[2], vertex2[2], vertex3[2]];

                let mut x_max = vertex1[0];
                let mut x_min = vertex1[0];
                let mut y_max = vertex1[1];
                let mut y_min = vertex1[1];
                let mut z_max = vertex1[2];
                let mut z_min = vertex1[2];
                for i in 0..3 {
                    if x_vals[i] > x_max {
                        x_max = x_vals[i];
                    }
                    if x_vals[i] < x_min {
                        x_min = x_vals[i];
                    }
                    if y_vals[i] > y_max {
                        y_max = y_vals[i];
                    }
                    if y_vals[i] < y_min {
                        y_min = y_vals[i];
                    }
                    if z_vals[i] > z_max {
                        z_max = z_vals[i];
                    }
                    if z_vals[i] < z_min {
                        z_min = z_vals[i];
                    }
                }
                let t1 = (fixed_node[0] < x_max) && (fixed_node[0] > x_min);
                let t2 = (fixed_node[1] < y_max) && (fixed_node[1] > y_min);
                let t3 = (fixed_node[2] < z_max) && (fixed_node[2] > z_min);

                // if i == 6 {
                //     println!("t1: {:?}, t2: {:?}, t3: {:?}", t1, t2, t3);
                // }

                if (t1 as i8) + (t2 as i8) + (t3 as i8) == 3 {  // if all are true, then it is inside this triangle
                    potential_error_triangles.push(triangle_iter);
                    potential_error_distances.push(d.abs());
                    // add the centroid
                    potential_error_triangle_centroid.push( (vertex1 + vertex2 + vertex3)/3. );
                } else {
                    if d.abs() < smallest_projection_difference {
                        smallest_projection_difference_id = triangle_iter;
                        smallest_projection_difference = d.abs();
                    }
                }
            }
        }

        // find the best triangle to project to
        let best_triangle;
        // let best_d;
        if potential_triangles.len() == 0 { // if no triangles that contain it, look at the less good triangles
            let mut closest = 0;
            if potential_error_triangles.len() == 0 {
                // set the new fixed node as the centroid
                let vertex1 = array_of_nodes.slice(s![array_of_triangles[[smallest_projection_difference_id, 0]] - 1, ..]).to_owned();
                let vertex2 = array_of_nodes.slice(s![array_of_triangles[[smallest_projection_difference_id, 1]] - 1, ..]).to_owned();
                let vertex3 = array_of_nodes.slice(s![array_of_triangles[[smallest_projection_difference_id, 2]] - 1, ..]).to_owned();
                fixed_node = (vertex1 + vertex2 + vertex3)/3.;

                best_triangle = smallest_projection_difference_id;

            } else {
                for j in 0..potential_error_distances.len() {
                    if potential_error_distances[j] < potential_error_distances[closest] {
                        closest = j;
                    }
                }
                
                // set the new fixed node as the centroid
                // fixed_node = potential_error_triangle_centroid[closest].clone();
                best_triangle = potential_error_triangles[closest];
            }

            // best_d = potential_distances[closest];

        } else {
            // now add it to the closest triangle
            let mut closest = 0;
            for j in 0..potential_distances.len() {
                if potential_distances[j] < potential_distances[closest] {
                    closest = j;
                }
            }
            let mut other_closest = 0;
            if potential_error_distances.len() != 0 {
                for j in 0..potential_error_distances.len() {
                    if potential_error_distances[j] < potential_error_distances[other_closest] {
                        other_closest = j;
                    }
                }
            }
            // if i == 6 {
            //     println!("closest = {:?}, other closest = {:?}", closest, other_closest);
            // }

            // if the triangle that is second is much better, then choose it instead
            // if potential_error_distances.len() == 0 {
            //     // best_d = potential_distances[closest];
            //     best_triangle = potential_triangles[closest];
            // } else if potential_distances[closest] > 10. * potential_error_distances[other_closest] {
            //     // fixed_node = potential_triangle_centroid[closest].clone();
            //     // best_d = potential_error_distances[other_closest];
            //     best_triangle = potential_error_triangles[other_closest]; 
            // } else {
            //     // best_d = potential_distances[closest];
            //     best_triangle = potential_triangles[closest];
            // }
            best_triangle = potential_triangles[closest];
            // if i == 38 {
            //     // best_triangle = potential_triangles[closest];
            //     println!("best triangle = {:?}", best_triangle);
            //     let vertex1 = array_of_nodes.slice(s![array_of_triangles[[best_triangle, 0]] - 1, ..]).to_owned();
            //     let vertex2 = array_of_nodes.slice(s![array_of_triangles[[best_triangle, 1]] - 1, ..]).to_owned();
            //     let vertex3 = array_of_nodes.slice(s![array_of_triangles[[best_triangle, 2]] - 1, ..]).to_owned();
            //     println!("v1: {:?}\nv2: {:?}\nv3: {:?}", &vertex1, &vertex2, vertex3);

            // }

        }
        // println!("best triangle: {:?}, best d: {:?}\n", best_triangle, best_d);



        // add fixed node
        let new_node_id = array_of_nodes.shape()[0] + 1;
        let new_node = fixed_node.into_shape((1, 3)).unwrap();
        array_of_nodes = concatenate(Axis(0), &[array_of_nodes.view(), new_node.view()]).unwrap();

        // change triangles
        let old_triangle = array_of_triangles.slice(s![best_triangle, ..]).to_owned();
        let mut new_triangle1 = old_triangle.clone();
        new_triangle1[0] = new_node_id;
        let mut new_triangle2 = old_triangle.clone();
        new_triangle2[1] = new_node_id;
        let mut new_triangle3 = old_triangle.clone();
        new_triangle3[2] = new_node_id;
        
        // println!("old triangle: {:?}\nT1: {:?}\nT2: {:?}\nT3: {:?}\n", old_triangle, &new_triangle1, &new_triangle2, &new_triangle3);
        
        let new_triangle2 = new_triangle2.into_shape((1, 3)).unwrap();
        let new_triangle3 = new_triangle3.into_shape((1, 3)).unwrap();

        // replace old triangle with one of the new ones
        array_of_triangles.slice_mut(s![best_triangle,..]).assign(&new_triangle1);

        // append new triangles
        array_of_triangles = concatenate(Axis(0), &[array_of_triangles.view(), new_triangle2.view()]).unwrap();
        array_of_triangles = concatenate(Axis(0), &[array_of_triangles.view(), new_triangle3.view()]).unwrap();
        number_of_triangles += 2;
    }

    (array_of_nodes, array_of_triangles)
}

fn is_point_in_triangle(point: &A1, a: &A1, b: &A1, c: &A1) -> (bool, f64) {

    // first get area of triangle
    let ba = b - a;
    let ca = c - a;
    let n = cross_product(&ba, &ca);
    let area = n.l2_dist(&A1::zeros(3)).unwrap() / 2.;

    // then calculate the areas of the triangles formed by each vertex and the point
    let ap = a - point;
    let bp = b - point;
    let cp = c - point;

    let d1 = cross_product(&ap, &bp);
    let v1 = d1.l2_dist(&A1::zeros(3)).unwrap() / 2.;

    let d2 = cross_product(&cp, &ap);
    let v2 = d2.l2_dist(&A1::zeros(3)).unwrap() / 2.;

    let d3 = cross_product(&bp, &cp);
    let v3 = d3.l2_dist(&A1::zeros(3)).unwrap() / 2.;

    // check if the sum of the three areas equals the triangle area
    let tol = 1e-12;

    // println!("difference in area: {:?}", (v1 + v2 + v3 - area).abs());
    ((v1 + v2 + v3 - area).abs() < tol, (v1 + v2 + v3 - area).abs())
}

// fn read_data() -> (A2, I2) {
//     let node_file_path = "mesh_test_data/nodes.txt";
//     let node_locations = std::fs::read_to_string(node_file_path).expect("node location file is missing");
//     let node_data: Vec<Vec<f64>> = node_locations.split("\n").map(|v| {
//         let loc:Vec<f64> = v.split_whitespace().map(|u| u.parse().unwrap()).collect();
//         loc
//     }).collect();

//     let mut nodes = A2::zeros((node_data.len(), 3));
//     (0..node_data.len()).into_iter().for_each(|k| {
//         nodes.slice_mut(s![k,..]).assign(&A1::from_vec(node_data.get(k).unwrap().to_vec()));
//     });

//     let triangle_file_path = "mesh_test_data/triangles.txt";
//     let node_of_triangles = std::fs::read_to_string(triangle_file_path).expect("triangle file is missing");
//     let triangle_data: Vec<Vec<usize>> = node_of_triangles.split("\n").map(|v| {
//         let loc:Vec<usize> = v.split_whitespace().map(|u| u.parse().unwrap()).collect();
//         loc
//     }).collect();    

//     let mut triangles = I2::zeros((triangle_data.len(), 3));
//     (0..triangle_data.len()).into_iter().for_each(|k| {
//         triangles.slice_mut(s![k,..]).assign(&I1::from_vec(triangle_data.get(k).unwrap().to_vec()));
//     });

//     (nodes, triangles)
// }

