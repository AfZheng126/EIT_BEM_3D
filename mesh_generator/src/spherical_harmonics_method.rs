

// idea for generating a mesh using spherical harmonics.


use std::f64::INFINITY;

use libm::{cos, sqrt};
use ndarray::{concatenate, s, Axis, Zip};
use ndarray_stats::{DeviationExt, QuantileExt};
use num_complex::Complex64;
use problem_inputs::{constants::NUMBER_OF_SPHERICAL_HARMONICS, distance_functions::{calculate_distance_from_interface, calculate_distance_gradients_analytically, find_normal_function, find_pseudo_distance_function}};
use rayon::iter::{ParallelBridge, ParallelIterator};
use spherical_harmonics_computations::compute_spherical_harmonics;
use structures::utils::{nd_grid, sort, unique_output_matrix};

use crate::{create_nodes::create_array_of_nodes_and_triangles, marching_cubes::marching_cubes, mk2t::mk2t, trisurfup::update_triangles, uniform::h_uniform, A1, A2, A3, I2};


pub fn spherical_harmonic_mesh(initial_edge_length: f64, bounding_box: A2, center: &A1, spherical_harmonic_coefficients: &A1) -> (A2, I2) {
    let _max_iterations = problem_inputs::constants::MAX_ITERATION;

    // create initial distribution in bounding box
    let x = A1::range(bounding_box[[0, 0]], bounding_box[[1, 0]], initial_edge_length);
    let y = A1::range(bounding_box[[0, 1]], bounding_box[[1, 1]], initial_edge_length);
    let z = A1::range(bounding_box[[0, 2]], bounding_box[[1, 2]], initial_edge_length);
    
    // first generate the triangulation of a sphere
    let origin = A1::zeros(3);
    let sphere_params = A1::from_vec(vec![1.0]);
    let interface_signed_distance = find_pseudo_distance_function(1);
    let interface_normal_function = find_normal_function(1);

    let (x_vals, y_vals, z_vals, voxel_vals) = generate_grid(x, y, z, &sphere_params, &origin, interface_signed_distance);

    // create isosurface
    // each column represents a node
    let triangles = marching_cubes(x_vals, y_vals, z_vals, voxel_vals, 0.0);

    // create nodes and triangles
    let (mut array_of_nodes, mut array_of_triangles) = create_array_of_nodes_and_triangles(triangles);
    (array_of_nodes, array_of_triangles) = spread_nodes_via_distmesh(50, array_of_nodes, array_of_triangles, initial_edge_length, &sphere_params, &origin, interface_signed_distance, interface_normal_function);

    // project points to true boundary
    array_of_nodes = project_nodes_to_boundary(array_of_nodes, spherical_harmonic_coefficients);

    // now shift all node locations by the center
    array_of_nodes += center;
    
    (array_of_nodes, array_of_triangles)
}


fn spread_nodes_via_distmesh(max_iter: usize, mut array_of_nodes: A2, mut array_of_triangles: I2, initial_edge_length: f64, interface_params: &A1, center: &A1, 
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
    
        // update node positions
        array_of_nodes = array_of_nodes + delta_t * force_tot;
    
    
        // bring all points back to the boundary
        let distance_from_interface = calculate_distance_from_interface(&array_of_nodes, interface_params, center, interface_signed_distance);
          
        // calculate analytic gradients (which is just the normal vector of the distance functions)
        let gradient = calculate_distance_gradients_analytically(&array_of_nodes, interface_params, center, distance_from_interface.clone(), interface_normal_function);        
        // project back to boundary
        array_of_nodes = array_of_nodes - &gradient;

        let temp = (&array_of_nodes - &prev_nodes).mapv(|v| v.abs()).sum_axis(Axis(1));
        for i in 0..temp.shape()[0] {
            let t = temp[i];
            if t.is_nan() {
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

// generate a grid of voxels
pub(crate) fn generate_grid(x: A1, y: A1, z: A1, interface_params: &A1, center: &A1, interface_signed_distance: fn(f64, f64, f64, &A1, &A1) -> f64) -> (A3, A3, A3, A3) {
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

// projects each node to the boundary (needs to assume that the boundary is star shaped otherwise the r value is not unique and it doesn't know what to do)
// the array of nodes is first the unit sphere centered at the origin
fn project_nodes_to_boundary(mut array_of_nodes: A2, spherical_harmonic_coefficients: &A1) -> A2 {
    
    // for each node, write it in spherical coordinates to get theta and phi
    array_of_nodes.axis_iter_mut(Axis(0)).par_bridge().for_each(|mut current_node| {
        // let current_node = old_array_of_nodes.slice(s![node_iter,..]).to_owned();
        let new_node = project_single_node_to_boundary_using_spherical_harmonics(current_node.to_owned(), spherical_harmonic_coefficients);

        for i in 0..3 {
            current_node[i] = new_node[i];
        }
    });


    // return the updated nodes
    array_of_nodes
}

// projects a point to the boundary of a spherical harmonic defined shape
pub fn project_single_node_to_boundary_using_spherical_harmonics(coordinate: A1, spherical_harmonic_coefficients: &A1) -> A1 {
    
    // let number_of_spherical_harmonic_expansions = sqrt(spherical_harmonic_coefficients.len() as f64) as usize; 
    let number_of_spherical_harmonic_expansions = NUMBER_OF_SPHERICAL_HARMONICS;
    let (r, theta, phi) = convert_to_spherical_coordinates(&coordinate);

    // compute the spherical harmonics at this theta and phi
    let cos_theta = cos(theta);
    let spherical_harmonics = compute_spherical_harmonics(cos_theta, phi, number_of_spherical_harmonic_expansions);

    // compute the correct radius using the spherical harmonics
    let mut true_radius = Complex64::new(0.0, 0.0);
    let mut iter = 0;
    for n_iter in 0..=number_of_spherical_harmonic_expansions {
        let n = n_iter as i8;
        for m in -n..=n {
            let m_iter = (m + n) as usize;
            true_radius += spherical_harmonic_coefficients[iter] * spherical_harmonics[n_iter][m_iter];
            iter += 1;
        }
    }

    // take real part of radius
    let new_radius = true_radius.re;

    // scale new radius so that it is non-negative
    // let new_radius = libm::log(1.0 + libm::exp(new_radius));
    // let new_radius = 1.0 / (1.0 + libm::exp(-new_radius)); // if you also want to bound it above by 1
    
    // convert spherical coordinates back into euclidian
    let new_node = new_radius * coordinate / r;
    new_node
}

fn convert_to_spherical_coordinates(x: &A1) -> (f64, f64, f64) {
    let r = x.l2_dist(&A1::zeros(3)).expect("unable to take norm");
    if r.abs() < 1e-15 {
        return (r, 0.0, 0.0);
    }
    let theta =  libm::acos(x[2] / r);
    let phi = libm::atan2(x[1], x[0]);
    return (r, theta, phi);
}

