// idea for generating a mesh using spherical harmonics.


use std::{collections::HashMap, f64::INFINITY, sync::Mutex};

use dual_numbers::{atan2_dual, dot_product, dual::Dual, dual_cross_product, dual_l2_norm, gaussian_elimination_dual::{gaussian_elimination_dual, solve_least_squares_dual}, mat_vec_mul, matrix_multiply, real_matrix_to_dual};
use libm::sqrt;
use ndarray::{concatenate, s, Axis, Zip};
use ndarray_stats::QuantileExt;
use num_complex::Complex64;
use problem_inputs::{constants::NUMBER_OF_SPHERICAL_HARMONICS, distance_functions::{calculate_distance_from_interface, calculate_distance_gradients_analytically, find_normal_function, find_pseudo_distance_function}};
use rayon::iter::{IntoParallelIterator, IntoParallelRefMutIterator, ParallelBridge, ParallelIterator};
use structures::{D1, D2, interface::Interface, node_dual::NodeDual, triangle_dual::TriangleDual, utils::{nd_grid, sort, unique_output_matrix}};

use crate::{A1, A2, A3, I2, create_nodes::create_array_of_nodes_and_triangles, marching_cubes::marching_cubes, mk2t::mk2t, trisurfup::update_triangles, uniform::h_uniform};

// create an interface (and its corresponding list/array of nodes/triangles from spherical harmonics)
pub fn create_interface_from_spherical_harmonic_dual(center: &D1, spherical_harmonic_coefficients: &D1, electrical_conductivity: Complex64, interface_id: usize, mesh_size: f64) -> (HashMap<usize, NodeDual>, HashMap<usize, TriangleDual>, D2, I2, Interface) {

    let box_size = problem_inputs::constants::INITIAL_BOX_SIZE;
    // create array of nodes/triangles
    let (array_of_nodes, array_of_triangles) = spherical_harmonic_mesh_dual(mesh_size, A2::from_shape_vec((2, 3), vec![-box_size, -box_size, -box_size, box_size, box_size, box_size]).unwrap(), 
        &center, &spherical_harmonic_coefficients);

    // create list of nodes/triangles
    let (list_of_nodes, list_of_triangles, interface) = 
        create_an_interface_from_array_of_nodes_no_normals_and_approximate_second_fundamental_form_dual(&array_of_nodes, &array_of_triangles, electrical_conductivity, interface_id);

    (list_of_nodes, list_of_triangles, array_of_nodes, array_of_triangles, interface)
}

pub fn update_spherical_harmonic_of_interface_dual(spherical_harmonic_coefficients: &D1, electrical_conductivity: Complex64, interface: &Interface, old_array_of_nodes: D2, old_array_of_triangles: I2) 
    -> (HashMap<usize, NodeDual>, HashMap<usize, TriangleDual>, D2, I2, Interface) {

    // iterate over array of nodes, which are ordered in terms of their ids
    let number_of_nodes_in_interface = interface.get_number_of_nodes();

    let new_array_of_nodes_m = Mutex::new(D2::zeros((number_of_nodes_in_interface, 3)));

    let nodes_to_consider = interface.get_nodes();
    let min_node_id = nodes_to_consider.iter().min().unwrap().to_owned();

    nodes_to_consider.into_par_iter().for_each(|node_id| {
        let current_node = old_array_of_nodes.slice(s![node_id - 1, ..]).to_owned();            
        let new_node = project_single_node_to_boundary_using_spherical_harmonics(current_node, spherical_harmonic_coefficients);

        // update
        let mut new_array_of_nodes_temp = new_array_of_nodes_m.lock().expect("new array of nodes is being used elsewhere");
        new_array_of_nodes_temp.slice_mut(s![node_id - min_node_id, ..]).assign(&new_node);
        drop(new_array_of_nodes_temp);
    });
    let new_array_of_nodes = new_array_of_nodes_m.into_inner().unwrap();

    // get shifted triangles
    let triangles_to_consider = interface.get_triangles();
    let number_of_triangles_in_interface = interface.get_number_of_triangles();
    let min_triangle_id = triangles_to_consider.iter().min().unwrap().to_owned();

    let mut new_array_of_triangles = old_array_of_triangles.slice(s![(min_triangle_id - 1)..(min_triangle_id + number_of_triangles_in_interface - 1),..]).to_owned();
    new_array_of_triangles = new_array_of_triangles - min_node_id + 1;

    // std::process::exit(0x0100);
    // create list of nodes/triangles
    let (list_of_nodes, list_of_triangles, interface) = 
        create_an_interface_from_array_of_nodes_no_normals_and_approximate_second_fundamental_form_dual(&new_array_of_nodes, &new_array_of_triangles, electrical_conductivity, interface.get_id());

    (list_of_nodes, list_of_triangles, new_array_of_nodes, old_array_of_triangles.clone(), interface)
}

pub fn update_center_of_interface_dual(center_shift: D1, electrical_conductivity: Complex64, interface: &Interface, old_array_of_nodes: D2, old_array_of_triangles: I2) 
    -> (HashMap<usize, NodeDual>, HashMap<usize, TriangleDual>, D2, I2, Interface) {

    // iterate over array of nodes, which are ordered in terms of their ids
    let number_of_nodes_in_interface = interface.get_number_of_nodes();

    let new_array_of_nodes_m = Mutex::new(D2::zeros((number_of_nodes_in_interface, 3)));

    let nodes_to_consider = interface.get_nodes();
    let min_node_id = nodes_to_consider.iter().min().unwrap().to_owned();

    nodes_to_consider.into_par_iter().for_each(|node_id| {
        let current_node = old_array_of_nodes.slice(s![node_id - 1, ..]).to_owned();            
        let new_node = current_node + &center_shift;

        // update
        let mut new_array_of_nodes_temp = new_array_of_nodes_m.lock().expect("new array of nodes is being used elsewhere");
        new_array_of_nodes_temp.slice_mut(s![node_id - min_node_id, ..]).assign(&new_node);
        drop(new_array_of_nodes_temp);
    });

    let new_array_of_nodes = new_array_of_nodes_m.into_inner().unwrap();

    // get shifted triangles
    let triangles_to_consider = interface.get_triangles();
    let number_of_triangles_in_interface = interface.get_number_of_triangles();
    let min_triangle_id = triangles_to_consider.iter().min().unwrap().to_owned();
    let mut new_array_of_triangles = old_array_of_triangles.slice(s![(min_triangle_id - 1)..(min_triangle_id + number_of_triangles_in_interface - 1),..]).to_owned();
    new_array_of_triangles = new_array_of_triangles - min_node_id + 1;

    // create list of nodes/triangles
    let (list_of_nodes, list_of_triangles, interface) = 
        create_an_interface_from_array_of_nodes_no_normals_and_approximate_second_fundamental_form_dual(&new_array_of_nodes, &new_array_of_triangles, electrical_conductivity, interface.get_id());

    (list_of_nodes, list_of_triangles, new_array_of_nodes, old_array_of_triangles.clone(), interface)
}

pub fn spherical_harmonic_mesh_dual(initial_edge_length: f64, bounding_box: A2, center: &D1, spherical_harmonic_coefficients: &D1) -> (D2, I2) {
    // fist create unit sphere mesh
    let sphere_center = A1::zeros(3);

    // create initial distribution in bounding box
    let x = A1::range(bounding_box[[0, 0]], bounding_box[[1, 0]], initial_edge_length);
    let y = A1::range(bounding_box[[0, 1]], bounding_box[[1, 1]], initial_edge_length);
    let z = A1::range(bounding_box[[0, 2]], bounding_box[[1, 2]], initial_edge_length);
    
    // first generate the triangulation of a sphere
    let sphere_params = A1::from_vec(vec![1.0]);
    let interface_signed_distance = find_pseudo_distance_function(1);
    let interface_normal_function = find_normal_function(1);

    let (x_vals, y_vals, z_vals, voxel_vals) = generate_grid(x, y, z, &sphere_params, &sphere_center, interface_signed_distance);

    // create isosurface
    // each column represents a node
    let triangles = marching_cubes(x_vals, y_vals, z_vals, voxel_vals, 0.0);

    // create nodes and triangles
    let (mut array_of_nodes, mut array_of_triangles) = create_array_of_nodes_and_triangles(triangles); 

    (array_of_nodes, array_of_triangles) = spread_nodes_via_distmesh(50, array_of_nodes, array_of_triangles, initial_edge_length, &sphere_params, &sphere_center, interface_signed_distance, interface_normal_function);

    // convert to duals (this is allowed as nothing yet depends on the parameters, we created a sphere)
    let mut array_of_nodes = real_matrix_to_dual(&array_of_nodes);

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
fn project_nodes_to_boundary(mut array_of_nodes: D2, spherical_harmonic_coefficients: &D1) -> D2 {
    
    // for each node, write it in spherical coordinates to get theta and phi
    array_of_nodes.axis_iter_mut(Axis(0)).par_bridge().for_each(|mut current_node| { // remember to do par_bridge.().for_each
        // let current_node = old_array_of_nodes.slice(s![node_iter,..]).to_owned();
        let new_node = project_single_node_to_boundary_using_spherical_harmonics(current_node.to_owned(), spherical_harmonic_coefficients);

        for i in 0..3 {
            current_node[i] = new_node[i].clone();
        }
    });


    // return the updated nodes
    array_of_nodes
}

// projects a point to the boundary of a spherical harmonic defined shape
pub(crate) fn project_single_node_to_boundary_using_spherical_harmonics(coordinate: D1, spherical_harmonic_coefficients: &D1) -> D1 {
    
    // let number_of_spherical_harmonic_expansions = sqrt(spherical_harmonic_coefficients.len() as f64) as usize; 
    let number_of_spherical_harmonic_expansions = NUMBER_OF_SPHERICAL_HARMONICS;
    let (r, theta, phi) = convert_to_spherical_coordinates(&coordinate);

    // compute the spherical harmonics at this theta and phi
    let cos_theta = (theta).cos();
    let spherical_harmonics = compute_spherical_harmonics_dual(cos_theta, phi, number_of_spherical_harmonic_expansions);

    // compute the correct radius using the spherical harmonics
    let mut true_radius = Dual::zero();
    let mut iter = 0;
    for n_iter in 0..=number_of_spherical_harmonic_expansions {
        let n = n_iter as i8;
        for m in -n..=n {
            let m_iter = (m + n) as usize;
            true_radius += spherical_harmonic_coefficients[iter].clone() * spherical_harmonics[n_iter][m_iter].clone();
            iter += 1;
        }
    }

    // take real part of radius
    // let new_radius = true_radius.re;
    let new_radius = true_radius;

    // scale new radius so that it is non-negative
    // let new_radius = libm::log(1.0 + libm::exp(new_radius));
    // let new_radius = 1.0 / (1.0 + libm::exp(-new_radius)); // if you also want to bound it above by 1
    
    // convert spherical coordinates back into euclidian
    let new_node = coordinate * new_radius  / r;
    new_node
}

fn convert_to_spherical_coordinates(x: &D1) -> (Dual, Dual, Dual) {
    let r = dual_l2_norm(x);
    if r.get_value().re.abs() < 1e-15 {
        return (r, Dual::zero(), Dual::zero()); // Not sure if this is correct
    }
    let theta =  (x[2].clone() / r.clone()).acos();
    let phi = atan2_dual(&x[1], &x[0]);
    return (r, theta, phi);
}

// code to create a single interface using only array of nodes/triangles data (only for interfaces without electrodes)
fn create_an_interface_from_array_of_nodes_no_normals_and_approximate_second_fundamental_form_dual(array_of_nodes: &D2, array_of_triangles: &I2, electric_conductivity: Complex64, interface_id: usize) 
    -> (HashMap<usize, NodeDual>, HashMap<usize, TriangleDual>, Interface) {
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
        let (area, triangle_normal_vector) = area_and_normal_with_arrays_dual(&node_a, &node_b, &node_c);

        // create instance of triangle
        let current_triangle = TriangleDual::dual_new(triangle_id, triangle_nodes.to_vec(), triangle_normal_vector, area);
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
    (1..number_of_nodes+1).into_iter().for_each(|node_id| {
        let coordinate = array_of_nodes.slice(s![node_id - 1, ..]).to_owned();
        let current_node = NodeDual::dual_new_from_array(node_id, coordinate, D1::zeros(3), None);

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
        let mut approximate_node_normal = D1::zeros(3);
        let triangles_to_check = triangles_each_node_is_on.get(&node_id).expect("this is somehow not on any triangle");
        for triangle_id in triangles_to_check {
            let triangle_temp =  list_of_triangles.get(triangle_id).expect("unable to find triangle");
            let triangle_normal = triangle_temp.get_normal_vector();
            // find the angle of the triangle at the vertex
            let incident_angle = triangle_temp.get_incident_angle(current_node, &list_of_nodes_clone);
            approximate_node_normal = approximate_node_normal + triangle_normal * incident_angle;
        }

        let norm = dual_l2_norm(&approximate_node_normal);
        approximate_node_normal = approximate_node_normal / norm;

        current_node.set_normal_vector(approximate_node_normal);

    });

    // now approximate second fundamental form
    let list_of_nodes_clone = list_of_nodes.clone();
    list_of_nodes.par_iter_mut().for_each(|(node_id, current_node)| {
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
        let mut matrix = D2::zeros((num_equations, 5));
        let mut b = D1::zeros(num_equations);
        for i in 0..num_equations {
            let neighbor_node = list_of_nodes_clone.get(&neighboring_nodes[i]).expect("unable to find node");
            let mut other_x = neighbor_node.get_coordinate();
            // translate everthing so that x is the origin
            other_x = other_x - &x; // this should now be independent of the centers


            // rotate the node
            other_x = mat_vec_mul(&rotation_matrix, &other_x);
            matrix[[i, 0]] = other_x[0].clone() * other_x[0].clone(); // x^2
            matrix[[i, 1]] = other_x[1].clone() * other_x[1].clone(); // y^2
            matrix[[i, 2]] = other_x[0].clone() * other_x[1].clone(); // xy
            matrix[[i, 3]] = other_x[0].clone(); // x
            matrix[[i, 4]] = other_x[1].clone(); // y
            b[i] = other_x[2].clone();  // z
        }
        
        let s;
        if num_equations > 5 {  // over determined system so use least squares
            s = solve_least_squares_dual(matrix, b);
        } else if num_equations == 5 {  // square system so use gaussian elimination
            s = gaussian_elimination_dual(matrix, b);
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
            let mut matrix = D2::zeros((num_equations, 5));
            let mut b = D1::zeros(num_equations);
            for i in 0..num_equations {
                let neighbor_node = list_of_nodes_clone.get(&bigger_neighboring_nodes[i]).expect("unable to find node");
                let mut other_x = neighbor_node.get_coordinate();
                // translate the node
                other_x = other_x - &x;
                // rotate the node
                other_x = mat_vec_mul(&rotation_matrix, &other_x);
                matrix[[i, 0]] = other_x[0].clone() * other_x[0].clone(); // x^2
                matrix[[i, 1]] = other_x[1].clone() * other_x[1].clone(); // y^2
                matrix[[i, 2]] = other_x[0].clone() * other_x[1].clone(); // xy
                matrix[[i, 3]] = other_x[0].clone(); // x
                matrix[[i, 4]] = other_x[1].clone(); // y
                b[i] = other_x[2].clone();  // z
            }

            if num_equations > 5 {  // over determined system so use least squares
                s = solve_least_squares_dual(matrix, b);
            } else if num_equations == 5 {  // square system so use gaussian elimination
                s = gaussian_elimination_dual(matrix, b);
            } else {
                println!("node id: {:?}", node_id);
                println!("nearby triangles: {:?}", nearby_triangles);
                println!("neighbors: {:?}", bigger_neighboring_nodes);
                panic!("something is wrong");
            }
        }

        // shape_tester.slice_mut(s![node_id - 1, ..]).assign(&s);
        let second_fundamental_form = D2::from_shape_vec((2, 2), vec![s[0].clone() * 2.0, s[2].clone(), s[2].clone(), s[1].clone() * 2.0]).expect("wrong dimensions when creating second fundamental form");
        current_node.set_second_fundamental_form(second_fundamental_form);
    });
    // construct interface
    let mut parent_interface = Interface::new(interface_id, electric_conductivity);
    let mut current_triangle_id = 1;
    (1..number_of_triangles + 1).into_iter().for_each(|_x|{
        let triangle_nodes = list_of_triangles.get(&current_triangle_id).unwrap().get_nodes();
        parent_interface.add_triangle(current_triangle_id, triangle_nodes);
        current_triangle_id += 1;
    });

    (list_of_nodes, list_of_triangles, parent_interface)
}

// We assume that the order of the nodes are so that the normal is outward pointing.
// Without information of the node normals, we have no way of checking if this is true. 
fn area_and_normal_with_arrays_dual(a: &D1, b: &D1, c: &D1) -> (Dual, D1) {
    let ab = b - a;
    let ac = c - a;
    let normal = dual_cross_product(&ab, &ac);   // not sure whether to use (ac, ab) or (ab, ac)
    let normal_norm = dual_l2_norm(&normal);
    let area = normal_norm.clone() / 2.;
    let normal_vector = normal / normal_norm;
    (area, normal_vector)
}

fn get_rotational_matrix(normal_x: &D1) -> D2 {
    // find the rotation matrix that makes n(x) equal to [0, 0, 1]
    let final_normal = D1::from_vec(vec![Dual::zero(), Dual::zero(), Dual::one()]);
    let mut v = dual_cross_product(&normal_x, &final_normal);
    let angle = dot_product(normal_x, &final_normal).acos();

    if dual_l2_norm(&v).value.re != 0.0 {
        let norm_of_v = dual_l2_norm(&v);
        v = v / norm_of_v;
    }
    let skew_v = skew_symmetric(&v);
    let v_as_2d_array = v.into_shape((1, 3)).unwrap();
    let rotation_matrix = D2::eye(3) * angle.cos() + ( matrix_multiply(&v_as_2d_array.t().to_owned(), &v_as_2d_array))* (-angle.cos() + 1.0) + skew_v * angle.sin();
    rotation_matrix
}

fn skew_symmetric(v: &D1) -> D2 {
    D2::from_shape_vec((3, 3), vec![Dual::zero(), -v[2].clone(), v[1].clone(), v[2].clone(), Dual::zero(), -v[0].clone(), -v[1].clone(), v[0].clone(), Dual::zero()]).expect("couldn't create matrix")
}

fn compute_spherical_harmonics_dual(cos_theta: Dual, phi: Dual, max_n: usize) -> Vec<Vec<Dual>> {
    let normalized_p_nm = compute_normalized_associated_legendre_functions(max_n, cos_theta);
    let mut spherical_harmonics = create_empty_multipole_vector(max_n);
    for n_iter in 0..=max_n {
        let n = n_iter as i8;
        for m in -n..=n {
            let m_abs = m.abs() as usize;
            let ephi = (phi.clone() * m as f64).cos() + (phi.clone() * m as f64).sin() * Complex64::i(); // cos(m phi) + i sin(m phi)

            // update value
            spherical_harmonics[n as usize][(m+n) as usize] = normalized_p_nm[n as usize][m_abs].clone() * ephi;
        }
    }

    spherical_harmonics
}

// returns Y_n^m(x) / e^im\phi = sqrt((n-|m|)! / (n+|m|)!) * P_n^m(x) for n = 0..=max_n and m = 0..=n 
fn compute_normalized_associated_legendre_functions(max_n: usize, x: Dual) -> Vec<Vec<Dual>> {
    let mut p = vec![vec![Dual::zero(); max_n + 1]; max_n + 1];

    // compute u
    let u = -((-x.clone() + 1.0) * (x.clone() + 1.0)).sqrt();

    // initialize the base case
    p[0][0] = Dual::one();

    // compute the values for m=0 to m=p
    for m in 0..=max_n {
        if m > 0 {
            p[m][m] = p[m - 1][m - 1].clone() * u.clone() * ((2 * m - 1) as f64 / (2 * m) as f64).sqrt();
        }
        if m < max_n {
            p[m+1][m] = x.clone() * p[m][m].clone() * ((2 * m + 1) as f64).sqrt();
        }
        for n in m + 2..=max_n {
            p[n][m] = (x.clone() * (2 * n - 1) as f64 * p[n - 1][m].clone() - p[n - 2][m].clone() * ((n + m - 1) as f64 * (n - m - 1) as f64).sqrt() ) / ((n - m) as f64 * (n + m) as f64).sqrt();
        }
    }

    // // Multiply by sqrt(2n + 1)
    // for n in 0..=max_n {
    //     for m in 0..=n {
    //         p[n][m] *= ((2 * n + 1) as f64).sqrt();
    //     }
    // }

    p
}

fn create_empty_multipole_vector(p: usize) -> Vec<Vec<Dual>> {
    let mut multipoles = Vec::new();
    for i in 0..=p { // iterate over the different Legendre polynomial degrees
        let mut multipoles_for_n = Vec::new();
        let n = i as i8;
        for _ in -n..=n {
            let val_for_m = Dual::zero();
            multipoles_for_n.push(val_for_m);
        }
        multipoles.push(multipoles_for_n);
    }
    multipoles
}

// fn display_matrix(matrix: D2) {
//     let num_col = matrix.shape()[0];
//     let num_row = matrix.shape()[1];

//     for i in 0..num_row {
//         for j in 0..num_col {
//             let dual = matrix[[j, i]].clone();
//             let val = dual.get_value();
//             let grad = dual.get_gradient();

//             println!("({:?}, {:?}): {:?} + {:?}i", i, j, val.re, val.im);

//             for k in 0..grad.len() {
//                 let g = grad[k];
//                 println!("\t{:?} + {:?}i", g.re, g.im)
//             }
//         }
//     }
//     println!("\n")
// }

// fn display_vector(vector: D1) {
//     for k in 0..vector.len() {
//         let dual = vector[k].clone();
//         let val = dual.get_value();
//         let grad = dual.get_gradient();
//         println!("{:?}: {:?} + {:?}i", k, val.re, val.im);
//         for k in 0..grad.len() {
//             let g = grad[k];
//             println!("\t{:?} + {:?}i", g.re, g.im)
//         }
//     }
//     println!("\n")
// }