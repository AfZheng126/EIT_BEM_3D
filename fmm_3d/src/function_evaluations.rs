use std::collections::HashMap;

use analytic_integrals::{analytic_method_evaluate_near_singular_integral, geometric_method_evaluate_singular_integral};
use ndarray_stats::DeviationExt;
use ndarray::s;

use structures::{node::Node, triangle::Triangle, utils::cross_product, A1, A2};

// computes Kernal and Green weights, doesn't add them together with the correct contact impedance scaling
pub(crate) fn evaluate_near_interaction(node: &Node, triangle: &Triangle, list_of_nodes: &HashMap<usize, Node>) -> (A2, A2) {
    // let node_id = node.get_id();

    // let mut node_temp = node.clone();
    // let is_close = node_temp.add_nearby_triangle_unmutable(triangle, 0.0005, list_of_nodes);
    let is_close = node.close_to(triangle);

    let (x, normal, triangle_coordinates) = change_node_info_to_matrix(&node, triangle, list_of_nodes);
    let kernal_gamma_weights;
    let green_gamma_weights;

    // two regions
    if triangle.contains_node(node.get_id()) {                                  // singular region
        
        // evaluate kernal via duffy transform
        // data for Duffy method
        // let number_of_gauss_legendre_nodes = crate::constants::NUMBER_OF_GAUSS_LEGENDRE_NODES;
        // let (nodes, weights) = crate::create_collocation_matrix::gauss_legendre_nodes::get_gauss_legendre_nodes(number_of_gauss_legendre_nodes);
        // let (gauss_legendre_x_nodes, gauss_legendre_y_nodes) = crate::utils::meshgrid(nodes.clone(), nodes);
        // let number_of_gamma_nodes = 3; // linear interpolation of gamma
        // let jacobian = 2.0 * triangle.get_area();
        // let distance_matrix = triangle.unmutable_get_dist(&node.get_coordinate(), list_of_nodes);
        // let mapping_matrix = triangle.unmutable_get_coordinates(list_of_nodes);
        // let (triangle_permutation_vector, mut mapping_matrix) = crate::utils::change_triangle_info_for_duffy_method(mapping_matrix, &distance_matrix);
        // let inverse = A2::from_shape_vec((3, 3), vec![-1., -1., 1., 0., 1., 0., 1., 0., 0.]).unwrap();
        // mapping_matrix = mapping_matrix.t().dot(&inverse);
        // kernal_gamma_weights = jacobian * crate::create_collocation_matrix::evaluate_kernal::integrate_kernal_with_duffy(&triangle.get_normal_vector(), &node, &gauss_legendre_x_nodes, &gauss_legendre_y_nodes, &weights, number_of_gauss_legendre_nodes, 
        //     &mapping_matrix, &distance_matrix, true, number_of_gamma_nodes, triangle_permutation_vector);

        // evaluate kernal via geometric method
        // println!("old normal: {:?}", node.get_normal_vector());
        let (normal_x, triangle, triangle_permutation_vector) = change_node_info_for_geometric_method(&node, triangle, list_of_nodes);
        let second_fundamental_form = node.get_second_fundamental_form();

        kernal_gamma_weights = geometric_method_evaluate_singular_integral(&triangle, &normal_x, triangle_permutation_vector, &second_fundamental_form);
        // set kernal to zero
        // kernal_gamma_weights = A2::zeros((1, 3));

        green_gamma_weights = analytic_method_evaluate_near_singular_integral(&x, &normal, &triangle_coordinates, 1, false, &second_fundamental_form);        
        // set green to zero
        // green_gamma_weights = A2::zeros((1, 3));

    } else if is_close {     // near singular region
        // evaluate shape operator at the projection of x onto the boundary

        let second_fundamental_form = A2::eye(2);
        kernal_gamma_weights = analytic_method_evaluate_near_singular_integral(&x, &normal, &triangle_coordinates, 0, false, &second_fundamental_form);

        // find the preimage of the origin
        // let preimage_of_origin = rotate_triangle_onto_xy_plane(&triangle_coordinates, &x);
        // let shape_operator = get_shape_operator(triangle.get_nodes()[0], &preimage_of_origin, nodes_on_each_interface, problem_inputs);
        // node id is to check which interface we are looking at (in this case, it is the interface the triangle lives on)

        // need to fix (fix the new geometric method for near singular and then also consider when x and Delta are on the same interface or not)

        // evaluate kernal analytically
        // kernal_gamma_weights = analytic_method_evaluate_near_singular_integral(&x, &normal, &triangle_coordinates, 0, false, &shape_operator);
        // set kernal to zero
        // kernal_gamma_weights = A2::zeros((1, 3));

        green_gamma_weights = analytic_method_evaluate_near_singular_integral(&x, &normal, &triangle_coordinates, 1, false, &second_fundamental_form);
        // set green to zero
        // green_gamma_weights = A2::zeros((1, 3));

        // let jacobian = 2.0 * triangle.get_area();

        // kernal_gamma_weights = jacobian * quadrature_integration::integrate_with_quadrature::calculate_kernal_integral_with_quadrature(triangle, list_of_nodes, &node, 3);
        // green_gamma_weights = jacobian * quadrature_integration::integrate_with_quadrature::calculate_green_integral_with_quadrature(triangle, list_of_nodes, &node, 3);
    } else {
        // let jacobian = 2.0 * triangle.get_area();

        // kernal_gamma_weights = jacobian * quadrature_integration::integrate_with_quadrature::calculate_kernal_integral_with_quadrature(triangle, list_of_nodes, &node, 3);
        // green_gamma_weights = jacobian * quadrature_integration::integrate_with_quadrature::calculate_green_integral_with_quadrature(triangle, list_of_nodes, &node, 3);

        kernal_gamma_weights = analytic_method_evaluate_near_singular_integral(&x, &normal, &triangle_coordinates, 0, false, &A2::eye(2));
        green_gamma_weights = analytic_method_evaluate_near_singular_integral(&x, &normal, &triangle_coordinates, 1, false, &A2::eye(2));
    }

    (kernal_gamma_weights, green_gamma_weights)
}

fn change_node_info_to_matrix(current_node: &Node, current_triangle: &Triangle, list_of_nodes: &HashMap<usize, Node>) -> (A1, A1, A2) {
    let x = current_node.get_coordinate();
    let normal = current_node.get_normal_vector();
    let triangle_nodes = current_triangle.get_nodes();

    let v1 = list_of_nodes.get(&triangle_nodes[0]).expect("cannot find node").get_coordinate();
    let v2 = list_of_nodes.get(&triangle_nodes[1]).expect("cannot find node").get_coordinate();
    let v3 = list_of_nodes.get(&triangle_nodes[2]).expect("cannot find node").get_coordinate();
    let triangle = A2::from_shape_vec((3, 3), vec![v1[0], v1[1], v1[2], v2[0], v2[1], v2[2], v3[0], v3[1], v3[2]]).unwrap();
    (x, normal, triangle)
}

fn change_node_info_for_geometric_method(current_node: &Node, current_triangle: &Triangle, list_of_nodes: &HashMap<usize, Node>) -> (A1, A2, Vec<usize>) {
    let node_id = current_node.get_id();
    let normal = current_node.get_normal_vector();
    let triangle_nodes = current_triangle.get_nodes();

    let triangle_permutation_vector;
    // permute so that v1 is the target
    if triangle_nodes[1] == node_id {
        triangle_permutation_vector = vec![1, 0, 2];
    } else if triangle_nodes[2] == node_id {
        triangle_permutation_vector = vec![2, 1, 0];
    } else {
        triangle_permutation_vector = vec![0, 1, 2];
    }

    // the vectors are so that V1 is the node
    let v1 = list_of_nodes.get(&triangle_nodes[triangle_permutation_vector[0]]).unwrap().get_coordinate();
    let v2 = list_of_nodes.get(&triangle_nodes[triangle_permutation_vector[1]]).unwrap().get_coordinate();
    let v3 = list_of_nodes.get(&triangle_nodes[triangle_permutation_vector[2]]).unwrap().get_coordinate();
    let triangle = A2::from_shape_vec((3, 3), vec![v1[0], v1[1], v1[2], v2[0], v2[1], v2[2], v3[0], v3[1], v3[2]]).unwrap();
    
    (normal, triangle, triangle_permutation_vector)
}

// triangle: each row is a point
#[allow(dead_code)]
fn rotate_triangle_onto_xy_plane(triangle: &A2, x: &A1) -> A1 {
    // println!("triangle: {:?}\nx: {:?}\nnormal: {:?}", triangle, x, normal_x);
    // first get the normal vector of the triangle
    let v1 = A1::from_vec(vec![triangle[[0, 0]], triangle[[0, 1]], triangle[[0, 2]]]);
    let v2 = A1::from_vec(vec![triangle[[1, 0]], triangle[[1, 1]], triangle[[1, 2]]]);
    let v3 = A1::from_vec(vec![triangle[[2, 0]], triangle[[2, 1]], triangle[[2, 2]]]);
    let zero = A1::zeros(3);
    
    let vector1 = v2 - &v1;
    let vector2 = v3 - &v1;

    let mut normal = cross_product(&vector1, &vector2);
    let n = normal.l2_dist(&zero).unwrap();
    normal = normal / n;
    // println!("triangle normal: {:?}, n: {:?}", normal, n);

    // find the rotation matrix
    let xy_normal = A1::from_vec(vec![0., 0., 1.]);
    let v = cross_product(&normal, &xy_normal);
    let s = v.l2_dist(&zero).expect("unable to compute l2 norm");
    // println!("s: {:?}", s);
    let rotation_matrix;
    if s < 1e-15 {
        // triangle is already parallel to XY plane
        rotation_matrix = A2::eye(3);
    } else {
        let c = normal.dot(&xy_normal);
        rotation_matrix = A2::eye(3) + skew_symmetric(&v) + skew_symmetric(&v).dot(&skew_symmetric(&v)) * (1.0 - c)/s.powi(2);
    }
    // println!("rotation matrix: {:?}", rotation_matrix);
    let mut new_x = rotation_matrix.dot(x);
    let mut new_triangle = rotation_matrix.dot(&triangle.t()).t().to_owned(); // each row is a point, so first transpose the triangle, then transpose the result to be consistent
    // println!("\nnew x: {:?}\nnew normal: {:?}\nnew triangle: {:?}", new_x, new_normal_x, new_triangle);

    let mut preimage_of_origin = A1::zeros(3);  // rotations doesn't shift the origin currently

    // now translate triangle to XY-axis
    let z_val = new_triangle[[0, 2]];
    new_triangle.slice_mut(s![..,2]).assign(&A1::zeros(3));
    new_x[2] = new_x[2] - z_val;
    preimage_of_origin[2] = preimage_of_origin[2] + z_val;
    // println!("\nnew x: {:?}\nnew normal: {:?}\nnew triangle: {:?}", new_x, new_normal_x, new_triangle);
    
    // now translate x to z-axis
    preimage_of_origin[0] = preimage_of_origin[0] + new_x[0];
    preimage_of_origin[1] = preimage_of_origin[1] + new_x[1];

    new_x[0] = 0.0;
    new_x[1] = 0.0;
    // println!("\nnew x: {:?}\nnew normal: {:?}\nnew triangle: {:?}", new_x, new_normal_x, new_triangle);

    // std::process::exit(0x0100);
    preimage_of_origin
}

fn skew_symmetric(v: &A1) -> A2 {
    A2::from_shape_vec((3, 3), vec![0.0, -v[2], v[1], v[2], 0.0, -v[0], -v[1], v[0], 0.0]).expect("couldn't create matrix")
}