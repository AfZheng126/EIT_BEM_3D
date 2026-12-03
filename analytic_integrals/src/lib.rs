use evaluate_integrals::geometric_method_nearby_integrate_integral;
use ndarray::prelude::*;
use ndarray_stats::DeviationExt;
use utils::{cross_product, rotate_surface_to_be_tangent, rotate_surface_to_be_tangent_for_near_interaction, skew_symmetric};

// private
mod evaluate_integrals;
mod side_map_table;
mod utils;
mod structures;
mod integrals;
pub mod integrals_for_paper;

type A1 = Array1<f64>;
type A2 = Array2<f64>;

use std::f64::consts::PI;

use {
    evaluate_integrals::{integrate_green_analytically, integrate_kernal_analytically, geometric_method_integrate_integral}, 
    side_map_table::SIDE_TABLE, structures::AnalyticTriangle, utils::{get_intepolation_constants, is_positively_oriented}
};

// functions that starts the integration process
// analytic method for integrating near singular integrals (when x is not on the triangle for kernal, or any green)
// integral types:
// 0: only kernal
// 1: only green
// 2: kernal + green
// geometric or analytic: true == geometric, false == analytic
pub fn analytic_method_evaluate_near_singular_integral(x: &A1, normal_x: &A1, triangle: &A2, integral_type: usize, geometric_or_analytic: bool, second_fundamental_form: &A2) -> A2 {

    let print_data = false;

    let c;
    // let second_fundamental_form;
    let rotated_triangle;
    let triangle_permutation_vector;
    let rotated_normal_x;
    if integral_type == 0 && geometric_or_analytic {
        // rotate so that x is the origin, normal_x = [0, 0, 1], and then project triangle onto xy-plane
        let (new_triangle, permutation_vector, _first_rotation_matrix) = rotate_surface_to_be_tangent_for_near_interaction(x, triangle, normal_x);
        c = 0.0;
        rotated_triangle = new_triangle;
        triangle_permutation_vector = permutation_vector;
        rotated_normal_x = A1::from_vec(vec![0.0, 0.0, 1.0]);
        // get the orthogonal vectors to the normal
        // let u1 = A1::from_vec(vec![1., 0., 0.]);
        // let e1 = first_rotation_matrix.t().dot(&u1);

        // let u2 = A1::from_vec(vec![0., 1., 0.]);
        // let e2 = first_rotation_matrix.t().dot(&u2);

        // // calculate second fundamental form
        // let k_11 = shape_operator.dot(&e1);
        // let k_11 = e1.dot(&k_11);

        // let k_12 = shape_operator.dot(&e1);
        // let k_12 = e2.dot(&k_12);

        // let k_22 = shape_operator.dot(&e2);
        // let k_22 = e2.dot(&k_22);

        // second_fundamental_form = A2::from_shape_vec((2, 2), vec![k_11, k_12, k_12, k_22]).expect("unable to create second fundamental form");
    } else {
        // rotate so that x is on z-axis and triangle is on xy-plane
        let (triangle_temp, x, normal, _rotation_matrix, _preimage_of_origin) = rotate_triangle_onto_xy_plane(triangle, x, normal_x);
        c = x[2];
        rotated_normal_x = normal;

        // second_fundamental_form = A2::zeros((2, 2));

        // make first row the vertex with the smallest norm and that the triangle is positively oriented
        (rotated_triangle, triangle_permutation_vector) = is_positively_oriented(triangle_temp.clone());
    }

    if print_data {
        println!("c: {:?}, normal: {:?},\nnew_triangle: {:?}\nold triangle: {:?}\n second fundamental form: {:?}", c, rotated_normal_x, rotated_triangle, triangle, second_fundamental_form);
    }

    // create analytic triangle structure with new rotated triangle
    let analytic_triangle = AnalyticTriangle::new(rotated_triangle.clone());

    // always pretend gamma is linear, even if it is actually singular
    let number_of_gamma_nodes = 3;
    let interpolation_constants = get_intepolation_constants(&rotated_triangle);
    // let interpolation_constants = A2::eye(1);
    let mut gamma_weights = vec![Vec::new(); number_of_gamma_nodes]; // vector of values of all integrals
    let mut final_weights = vec![0.0; number_of_gamma_nodes]; // sum of values of all integrals

    // first check if the origin is in the triangle
    if analytic_triangle.contains_origin() {
        let mut weights;
        if integral_type == 0 { // only Kernal
            if geometric_or_analytic {
                weights = geometric_method_nearby_integrate_integral(Vec::new(), Vec::new(), 0.0, analytic_triangle.get_critical_radius(0), c, &rotated_normal_x, &interpolation_constants, &second_fundamental_form);
            } else {
                weights = integrate_kernal_analytically(Vec::new(), Vec::new(), 0.0, analytic_triangle.get_critical_radius(0), c, &rotated_normal_x, &interpolation_constants);
            }
        } else if integral_type == 1 { // only green
            weights = integrate_green_analytically(Vec::new(), Vec::new(), 0.0, analytic_triangle.get_critical_radius(0), c, &interpolation_constants);
        } else {
            panic!("integral type is not supported")
        }

        for i in 0..number_of_gamma_nodes {
            gamma_weights[i].append(&mut weights[triangle_permutation_vector[i]]);
        }
    }

    // iterate through the different regions in which theta is continuous in r
    let p = analytic_triangle.get_critical_points_order();
    let n = analytic_triangle.get_number_of_critical_points();

    // initial start is always [inactive, inactive, inactive]
    let mut activity = vec![-1, -1, -1];
    for i in 0..n-1 { // don't loop the last one as that one just makes all sides inactive
        let current_point = p[i];
        match current_point {
            0 | 1 | 2 => {
                if activity[SIDE_TABLE[current_point][0]] == 0 {
                    activity[SIDE_TABLE[current_point][0]] = 1;
                } else {
                    activity[SIDE_TABLE[current_point][0]] = - activity[SIDE_TABLE[current_point][0]];
                }
                if activity[SIDE_TABLE[current_point][1]] == 0 {
                    activity[SIDE_TABLE[current_point][1]] = 1;
                } else {
                    activity[SIDE_TABLE[current_point][1]] = - activity[SIDE_TABLE[current_point][1]];
                }
            },
            3 | 4| 5 => {
                if activity[SIDE_TABLE[current_point][0]] == -1 {
                    activity[SIDE_TABLE[current_point][0]] = 0;
                } else {
                    panic!("activity went wrong somewhere")
                }
            },
            _ => panic!("permutation vector has a problem")
        }

        // now decide the arccos and which signs to use
        let mut angle_bounds = Vec::new();
        let mut angle_signs = Vec::new();
    
        let mut last_sign = 0;
        let mut last_side = 0;
        let mut add_last = 0;
        let mut right_left_order = true;

        for side_number in 0..3 {
            let vertex = analytic_triangle.get_vertex(side_number);
            let projection = analytic_triangle.get_orthogonal_projection(side_number);
            if activity[side_number] == 1 {
                if vertex.get_right() == 0 {
                    // find which one to add
                    if right_left_order {
                        angle_signs.push(projection.get_right());
                    } else {
                        angle_signs.push(projection.get_left());
                    }
                } else {
                    angle_signs.push(vertex.get_right());
                }
                add_last = -1; // first edge has passed, no longer need to add the left side of a split edge last
                angle_bounds.push(projection);
                right_left_order = !right_left_order; // switch order for next edge
            } else if activity[side_number] == 0 {
                if add_last == 0 {
                    // add left side at the end if this is the first edge that is not inactive
                    last_sign = projection.get_left();
                    add_last = 1;
                    last_side = side_number;

                    angle_signs.push(projection.get_right());
                    angle_bounds.push(projection);
                    right_left_order = !right_left_order; // switch order for next edge
                } else {
                    // add both left and right of projection point
                    if right_left_order {
                        angle_signs.push(projection.get_right());
                        angle_bounds.push(projection);
                        angle_signs.push(projection.get_left());
                        angle_bounds.push(projection);
                    } else {
                        angle_signs.push(projection.get_left());
                        angle_bounds.push(projection);
                        angle_signs.push(projection.get_right());
                        angle_bounds.push(projection);
                    }
                    // added two points, so don't change order
                }
            } else {
                // do nothing as edge is inactive
            }
        }
        if add_last == 1 {
            angle_signs.push(last_sign);
            angle_bounds.push(analytic_triangle.get_orthogonal_projection(last_side));
            right_left_order = !right_left_order;
        }
        if right_left_order == false {
            panic!("something went wrong")
        }

        if print_data {
            println!("angle signs: {:?}\nangle_bounds: {:?}\nradius: [{:?}, {:?}]\n", angle_signs, angle_bounds, analytic_triangle.get_critical_radius(i), analytic_triangle.get_critical_radius(i+1));
        }

        let mut weights;
        if integral_type == 0 { // only kernal
            if geometric_or_analytic {
                weights = geometric_method_nearby_integrate_integral(angle_signs, angle_bounds, analytic_triangle.get_critical_radius(i), analytic_triangle.get_critical_radius(i+1), c, &rotated_normal_x, &interpolation_constants, &second_fundamental_form);
            } else {
                weights = integrate_kernal_analytically(angle_signs, angle_bounds, analytic_triangle.get_critical_radius(i), analytic_triangle.get_critical_radius(i+1), c, &rotated_normal_x, &interpolation_constants);
            }
        } else if integral_type == 1 { // only green
            weights = integrate_green_analytically(angle_signs, angle_bounds, analytic_triangle.get_critical_radius(i), analytic_triangle.get_critical_radius(i+1), c, &interpolation_constants);
        } else {
            panic!("integral type not supported")
        }

        if print_data {
            println!("weights: {:?}, triangle permutation vector: {:?}", weights, triangle_permutation_vector);
        }
        for k in 0..number_of_gamma_nodes {
            gamma_weights[k].append(&mut weights[triangle_permutation_vector[k]]);
        }
    }

    for i in 0..number_of_gamma_nodes {
        // let temp = compensated_summation(&gamma_weights[i]);
        let temp: f64 = gamma_weights[i].iter().sum();
        final_weights[i] = temp / (4.0 * PI);
    }

    if integral_type == 1 { // green is -1/4pi|x-y|
        for i in 0..number_of_gamma_nodes {
            final_weights[i] = - final_weights[i];
        }
    }

    // if integral_type == 1 {
    //     println!("final weights: {:?}", final_weights);
    // }
    A2::from_shape_vec((1, number_of_gamma_nodes), final_weights).unwrap()
}

// assuming that the target node is the first row of the triangle
// the second fundamental form is a 2x2 matrix which is just the second order derivatives of the function whose graph is locally the manifold
pub fn geometric_method_evaluate_singular_integral(triangle: &A2, normal_x: &A1, triangle_permutation_vector: Vec<usize>, second_fundamental_form: &A2) -> A2 {
    // rotate to make normal_x be (0, 0, 1), V1 = (0, 0, 0), and V2 = (x, 0, 0)
    let (new_triangle, permutation_vector, second_rotation_matrix) = rotate_surface_to_be_tangent(triangle, normal_x);
    // let (new_triangle, permutation_vector, second_rotation_matrix) = rotate_surface_to_be_tangent2(triangle, normal_x);
    
    let mut new_triangle_permutation_vector = vec![0, 1, 2];
    for k in 0..3 {
        new_triangle_permutation_vector[k] = triangle_permutation_vector[permutation_vector[k]];
    }
    // println!("new triangle: {:?}, {:?}", &new_triangle, &permutation_vector);

    // get the orthogonal vectors to the normal
    let u1 = A1::from_vec(vec![1., 0.]);
    let e1 = second_rotation_matrix.t().dot(&u1);

    let u2 = A1::from_vec(vec![0., 1.]);
    let e2 = second_rotation_matrix.t().dot(&u2);

    // println!("e1: {:?}\ne2: {:?}", e1, e2);

    // calculate second fundamental form
    let k_11 = second_fundamental_form.dot(&e1);
    let k_11 = e1.dot(&k_11);

    let k_12 = second_fundamental_form.dot(&e1);
    let k_12 = e2.dot(&k_12);

    let k_22 = second_fundamental_form.dot(&e2);
    let k_22 = e2.dot(&k_22);

    let second_fundamental_form = A2::from_shape_vec((2, 2), vec![k_11, k_12, k_12, k_22]).expect("unable to create second fundamental form");
    
    // println!("rotational matrices:\n{:?}\n{:?}", first_rotation_matrix, second_rotation_matrix);
    // println!("second fundamental form: {:?}", second_fundamental_form);
    // std::process::exit(0x0100);
    
    // integrate analytically
    let gamma_weights = geometric_method_integrate_integral(&new_triangle, 2, &second_fundamental_form, new_triangle_permutation_vector);
    - gamma_weights / 2.

    // let gamma_weights = centroid_method_integrate_integral(&new_triangle, permutation_vector);
    // gamma_weights
}

// triangle: each row is a point
// rotates so that x is on the z-axis and the triangle is on the xy-plane
pub fn rotate_triangle_onto_xy_plane(triangle: &A2, x: &A1, normal_x: &A1) -> (A2, A1, A1, A2, A1) {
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
    let new_normal_x = rotation_matrix.dot(normal_x); // normal is only changed by rotation, not translation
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
    let shift_matrix = A2::from_shape_vec((3, 3), vec![new_x[0], new_x[1], 0.0, new_x[0], new_x[1], 0.0, new_x[0], new_x[1], 0.0]).unwrap();
    new_triangle = new_triangle - shift_matrix;
    preimage_of_origin[0] = preimage_of_origin[0] + new_x[0];
    preimage_of_origin[1] = preimage_of_origin[1] + new_x[1];

    new_x[0] = 0.0;
    new_x[1] = 0.0;

    (new_triangle, new_x, new_normal_x, rotation_matrix, preimage_of_origin)
}