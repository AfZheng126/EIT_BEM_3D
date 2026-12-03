use dual_numbers::{dot_product, dual::Dual, dual_cross_product, dual_l2_norm, mat_vec_mul, matrix_multiply};
use evaluate_integrals::geometric_method_nearby_integrate_integral;
use ndarray::prelude::*;
use utils::{rotate_surface_to_be_tangent, rotate_surface_to_be_tangent_for_near_interaction, skew_symmetric};

// private
mod evaluate_integrals;
mod side_map_table;
mod utils;
mod structures;
pub mod integrals;
// pub mod integrals_for_paper;

type A1 = Array1<f64>;
type D1 = Array1<Dual>;
type D2 = Array2<Dual>;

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
pub fn analytic_method_evaluate_near_singular_integral(x: &D1, normal_x: &D1, triangle: &D2, integral_type: usize, geometric_or_analytic: bool, second_fundamental_form: &D2) -> D2 {

    // println!("x = {:?}", x);
    // println!("nx = {:?}\n{:?}\n{:?}", &normal_x[0], &normal_x[1], &normal_x[2]);

    let print_data = false;

    let c;
    // let second_fundamental_form;
    let rotated_triangle;
    let triangle_permutation_vector;
    let rotated_normal_x;
    if integral_type == 0 && geometric_or_analytic {
        // rotate so that x is the origin, normal_x = [0, 0, 1], and then project triangle onto xy-plane
        let (new_triangle, permutation_vector, _first_rotation_matrix) = rotate_surface_to_be_tangent_for_near_interaction(x, triangle, normal_x);
        c = Dual::zero();
        rotated_triangle = new_triangle;
        triangle_permutation_vector = permutation_vector;
        rotated_normal_x = D1::from_vec(vec![Dual::zero(), Dual::zero(), Dual::one()]);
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
        c = x[2].clone();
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
    let mut final_weights = vec![Dual::zero(); number_of_gamma_nodes]; // sum of values of all integrals

    // first check if the origin is in the triangle
    if analytic_triangle.contains_origin() {
        let mut weights;
        if integral_type == 0 { // only Kernal
            if geometric_or_analytic {
                weights = geometric_method_nearby_integrate_integral(Vec::new(), Vec::new(), Dual::zero(), analytic_triangle.get_critical_radius(0), c.clone(), &rotated_normal_x, &interpolation_constants, &second_fundamental_form);
            } else {
                weights = integrate_kernal_analytically(Vec::new(), Vec::new(), Dual::zero(), analytic_triangle.get_critical_radius(0), c.clone(), &rotated_normal_x, &interpolation_constants);
            }
        } else if integral_type == 1 { // only green
            weights = integrate_green_analytically(Vec::new(), Vec::new(), Dual::zero(), analytic_triangle.get_critical_radius(0), c.clone(), &interpolation_constants);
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
                weights = geometric_method_nearby_integrate_integral(angle_signs, angle_bounds, analytic_triangle.get_critical_radius(i), analytic_triangle.get_critical_radius(i+1), c.clone(), &rotated_normal_x, &interpolation_constants, &second_fundamental_form);
            } else {
                weights = integrate_kernal_analytically(angle_signs, angle_bounds, analytic_triangle.get_critical_radius(i), analytic_triangle.get_critical_radius(i+1), c.clone(), &rotated_normal_x, &interpolation_constants);
            }
        } else if integral_type == 1 { // only green
            weights = integrate_green_analytically(angle_signs, angle_bounds, analytic_triangle.get_critical_radius(i), analytic_triangle.get_critical_radius(i+1), c.clone(), &interpolation_constants);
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
        let temp: Dual = gamma_weights[i].iter().sum();
        final_weights[i] = temp / (4.0 * PI);
    }

    if integral_type == 1 { // green is -1/4pi|x-y|
        for i in 0..number_of_gamma_nodes {
            final_weights[i] = - final_weights[i].clone();
        }
    }

    // if integral_type == 1 {
    //     println!("final weights: {:?}", final_weights);
    // }
    D2::from_shape_vec((1, number_of_gamma_nodes), final_weights).unwrap()
}

// assuming that the target node is the first row of the triangle
// the second fundamental form is a 2x2 matrix which is just the second order derivatives of the function whose graph is locally the manifold
pub fn geometric_method_evaluate_singular_integral(triangle: &D2, normal_x: &D1, triangle_permutation_vector: Vec<usize>, second_fundamental_form: &D2) -> D2 {
    // rotate to make normal_x be (0, 0, 1), V1 = (0, 0, 0), and V2 = (x, 0, 0)
    let (new_triangle, permutation_vector, second_rotation_matrix) = rotate_surface_to_be_tangent(triangle, normal_x);
    // let (new_triangle, permutation_vector, second_rotation_matrix) = rotate_surface_to_be_tangent2(triangle, normal_x);
    
    let mut new_triangle_permutation_vector = vec![0, 1, 2];
    for k in 0..3 {
        new_triangle_permutation_vector[k] = triangle_permutation_vector[permutation_vector[k]];
    }
    // println!("new triangle: {:?}, {:?}", &new_triangle, &permutation_vector);

    // get the orthogonal vectors to the normal
    let u1 = D1::from_vec(vec![Dual::one(), Dual::zero()]);
    let e1 = mat_vec_mul(&second_rotation_matrix.t().to_owned(), &u1);

    let u2 = D1::from_vec(vec![Dual::zero(), Dual::one()]);
    let e2 = mat_vec_mul(&second_rotation_matrix.t().to_owned(), &u2);

    // println!("e1: {:?}\ne2: {:?}", e1, e2);

    // calculate second fundamental form
    let k_11 = mat_vec_mul(second_fundamental_form, &e1);
    let k_11 = dot_product(&e1, &k_11);

    let k_12 = mat_vec_mul(second_fundamental_form, &e1);
    let k_12 = dot_product(&e2, &k_12);

    let k_22 = mat_vec_mul(second_fundamental_form, &e2);
    let k_22 = dot_product(&e2, &k_22);

    let second_fundamental_form = D2::from_shape_vec((2, 2), vec![k_11, k_12.clone(), k_12, k_22]).expect("unable to create second fundamental form");
    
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
pub fn rotate_triangle_onto_xy_plane(triangle: &D2, x: &D1, normal_x: &D1) -> (D2, D1, D1, D2, D1) {
    // println!("triangle: {:?}\nx: {:?}\nnormal: {:?}", triangle, x, normal_x);
    // first get the normal vector of the triangle
    let v1 = D1::from_vec(vec![triangle[[0, 0]].clone(), triangle[[0, 1]].clone(), triangle[[0, 2]].clone()]);
    let v2 = D1::from_vec(vec![triangle[[1, 0]].clone(), triangle[[1, 1]].clone(), triangle[[1, 2]].clone()]);
    let v3 = D1::from_vec(vec![triangle[[2, 0]].clone(), triangle[[2, 1]].clone(), triangle[[2, 2]].clone()]);
    
    let vector1 = v2 - &v1;
    let vector2 = v3 - v1;

    let mut normal = dual_cross_product(&vector1, &vector2);
    let n = dual_l2_norm(&normal);
    normal = normal / n;
    // println!("triangle normal: {:?}", normal);

    // find the rotation matrix
    let xy_normal = D1::from_vec(vec![Dual::zero(), Dual::zero(), Dual::one()]);
    let v = dual_cross_product(&normal, &xy_normal);
    let s = dual_l2_norm(&v);
    // println!("s: {:?}", s);
    let rotation_matrix;
    if s.value.re < 1e-15 {
        // triangle is already parallel to XY plane
        rotation_matrix = D2::eye(3);
    } else {
        let c = dot_product(&normal, &xy_normal);
        rotation_matrix = D2::eye(3) + skew_symmetric(&v) + matrix_multiply(&skew_symmetric(&v), &skew_symmetric(&v)) * (-c + 1.0) / s.powi(2);
    }
    // println!("rotation matrix: {:?}", rotation_matrix);
    let mut new_x = mat_vec_mul(&rotation_matrix, x);
    let new_normal_x = mat_vec_mul(&rotation_matrix, &normal_x); // normal is only changed by rotation, not translation
    let mut new_triangle = matrix_multiply(&rotation_matrix, &triangle.t().to_owned()).t().to_owned(); // each row is a point, so first transpose the triangle, then transpose the result to be consistent
    // println!("\nnew x: {:?}\nnew normal: {:?}\nnew triangle: {:?}", new_x, new_normal_x, new_triangle);

    let mut preimage_of_origin = D1::zeros(3);  // rotations doesn't shift the origin currently

    // now translate triangle to XY-axis
    let z_val = new_triangle[[0, 2]].clone();
    new_triangle.slice_mut(s![..,2]).assign(&D1::zeros(3));
    new_x[2] = new_x[2].clone() - z_val.clone();
    preimage_of_origin[2] = preimage_of_origin[2].clone() + z_val;
    // println!("\nnew x: {:?}\nnew normal: {:?}\nnew triangle: {:?}", new_x, new_normal_x, new_triangle);
    // now translate x to z-axis
    let shift_matrix = D2::from_shape_vec((3, 3), vec![new_x[0].clone(), new_x[1].clone(), Dual::zero(), 
        new_x[0].clone(), new_x[1].clone(), Dual::zero(), 
        new_x[0].clone(), new_x[1].clone(), Dual::zero()]).unwrap();
    new_triangle = new_triangle - shift_matrix;
    preimage_of_origin[0] = preimage_of_origin[0].clone() + new_x[0].clone();
    preimage_of_origin[1] = preimage_of_origin[1].clone() + new_x[1].clone();

    new_x[0] = Dual::zero();
    new_x[1] = Dual::zero();

    (new_triangle, new_x, new_normal_x, rotation_matrix, preimage_of_origin)
}