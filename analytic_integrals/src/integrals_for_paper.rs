use std::f64::consts::PI;

use libm::{atan2, sin};
use ndarray::{s, Zip};
use ndarray_stats::DeviationExt;

use crate::{integrals::{integrate_j0, integrate_jx, integrate_jy}, rotate_triangle_onto_xy_plane, A1, A2};

use super::{integrals::{geometric_xx, geometric_yy, geometric_xxy, geometric_xyy, geometric_xxx, geometric_yyy, integrate_i0, integrate_ix, integrate_iy, integrate_ixx, integrate_iyy, integrate_ixy}, side_map_table::SIDE_TABLE, structures::{AnalyticTriangle, ProjectionPoint}, utils::{get_theta_2, is_positively_oriented, rotate_surface_to_be_tangent}};

pub fn evaluate_integral_analytically_for_paper(x: &A1, normal: &A1, triangle: &A2, integral_type: usize, _second_fundamental_form: &A2) -> (A1, A1, A2, f64) {
    // first perform transformations and create analytic triangles
    // this transformation doesn't change the order of the vertices
    let (triangle, x, normal, _rotation_matrix, _preimage_of_origin) = rotate_triangle_onto_xy_plane(triangle, x, normal);
    let c = x[2];

    // make first row the vertex with the smallest norm and that the triangle is positively oriented
    let (triangle, _triangle_permutation_vector) = is_positively_oriented(triangle.clone());

    // save this triangle
    let new_triangle = triangle.clone();
    let new_x = x.clone();
    let new_normal = normal.clone();
    // println!("new triangle: {:?}\nnew x: {:?}\nnew normal: {:?}", triangle, new_x, new_normal);

    // create analytic triangle
    let analytic_triangle = AnalyticTriangle::new(triangle.clone());
    
    // ordered in the original triangle, not the permuted triangle
    let mut values_to_sum = Vec::new();
    
    // first check if the origin is in the triangle
    if analytic_triangle.contains_origin() {
        // println!("integrating starting at origin");
        let mut weights;
        if integral_type == 0 {
            weights = integrate_only_kernal(Vec::new(), Vec::new(), 0.0, analytic_triangle.get_critical_radius(0), c, &normal);
        } else if integral_type == 1 {
            weights = integrate_kernal_x(Vec::new(), Vec::new(), 0.0, analytic_triangle.get_critical_radius(0), c, &normal);
        } else if integral_type == 2 {
            weights = integrate_kernal_y(Vec::new(), Vec::new(), 0.0, analytic_triangle.get_critical_radius(0), c, &normal);
        } else {  
            panic!("integral type not supported")
        }

        values_to_sum.append(&mut weights);
    }

    // interate through the different regions in which theta is continuous
    let critical_points_order = analytic_triangle.get_critical_points_order();    

    let n = analytic_triangle.get_number_of_critical_points();
    // initial start is always [inactive, inactive, inactive]
    let mut activity = vec![-1, -1, -1];

    for i in 0..n-1 { // don't loop the last one as that one just makes all sides inactive

        /* Example: activity is currently of the form
        [active, inactive, active]
        if we hit v2, so d1+ changes to d2( + or - [one of them])
             hence, we get [inactive, active, active]
        if we hit d2, then integral splits to become
              [active, split, active]

        if we hit a vertex, inactive and active switch, but split always becomes active (what if two vertex have same radius?)
        if we hit projection, inactive becomes split (it will always be initially inactive)
        */

        // check what is the current type
        let current_point = critical_points_order[i];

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
            3 | 4 | 5 => {
                if activity[SIDE_TABLE[current_point][0]] == -1 {
                    activity[SIDE_TABLE[current_point][0]] = 0;
                } else {
                    println!("triangle: {:?}", &triangle);
                    println!("vertex 1: {:?}\nvertex2: {:?}\nvertex 3: {:?}", analytic_triangle.get_vertex(0), analytic_triangle.get_vertex(1), analytic_triangle.get_vertex(2));
                    println!("projection points 1: {:?} \nprojection points 2: {:?}\nprojection points 3: {:?}", analytic_triangle.get_orthogonal_projection(0), analytic_triangle.get_orthogonal_projection(1), analytic_triangle.get_orthogonal_projection(2));
                    println!("current point: {:?}", current_point);
                    println!("activity: {:?}", &activity);
                    println!("critical point order: {:?}", &critical_points_order);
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
                // add only one side of projection point, which is the right side and NOT the left side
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
                    // println!("adding left last");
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

        let mut weights;
        if integral_type == 0 {
            weights = integrate_only_kernal(angle_signs, angle_bounds, analytic_triangle.get_critical_radius(i), analytic_triangle.get_critical_radius(i+1), c, &normal);
        } else if integral_type == 1 {
            weights = integrate_kernal_x(angle_signs, angle_bounds, analytic_triangle.get_critical_radius(i), analytic_triangle.get_critical_radius(i+1), c, &normal);
        } else if integral_type == 2 {
            weights = integrate_kernal_y(angle_signs, angle_bounds, analytic_triangle.get_critical_radius(i), analytic_triangle.get_critical_radius(i+1), c, &normal);
        } else {
            panic!("integral type not supported")
        }
        values_to_sum.append(&mut weights);
    }

    let mut final_val = values_to_sum.iter().sum();

    // divide by the 4 pi
    final_val = final_val / (4.0 * PI);
    
    (new_x, new_normal, new_triangle, final_val)
}

pub(crate) fn integrate_only_kernal(angle_signs: Vec<i8>, angle_bounds: Vec<&ProjectionPoint>, radius_start: f64, radius_end: f64, c:f64, normal: &A1) -> Vec<f64> {
    let n = angle_signs.len();

    // check that n is even
    if (n % 2) != 0 {
        panic!("number of boundaries is not even.")
    }

    let mut integral_vals = Vec::new();

    if n == 0 {
        // println!("integrating around origin ------------------------");
        // integrate from 0 to 2 pi
        let phi_start = PI/2.;
        let d_norm_start = 0.0;
        let sign_start = -1.0;
        // this makes phi - arccos(0) = 0

        let phi_end = 3.*PI / 2.;
        let d_norm_end = 0.0;
        let sign_end = 1.0;
        // this makes phi + arccos(0) = 2pi

        let i1_val = integrate_i0(phi_end, phi_start, c, radius_end, radius_start, d_norm_end, d_norm_start, sign_end, sign_start);
        let i2_val = integrate_ix(phi_end, phi_start, c, radius_end, radius_start, d_norm_end, d_norm_start, sign_end, sign_start);
        let i3_val = integrate_iy(phi_end, phi_start, c, radius_end, radius_start, d_norm_end, d_norm_start, sign_end, sign_start);

        // println!("d norm start: {:?}, phi start: {:?}, sign start: {:?}\nd norm end: {:?}, phi end: {:?}, sign end: {:?}\nradius start: {:?}, radius end: {:?}\nc: {:?}\ni1: {:?}\ti2: {:?}\ti3: {:?}\ni4: {:?}\ti5: {:?}\ti6: {:?}", 
        //         d_norm_start, phi_start, sign_start, d_norm_end, phi_end, sign_end, radius_start, radius_end, &c, i1_val, i2_val, i3_val, i4_val, i5_val, i6_val);

        let i1 = c * normal[2] * i1_val;
        let i2 = - normal[0] * i2_val;
        let i3 = - normal[1] * i3_val;
        integral_vals = vec![i1, i2, i3];
    } else {
        let n2 = n / 2;
        for k in 0..n2 {
            // println!("new region---------------------------------");
            let d_start = angle_bounds.get(2*k).unwrap().to_owned();
            let phi_start = d_start.get_angle();
            let d_norm_start = d_start.get_norm();
            let sign_start = angle_signs.get(2*k).unwrap().to_owned() as f64; // 1.0 or -1.0

            let d_end = angle_bounds.get(2*k + 1).unwrap().to_owned();
            let phi_end = d_end.get_angle();
            let d_norm_end = d_end.get_norm();
            let sign_end = angle_signs.get(2*k + 1).unwrap().to_owned() as f64; // 1.0 or -1.0

            let i1_val = integrate_i0(phi_end, phi_start, c, radius_end, radius_start, d_norm_end, d_norm_start, sign_end, sign_start);
            let i2_val = integrate_ix(phi_end, phi_start, c, radius_end, radius_start, d_norm_end, d_norm_start, sign_end, sign_start);
            let i3_val = integrate_iy(phi_end, phi_start, c, radius_end, radius_start, d_norm_end, d_norm_start, sign_end, sign_start);

            // println!("d norm start: {:?}, phi start: {:?}, sign start: {:?}\nd norm end: {:?}, phi end: {:?}, sign end: {:?}\nradius start: {:?}, radius end: {:?}\nc: {:?}\ni1: {:?}\ti2: {:?}\ti3: {:?}\ni4: {:?}\ti5: {:?}\ti6: {:?}", 
            //         d_norm_start, phi_start, sign_start, d_norm_end, phi_end, sign_end, radius_start, radius_end, &c, i1_val, i2_val, i3_val, i4_val, i5_val, i6_val);

            let i1 = c * normal[2] * i1_val;
            let i2 = - normal[0] * i2_val;
            let i3 = - normal[1] * i3_val;
            integral_vals.append(&mut vec![i1, i2, i3]);
        }
    }
    integral_vals
}

pub(crate) fn integrate_kernal_x(angle_signs: Vec<i8>, angle_bounds: Vec<&ProjectionPoint>, radius_start: f64, radius_end: f64, c:f64, normal: &A1) -> Vec<f64> {
    let n = angle_signs.len();

    // check that n is even
    if (n % 2) != 0 {
        panic!("number of boundaries is not even.")
    }

    let mut integral_vals = Vec::new();

    if n == 0 {
        // println!("integrating around origin ------------------------");
        // integrate from 0 to 2 pi
        let phi_start = PI/2.;
        let d_norm_start = 0.0;
        let sign_start = -1.0;
        // this makes phi - arccos(0) = 0

        let phi_end = 3.*PI / 2.;
        let d_norm_end = 0.0;
        let sign_end = 1.0;
        // this makes phi + arccos(0) = 2pi

        let i2_val = integrate_ix(phi_end, phi_start, c, radius_end, radius_start, d_norm_end, d_norm_start, sign_end, sign_start);
        let i4_val = integrate_ixx(phi_end, phi_start, c, radius_end, radius_start, d_norm_end, d_norm_start, sign_end, sign_start);
        let i6_val = integrate_ixy(phi_end, phi_start, c, radius_end, radius_start, d_norm_end, d_norm_start, sign_end, sign_start);

        // println!("d norm start: {:?}, phi start: {:?}, sign start: {:?}\nd norm end: {:?}, phi end: {:?}, sign end: {:?}\nradius start: {:?}, radius end: {:?}\nc: {:?}\ni1: {:?}\ti2: {:?}\ti3: {:?}\ni4: {:?}\ti5: {:?}\ti6: {:?}", 
        //         d_norm_start, phi_start, sign_start, d_norm_end, phi_end, sign_end, radius_start, radius_end, &c, i1_val, i2_val, i3_val, i4_val, i5_val, i6_val);
        
        let i2 = c* normal[2] * i2_val;
        let i4 = - normal[0] * i4_val;
        let i6 = - normal[1] * i6_val; 
        integral_vals.append(&mut vec![i2, i4, i6]);
    } else {
        let n2 = n / 2;
        for k in 0..n2 {
            // println!("new region---------------------------------");
            let d_start = angle_bounds.get(2*k).unwrap().to_owned();
            let phi_start = d_start.get_angle();
            let d_norm_start = d_start.get_norm();
            let sign_start = angle_signs.get(2*k).unwrap().to_owned() as f64; // 1.0 or -1.0

            let d_end = angle_bounds.get(2*k + 1).unwrap().to_owned();
            let phi_end = d_end.get_angle();
            let d_norm_end = d_end.get_norm();
            let sign_end = angle_signs.get(2*k + 1).unwrap().to_owned() as f64; // 1.0 or -1.0

            let i2_val = integrate_ix(phi_end, phi_start, c, radius_end, radius_start, d_norm_end, d_norm_start, sign_end, sign_start);
            let i4_val = integrate_ixx(phi_end, phi_start, c, radius_end, radius_start, d_norm_end, d_norm_start, sign_end, sign_start);
            let i6_val = integrate_ixy(phi_end, phi_start, c, radius_end, radius_start, d_norm_end, d_norm_start, sign_end, sign_start);

            // println!("d norm start: {:?}, phi start: {:?}, sign start: {:?}\nd norm end: {:?}, phi end: {:?}, sign end: {:?}\nradius start: {:?}, radius end: {:?}\nc: {:?}\ni1: {:?}\ti2: {:?}\ti3: {:?}\ni4: {:?}\ti5: {:?}\ti6: {:?}", 
            //         d_norm_start, phi_start, sign_start, d_norm_end, phi_end, sign_end, radius_start, radius_end, &c, i1_val, i2_val, i3_val, i4_val, i5_val, i6_val);

            let i2 = c* normal[2] * i2_val;
            let i4 = - normal[0] * i4_val;
            let i6 = - normal[1] * i6_val; 
            integral_vals.append(&mut vec![i2, i4, i6]);
        }
    }
    integral_vals
}

pub(crate) fn integrate_kernal_y(angle_signs: Vec<i8>, angle_bounds: Vec<&ProjectionPoint>, radius_start: f64, radius_end: f64, c:f64, normal: &A1) -> Vec<f64> {
    let n = angle_signs.len();

    // check that n is even
    if (n % 2) != 0 {
        panic!("number of boundaries is not even.")
    }

    let mut integral_vals = Vec::new();

    if n == 0 {
        // println!("integrating around origin ------------------------");
        // integrate from 0 to 2 pi
        let phi_start = PI/2.;
        let d_norm_start = 0.0;
        let sign_start = -1.0;
        // this makes phi - arccos(0) = 0

        let phi_end = 3.*PI / 2.;
        let d_norm_end = 0.0;
        let sign_end = 1.0;
        // this makes phi + arccos(0) = 2pi

        let i3_val = integrate_iy(phi_end, phi_start, c, radius_end, radius_start, d_norm_end, d_norm_start, sign_end, sign_start);
        let i5_val = integrate_iyy(phi_end, phi_start, c, radius_end, radius_start, d_norm_end, d_norm_start, sign_end, sign_start);
        let i6_val = integrate_ixy(phi_end, phi_start, c, radius_end, radius_start, d_norm_end, d_norm_start, sign_end, sign_start);

        // println!("d norm start: {:?}, phi start: {:?}, sign start: {:?}\nd norm end: {:?}, phi end: {:?}, sign end: {:?}\nradius start: {:?}, radius end: {:?}\nc: {:?}\ni1: {:?}\ti2: {:?}\ti3: {:?}\ni4: {:?}\ti5: {:?}\ti6: {:?}", 
        //         d_norm_start, phi_start, sign_start, d_norm_end, phi_end, sign_end, radius_start, radius_end, &c, i1_val, i2_val, i3_val, i4_val, i5_val, i6_val);
        
        let i3 = c * normal[2] * i3_val;
        let i5 = - normal[1] * i5_val;
        let i6 = - normal[0] * i6_val;
        integral_vals.append(&mut vec![i3, i5, i6]);
    } else {
        let n2 = n / 2;
        for k in 0..n2 {
            // println!("new region---------------------------------");
            let d_start = angle_bounds.get(2*k).unwrap().to_owned();
            let phi_start = d_start.get_angle();
            let d_norm_start = d_start.get_norm();
            let sign_start = angle_signs.get(2*k).unwrap().to_owned() as f64; // 1.0 or -1.0

            let d_end = angle_bounds.get(2*k + 1).unwrap().to_owned();
            let phi_end = d_end.get_angle();
            let d_norm_end = d_end.get_norm();
            let sign_end = angle_signs.get(2*k + 1).unwrap().to_owned() as f64; // 1.0 or -1.0

            let i3_val = integrate_iy(phi_end, phi_start, c, radius_end, radius_start, d_norm_end, d_norm_start, sign_end, sign_start);
            let i5_val = integrate_iyy(phi_end, phi_start, c, radius_end, radius_start, d_norm_end, d_norm_start, sign_end, sign_start);
            let i6_val = integrate_ixy(phi_end, phi_start, c, radius_end, radius_start, d_norm_end, d_norm_start, sign_end, sign_start);

            // println!("d norm start: {:?}, phi start: {:?}, sign start: {:?}\nd norm end: {:?}, phi end: {:?}, sign end: {:?}\nradius start: {:?}, radius end: {:?}\nc: {:?}\ni3: {:?}\ti5: {:?}\ni6: {:?}", 
            //         d_norm_start, phi_start, sign_start, d_norm_end, phi_end, sign_end, radius_start, radius_end, &c, i3_val, i5_val, i6_val);

            let i3 = c * normal[2] * i3_val;
            let i5 = - normal[1] * i5_val;
            let i6 = - normal[0] * i6_val; 
            integral_vals.append(&mut vec![i3, i5, i6]);
        }
    }
    integral_vals
}

// pub(crate) fn integrate_kernal_with_duffy(triangle_normal: &A1, node_coordinate: &A1, node_normal: &A1, gauss_legendre_x_nodes:&A2, gauss_legendre_y_nodes:&A2, weights: &A2, number_of_nodes: usize, mapping_matrix: &A2, distance_matrix: &A2, mut a1: f64, mut a2: f64) -> (f64, f64, f64) {
//     // define how far the node is from the singularity node on the triangle
//     let zero = A1::zeros(3);
//     let d1 = distance_matrix.index_axis(Axis(0), 0).l2_dist(&zero).expect("could not compute l2 distance when calculating kernal");
//     let d2 = distance_matrix.index_axis(Axis(0), 1).l2_dist(&zero).expect("could not compute l2 distance when calculating kernal");
//     let d3 = distance_matrix.index_axis(Axis(0), 2).l2_dist(&zero).expect("could not compute l2 distance when calculating kernal");
//     let d = vec![d1, d2, d3];
//     let max_omega = d.into_iter().max_by(|a, b| a.total_cmp(b)).ok_or_else(|| 1.0).expect("max omega is 0");
//     // find the best a1 and a2 (kind of best)
//     if a1 != 0.0 {
//         // based on max omega, change other parameters
//         if max_omega > 0.7 {
//             // if triangle is large, then 
//             a1 = 0.409 - 0.37*max_omega;
//             // a1 = 0.40 - 0.37 * max_omega;
//             // a1 = 0.36;
//         } else if max_omega > 0.1 {
//             // not sure if linear relation is the best
//             // a1 = 0.40 - 0.37 * max_omega;
//             a1 = 0.409 - 0.37 * max_omega;
//             // a1 = 0.36;
//         } else if max_omega > 0.05 {
//             a1 = 0.418 - 0.55 * max_omega;
//             // a1 = 1.0;
//         } else if max_omega > 0.01 {
//             a1 = 0.4187 - 0.62 * max_omega;
//         } else {
//             // if max_omega is very small (<0.01) just set the integral to 0
//             a1 = 1.0;
//         }
//         if a1 < 0.0 {
//             a1 = 0.1;
//         }

//         a2 = a1 + 0.1;
//         if a2 > 1.0 {
//             a2 = 1.0;
//         }
//     }

//     // calculate Kvals
//     let mut k_vals = A2::zeros((number_of_nodes, number_of_nodes));
//     Zip::from(&mut k_vals).and(gauss_legendre_x_nodes).and(gauss_legendre_y_nodes).for_each(|k, s1, s2| {
//         *k = calculate_kernal_with_duffy(*s1, *s2, node_coordinate, node_normal, &triangle_normal, &mapping_matrix, max_omega, a1, a2);
//     });

//     // let mut l1_vals = A2::zeros((number_of_nodes, number_of_nodes));
//     // Zip::from(&mut l1_vals).and(gauss_legendre_x_nodes).for_each(|k, s1| {
//     //     *k = 1.0 - s1;          // 1 - s - t
//     // });

//     let mut l2_vals = A2::zeros((number_of_nodes, number_of_nodes));
//     Zip::from(&mut l2_vals).and(gauss_legendre_x_nodes).and(gauss_legendre_y_nodes).for_each(|k, s1, s2| {
//         let simplex_point = duffy_transform(arr1(&[*s1, *s2, 0.0]));
//         let original_points = affine_transform(simplex_point, mapping_matrix);
//         *k = original_points[0]; // x
//     });

//     let mut l3_vals = A2::zeros((number_of_nodes, number_of_nodes));
//     Zip::from(&mut l3_vals).and(gauss_legendre_x_nodes).and(gauss_legendre_y_nodes).for_each(|k, s1, s2| {
//         let simplex_point = duffy_transform(arr1(&[*s1, *s2, 0.0]));
//         let original_points = affine_transform(simplex_point, mapping_matrix);
//         *k = original_points[1]; // y
//     });
    
//     // integrate to get weights
//     // let w1 = weights * &k_vals * l1_vals;
//     let w2 = weights * &k_vals * l2_vals;
//     let w3 = weights * &k_vals * l3_vals;
//     // let sum_of_weights = vec![w1.sum(), w2.sum(), w3.sum()];
//     // A2::from_shape_vec((1, 3), sum_of_weights).unwrap()

//     let w = weights * &k_vals;
//     // println!("W: {:?}, W1 + W2 + W3: {:?}", w.sum(), w1.sum() + w2.sum() + w3.sum());
//     (w.sum(), w2.sum(), w3.sum())

// }

// // calculate kernal function using Duffy transform when the kernal is the normal derivative of the Green's function in 3D
// fn calculate_kernal_with_duffy(s1: f64, s2: f64, node_coordinate: &A1, node_normal: &A1, triangle_normal_vector: &A1, mapping_matrix: &A2, max_omega: f64, a1: f64, a2: f64) -> f64 {
//     // println!("duffy");
    
//     // first map points back to original triangle
//     let simplex_point = duffy_transform(A1::from_vec(vec![s1,s2, 0.0]));

//     let original_points = affine_transform(simplex_point, mapping_matrix);

//     // look at how far the node is from the gauss legendre point
//     let d = node_coordinate - &original_points;
//     let alpha:f64;
//     let omega = d.l2_dist(&A1::zeros(3)).unwrap() / max_omega;

//     let a3;
//     if a1 == a2 {
//         a3 = a1;
//     } else {
//         a3 = 1.0/(a2 - a1);
//     } 

//     if omega < a1 {
//         alpha = 0.0;
//     } else if (omega >= a1) && (omega < a2) {
//         alpha = 1. - exp(1.0 + 1.0/((a3*(omega - a1)).powi(2) - 1.0));
//     } else {
//         alpha = 1.0;
//     }
//     let true_normal_vector = node_normal;
//     let normal_vector = alpha * true_normal_vector + (1.0 - alpha) * triangle_normal_vector;

//     // evaluate Kernal
//     let result = (&d.dot(&normal_vector) * s1) / (4.0*PI*((&d.mapv(|d| d.powi(2))).sum()).powf(1.5));
//     result
// }

// Geometric Method for paper
pub fn geometric_integrate_singular(triangle: &A2, normal_x: &A1, second_fundamental_form: &A2, triangle_permutation_vector: Vec<usize>, integral_type: usize) -> f64 {
    // rotate to make normal_x be (0, 0, 1), V1 = (0, 0, 0), and V2 = (x, 0, 0)
    let (new_triangle, permutation_vector, _first_rotation_matrix) = rotate_surface_to_be_tangent(triangle, normal_x);
    let mut new_triangle_permutation_vector = vec![0, 1, 2];
    for k in 0..3 {
        new_triangle_permutation_vector[k] = triangle_permutation_vector[permutation_vector[k]];
    }
    // println!("new triangle: {:?}, {:?}", &new_triangle, &permutation_vector);
    
    // integrate analytically
    let val = evaluate_singular_integral_geometrically(&new_triangle, &second_fundamental_form, integral_type);

    - val / 2.
}

// Geometric Method for algorithm
pub fn evaluate_singular_integral_geometrically(triangle: &A2, second_fundamental_form: &A2, integral_type: usize) -> f64 {

    let mut final_value = Vec::new();

    // calculate values needed for integral
    let theta_end = atan2(triangle[[2, 1]], triangle[[2, 0]]);
    let theta_2 = get_theta_2(triangle);
    if theta_2 == 0.0 {
        panic!("theta 2 should not be 0 as the triangle is not degenerate")
    }
    let vertex_2_norm = triangle.slice(s![1,..]).l2_dist(&A1::zeros(3)).unwrap();

    // evaluate integrals
    let mut weights = integrate_integral_geometrically(theta_2, theta_end, vertex_2_norm, second_fundamental_form, integral_type);
    final_value.append(&mut weights);

    // sum up all the values
    let mut val = final_value.iter().sum();

    // divide by the 4 pi
    val = val / (4.0 * PI);

    val
}

// integrate in radius and then in theta for the singular integrals using the second fundamental form
pub(crate) fn integrate_integral_geometrically(theta_2: f64, theta_end: f64, vertex_2_norm: f64, second_fundamental_form: &A2, method: usize) -> Vec<f64> {

    let mut integral_values = Vec::new();

    let sin_theta_2 = sin(theta_2);
    let vertex_2_norm_squared = vertex_2_norm.powi(2);
    let sin_theta_2_squared = sin_theta_2.powi(2);
    
    let i1_val = geometric_xx(theta_2, theta_end);
    let i2_val = geometric_yy(theta_2, theta_end);
    let i3_val = geometric_xxy(theta_2, theta_end);
    let i4_val = geometric_xyy(theta_2, theta_end);
    let i5_val = geometric_xxx(theta_2, theta_end);
    let i6_val = geometric_yyy(theta_2, theta_end);
    
    if method == 0 {
        // integrate only kernal
        let i1 = second_fundamental_form[[0, 0]] * vertex_2_norm * sin_theta_2 * i1_val;
        let i2 = second_fundamental_form[[1, 1]] * vertex_2_norm * sin_theta_2 * i2_val;
        integral_values.append(&mut vec![i1, i2]);
    } else if method == 1 {
        // integrate kernal * x
        let i4 = 0.5 * second_fundamental_form[[1, 1]] * vertex_2_norm_squared * sin_theta_2_squared * i4_val;
        let i5 = 0.5 * second_fundamental_form[[0, 0]] * vertex_2_norm_squared * sin_theta_2_squared * i5_val;
        integral_values.append(&mut vec![i4, i5]);
    } else if method == 2 {
        // integrate kernal * y
        let i3 = 0.5 * second_fundamental_form[[0, 0]] * vertex_2_norm_squared * sin_theta_2_squared * i3_val;
        let i6 = 0.5 * second_fundamental_form[[1, 1]] * vertex_2_norm_squared * sin_theta_2_squared * i6_val;
        integral_values.append(&mut vec![i3, i6]);
    } else {
        panic!("method not available")
    }
    integral_values
}


// Integrate of (Green * interpolation polynomial)
pub fn evaluate_green_analytically_for_paper(x: &A1, normal: &A1, triangle: &A2, integral_type: usize, _second_fundamental_form: &A2) -> (A1, A1, A2, f64) {    
    // first perform transformations and create analytic triangles
    // this transformation doesn't change the order of the vertices
    let (triangle, x, normal, _rotation_matrix, _preimage_of_origin) = rotate_triangle_onto_xy_plane(triangle, x, normal);
    let c = x[2];

    // make first row the vertex with the smallest norm and that the triangle is positively oriented
    let (triangle, _triangle_permutation_vector) = is_positively_oriented(triangle.clone());

    // save this triangle
    let new_triangle = triangle.clone();
    let new_x = x.clone();
    let new_normal = normal.clone();
    // println!("new triangle: {:?}\nnew x: {:?}\nnew normal: {:?}", triangle, new_x, new_normal);

    // create analytic triangle
    let analytic_triangle = AnalyticTriangle::new(triangle.clone());
    
    // ordered in the original triangle, not the permuted triangle
    let mut values_to_sum = Vec::new();
    
    // first check if the origin is in the triangle
    if analytic_triangle.contains_origin() {
        // println!("integrating starting at origin");
        let mut weights;
        if integral_type == 0 {
            weights = integrate_only_green(Vec::new(), Vec::new(), 0.0, analytic_triangle.get_critical_radius(0), c);
        } else if integral_type == 1 {
            weights = integrate_green_x(Vec::new(), Vec::new(), 0.0, analytic_triangle.get_critical_radius(0), c);
        } else if integral_type == 2 {
            weights = integrate_green_y(Vec::new(), Vec::new(), 0.0, analytic_triangle.get_critical_radius(0), c);
        } else {  
            panic!("integral type not supported")
        }

        values_to_sum.append(&mut weights);
    }
    
    // interate through the different regions in which theta is continuous
    let critical_points_order = analytic_triangle.get_critical_points_order();    

    let n = analytic_triangle.get_number_of_critical_points();
    // initial start is always [inactive, inactive, inactive]
    let mut activity = vec![-1, -1, -1];

    for i in 0..n-1 { // don't loop the last one as that one just makes all sides inactive

        /* Example: activity is currently of the form
        [active, inactive, active]
        if we hit v2, so d1+ changes to d2( + or - [one of them])
             hence, we get [inactive, active, active]
        if we hit d2, then integral splits to become
              [active, split, active]

        if we hit a vertex, inactive and active switch, but split always becomes active (what if two vertex have same radius?)
        if we hit projection, inactive becomes split (it will always be initially inactive)
        */

        // check what is the current type
        let current_point = critical_points_order[i];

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
            3 | 4 | 5 => {
                if activity[SIDE_TABLE[current_point][0]] == -1 {
                    activity[SIDE_TABLE[current_point][0]] = 0;
                } else {
                    println!("triangle: {:?}", &triangle);
                    println!("vertex 1: {:?}\nvertex2: {:?}\nvertex 3: {:?}", analytic_triangle.get_vertex(0), analytic_triangle.get_vertex(1), analytic_triangle.get_vertex(2));
                    println!("projection points 1: {:?} \nprojection points 2: {:?}\nprojection points 3: {:?}", analytic_triangle.get_orthogonal_projection(0), analytic_triangle.get_orthogonal_projection(1), analytic_triangle.get_orthogonal_projection(2));
                    println!("current point: {:?}", current_point);
                    println!("activity: {:?}", &activity);
                    println!("critical point order: {:?}", &critical_points_order);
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
                // add only one side of projection point, which is the right side and NOT the left side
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
                    // println!("adding left last");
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

        let mut weights;
        if integral_type == 0 {
            weights = integrate_only_green(angle_signs, angle_bounds, analytic_triangle.get_critical_radius(i), analytic_triangle.get_critical_radius(i+1), c);
        } else if integral_type == 1 {
            weights = integrate_green_x(angle_signs, angle_bounds, analytic_triangle.get_critical_radius(i), analytic_triangle.get_critical_radius(i+1), c);
        } else if integral_type == 2 {
            weights = integrate_kernal_y(angle_signs, angle_bounds, analytic_triangle.get_critical_radius(i), analytic_triangle.get_critical_radius(i+1), c, &normal);
        } else {
            panic!("integral type not supported")
        }
        values_to_sum.append(&mut weights);
    }

    let mut final_val = values_to_sum.iter().sum();

    // divide by the - 4 pi
    final_val =  -1.0 * final_val / (4.0 * PI);
    
    (new_x, new_normal, new_triangle, final_val)
}

fn integrate_only_green(angle_signs: Vec<i8>, angle_bounds: Vec<&ProjectionPoint>, radius_start: f64, radius_end: f64, c:f64) -> Vec<f64> {
    let n = angle_signs.len();

    // check that n is even
    if (n % 2) != 0 {
        panic!("number of boundaries is not even.")
    }

    let mut integral_vals = Vec::new();
    
    if n == 0 {
        // integrate from 0 to 2 pi
        let phi_start = PI/2.;
        let d_norm_start = 0.0;
        let sign_start = -1.0;
        // this makes phi - arccos(0) = 0

        let phi_end = 3.*PI / 2.;
        let d_norm_end = 0.0;
        let sign_end = 1.0;
        // this makes phi + arccos(0) = 2pi

        let j0_val = integrate_j0(phi_end, phi_start, c, radius_end, radius_start, d_norm_end, d_norm_start, sign_end, sign_start);
        // let jx_val = integrate_jx(phi_end, phi_start, c, radius_end, radius_start, d_norm_end, d_norm_start, sign_end, sign_start);
        // let jy_val = integrate_jy(phi_end, phi_start, c, radius_end, radius_start, d_norm_end, d_norm_start, sign_end, sign_start);

        // if !j1_val.is_finite() || !j2_val.is_finite() || !j3_val.is_finite() {
        //     println!("d norm start: {:?}, phi start: {:?}, sign start: {:?}\nd norm end: {:?}, phi end: {:?}, sign end: {:?}\nradius start: {:?}, radius end: {:?}\nc: {:?}\nj1: {:?}\tj2: {:?}\tj3: {:?}", 
        //         d_norm_start, phi_start, sign_start, d_norm_end, phi_end, sign_end, radius_start, radius_end, &c, j1_val, j2_val, j3_val);
        //     panic!("something is not finite");
        // }

        integral_vals = vec![j0_val];
    } else {
        let n2 = n / 2;
        for k in 0..n2 {
            let d_start = angle_bounds.get(2*k).unwrap().to_owned();
            let phi_start = d_start.get_angle();
            let d_norm_start = d_start.get_norm();
            let sign_start = angle_signs.get(2*k).unwrap().to_owned() as f64; // 1.0 or -1.0

            let d_end = angle_bounds.get(2*k + 1).unwrap().to_owned();
            let phi_end = d_end.get_angle();
            let d_norm_end = d_end.get_norm();
            let sign_end = angle_signs.get(2*k + 1).unwrap().to_owned() as f64; // 1.0 or -1.0

            let j0_val = integrate_j0(phi_end, phi_start, c, radius_end, radius_start, d_norm_end, d_norm_start, sign_end, sign_start);
            // let jx_val = integrate_jx(phi_end, phi_start, c, radius_end, radius_start, d_norm_end, d_norm_start, sign_end, sign_start);
            // let jy_val = integrate_jy(phi_end, phi_start, c, radius_end, radius_start, d_norm_end, d_norm_start, sign_end, sign_start);
            
            integral_vals.push(j0_val);
        }

    }
    integral_vals
}

fn integrate_green_x(angle_signs: Vec<i8>, angle_bounds: Vec<&ProjectionPoint>, radius_start: f64, radius_end: f64, c:f64) -> Vec<f64> {
    let n = angle_signs.len();

    // check that n is even
    if (n % 2) != 0 {
        panic!("number of boundaries is not even.")
    }

    let mut integral_vals = Vec::new();
    
    if n == 0 {
        // integrate from 0 to 2 pi
        let phi_start = PI/2.;
        let d_norm_start = 0.0;
        let sign_start = -1.0;
        // this makes phi - arccos(0) = 0

        let phi_end = 3.*PI / 2.;
        let d_norm_end = 0.0;
        let sign_end = 1.0;
        // this makes phi + arccos(0) = 2pi

        // let j0_val = integrate_j0(phi_end, phi_start, c, radius_end, radius_start, d_norm_end, d_norm_start, sign_end, sign_start);
        let jx_val = integrate_jx(phi_end, phi_start, c, radius_end, radius_start, d_norm_end, d_norm_start, sign_end, sign_start);
        // let jy_val = integrate_jy(phi_end, phi_start, c, radius_end, radius_start, d_norm_end, d_norm_start, sign_end, sign_start);

        // if !j1_val.is_finite() || !j2_val.is_finite() || !j3_val.is_finite() {
        //     println!("d norm start: {:?}, phi start: {:?}, sign start: {:?}\nd norm end: {:?}, phi end: {:?}, sign end: {:?}\nradius start: {:?}, radius end: {:?}\nc: {:?}\nj1: {:?}\tj2: {:?}\tj3: {:?}", 
        //         d_norm_start, phi_start, sign_start, d_norm_end, phi_end, sign_end, radius_start, radius_end, &c, j1_val, j2_val, j3_val);
        //     panic!("something is not finite");
        // }

        integral_vals = vec![jx_val];
    } else {
        let n2 = n / 2;
        for k in 0..n2 {
            let d_start = angle_bounds.get(2*k).unwrap().to_owned();
            let phi_start = d_start.get_angle();
            let d_norm_start = d_start.get_norm();
            let sign_start = angle_signs.get(2*k).unwrap().to_owned() as f64; // 1.0 or -1.0

            let d_end = angle_bounds.get(2*k + 1).unwrap().to_owned();
            let phi_end = d_end.get_angle();
            let d_norm_end = d_end.get_norm();
            let sign_end = angle_signs.get(2*k + 1).unwrap().to_owned() as f64; // 1.0 or -1.0

            // let j0_val = integrate_j0(phi_end, phi_start, c, radius_end, radius_start, d_norm_end, d_norm_start, sign_end, sign_start);
            let jx_val = integrate_jx(phi_end, phi_start, c, radius_end, radius_start, d_norm_end, d_norm_start, sign_end, sign_start);
            // let jy_val = integrate_jy(phi_end, phi_start, c, radius_end, radius_start, d_norm_end, d_norm_start, sign_end, sign_start);
            
            integral_vals.push(jx_val);
        }

    }
    integral_vals
}

fn integrate_green_y(angle_signs: Vec<i8>, angle_bounds: Vec<&ProjectionPoint>, radius_start: f64, radius_end: f64, c:f64) -> Vec<f64> {
    let n = angle_signs.len();

    // check that n is even
    if (n % 2) != 0 {
        panic!("number of boundaries is not even.")
    }

    let mut integral_vals = Vec::new();
    
    if n == 0 {
        // integrate from 0 to 2 pi
        let phi_start = PI/2.;
        let d_norm_start = 0.0;
        let sign_start = -1.0;
        // this makes phi - arccos(0) = 0

        let phi_end = 3.*PI / 2.;
        let d_norm_end = 0.0;
        let sign_end = 1.0;
        // this makes phi + arccos(0) = 2pi

        // let j0_val = integrate_j0(phi_end, phi_start, c, radius_end, radius_start, d_norm_end, d_norm_start, sign_end, sign_start);
        // let jx_val = integrate_jx(phi_end, phi_start, c, radius_end, radius_start, d_norm_end, d_norm_start, sign_end, sign_start);
        let jy_val = integrate_jy(phi_end, phi_start, c, radius_end, radius_start, d_norm_end, d_norm_start, sign_end, sign_start);

        // if !j1_val.is_finite() || !j2_val.is_finite() || !j3_val.is_finite() {
        //     println!("d norm start: {:?}, phi start: {:?}, sign start: {:?}\nd norm end: {:?}, phi end: {:?}, sign end: {:?}\nradius start: {:?}, radius end: {:?}\nc: {:?}\nj1: {:?}\tj2: {:?}\tj3: {:?}", 
        //         d_norm_start, phi_start, sign_start, d_norm_end, phi_end, sign_end, radius_start, radius_end, &c, j1_val, j2_val, j3_val);
        //     panic!("something is not finite");
        // }

        integral_vals = vec![jy_val];
    } else {
        let n2 = n / 2;
        for k in 0..n2 {
            let d_start = angle_bounds.get(2*k).unwrap().to_owned();
            let phi_start = d_start.get_angle();
            let d_norm_start = d_start.get_norm();
            let sign_start = angle_signs.get(2*k).unwrap().to_owned() as f64; // 1.0 or -1.0

            let d_end = angle_bounds.get(2*k + 1).unwrap().to_owned();
            let phi_end = d_end.get_angle();
            let d_norm_end = d_end.get_norm();
            let sign_end = angle_signs.get(2*k + 1).unwrap().to_owned() as f64; // 1.0 or -1.0

            // let j0_val = integrate_j0(phi_end, phi_start, c, radius_end, radius_start, d_norm_end, d_norm_start, sign_end, sign_start);
            // let jx_val = integrate_jx(phi_end, phi_start, c, radius_end, radius_start, d_norm_end, d_norm_start, sign_end, sign_start);
            let jy_val = integrate_jy(phi_end, phi_start, c, radius_end, radius_start, d_norm_end, d_norm_start, sign_end, sign_start);
            
            integral_vals.push(jy_val);
        }

    }
    integral_vals
}


// Duffy Method
pub fn integrate_kernal_with_duffy(x: &A1, gauss_legendre_x_nodes:&A2, gauss_legendre_y_nodes:&A2, weights: &A2, number_of_nodes: usize, mapping_matrix: &A2) -> (f64, f64, f64) {

    // calculate Kvals
    let mut k_vals = A2::zeros((number_of_nodes, number_of_nodes));
    Zip::from(&mut k_vals).and(gauss_legendre_x_nodes).and(gauss_legendre_y_nodes).for_each(|k, s1, s2| {
        *k = compute_green_with_duffy(*s1, *s2, x, &mapping_matrix);
    });

    let mut l1_vals = A2::zeros((number_of_nodes, number_of_nodes));
    Zip::from(&mut l1_vals).and(gauss_legendre_x_nodes).for_each(|k, s1| {
        *k = 1.0 - s1;          // 1 - s - t
    });

    let mut l2_vals = A2::zeros((number_of_nodes, number_of_nodes));
    Zip::from(&mut l2_vals).and(gauss_legendre_x_nodes).and(gauss_legendre_y_nodes).for_each(|k, s1, s2| {
        let simplex_point = duffy_transform(A1::from_vec(vec![*s1, *s2, 0.0]));
        let original_points = affine_transform(simplex_point, mapping_matrix);
        *k = original_points[0]; // x
    });

    let mut l3_vals = A2::zeros((number_of_nodes, number_of_nodes));
    Zip::from(&mut l3_vals).and(gauss_legendre_x_nodes).and(gauss_legendre_y_nodes).for_each(|k, s1, s2| {
        let simplex_point = duffy_transform(A1::from_vec(vec![*s1, *s2, 0.0]));
        let original_points = affine_transform(simplex_point, mapping_matrix);
        *k = original_points[1]; // y
    });
    
    // integrate to get weights
    // let w1 = weights * &k_vals * l1_vals;
    let w2 = weights * &k_vals * l2_vals;
    let w3 = weights * &k_vals * l3_vals;
    // let sum_of_weights = vec![w1.sum(), w2.sum(), w3.sum()];
    // A2::from_shape_vec((1, 3), sum_of_weights).unwrap()

    let w = weights * &k_vals;
    // println!("W: {:?}, W1 + W2 + W3: {:?}", w.sum(), w1.sum() + w2.sum() + w3.sum());
    (w.sum(), w2.sum(), w3.sum())

}

// calculate kernal function using Duffy transform when the kernal is the normal derivative of the Green's function in 3D
fn compute_green_with_duffy(s1: f64, s2: f64, x: &A1, mapping_matrix: &A2) -> f64 {
    // println!("duffy");
    // first map points back to original triangle
    let simplex_point = duffy_transform(A1::from_vec(vec![s1,s2, 0.0]));

    let original_points = affine_transform(simplex_point, mapping_matrix);

    // look at how far the node is from the gauss legendre point
    let d = x - &original_points;

    // evaluate Kernal
    let result = s1 / (4.0*PI*((&d.mapv(|d| d.powi(2))).sum()).sqrt());
    result
}



// map square to unit simplex shifted up by 1 in the z-direction
pub(crate) fn duffy_transform(s:A1) -> A1 {
    let s1 = (1.0 - s[1])*s[0];
    let s2 = s[0]*s[1];
    A1::from_vec(vec![s1, s2, 1.0])
}

// map points from unit simplex to original triangle
pub(crate) fn affine_transform(s:A1, mapping_matrix: &A2) -> A1 {
    let b = mapping_matrix.dot(&s);
    b
}