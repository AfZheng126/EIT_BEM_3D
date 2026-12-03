use std::{f64::consts::PI};

use dual_numbers::{atan2_dual, dot_product, dual::Dual, dual_cross_product, dual_l2_dist, dual_l2_norm, matrix_multiply};
use ndarray::s;

use crate::{D1, D2};

pub(crate) fn project_onto_line(point: &D1, vertex1: &D1, vertex2: &D1) -> D1 {
    // calculate direction vector of the line
    let mut direction = vertex2 - vertex1;
    
    // normalize direction vector
    direction = &direction / dual_l2_norm(&direction);

    // calcualte the vector from vertex1 to the given point
    let point_vector = point - vertex1;

    // calculate the projection of point vector onto the line direction
    let projection_length = dot_product(&point_vector, &direction);
    
    // calculate the projected point
    let mut projection_point = vertex1 + direction * projection_length;

    // check if projection point has bigger norm than the vertices, otherwise just set projection point to equal to vertex since they are so close together
    let norm = dual_l2_norm(&projection_point);
    let norm1 = dual_l2_norm(vertex1);
    let norm2 = dual_l2_norm(vertex2);
    if norm.value.re >= norm1.value.re {
        for i in 0..3 {
            projection_point[i].value = vertex1[i].get_value();
        }
        // projection_point = vertex1.clone();
    } else if norm.value.re >= norm2.value.re {
        for i in 0..3 {
            projection_point[i].value = vertex2[i].get_value();
        }
        // projection_point = vertex2.clone();
    }

    // let diff1 = dual_l2_norm(&(vertex1 - projection_point.clone()));
    // let diff2 = dual_l2_norm(&(vertex2 - projection_point.clone()));

    // if diff1.value.re < 1e-10 {
    //     for i in 0..3 {
    //         projection_point[i].value = vertex1[i].get_value();
    //     }
    // } else if diff2.value.re < 1e-10 {
    //     for i in 0..3 {
    //         projection_point[i].value = vertex2[i].get_value();
    //     }
    // }


    projection_point
}

pub(crate) fn get_angle(point: &D1) -> Dual {
    let theta = (point[1].clone() / point[0].clone()).atan();
    if theta.value.re < 0. {
        // if x-coordinate is negative, then shift by pi/2 to the other quadrant, otherwise shift by 2 pi to make it positive
        if point[0].value.re < 0.0 {
            theta + PI
        } else {
            theta + 2. * PI
        }
    } else {
        if point[0].value.re < 0.0 {
            theta + PI
        } else {
            theta
        }
    }
}

pub(crate) fn is_point_on_segment(point: &D1, vertex1: &D1, vertex2: &D1) -> bool {
    // check if point is within the bounding box of the segment
    let min_x = vertex1[0].clone().min(vertex2[0].clone());
    let max_x = vertex1[0].clone().max(vertex2[0].clone());
    let min_y = vertex1[1].clone().min(vertex2[1].clone());
    let max_y = vertex1[1].clone().max(vertex2[1].clone());

    if point[0] < min_x || point[0] > max_x || point[1] < min_y || point[1] > max_y {
        return false;
    }
    // check if the point is one of the vertices
    if dual_l2_dist(point, vertex1).value.re < 1e-10 || dual_l2_dist(point, vertex2).value.re < 1e-10 {
        return false;
    }
    // if their norms are numerically equivalent, return false, as then we would have r_start = r_end
    // let zero = A1::zeros(3);
    // if (point.l2_dist(&zero).unwrap() - vertex1.l2_dist(&zero).unwrap()).abs() < 1e-12 || (point.l2_dist(&zero).unwrap() - vertex2.l2_dist(&zero).unwrap()).abs() < 1e-12 {
    //     return  false;
    // }
    

    // check if the point satisfies the equation of the line
    let dx = vertex2[0].clone() - vertex1[0].clone();
    if dx.value.re.abs() > 1e-14 {
        let dy = vertex2[1].clone() - vertex1[1].clone();
        let m = dy / dx;
        let b = vertex2[1].clone() - m.clone() * vertex2[0].clone();

        let y_expected = m * point[0].clone() + b;
        if (y_expected - point[1].clone()).get_value().re.abs() < 1e-10 {
            return true;
        } else {
            return false;
        }
    } else {
        return true;
    }
    
}

pub(crate) fn sort_by_norm(critical_points: &D2, permutation_vector: Vec<usize>) -> (D2, Vec<usize>) {
    let mut norms = Vec::new();
    for i in 0..critical_points.shape()[0] {
        let row = critical_points.slice(s![i, ..]).to_owned();
        norms.push(dual_l2_norm(&row).value.re);
    }

    let prev_norms = norms.clone();
    let mut temp_p: Vec<usize> = (0..critical_points.shape()[0]).collect();
    norms.sort_by(|a, b| a.partial_cmp(b).unwrap());
    temp_p.sort_by(|a, b| prev_norms[*a].partial_cmp(&prev_norms[*b]).unwrap());

    let mut result = D2::zeros((critical_points.shape()[0], critical_points.shape()[1]));
    let mut new_permutation_vector = Vec::new();
    temp_p.into_iter().enumerate().for_each(|(row, val)| {
        result.slice_mut(s![row, ..]).assign(&critical_points.slice(s![val,..]));
        new_permutation_vector.push(permutation_vector[val]);
    });

    (result, new_permutation_vector)
}

// checks if the triangle is positively oriented and that the first row is the vertex closest to the origin
pub(crate) fn is_positively_oriented(mut triangle: D2) -> (D2, Vec<usize>) {
    let mut permutation_vector = vec![0, 1, 2];
    let mut v1 = triangle.slice(s![0,..]).to_owned();
    let mut v2 = triangle.slice(s![1,..]).to_owned();
    let mut v3 = triangle.slice(s![2,..]).to_owned();

    // first make trianlge have the first vertex be the smallest
    let mut new_triangle = triangle.clone();
    if dual_l2_norm(&v1) > dual_l2_norm(&v2) {
        new_triangle.slice_mut(s![0,..]).assign(&triangle.slice(s![1,..]));
        new_triangle.slice_mut(s![1,..]).assign(&triangle.slice(s![0,..]));
        
        triangle = new_triangle.clone();
        let temp = v2.clone();
        v2 = v1;
        v1 = temp;
        permutation_vector.swap(1, 0);
    }

    if dual_l2_norm(&v1) > dual_l2_norm(&v3) {
        new_triangle.slice_mut(s![0,..]).assign(&triangle.slice(s![2,..]));
        new_triangle.slice_mut(s![2,..]).assign(&triangle.slice(s![0,..]));

        triangle = new_triangle.clone();
        let temp = v3.clone();
        v3 = v1;
        v1 = temp;
        permutation_vector.swap(2, 0);
    }

    let vector1 = v2 - &v1;
    let vector2 = v3 - &v1;

    let determinant = vector1[0].clone() * vector2[1].clone() - vector1[1].clone() * vector2[0].clone();

    if determinant.value.re < 0. {
        new_triangle.slice_mut(s![1,..]).assign(&triangle.slice(s![2,..]));
        new_triangle.slice_mut(s![2,..]).assign(&triangle.slice(s![1,..]));
        permutation_vector.swap(1, 2);
        
        (new_triangle, permutation_vector)
    } else {
        (new_triangle, permutation_vector)
    }
}

// assuming that the target is V1
// first rotates so that nx = [0, 0, 1]
// then translates so that x=V1 is the origin
// then projects triangle to XY-plane
// then rotates so that V1V2 edge is on X-axis
// returns the rotated triangle and the changed permutations of the nodes to make the triangle positively oriented
// the permutation is only in the nodes, so the coordinate variables were not switched, only rotated
// also returns the two rotational matrices as we need to invert them to get the correct second fundamental form.
pub(crate) fn rotate_surface_to_be_tangent(triangle: &D2, normal_x: &D1) -> (D2, Vec<usize>, D2) {
    // translate so that V1 is the origin (which also makes it the smallest vertex in norm)
    let translation_x = triangle[[0, 0]].clone();
    let translation_y = triangle[[0, 1]].clone();
    let translation_z = triangle[[0, 2]].clone();
    let shift_matrix = D2::from_shape_vec((3, 3), vec![translation_x.clone(), translation_y.clone(), translation_z.clone(), 
        translation_x.clone(), translation_y.clone(), translation_z.clone(), translation_x, translation_y, translation_z]).unwrap();
    let mut new_triangle = triangle - shift_matrix;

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

    let temp = new_triangle.t().to_owned();
    new_triangle = matrix_multiply(&rotation_matrix, &temp).t().to_owned();
    
    // now project points onto the XY-plane
    new_triangle[[0, 2]] = Dual::zero();
    new_triangle[[1, 2]] = Dual::zero();
    new_triangle[[2, 2]] = Dual::zero();
    
    // check if the projected triangle is positively oriented
    let permutation_vector;
    (new_triangle, permutation_vector) = is_positively_oriented(new_triangle);

    // now rotate so V1V2 lies on the positive x-axis
    // calculate angle to rotate the triangle
    let theta = atan2_dual(&new_triangle[[1, 1]], &new_triangle[[1, 0]]);
    let second_rotation_matrix = D2::from_shape_vec((3, 3), vec![(-theta.clone()).cos(), - (-theta.clone()).sin(), Dual::zero(), (-theta.clone()).sin(), (-theta.clone()).cos(), 
        Dual::zero(), Dual::zero(), Dual::zero(), Dual::one()]).unwrap();
    new_triangle = matrix_multiply(&second_rotation_matrix, &new_triangle.t().to_owned()).t().to_owned();
    let smaller_rotation_matrix = D2::from_shape_vec((2, 2), vec![(-theta.clone()).cos(), - (-theta.clone()).sin(), (-theta.clone()).sin(), (-theta).cos()]).unwrap();

    (new_triangle, permutation_vector, smaller_rotation_matrix)
}

// same as the previous rotation, but no rotating triangle so that one edge lies on the x-axis
// returns the rotated triangle and the changed permutations of the nodes to make the triangle positively oriented
// the permutation is only in the nodes, so the coordinate variables were not switched, only rotated
// also returns the rotational matrices as we need to invert them to get the correct second fundamental form.
pub(crate) fn rotate_surface_to_be_tangent_for_near_interaction(x: &D1, triangle: &D2, normal_x: &D1) -> (D2, Vec<usize>, D2) {
    // translate so that x is the origin
    let translation_x = x[0].clone();
    let translation_y = x[1].clone();
    let translation_z = x[2].clone();
    let shift_matrix = D2::from_shape_vec((3, 3), vec![translation_x.clone(), translation_y.clone(), translation_z.clone(), 
        translation_x.clone(), translation_y.clone(), translation_z.clone(), translation_x, translation_y, translation_z]).unwrap();
    let mut new_triangle = triangle - shift_matrix;
        
    // find the rotation matrix that makes n(x) equal to [0, 0, 1]
    let rotation_matrix = get_rotational_matrix(normal_x);

    let temp = new_triangle.t().to_owned();
    new_triangle = matrix_multiply(&rotation_matrix, &temp);

    // now project points onto the XY-plane
    new_triangle[[0, 2]] = Dual::zero();
    new_triangle[[1, 2]] = Dual::zero();
    new_triangle[[2, 2]] = Dual::zero();
    
    // check if the projected triangle is positively oriented
    let permutation_vector;
    (new_triangle, permutation_vector) = is_positively_oriented(new_triangle);

    (new_triangle, permutation_vector, rotation_matrix)
}

pub(crate) fn get_rotational_matrix(normal_x: &D1) -> D2 {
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

pub(crate) fn skew_symmetric(v: &D1) -> D2 {
    D2::from_shape_vec((3, 3), vec![Dual::zero(), -v[2].clone(), v[1].clone(), v[2].clone(), Dual::zero(), -v[0].clone(), -v[1].clone(), v[0].clone(), Dual::zero()]).expect("couldn't create matrix")
}

// barycentric interpolation
pub(crate) fn get_intepolation_constants(triangle: &D2) -> D2 {
    let a = triangle[[1, 1]].clone() - triangle[[2, 1]].clone(); // P_2y - P_3y
    let b = triangle[[0, 0]].clone() - triangle[[2, 0]].clone(); // P_1x - P_3x
    let c = triangle[[2, 0]].clone() - triangle[[1, 0]].clone(); // P_3x - P_2x
    let d = triangle[[0, 1]].clone() - triangle[[2, 1]].clone(); // P_1y - P_3y

    let v = a.clone() * b.clone() + c.clone() * d.clone();
    // if !v.get_value().is_normal() {
    //     println!("triangle: {:?}\nv:{:?}", &triangle, &v);
    //     panic!("cannot get interpolation constants");
    // }
    
    let w1_const = (-a.clone() * triangle[[2, 0]].clone() - c.clone() * triangle[[2, 1]].clone()) / v.clone();
    let w1_x = a / v.clone();
    let w1_y = c / v.clone();

    let w2_const = (d.clone() * triangle[[0, 0]].clone() - b.clone() * triangle[[0, 1]].clone()) / v.clone();
    let w2_x = -d / v.clone();
    let w2_y = b / v.clone();

    let w3_const = (-(triangle[[0, 1]].clone() - triangle[[1, 1]].clone())*triangle[[1, 0]].clone() - (triangle[[1, 0]].clone() - triangle[[0, 0]].clone())*triangle[[1, 1]].clone()) / v.clone();
    let w3_x = (triangle[[0, 1]].clone() - triangle[[1, 1]].clone()) / v.clone();
    let w3_y = (triangle[[1, 0]].clone() - triangle[[0, 0]].clone()) / v;

    D2::from_shape_vec((3, 3), vec![w1_const, w1_x, w1_y, w2_const, w2_x, w2_y, w3_const, w3_x, w3_y]).unwrap()
}

// get interior angle using cosine law
pub(crate) fn get_theta_2(triangle: &D2) -> Dual {
    let v1 = triangle.slice(s![0,..]).to_owned();
    let v2 = triangle.slice(s![1,..]).to_owned();
    let v3 = triangle.slice(s![2,..]).to_owned();
    
    let a = dual_l2_dist(&v2, &v3); // length of V2V3
    let b = dual_l2_dist(&v1, &v3); // length of V1V3
    let c = dual_l2_dist(&v1, &v2); // length of V1V2

    let cos_angle_2 = (a.clone().powi(2) + c.clone().powi(2) - b.powi(2)) / (a * c * 2.0);
    let theta2 = cos_angle_2.acos();
    theta2
}