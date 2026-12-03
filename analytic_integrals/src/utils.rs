use std::f64::consts::PI;

use libm::{acos, atan, atan2, cos, sin};
use ndarray::s;
use ndarray_stats::DeviationExt;

use crate::{A1, A2};

// computes cross_product
pub(crate) fn cross_product(a:&A1, b: &A1) -> A1 {
    let v = vec![a[1]*b[2] - b[1]*a[2], b[0]*a[2] - a[0]*b[2], a[0]*b[1] - b[0]*a[1]];
    A1::from_vec(v)
}

pub(crate) fn project_onto_line(point: &A1, vertex1: &A1, vertex2: &A1) -> A1 {
    // calculate direction vector of the line
    let mut direction = vertex2 - vertex1;
    
    // normalize direction vector
    direction = &direction / direction.l2_dist(&A1::zeros(3)).unwrap();

    // calcualte the vector from vertex1 to the given point
    let point_vector = point - vertex1;

    // calculate the projection of point vector onto the line direction
    let projection_length = point_vector.dot(&direction);
    
    // calculate the projected point
    let mut projection_point = vertex1 + projection_length * direction;

    // check if projection point has bigger norm than the vertices, otherwise just set projection point to equal to vertex since they are so close together
    let zero = A1::zeros(3);
    let norm = projection_point.l2_dist(&zero).unwrap();
    let norm1 = vertex1.l2_dist(&zero).unwrap();
    let norm2 = vertex2.l2_dist(&zero).unwrap();
    if norm >= norm1 {
        projection_point = vertex1.clone();
    } else if norm >= norm2 {
        projection_point = vertex2.clone();
    }


    // let norm1 = vertex1.l2_dist(&projection_point).unwrap();
    // let norm2 = vertex2.l2_dist(&projection_point).unwrap();
    // if norm1 < 1e-10 {
    //     projection_point = vertex1.clone();
    // } else if norm2 < 1e-10 {
    //     projection_point = vertex2.clone();
    // }

    projection_point
}

pub(crate) fn get_angle(point: &A1) -> f64 {
    let theta = atan(point[1] / point[0]);
    if theta < 0. {
        // if x-coordinate is negative, then shift by pi/2 to the other quadrant, otherwise shift by 2 pi to make it positive
        if point[0] < 0.0 {
            theta + PI
        } else {
            theta + 2. * PI
        }
    } else {
        if point[0] < 0.0 {
            theta + PI
        } else {
            theta
        }
    }
}

pub(crate) fn is_point_on_segment(point: &A1, vertex1: &A1, vertex2: &A1) -> bool {
    // check if point is within the bounding box of the segment
    let min_x = vertex1[0].min(vertex2[0]);
    let max_x = vertex1[0].max(vertex2[0]);
    let min_y = vertex1[1].min(vertex2[1]);
    let max_y = vertex1[1].max(vertex2[1]);

    if point[0] < min_x || point[0] > max_x || point[1] < min_y || point[1] > max_y {
        return false;
    }
    // check if the point is one of the vertices
    if point.l2_dist(&vertex1).unwrap() < 1e-10 || point.l2_dist(&vertex2).unwrap() < 1e-10 {
        return false;
    }
    // if their norms are numerically equivalent, return false, as then we would have r_start = r_end
    // let zero = A1::zeros(3);
    // if (point.l2_dist(&zero).unwrap() - vertex1.l2_dist(&zero).unwrap()).abs() < 1e-12 || (point.l2_dist(&zero).unwrap() - vertex2.l2_dist(&zero).unwrap()).abs() < 1e-12 {
    //     return  false;
    // }
    

    // check if the point satisfies the equation of the line
    let dx = vertex2[0] - vertex1[0];
    if dx.abs() > 1e-14 {
        let dy = vertex2[1] - vertex1[1];
        let m = dy / dx;
        let b = vertex2[1] - m * vertex2[0];

        let y_expected = m * point[0] + b;
        if (y_expected - point[1]).abs() < 1e-10 {
            return true;
        } else {
            return false;
        }
    } else {
        return true;
    }
    
}

pub(crate) fn sort_by_norm(critical_points: &A2, permutation_vector: Vec<usize>) -> (A2, Vec<usize>) {
    let mut norms = Vec::new();
    for i in 0..critical_points.shape()[0] {
        let row = critical_points.slice(s![i, ..]).to_owned();
        norms.push(row.l2_dist(&A1::zeros(critical_points.shape()[1])).expect("unable to compute l2 norm"));
    }

    let prev_norms = norms.clone();
    let mut temp_p: Vec<usize> = (0..critical_points.shape()[0]).collect();
    norms.sort_by(|a, b| a.partial_cmp(b).unwrap());
    temp_p.sort_by(|a, b| prev_norms[*a].partial_cmp(&prev_norms[*b]).unwrap());

    let mut result = A2::zeros((critical_points.shape()[0], critical_points.shape()[1]));
    let mut new_permutation_vector = Vec::new();
    temp_p.into_iter().enumerate().for_each(|(row, val)| {
        result.slice_mut(s![row, ..]).assign(&critical_points.slice(s![val,..]));
        new_permutation_vector.push(permutation_vector[val]);
    });

    (result, new_permutation_vector)
}

// checks if the triangle is positively oriented and that the first row is the vertex closest to the origin
pub(crate) fn is_positively_oriented(mut triangle: A2) -> (A2, Vec<usize>) {
    let mut permutation_vector = vec![0, 1, 2];
    let mut v1 = triangle.slice(s![0,..]).to_owned();
    let mut v2 = triangle.slice(s![1,..]).to_owned();
    let mut v3 = triangle.slice(s![2,..]).to_owned();
    let zero = A1::zeros(3);

    // first make trianlge have the first vertex be the smallest
    let mut new_triangle = triangle.clone();
    if v1.l2_dist(&zero).unwrap() > v2.l2_dist(&zero).unwrap() {
        new_triangle.slice_mut(s![0,..]).assign(&triangle.slice(s![1,..]));
        new_triangle.slice_mut(s![1,..]).assign(&triangle.slice(s![0,..]));
        
        triangle = new_triangle.clone();
        let temp = v2.clone();
        v2 = v1;
        v1 = temp;
        permutation_vector.swap(1, 0);
    }

    if v1.l2_dist(&zero).unwrap() > v3.l2_dist(&zero).unwrap() {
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

    let determinant = vector1[0 as usize] * vector2[1 as usize] - vector1[1 as usize] * vector2[0 as usize];

    if determinant < 0. {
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
pub(crate) fn rotate_surface_to_be_tangent(triangle: &A2, normal_x: &A1) -> (A2, Vec<usize>, A2) {
    // translate so that V1 is the origin (which also makes it the smallest vertex in norm)
    let translation_x = triangle[[0, 0]];
    let translation_y = triangle[[0, 1]];
    let translation_z = triangle[[0, 2]];
    let shift_matrix = A2::from_shape_vec((3, 3), vec![translation_x, translation_y, translation_z, translation_x, translation_y, translation_z, translation_x, translation_y, translation_z]).unwrap();
    let mut new_triangle = triangle - shift_matrix;

    // find the rotation matrix that makes n(x) equal to [0, 0, 1]
    let zero = A1::zeros(3);
    let final_normal = A1::from_vec(vec![0., 0., 1.]);
    let mut v = cross_product(&normal_x, &final_normal);
    let angle = acos(normal_x.dot(&final_normal));

    if v.l2_dist(&zero).unwrap() != 0.0 {
        let norm_of_v = v.l2_dist(&zero).unwrap();
        v = v / norm_of_v;
    }
    let skew_v = skew_symmetric(&v);
    let v_as_2d_array = v.into_shape((1, 3)).unwrap();
    let rotation_matrix = cos(angle) * A2::eye(3) + (1.0 - cos(angle)) * (v_as_2d_array.t().dot(&v_as_2d_array)) + sin(angle) * skew_v;

    let temp = new_triangle.t().to_owned();
    new_triangle = rotation_matrix.dot(&temp).t().to_owned();
    
    // now project points onto the XY-plane
    new_triangle[[0, 2]] = 0.0;
    new_triangle[[1, 2]] = 0.0;
    new_triangle[[2, 2]] = 0.0;
    
    // check if the projected triangle is positively oriented
    let permutation_vector;
    (new_triangle, permutation_vector) = is_positively_oriented(new_triangle);

    // now rotate so V1V2 lies on the positive x-axis
    // calculate angle to rotate the triangle
    let theta = atan2(new_triangle[[1, 1]], new_triangle[[1, 0]]);
    let second_rotation_matrix = A2::from_shape_vec((3, 3), vec![cos(-theta), - sin(-theta), 0.0, sin(-theta), cos(-theta), 0.0, 0.0, 0.0, 1.0]).unwrap();
    new_triangle = (second_rotation_matrix.dot(&(new_triangle.t()))).t().to_owned();
    let smaller_rotation_matrix = A2::from_shape_vec((2, 2), vec![cos(-theta), - sin(-theta), sin(-theta), cos(-theta)]).unwrap();

    (new_triangle, permutation_vector, smaller_rotation_matrix)
}

#[allow(dead_code)]
pub(crate) fn rotate_surface_to_be_tangent2(triangle: &A2, normal_x: &A1) -> (A2, Vec<usize>, A2) {
    // translate so that V1 is the origin (which also makes it the smallest vertex in norm)
    let translation_x = triangle[[0, 0]];
    let translation_y = triangle[[0, 1]];
    let translation_z = triangle[[0, 2]];
    let shift_matrix = A2::from_shape_vec((3, 3), vec![translation_x, translation_y, translation_z, translation_x, translation_y, translation_z, translation_x, translation_y, translation_z]).unwrap();
    let mut new_triangle = triangle - shift_matrix;

    // find the rotation matrix that makes n(x) equal to [0, 0, 1]
    let zero = A1::zeros(3);
    let final_normal = A1::from_vec(vec![0., 0., 1.]);
    let mut v = cross_product(&normal_x, &final_normal);
    let angle = acos(normal_x.dot(&final_normal));

    if v.l2_dist(&zero).unwrap() != 0.0 {
        let norm_of_v = v.l2_dist(&zero).unwrap();
        v = v / norm_of_v;
    }
    let skew_v = skew_symmetric(&v);
    let v_as_2d_array = v.into_shape((1, 3)).unwrap();
    let rotation_matrix = cos(angle) * A2::eye(3) + (1.0 - cos(angle)) * (v_as_2d_array.t().dot(&v_as_2d_array)) + sin(angle) * skew_v;

    let temp = new_triangle.t().to_owned();
    new_triangle = rotation_matrix.dot(&temp).t().to_owned();
    
    // now project points onto the XY-plane
    // new_triangle[[0, 2]] = 0.0;
    // new_triangle[[1, 2]] = 0.0;
    // new_triangle[[2, 2]] = 0.0;
    
    // check if the projected triangle is positively oriented
    let permutation_vector;
    (new_triangle, permutation_vector) = is_positively_oriented(new_triangle);

    // now rotate so V1V2 lies on the positive x-axis
    // calculate angle to rotate the triangle
    let theta = atan2(new_triangle[[1, 1]], new_triangle[[1, 0]]);
    let second_rotation_matrix = A2::from_shape_vec((3, 3), vec![cos(-theta), - sin(-theta), 0.0, sin(-theta), cos(-theta), 0.0, 0.0, 0.0, 1.0]).unwrap();
    new_triangle = (second_rotation_matrix.dot(&(new_triangle.t()))).t().to_owned();
    let smaller_rotation_matrix = A2::from_shape_vec((2, 2), vec![cos(-theta), - sin(-theta), sin(-theta), cos(-theta)]).unwrap();

    (new_triangle, permutation_vector, smaller_rotation_matrix)
}

// same as the previous rotation, but no rotating triangle so that one edge lies on the x-axis
// returns the rotated triangle and the changed permutations of the nodes to make the triangle positively oriented
// the permutation is only in the nodes, so the coordinate variables were not switched, only rotated
// also returns the rotational matrices as we need to invert them to get the correct second fundamental form.
pub(crate) fn rotate_surface_to_be_tangent_for_near_interaction(x: &A1, triangle: &A2, normal_x: &A1) -> (A2, Vec<usize>, A2) {
    // translate so that x is the origin
    let translation_x = x[0];
    let translation_y = x[1];
    let translation_z = x[2];
    let shift_matrix = A2::from_shape_vec((3, 3), vec![translation_x, translation_y, translation_z, translation_x, translation_y, translation_z, translation_x, translation_y, translation_z]).unwrap();
    let mut new_triangle = triangle - shift_matrix;
        
    // find the rotation matrix that makes n(x) equal to [0, 0, 1]
    let rotation_matrix = get_rotational_matrix(normal_x);

    let temp = new_triangle.t().to_owned();
    new_triangle = rotation_matrix.dot(&temp).t().to_owned();

    // now project points onto the XY-plane
    new_triangle[[0, 2]] = 0.0;
    new_triangle[[1, 2]] = 0.0;
    new_triangle[[2, 2]] = 0.0;
    
    // check if the projected triangle is positively oriented
    let permutation_vector;
    (new_triangle, permutation_vector) = is_positively_oriented(new_triangle);

    (new_triangle, permutation_vector, rotation_matrix)
}

pub fn get_rotational_matrix(normal_x: &A1) -> A2 {
    // find the rotation matrix that makes n(x) equal to [0, 0, 1]
    let zero = A1::zeros(3);
    let final_normal = A1::from_vec(vec![0., 0., 1.]);
    let mut v = cross_product(&normal_x, &final_normal);
    let angle = acos(normal_x.dot(&final_normal));

    if v.l2_dist(&zero).unwrap() != 0.0 {
        let norm_of_v = v.l2_dist(&zero).unwrap();
        v = v / norm_of_v;
    }
    let skew_v = skew_symmetric(&v);
    let v_as_2d_array = v.into_shape((1, 3)).unwrap();
    let rotation_matrix = cos(angle) * A2::eye(3) + (1.0 - cos(angle)) * (v_as_2d_array.t().dot(&v_as_2d_array)) + sin(angle) * skew_v;
    rotation_matrix
}

pub(crate) fn skew_symmetric(v: &A1) -> A2 {
    A2::from_shape_vec((3, 3), vec![0.0, -v[2], v[1], v[2], 0.0, -v[0], -v[1], v[0], 0.0]).expect("couldn't create matrix")
}

// barycentric interpolation
pub(crate) fn get_intepolation_constants(triangle: &A2) -> A2 {
    let a = triangle[[1, 1]] - triangle[[2, 1]]; // P_2y - P_3y
    let b = triangle[[0, 0]] - triangle[[2, 0]]; // P_1x - P_3x
    let c = triangle[[2, 0]] - triangle[[1, 0]]; // P_3x - P_2x
    let d = triangle[[0, 1]] - triangle[[2, 1]]; // P_1y - P_3y

    let v = a*b + c*d;
    if !v.is_normal() {
        println!("triangle: {:?}\nv:{:?}", &triangle, &v);
        panic!("cannot get interpolation constants");
    }
    
    let w1_const = (-a*triangle[[2, 0]] - c*triangle[[2, 1]]) / v;
    let w1_x = a / v;
    let w1_y = c / v;

    let w2_const = (d * triangle[[0, 0]] - b * triangle[[0, 1]]) / v;
    let w2_x = -d / v;
    let w2_y = b / v;

    let w3_const = (-(triangle[[0, 1]] - triangle[[1, 1]])*triangle[[1, 0]] - (triangle[[1, 0]] - triangle[[0, 0]])*triangle[[1, 1]]) / v;
    let w3_x = (triangle[[0, 1]] - triangle[[1, 1]]) / v;
    let w3_y = (triangle[[1, 0]] - triangle[[0, 0]]) / v;

    A2::from_shape_vec((3, 3), vec![w1_const, w1_x, w1_y, w2_const, w2_x, w2_y, w3_const, w3_x, w3_y]).unwrap()
}

// get interior angle using cosine law
pub(crate) fn get_theta_2(triangle: &A2) -> f64 {
    let v1 = triangle.slice(s![0,..]).to_owned();
    let v2 = triangle.slice(s![1,..]).to_owned();
    let v3 = triangle.slice(s![2,..]).to_owned();
    
    let a = v2.l2_dist(&v3).unwrap(); // length of V2V3
    let b = v1.l2_dist(&v3).unwrap(); // length of V1V3
    let c = v1.l2_dist(&v2).unwrap(); // length of V1V2

    let cos_angle_2 = (a.powi(2) + c.powi(2) - b.powi(2)) / (2. * a * c);
    let theta2 = acos(cos_angle_2);
    theta2
}