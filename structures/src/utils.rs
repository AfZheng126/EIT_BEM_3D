use std::cmp::Ordering;
use std::cmp::Ordering::{Less, Equal, Greater};
use std::collections::HashMap;
use std::sync::Mutex;

use libm::{cos, sin};
use ndarray::{concatenate, s, ArrayView1, Axis};
use ndarray_stats::DeviationExt;
use num_complex::Complex64;

use crate::node::Node;
use crate::{A1, A2, A3, I1, I2};

// computes cross_product
pub fn cross_product(a:&A1, b: &A1) -> A1 {
    let v = vec![a[1]*b[2] - b[1]*a[2], b[0]*a[2] - a[0]*b[2], a[0]*b[1] - b[0]*a[1]];
    A1::from_vec(v)
}

// meshgrid function for vectors
pub fn meshgrid(x: A1, y: A1) -> (A2, A2) {
    let nx = x.dim();
    let ny = y.dim();
    let x = x.into_shape((nx, 1)).unwrap();
    let y = y.into_shape((1, ny)).unwrap();
    
    let mut x_nodes = concatenate(Axis(0), &[x.view()]).unwrap();
    let mut y_nodes = concatenate(Axis(0), &[y.view()]).unwrap();

    for _ in 0..ny-1 {
        x_nodes = concatenate(Axis(1), &[x_nodes.view(), x.view()]).unwrap();
    }
    for _ in 0..nx-1 {
        y_nodes = concatenate(Axis(0), &[y_nodes.view(), y.view()]).unwrap();
    }

    (x_nodes, y_nodes)
}

// nd_grid function for vectors
pub fn nd_grid(x: A1, y: A1, z: A1) -> (A3, A3, A3) {
    let nx = x.dim();
    let ny = y.dim();
    let nz = z.dim();
    
    let (x, y) = meshgrid(x, y);
    let x = x.into_shape((nx, ny, 1)).unwrap();
    let y = y.into_shape((nx, ny, 1)).unwrap();

    let mut x_nodes = concatenate(Axis(2), &[x.view()]).unwrap();
    let mut y_nodes = concatenate(Axis(2), &[y.view()]).unwrap();

    let temp = A3::from_elem((nx, ny, 1), z[0]);
    let mut z_nodes = concatenate(Axis(2), &[temp.view()]).unwrap();
    
    for i in 1..nz {
        x_nodes = concatenate(Axis(2), &[x_nodes.view(), x.view()]).unwrap();
        y_nodes = concatenate(Axis(2), &[y_nodes.view(), y.view()]).unwrap();
        z_nodes = concatenate(Axis(2), &[z_nodes.view(), A3::from_elem((nx, ny, 1), z[i]).view()]).unwrap();
    }

    (x_nodes, y_nodes, z_nodes)
}

// find unique rows in a (n x 2) array and order them 
// working with positive integers, so the ordering is not too hard
// output is the indices
pub fn unique_output_indices(a: &I2) -> I1 {
    let n = a.shape()[0];

    // first find unique rows
    let mut unique_rows:Vec<I1> = Vec::new();
    a.axis_iter(Axis(0)).for_each(|row| {
        let temp = row.to_owned();
        if unique_rows.contains(&temp) == false {
            unique_rows.push(temp);
        }
    });

    // then sort the rows
    unique_rows.sort_by(|row1, row2| compare_integer_rows(row1.to_owned(), row2.to_owned()));

    // temp_check_vec(&unique_rows, "unique_rows_test_indices.txt");

    // now index the rows
    let mut jx = I1::zeros(n);
    a.axis_iter(Axis(0)).enumerate().for_each(|(row_iter, row)| { 
        let index = unique_rows.clone().iter().position(|rows| rows == row).unwrap();
        jx[row_iter] = index;
    });
    jx
}

// find unique rows of a (n x 2) array and order them
pub fn unique_output_matrix(a: &I2) -> I2 {
    // first find unique rows
    let mut unique_rows = Vec::new();
    let mut all_rows = Vec::new();
    a.axis_iter(Axis(0)).for_each(|row| {
        if unique_rows.contains(&row) == false {
            unique_rows.push(row.clone());
        }
        all_rows.push(row.clone());
    });

    // then sort the rows
    unique_rows.sort_by(|row1, row2| compare_integer_rows(row1.to_owned(), row2.to_owned()));
    all_rows.sort_by(|row1, row2| compare_integer_rows(row1.to_owned(), row2.to_owned()));

    // build the sorted array
    let mut result = I2::zeros((unique_rows.len(), a.shape()[1]));
    unique_rows.into_iter().enumerate().for_each(|(k, row)| {
        result.slice_mut(s![k, ..]).assign(&row);
    });
    result
}

// sort a (n x 2) array in its rows 
pub fn sort(mut a: I2) -> I2 {
    let n = a.shape()[0];
    (0..n).into_iter().for_each(|row| {
        let u1 = a[[row, 0]];
        let u2 = a[[row, 1]];
        if u1 > u2 {
            a[[row, 0]] = u2;
            a[[row, 1]] = u1;
        }
    });
    a
}

// sort a integer vector and output the changed indices
pub fn sort_and_output_indices(a: I1) -> (I1, I1) {
    let mut vector_with_indices = Vec::new();
    a.iter().enumerate().for_each(|(row_index, val)| {
        vector_with_indices.push(I1::from_vec(vec![*val, row_index]));
    });
    vector_with_indices.sort_by(|row1, row2| compare_integer_rows(row1.to_owned(), row2.to_owned()));

    // now output the sorted column and the indices
    let mut sorted_a = I1::from_elem(1, vector_with_indices[0][0]);
    let mut indices = I1::from_elem(1, vector_with_indices[0][1]);
    for k in 1..vector_with_indices.len() {
        sorted_a = concatenate(Axis(0), &[sorted_a.view(), I1::from_elem(1, vector_with_indices[k][0]).view()]).unwrap();
        indices = concatenate(Axis(0), &[indices.view(), I1::from_elem(1, vector_with_indices[k][1]).view()]).unwrap();
    }
    (sorted_a, indices)
}

fn compare_integer_rows(u1: I1, u2: I1) -> Ordering {
    if u1[0] < u2[0] {
        return Less;
    } else if  u1[0] == u2[0] {
        if u1[1] < u2[1] {
            return Less;
        } else if  u1[1] == u2[1] {
            return Equal;
        } else {
            return Greater;
        }
    } else {
        return Greater;
    }
}

// diff function from matlab
pub fn diff(a: &I1) -> I1 {
    let n = a.dim();
    let mut result = I1::zeros(n-1);
    let mut current_value = a[0];
    for i in 1..n {
        if a[i] != current_value {
            result[i-1] = 1;
            current_value = a[i];
        }
    }
    result
}

// find function from matlab
pub fn find(a: &I1, val: usize) -> I1 {
    // find the first instance of val
    let found = false;
    let mut current_row = 0;
    while found == false {
        if a[current_row] == val {
            break;
        } else {
            current_row += 1;
        }
    }
    let first = current_row;
    let mut result = I1::from_elem(1, first);
    
    for index in current_row+1..a.dim() {
        if a[index] == val {
            result = concatenate(Axis(0), &[result.view(), I1::from_elem(1, index).view()]).unwrap();
        }
    }
    result
}

// convert mutable hashmap of nodes to unmatable hashmap of nodes
pub fn create_unmutable_nodes(list_of_nodes_mutable: HashMap<usize, Mutex<Node>>) -> HashMap<usize, Node> {
    //create unmutable list of nodes
    let mut list_of_nodes = HashMap::new();
    for (key, val) in list_of_nodes_mutable {
        let node = val.into_inner().unwrap();
        list_of_nodes.insert(key, node);
    }
    list_of_nodes
}

pub fn change_triangle_info_for_duffy_method(mut mapping_matrix: A2, distance_matrix: &A2) -> (Vec<usize>, A2) {
    let zero = A1::zeros(3);
    let d1 = distance_matrix.index_axis(Axis(0), 0).l2_dist(&zero).expect("could not compute l2 distance when calculating kernal");
    let d2 = distance_matrix.index_axis(Axis(0), 1).l2_dist(&zero).expect("could not compute l2 distance when calculating kernal");
    let d3 = distance_matrix.index_axis(Axis(0), 2).l2_dist(&zero).expect("could not compute l2 distance when calculating kernal");
    let d = vec![d1, d2, d3];
    let mut min_row = 0;
    let mut min_d = d1;
    for i in 0..3 {
        if d[i] < min_d {
            min_d = d[i];
            min_row = i;
        }
    }
    let triangle_permutation_vector;

    if min_row == 1 {
        triangle_permutation_vector = vec![1, 2, 0];
    } else if min_row == 2 {
        triangle_permutation_vector = vec![2, 0, 1];
    } else {
        triangle_permutation_vector = vec![0, 1, 2];
    } 

    // create new triangle
    let old_triangle = mapping_matrix.clone();
    for i in 0..3 {
        mapping_matrix.slice_mut(s![i, ..]).assign(&old_triangle.slice(s![triangle_permutation_vector[i], ..]));
    }

    // // get inverse of permutation
    // if min_row == 1 {
    //     triangle_permutation_vector = vec![2, 0, 1];
    // } else if min_row == 2 {
    //     triangle_permutation_vector = vec![1, 2, 0];
    // } else {
    //     triangle_permutation_vector = vec![0, 1, 2];
    // } 

    (triangle_permutation_vector, mapping_matrix)
}

pub fn get_rotational_matrix(normal_x: &A1) -> A2 {
    // find the rotation matrix that makes n(x) equal to [0, 0, 1]
    let zero = A1::zeros(3);
    let final_normal = A1::from_vec(vec![0., 0., 1.]);
    let mut v = cross_product(&normal_x, &final_normal);
    let angle = libm::acos(normal_x.dot(&final_normal));

    if v.l2_dist(&zero).unwrap() != 0.0 {
        let norm_of_v = v.l2_dist(&zero).unwrap();
        v = v / norm_of_v;
    }
    let skew_v = skew_symmetric(&v);
    let v_as_2d_array = v.into_shape((1, 3)).unwrap();
    let rotation_matrix = cos(angle) * A2::eye(3) + (1.0 - cos(angle)) * (v_as_2d_array.t().dot(&v_as_2d_array)) + sin(angle) * skew_v;
    rotation_matrix
}

pub fn skew_symmetric(v: &A1) -> A2 {
    A2::from_shape_vec((3, 3), vec![0.0, -v[2], v[1], v[2], 0.0, -v[0], -v[1], v[0], 0.0]).expect("couldn't create matrix")
}

// computes the l2 norm for complex numbers
pub fn complex_l2_norm(a: ArrayView1<Complex64>) -> f64 {
    let mut sum = 0.0;
    for x in a {
        sum += x.norm_sqr();
    }
    sum.sqrt()
}