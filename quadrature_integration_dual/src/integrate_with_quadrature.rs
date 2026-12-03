use std::{collections::HashMap, f64::consts::PI};

use dual_numbers::{dual::Dual, mat_vec_mul, matrix_multiply, matrix_multiply_dual_real};
use libm::{sqrt};
use ndarray::{concatenate, s, Axis};
use structures::{node_dual::NodeDual, triangle_dual::TriangleDual, D2, A1, A2};

use crate::transformations::affine_transform;

// obtain gamma weights via interpolation on quadrature
pub fn calculate_kernal_integral_with_quadrature(triangle: &TriangleDual, list_of_nodes: &HashMap<usize, NodeDual>, node: &NodeDual, mut quadrature_number: usize) -> D2 {
    let normal_x = node.get_normal_vector();

    let weights;
    let interpolation_function_values;
    let mut quadrature_nodes;

    let distances;

    if quadrature_number == 3 { 
        // linear interpolation with 3 point quadrature
        weights = A1::from_vec(vec![1.0/6.0, 1.0/6.0, 1.0/6.0]);
        interpolation_function_values = A2::eye(3);
        distances = triangle.unmutable_get_dist(&node.get_coordinate(), &list_of_nodes);
    } else if quadrature_number == 7 {
        // 7 point open quadrature (Stroud p.314)

        // get mapping matrix for baycentric coordinates
        let mut mapping_matrix = triangle.unmutable_get_coordinates(list_of_nodes);
        let inverse = D2::from_shape_vec((3, 3), vec![-Dual::one(), -Dual::one(), Dual::one(), Dual::zero(), Dual::one(), Dual::zero(), Dual::one(), Dual::zero(), Dual::zero()]).unwrap();
        mapping_matrix = matrix_multiply(&mapping_matrix.t().to_owned(), &inverse);

        // constants for the quadrature
        let alpha = (6.0 - sqrt(15.0))/21.0;
        let beta = (9.0 + 2.0 * sqrt(15.0))/21.0;
        let gamma = (6.0 + sqrt(15.0))/21.0;
        let delta = (9.0 - 2.0 * sqrt(15.0))/21.0;
        let b = (155.0 - sqrt(15.0))/2400.0;
        let c = (155.0 + sqrt(15.0))/2400.0;

        // get quadrature nodes
        quadrature_nodes = D2::zeros((7, 3));
        let p = affine_transform(A1::from_vec(vec![1./3., 1./3., 1.]), &mapping_matrix);
        quadrature_nodes.slice_mut(s![0,..]).assign(&p);
        let p = affine_transform(A1::from_vec(vec![alpha, alpha, 1.]), &mapping_matrix);
        quadrature_nodes.slice_mut(s![1,..]).assign(&p);
        let p = affine_transform(A1::from_vec(vec![alpha, beta, 1.]), &mapping_matrix);
        quadrature_nodes.slice_mut(s![2,..]).assign(&p);
        let p = affine_transform(A1::from_vec(vec![beta, alpha, 1.]), &mapping_matrix);
        quadrature_nodes.slice_mut(s![3,..]).assign(&p);
        let p = affine_transform(A1::from_vec(vec![gamma, gamma, 1.]), &mapping_matrix);
        quadrature_nodes.slice_mut(s![4,..]).assign(&p);
        let p = affine_transform(A1::from_vec(vec![gamma, delta, 1.]), &mapping_matrix);
        quadrature_nodes.slice_mut(s![5,..]).assign(&p);
        let p = affine_transform(A1::from_vec(vec![delta, gamma, 1.]), &mapping_matrix);
        quadrature_nodes.slice_mut(s![6,..]).assign(&p);
        
        weights = A1::from_vec(vec![9.0/80.0, b, b, b, c, c, c]);
        interpolation_function_values = A2::from_shape_vec((3, 7), vec![
            1./3., 1.-2.*alpha, 1.-alpha-beta, 1.-beta-alpha, 1.-2.*gamma, 1.-gamma-delta, 1.-delta-gamma,
            1./3., alpha, beta, alpha, gamma, delta, gamma,
            1./3., alpha, alpha, beta, gamma, gamma, delta
        ]).unwrap();

        let node_coordinate = node.get_coordinate();
        let node_x = D2::from_elem((7, 1), node_coordinate[0].clone());
        let node_y = D2::from_elem((7, 1), node_coordinate[1].clone());
        let node_z = D2::from_elem((7, 1), node_coordinate[2].clone());

        let node_coordinate = concatenate(Axis(1), &[node_x.view(), node_y.view(), node_z.view()]).expect("cannot concatenate in quadrature integration");
        distances = node_coordinate - quadrature_nodes;
    } else if quadrature_number == 77 {
        // 7 point closed quadrature (Atkinson pg. 189)

        // get mapping matrix for baycentric coordinates
        let mut mapping_matrix = triangle.unmutable_get_coordinates(list_of_nodes);
        let inverse = D2::from_shape_vec((3, 3), vec![-Dual::one(), -Dual::one(), Dual::one(), Dual::zero(), Dual::one(), Dual::zero(), Dual::one(), Dual::zero(), Dual::zero()]).unwrap();
        mapping_matrix = matrix_multiply(&mapping_matrix.t().to_owned(), &inverse);

        // get quadrature nodes

        let alpha = 0.0;
        let beta = 1.0;
        let gamma = 0.5;
        let delta = 0.0;
        let b = 1. / 40.;
        let c = 1. / 15.;

        quadrature_nodes = D2::zeros((7, 3));
        let p = affine_transform(A1::from_vec(vec![1./3., 1./3., 1.]), &mapping_matrix);
        quadrature_nodes.slice_mut(s![0,..]).assign(&p);
        let p = affine_transform(A1::from_vec(vec![alpha, alpha, 1.]), &mapping_matrix);
        quadrature_nodes.slice_mut(s![1,..]).assign(&p);
        let p = affine_transform(A1::from_vec(vec![alpha, beta, 1.]), &mapping_matrix);
        quadrature_nodes.slice_mut(s![2,..]).assign(&p);
        let p = affine_transform(A1::from_vec(vec![beta, alpha, 1.]), &mapping_matrix);
        quadrature_nodes.slice_mut(s![3,..]).assign(&p);
        let p = affine_transform(A1::from_vec(vec![gamma, gamma, 1.]), &mapping_matrix);
        quadrature_nodes.slice_mut(s![4,..]).assign(&p);
        let p = affine_transform(A1::from_vec(vec![gamma, delta, 1.]), &mapping_matrix);
        quadrature_nodes.slice_mut(s![5,..]).assign(&p);
        let p = affine_transform(A1::from_vec(vec![delta, gamma, 1.]), &mapping_matrix);
        quadrature_nodes.slice_mut(s![6,..]).assign(&p);
        
        weights = A1::from_vec(vec![9.0/40.0, b, b, b, c, c, c]);
        interpolation_function_values = A2::from_shape_vec((3, 7), vec![
            1./3., 1.-2.*alpha, 1.-alpha-beta, 1.-beta-alpha, 1.-2.*gamma, 1.-gamma-delta, 1.-delta-gamma,
            1./3., alpha, beta, alpha, gamma, delta, gamma,
            1./3., alpha, alpha, beta, gamma, gamma, delta
        ]).unwrap();

        let node_coordinate = node.get_coordinate();
        let node_x = D2::from_elem((7, 1), node_coordinate[0].clone());
        let node_y = D2::from_elem((7, 1), node_coordinate[1].clone());
        let node_z = D2::from_elem((7, 1), node_coordinate[2].clone());

        let node_coordinate = concatenate(Axis(1), &[node_x.view(), node_y.view(), node_z.view()]).expect("cannot concatenate in quadrature integration");
        distances = node_coordinate - quadrature_nodes;
        quadrature_number = 7;
    } else {
        panic!("cannot do it with the given number of quadrature nodes")
    }

    let distance_squared = distances.clone() * distances.clone();
    let mut d_val = distance_squared.sum_axis(Axis(1));
    d_val = d_val.mapv(|a| a.powf(1.5));

    // let kernal_values = distances.dot(&normal_x).to_shape((quadrature_number, 1)).unwrap().to_owned() / ((4.*PI*d_val).to_shape((quadrature_number, 1)).unwrap());
    let kernal_values = mat_vec_mul(&distances, &normal_x).to_shape((quadrature_number, 1)).unwrap().to_owned() / ((d_val*4.*PI).to_shape((quadrature_number, 1)).unwrap());

    matrix_multiply_dual_real(&(kernal_values.t().to_owned() * weights.to_shape((1, quadrature_number)).unwrap().to_owned()), &interpolation_function_values.t().to_owned())
}

// obtain gamma weights via interpolation on quadrature
pub fn calculate_green_integral_with_quadrature(triangle: &TriangleDual, list_of_nodes: &HashMap<usize, NodeDual>, node: &NodeDual, mut quadrature_number: usize) -> D2 {

    let weights;
    let interpolation_function_values;
    let mut quadrature_nodes;

    let distances;

    if quadrature_number == 3 { 
        // linear interpolation with 3 point quadrature
        weights = A1::from_vec(vec![1.0/6.0, 1.0/6.0, 1.0/6.0]);
        interpolation_function_values = A2::eye(3);
        distances = triangle.unmutable_get_dist(&node.get_coordinate(), &list_of_nodes);
    } else if quadrature_number == 7 {
        // 7 point open quadrature (Stroud p.314)

        // get mapping matrix for baycentric coordinates
        let mut mapping_matrix = triangle.unmutable_get_coordinates(list_of_nodes);
        let inverse = D2::from_shape_vec((3, 3), vec![-Dual::one(), -Dual::one(), Dual::one(), Dual::zero(), Dual::one(), Dual::zero(), Dual::one(), Dual::zero(), Dual::zero()]).unwrap();
        mapping_matrix = matrix_multiply(&mapping_matrix.t().to_owned(), &inverse);

        // constants for the quadrature
        let alpha = (6.0 - sqrt(15.0))/21.0;
        let beta = (9.0 + 2.0 * sqrt(15.0))/21.0;
        let gamma = (6.0 + sqrt(15.0))/21.0;
        let delta = (9.0 - 2.0 * sqrt(15.0))/21.0;
        let b = (155.0 - sqrt(15.0))/2400.0;
        let c = (155.0 + sqrt(15.0))/2400.0;

        // get quadrature nodes
        quadrature_nodes = D2::zeros((7, 3));
        let p = affine_transform(A1::from_vec(vec![1./3., 1./3., 1.]), &mapping_matrix);
        quadrature_nodes.slice_mut(s![0,..]).assign(&p);
        let p = affine_transform(A1::from_vec(vec![alpha, alpha, 1.]), &mapping_matrix);
        quadrature_nodes.slice_mut(s![1,..]).assign(&p);
        let p = affine_transform(A1::from_vec(vec![alpha, beta, 1.]), &mapping_matrix);
        quadrature_nodes.slice_mut(s![2,..]).assign(&p);
        let p = affine_transform(A1::from_vec(vec![beta, alpha, 1.]), &mapping_matrix);
        quadrature_nodes.slice_mut(s![3,..]).assign(&p);
        let p = affine_transform(A1::from_vec(vec![gamma, gamma, 1.]), &mapping_matrix);
        quadrature_nodes.slice_mut(s![4,..]).assign(&p);
        let p = affine_transform(A1::from_vec(vec![gamma, delta, 1.]), &mapping_matrix);
        quadrature_nodes.slice_mut(s![5,..]).assign(&p);
        let p = affine_transform(A1::from_vec(vec![delta, gamma, 1.]), &mapping_matrix);
        quadrature_nodes.slice_mut(s![6,..]).assign(&p);
        
        weights = A1::from_vec(vec![9.0/80.0, b, b, b, c, c, c]);
        interpolation_function_values = A2::from_shape_vec((3, 7), vec![
            1./3., 1.-2.*alpha, 1.-alpha-beta, 1.-beta-alpha, 1.-2.*gamma, 1.-gamma-delta, 1.-delta-gamma,
            1./3., alpha, beta, alpha, gamma, delta, gamma,
            1./3., alpha, alpha, beta, gamma, gamma, delta
        ]).unwrap();

        let node_coordinate = node.get_coordinate();
        let node_x = D2::from_elem((7, 1), node_coordinate[0].clone());
        let node_y = D2::from_elem((7, 1), node_coordinate[1].clone());
        let node_z = D2::from_elem((7, 1), node_coordinate[2].clone());

        let node_coordinate = concatenate(Axis(1), &[node_x.view(), node_y.view(), node_z.view()]).expect("cannot concatenate in quadrature integration");
        distances = node_coordinate - quadrature_nodes;
    } else if quadrature_number == 77 {
        // 7 point closed quadrature (Atkinson pg. 189)

        // get mapping matrix for baycentric coordinates
        let mut mapping_matrix = triangle.unmutable_get_coordinates(list_of_nodes);
        let inverse = D2::from_shape_vec((3, 3), vec![-Dual::one(), -Dual::one(), Dual::one(), Dual::zero(), Dual::one(), Dual::zero(), Dual::one(), Dual::zero(), Dual::zero()]).unwrap();
        mapping_matrix = matrix_multiply(&mapping_matrix.t().to_owned(), &inverse);

        // get quadrature nodes

        let alpha = 0.0;
        let beta = 1.0;
        let gamma = 0.5;
        let delta = 0.0;
        let b = 1. / 40.;
        let c = 1. / 15.;

        quadrature_nodes = D2::zeros((7, 3));
        let p = affine_transform(A1::from_vec(vec![1./3., 1./3., 1.]), &mapping_matrix);
        quadrature_nodes.slice_mut(s![0,..]).assign(&p);
        let p = affine_transform(A1::from_vec(vec![alpha, alpha, 1.]), &mapping_matrix);
        quadrature_nodes.slice_mut(s![1,..]).assign(&p);
        let p = affine_transform(A1::from_vec(vec![alpha, beta, 1.]), &mapping_matrix);
        quadrature_nodes.slice_mut(s![2,..]).assign(&p);
        let p = affine_transform(A1::from_vec(vec![beta, alpha, 1.]), &mapping_matrix);
        quadrature_nodes.slice_mut(s![3,..]).assign(&p);
        let p = affine_transform(A1::from_vec(vec![gamma, gamma, 1.]), &mapping_matrix);
        quadrature_nodes.slice_mut(s![4,..]).assign(&p);
        let p = affine_transform(A1::from_vec(vec![gamma, delta, 1.]), &mapping_matrix);
        quadrature_nodes.slice_mut(s![5,..]).assign(&p);
        let p = affine_transform(A1::from_vec(vec![delta, gamma, 1.]), &mapping_matrix);
        quadrature_nodes.slice_mut(s![6,..]).assign(&p);
        
        weights = A1::from_vec(vec![9.0/40.0, b, b, b, c, c, c]);
        interpolation_function_values = A2::from_shape_vec((3, 7), vec![
            1./3., 1.-2.*alpha, 1.-alpha-beta, 1.-beta-alpha, 1.-2.*gamma, 1.-gamma-delta, 1.-delta-gamma,
            1./3., alpha, beta, alpha, gamma, delta, gamma,
            1./3., alpha, alpha, beta, gamma, gamma, delta
        ]).unwrap();

        let node_coordinate = node.get_coordinate();
        let node_x = D2::from_elem((7, 1), node_coordinate[0].clone());
        let node_y = D2::from_elem((7, 1), node_coordinate[1].clone());
        let node_z = D2::from_elem((7, 1), node_coordinate[2].clone());

        let node_coordinate = concatenate(Axis(1), &[node_x.view(), node_y.view(), node_z.view()]).expect("cannot concatenate in quadrature integration");
        distances = node_coordinate - quadrature_nodes;
        quadrature_number = 7;
    } else {
        panic!("cannot do it with the given number of quadrature nodes")
    }
    
    let distance_squared = distances.clone() * distances.clone();
    let mut d_val = distance_squared.sum_axis(Axis(1));
    d_val = d_val.mapv(|a| a.powf(0.5));

    let green_values = - D2::ones((quadrature_number, 1)) / ((d_val * 4.*PI).to_shape((quadrature_number, 1)).unwrap());
    
    matrix_multiply_dual_real(&(green_values.t().to_owned() * weights.to_shape((1, quadrature_number)).unwrap().to_owned()), &interpolation_function_values.t().to_owned())
}