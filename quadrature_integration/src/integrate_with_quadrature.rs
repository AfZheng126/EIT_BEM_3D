use std::{collections::HashMap, f64::consts::PI};

use libm::{exp, sqrt};
use ndarray::{concatenate, s, Axis, Zip};
use ndarray_stats::DeviationExt;
use structures::{node::Node, triangle::Triangle, A1, A2};

use crate::transformations::{affine_transform, duffy_transform};

// obtain gamma weights between target node and triangle
pub fn integrate_kernal_with_duffy(triangle_normal: &A1, node: &Node, gauss_legendre_x_nodes:&A2, gauss_legendre_y_nodes:&A2, weights: &A2, number_of_nodes: usize, 
    mapping_matrix: &A2, distance_matrix: &A2, singular: bool, number_of_gamma_nodes: usize, triangle_permutation_vector: Vec<usize>) -> A2 {
    // define how far the node is from the singularity node on the triangle
    let zero = A1::zeros(3);
    let d1 = distance_matrix.index_axis(Axis(0), 0).l2_dist(&zero).expect("could not compute l2 distance when calculating kernal");
    let d2 = distance_matrix.index_axis(Axis(0), 1).l2_dist(&zero).expect("could not compute l2 distance when calculating kernal");
    let d3 = distance_matrix.index_axis(Axis(0), 2).l2_dist(&zero).expect("could not compute l2 distance when calculating kernal");
    let d = vec![d1, d2, d3];
    let max_omega = d.into_iter().max_by(|a, b| a.total_cmp(b)).ok_or_else(|| 1.0).expect("max omega is 0");
    // find the best a1 and a2 (kind of best)
    let mut a1 = 0.0;
    let mut a2 = 0.0;
    if singular {
        // based on max omega, change other parameters
        if max_omega > 0.7 {
            // if triangle is large, then 
            // a1 = 0.211 - 0.1*max_omega;
            a1 = 0.40 - 0.37 * max_omega;
            // a1 = 0.36;
        } else if max_omega > 0.1 {
            // not sure if linear relation is the best
            a1 = 0.40 - 0.37 * max_omega;
            // a1 = 0.36;
        } else if max_omega > 0.05 {
            a1 = 0.418 - 0.55 * max_omega;
            // a1 = 1.0;
        } else if max_omega > 0.01 {
            a1 = 0.4187 - 0.62 * max_omega;
        } else {
            // if max_omega is very small (<0.01) just set the integral to 0
            a1 = 1.0;
        }
        if a1 < 0.0 {
            a1 = 0.1;
        }

        a2 = a1 + 0.1;
        if a2 > 1.0 {
            a2 = 1.0;
        }
    }

    // calculate Kvals
    let mut k_vals = A2::zeros((number_of_nodes, number_of_nodes));
    Zip::from(&mut k_vals).and(gauss_legendre_x_nodes).and(gauss_legendre_y_nodes).for_each(|k, s1, s2| {
        *k = calculate_kernal_with_duffy(*s1, *s2, &node, &triangle_normal, &mapping_matrix, max_omega, a1, a2);
    });

    // calculate values of interpolation polynomials
    if number_of_gamma_nodes == 3 {
        let mut l1_vals = A2::zeros((number_of_nodes, number_of_nodes));
        Zip::from(&mut l1_vals).and(gauss_legendre_x_nodes).for_each(|k, s1| {
            *k = 1.0 - s1;          // 1 - s - t
        });

        let mut l2_vals = A2::zeros((number_of_nodes, number_of_nodes));
        Zip::from(&mut l2_vals).and(gauss_legendre_x_nodes).and(gauss_legendre_y_nodes).for_each(|k, s1, s2| {
            *k = s1 * s2;           // t
        });

        let mut l3_vals = A2::zeros((number_of_nodes, number_of_nodes));
        Zip::from(&mut l3_vals).and(gauss_legendre_x_nodes).and(gauss_legendre_y_nodes).for_each(|k, s1, s2| {
            *k = (1.0 - s2) * s1;   // s
        });
        
        // integrate to get weights
        let w1 = weights * &k_vals * l1_vals;
        let w2 = weights * &k_vals * l2_vals;
        let w3 = weights * &k_vals * l3_vals;

        let sum_of_weights = vec![w1.sum(), w2.sum(), w3.sum()];
        let mut permuted_sum_of_weights = Vec::new();
        for i in 0..3 {
            permuted_sum_of_weights.push(sum_of_weights[triangle_permutation_vector[i]]);
        }
        
        A2::from_shape_vec((1, 3), permuted_sum_of_weights).unwrap()
        // A2::from_shape_vec((1, 3), vec![sum_of_weights[triangle_permutation_vector[0]], sum_of_weights[triangle_permutation_vector[1]], sum_of_weights[triangle_permutation_vector[2]]]).unwrap()
    } else if number_of_gamma_nodes == 1 {
        
        // integrate to get weights
        let w = weights * k_vals;
        A2::from_shape_vec((1, 1), vec![w.sum()]).unwrap()
    } else {
        panic!("number of gamma nodes on a triangle is not 1 or 3.")
    }

}

// calculate kernal function using Duffy transform when the kernal is the normal derivative of the Green's function in 3D
fn calculate_kernal_with_duffy(s1: f64, s2: f64, node: &Node, triangle_normal_vector: &A1, mapping_matrix: &A2, max_omega: f64, a1: f64, a2: f64) -> f64 {
    // first map points back to original triangle
    let simplex_point = duffy_transform(A1::from_vec(vec![s1,s2, 0.0]));

    let original_points = affine_transform(simplex_point, mapping_matrix);

    // look at how far the node is from the gauss legendre point
    let d = node.get_coordinate() - &original_points;

    let alpha:f64;

    let omega = d.l2_dist(&A1::zeros(3)).unwrap() / max_omega;

    let a3;
    if a1 == a2 {
        a3 = a1;
    } else {
        a3 = 1.0/(a2 - a1);
    } 

    if omega < a1 {
        alpha = 0.0;
    } else if (omega >= a1) && (omega < a2) {
        alpha = 1. - exp(1.0 + 1.0/((a3*(omega - a1)).powi(2) - 1.0));
    } else {
        alpha = 1.0;
    }
    let true_normal_vector = node.get_normal_vector();
    let normal_vector = alpha * true_normal_vector + (1.0 - alpha) * triangle_normal_vector;

    // evaluate Kernal
    let result = (&d.dot(&normal_vector) * s1) / (4.0*PI*((&d.mapv(|d| d.powi(2))).sum()).powf(1.5));
    result
}

// obtain gamma weights via interpolation on quadrature
pub fn calculate_kernal_integral_with_quadrature(triangle: &Triangle, list_of_nodes: &HashMap<usize, Node>, node: &Node, mut quadrature_number: usize) -> A2 {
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
        let inverse = A2::from_shape_vec((3, 3), vec![-1., -1., 1., 0., 1., 0., 1., 0., 0.]).unwrap();
        mapping_matrix = mapping_matrix.t().dot(&inverse);

        // constants for the quadrature
        let alpha = (6.0 - sqrt(15.0))/21.0;
        let beta = (9.0 + 2.0 * sqrt(15.0))/21.0;
        let gamma = (6.0 + sqrt(15.0))/21.0;
        let delta = (9.0 - 2.0 * sqrt(15.0))/21.0;
        let b = (155.0 - sqrt(15.0))/2400.0;
        let c = (155.0 + sqrt(15.0))/2400.0;

        // get quadrature nodes
        quadrature_nodes = A2::zeros((7, 3));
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
        let node_x = A2::from_elem((7, 1), node_coordinate[0]);
        let node_y = A2::from_elem((7, 1), node_coordinate[1]);
        let node_z = A2::from_elem((7, 1), node_coordinate[2]);

        let node_coordinate = concatenate(Axis(1), &[node_x.view(), node_y.view(), node_z.view()]).expect("cannot concatenate in quadrature integration");
        distances = node_coordinate - quadrature_nodes;
    } else if quadrature_number == 77 {
        // 7 point closed quadrature (Atkinson pg. 189)

        // get mapping matrix for baycentric coordinates
        let mut mapping_matrix = triangle.unmutable_get_coordinates(list_of_nodes);
        let inverse = A2::from_shape_vec((3, 3), vec![-1., -1., 1., 0., 1., 0., 1., 0., 0.]).unwrap();
        mapping_matrix = mapping_matrix.t().dot(&inverse);

        // get quadrature nodes

        let alpha = 0.0;
        let beta = 1.0;
        let gamma = 0.5;
        let delta = 0.0;
        let b = 1. / 40.;
        let c = 1. / 15.;

        quadrature_nodes = A2::zeros((7, 3));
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
        let node_x = A2::from_elem((7, 1), node_coordinate[0]);
        let node_y = A2::from_elem((7, 1), node_coordinate[1]);
        let node_z = A2::from_elem((7, 1), node_coordinate[2]);

        let node_coordinate = concatenate(Axis(1), &[node_x.view(), node_y.view(), node_z.view()]).expect("cannot concatenate in quadrature integration");
        distances = node_coordinate - quadrature_nodes;
        quadrature_number = 7;
    } else {
        panic!("cannot do it with the given number of quadrature nodes")
    }

    let distance_squared = distances.clone() * distances.clone();
    let mut d_val = distance_squared.sum_axis(Axis(1));
    d_val = d_val.mapv(|a| a.powf(1.5));

    let kernal_values = distances.dot(&normal_x).to_shape((quadrature_number, 1)).unwrap().to_owned() / ((4.*PI*d_val).to_shape((quadrature_number, 1)).unwrap());

    (kernal_values.t().to_owned() * weights.to_shape((1, quadrature_number)).unwrap().to_owned()).dot(&interpolation_function_values.t())
}

// obtain gamma weights via interpolation on quadrature
pub fn calculate_green_integral_with_quadrature(triangle: &Triangle, list_of_nodes: &HashMap<usize, Node>, node: &Node, mut quadrature_number: usize) -> A2 {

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
        let inverse = A2::from_shape_vec((3, 3), vec![-1., -1., 1., 0., 1., 0., 1., 0., 0.]).unwrap();
        mapping_matrix = mapping_matrix.t().dot(&inverse);

        // constants for the quadrature
        let alpha = (6.0 - sqrt(15.0))/21.0;
        let beta = (9.0 + 2.0 * sqrt(15.0))/21.0;
        let gamma = (6.0 + sqrt(15.0))/21.0;
        let delta = (9.0 - 2.0 * sqrt(15.0))/21.0;
        let b = (155.0 - sqrt(15.0))/2400.0;
        let c = (155.0 + sqrt(15.0))/2400.0;

        // get quadrature nodes
        quadrature_nodes = A2::zeros((7, 3));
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
        let node_x = A2::from_elem((7, 1), node_coordinate[0]);
        let node_y = A2::from_elem((7, 1), node_coordinate[1]);
        let node_z = A2::from_elem((7, 1), node_coordinate[2]);

        let node_coordinate = concatenate(Axis(1), &[node_x.view(), node_y.view(), node_z.view()]).expect("cannot concatenate in quadrature integration");
        distances = node_coordinate - quadrature_nodes;
    } else if quadrature_number == 77 {
        // 7 point closed quadrature (Atkinson pg. 189)

        // get mapping matrix for baycentric coordinates
        let mut mapping_matrix = triangle.unmutable_get_coordinates(list_of_nodes);
        let inverse = A2::from_shape_vec((3, 3), vec![-1., -1., 1., 0., 1., 0., 1., 0., 0.]).unwrap();
        mapping_matrix = mapping_matrix.t().dot(&inverse);

        // get quadrature nodes

        let alpha = 0.0;
        let beta = 1.0;
        let gamma = 0.5;
        let delta = 0.0;
        let b = 1. / 40.;
        let c = 1. / 15.;

        quadrature_nodes = A2::zeros((7, 3));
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
        let node_x = A2::from_elem((7, 1), node_coordinate[0]);
        let node_y = A2::from_elem((7, 1), node_coordinate[1]);
        let node_z = A2::from_elem((7, 1), node_coordinate[2]);

        let node_coordinate = concatenate(Axis(1), &[node_x.view(), node_y.view(), node_z.view()]).expect("cannot concatenate in quadrature integration");
        distances = node_coordinate - quadrature_nodes;
        quadrature_number = 7;
    } else {
        panic!("cannot do it with the given number of quadrature nodes")
    }
    
    let distance_squared = distances.clone() * distances.clone();
    let mut d_val = distance_squared.sum_axis(Axis(1));
    d_val = d_val.mapv(|a| a.powf(0.5));

    let green_values = - A2::ones((quadrature_number, 1)) / ((4.*PI*d_val).to_shape((quadrature_number, 1)).unwrap());
    
    (green_values.t().to_owned() * weights.to_shape((1, quadrature_number)).unwrap().to_owned()).dot(&interpolation_function_values.t())
}