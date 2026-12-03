use std::f64::{consts::PI, NAN};

use libm::{atan2, sin, sqrt};
use ndarray::s;
use ndarray_stats::DeviationExt;
use crate::integrals::{integrate_ixxx, integrate_ixxy, integrate_ixyy, integrate_iyyy};
use crate::utils::{cross_product, get_intepolation_constants, get_theta_2};

use crate::{A1, A2};

use super::{integrals::{integrate_i0, integrate_ix, integrate_iy, integrate_ixx, integrate_iyy, integrate_ixy, integrate_j0, integrate_jx, integrate_jy}, structures::ProjectionPoint};
use super::integrals::{geometric_xx, geometric_yy, geometric_xxy, geometric_xyy, geometric_xxx, geometric_yyy};

// evaluation of the different analytic integrals

// Integral of (Kernal * interpolation polynomial)
pub(crate) fn integrate_kernal_analytically(angle_signs: Vec<i8>, angle_bounds: Vec<&ProjectionPoint>, radius_start: f64, radius_end: f64, c:f64, normal: &A1, interpolation_constants: &A2) -> Vec<Vec<f64>> {
    let n = angle_signs.len();
    let number_of_gamma_nodes = interpolation_constants.shape()[0];

    // check that n is even
    if (n % 2) != 0 {
        panic!("number of boundaries is not even.")
    }

    let mut integral_vals = Vec::new();
    for _ in 0..number_of_gamma_nodes {
        integral_vals.push(Vec::new());
    }
    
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

        let i1_val = integrate_i0(phi_end, phi_start, c, radius_end, radius_start, d_norm_end, d_norm_start, sign_end, sign_start);
        let i2_val = integrate_ix(phi_end, phi_start, c, radius_end, radius_start, d_norm_end, d_norm_start, sign_end, sign_start);
        let i3_val = integrate_iy(phi_end, phi_start, c, radius_end, radius_start, d_norm_end, d_norm_start, sign_end, sign_start);
        let i4_val = integrate_ixx(phi_end, phi_start, c, radius_end, radius_start, d_norm_end, d_norm_start, sign_end, sign_start);
        let i5_val = integrate_iyy(phi_end, phi_start, c, radius_end, radius_start, d_norm_end, d_norm_start, sign_end, sign_start);
        let i6_val = integrate_ixy(phi_end, phi_start, c, radius_end, radius_start, d_norm_end, d_norm_start, sign_end, sign_start);

        // different number of integrals need to be computed depending on number of gamma nodes
        if number_of_gamma_nodes == 1 {
            let i1 = c * normal[2] * i1_val;
            let i2 = - normal[0] * i2_val;
            let i3 = - normal[1] * i3_val;
            
            let mut v = vec![i1, i2, i3];
            integral_vals[0].append(&mut v);
        } else if number_of_gamma_nodes == 3 {
            for i in 0..number_of_gamma_nodes {
                let i1 = c * normal[2] * interpolation_constants[[i, 0]] * i1_val;
                let i2 = (-normal[0] * interpolation_constants[[i, 0]] + c*normal[2]*interpolation_constants[[i, 1]]) * i2_val;
                let i3 = (-normal[1] * interpolation_constants[[i, 0]] + c*normal[2]*interpolation_constants[[i, 2]]) * i3_val;
                let i4 = (-normal[0] * interpolation_constants[[i, 1]]) * i4_val;
                let i5 = (-normal[1] * interpolation_constants[[i, 2]]) * i5_val;
                let i6 = (-normal[0] * interpolation_constants[[i, 2]] - normal[1] * interpolation_constants[[i, 1]]) * i6_val; 
                
                let mut v = vec![i1, i2, i3, i4, i5, i6];
                integral_vals[i].append(&mut v);
            }
        } else {
            panic!("number of gamma nodes is not 1 or 3")
        }

    } else {
        let n2 = n / 2;
        for k in 0..n2 {
            // println!("new region--------------------------------");
            let d_start = angle_bounds.get(2*k).unwrap().to_owned();
            let phi_start = d_start.get_angle();
            let d_norm_start = d_start.get_norm();
            let sign_start = angle_signs.get(2*k).unwrap().to_owned() as f64; // 1.0 or -1.0

            let d_end = angle_bounds.get(2*k + 1).unwrap().to_owned();
            let phi_end = d_end.get_angle();
            let d_norm_end = d_end.get_norm();
            let sign_end = angle_signs.get(2*k + 1).unwrap().to_owned() as f64; // 1.0 or -1.0

            let i0_val = integrate_i0(phi_end, phi_start, c, radius_end, radius_start, d_norm_end, d_norm_start, sign_end, sign_start);
            let ix_val = integrate_ix(phi_end, phi_start, c, radius_end, radius_start, d_norm_end, d_norm_start, sign_end, sign_start);
            let iy_val = integrate_iy(phi_end, phi_start, c, radius_end, radius_start, d_norm_end, d_norm_start, sign_end, sign_start);
            let ixx_val = integrate_ixx(phi_end, phi_start, c, radius_end, radius_start, d_norm_end, d_norm_start, sign_end, sign_start);
            let iyy_val = integrate_iyy(phi_end, phi_start, c, radius_end, radius_start, d_norm_end, d_norm_start, sign_end, sign_start);
            let ixy_val = integrate_ixy(phi_end, phi_start, c, radius_end, radius_start, d_norm_end, d_norm_start, sign_end, sign_start);

            // check for NaN values
            // println!("d norm start: {:?}, phi start: {:?}, sign start: {:?}\nd norm end: {:?}, phi end: {:?}, sign end: {:?}\nradius start: {:?}, radius end: {:?}\nc: {:?}\ni0: {:?}\tix: {:?}\tiy: {:?}\nixx: {:?}\tiyy: {:?}\tixy: {:?}", 
            //         d_norm_start, phi_start, sign_start, d_norm_end, phi_end, sign_end, radius_start, radius_end, &c, i0_val, ix_val, iy_val, ixx_val, iyy_val, ixy_val);
            
            // if !i0_val.is_finite() || !ix_val.is_finite() || !iy_val.is_finite() || !ixx_val.is_finite() || !iyy_val.is_finite() || !ixy_val.is_finite() {
            //     println!("d norm start: {:?}, phi start: {:?}, sign start: {:?}\nd norm end: {:?}, phi end: {:?}, sign end: {:?}\nradius start: {:?}, radius end: {:?}\nc: {:?}\ni0: {:?}\tix: {:?}\tiy: {:?}\nixx: {:?}\tiyy: {:?}\tixy: {:?}", 
            //         d_norm_start, phi_start, sign_start, d_norm_end, phi_end, sign_end, radius_start, radius_end, &c, i0_val, ix_val, iy_val, ixx_val, iyy_val, ixy_val);
            //     panic!("something is not finite");
            // }

            // different number of integrals need to be computed depending on number of gamma nodes
            if number_of_gamma_nodes == 1 {
                let i1 = c * normal[2] * i0_val;
                let i2 = - normal[0] * ix_val;
                let i3 = - normal[1] * iy_val;
                
                let mut v = vec![i1, i2, i3];
                integral_vals[0].append(&mut v);
            } else if number_of_gamma_nodes == 3 {
                for i in 0..number_of_gamma_nodes {
                    // println!("i: {:?} ------------", i);
                    let i1 = c * normal[2] * interpolation_constants[[i, 0]] * i0_val;
                    let i2 = (-normal[0] * interpolation_constants[[i, 0]] + c*normal[2]*interpolation_constants[[i, 1]]) * ix_val;
                    let i3 = (-normal[1] * interpolation_constants[[i, 0]] + c*normal[2]*interpolation_constants[[i, 2]]) * iy_val;
                    let i4 = (-normal[0] * interpolation_constants[[i, 1]]) * ixx_val;
                    let i5 = (-normal[1] * interpolation_constants[[i, 2]]) * iyy_val;
                    let i6 = (-normal[0] * interpolation_constants[[i, 2]] - normal[1] * interpolation_constants[[i, 1]]) * ixy_val; 
                    
                    let mut v = vec![i1, i2, i3, i4, i5, i6];
                    // println!("v: {:?}", v);
                    integral_vals[i].append(&mut v);
                }
            } else {
                panic!("number of gamma nodes is not 1 or 3")
            }
        }

    }
    integral_vals
}

// Integrate of (Green * interpolation polynomial)
pub(crate) fn integrate_green_analytically(angle_signs: Vec<i8>, angle_bounds: Vec<&ProjectionPoint>, radius_start: f64, radius_end: f64, c:f64, interpolation_constants: &A2) -> Vec<Vec<f64>> {
    let n = angle_signs.len();
    let number_of_gamma_nodes = interpolation_constants.shape()[0];

    // check that n is even
    if (n % 2) != 0 {
        panic!("number of boundaries is not even.")
    }

    let mut integral_vals = Vec::new();
    for _ in 0..number_of_gamma_nodes {
        integral_vals.push(Vec::new());
    }
    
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

        let j1_val = integrate_j0(phi_end, phi_start, c, radius_end, radius_start, d_norm_end, d_norm_start, sign_end, sign_start);
        let j2_val = integrate_jx(phi_end, phi_start, c, radius_end, radius_start, d_norm_end, d_norm_start, sign_end, sign_start);
        let j3_val = integrate_jy(phi_end, phi_start, c, radius_end, radius_start, d_norm_end, d_norm_start, sign_end, sign_start);

        // if !j1_val.is_finite() || !j2_val.is_finite() || !j3_val.is_finite() {
        //     println!("d norm start: {:?}, phi start: {:?}, sign start: {:?}\nd norm end: {:?}, phi end: {:?}, sign end: {:?}\nradius start: {:?}, radius end: {:?}\nc: {:?}\nj1: {:?}\tj2: {:?}\tj3: {:?}", 
        //         d_norm_start, phi_start, sign_start, d_norm_end, phi_end, sign_end, radius_start, radius_end, &c, j1_val, j2_val, j3_val);
        //     panic!("something is not finite");
        // }

        // different number of integrals need to be computed depending on number of gamma nodes
        if number_of_gamma_nodes == 1 {
            let j1 = j1_val;
            let mut v = vec![j1];
            integral_vals[0].append(&mut v);
        } else if number_of_gamma_nodes == 3 {
            for i in 0..3 {
                let j1 = interpolation_constants[[i, 0]] * j1_val;
                let j2 = interpolation_constants[[i, 1]] * j2_val;
                let j3 = interpolation_constants[[i, 2]] * j3_val;
                
                let mut v = vec![j1, j2, j3];
                integral_vals[i].append(&mut v);
            }
        } else {
            panic!("number of gamma nodes is not 1 or 3")
        }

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

            let j1_val = integrate_j0(phi_end, phi_start, c, radius_end, radius_start, d_norm_end, d_norm_start, sign_end, sign_start);
            let j2_val = integrate_jx(phi_end, phi_start, c, radius_end, radius_start, d_norm_end, d_norm_start, sign_end, sign_start);
            let j3_val = integrate_jy(phi_end, phi_start, c, radius_end, radius_start, d_norm_end, d_norm_start, sign_end, sign_start);
            
            // if !j1_val.is_finite() || !j2_val.is_finite() || !j3_val.is_finite() {
            //     println!("d norm start: {:?}, phi start: {:?}, sign start: {:?}\nd norm end: {:?}, phi end: {:?}, sign end: {:?}\nradius start: {:?}, radius end: {:?}\nc: {:?}\nj1: {:?}\tj2: {:?}\tj3: {:?}", 
            //         d_norm_start, phi_start, sign_start, d_norm_end, phi_end, sign_end, radius_start, radius_end, &c, j1_val, j2_val, j3_val);
            //     panic!("something is not finite");
            // }

            // different number of integrals need to be computed depending on number of gamma nodes
            if number_of_gamma_nodes == 1 {
                let mut v = vec![j1_val];
                integral_vals[0].append(&mut v);
            } else if number_of_gamma_nodes == 3 {
                for i in 0..3 {
                    let j1 = interpolation_constants[[i, 0]] * j1_val;
                    let j2 = interpolation_constants[[i, 1]] * j2_val;
                    let j3 = interpolation_constants[[i, 2]] * j3_val;
                    
                    let mut v = vec![j1, j2, j3];
                    integral_vals[i].append(&mut v);
                }
            } else {
                panic!("number of gamma nodes is not 1 or 3")
            }
        }

    }
    integral_vals
}


// integrate in radius and then in theta for the singular integrals using the second fundamental form
pub(crate) fn integrate_integral_geometrically(theta_2: f64, theta_end: f64, vertex_2_norm: f64, second_fundamental_form: &A2, interpolation_constants: &A2) -> Vec<Vec<f64>> {

    let mut integral_values = vec![Vec::new(), Vec::new(), Vec::new()];

    let sin_theta_2 = sin(theta_2);
    let vertex_2_norm_squared = vertex_2_norm.powi(2);
    let sin_theta_2_squared = sin_theta_2.powi(2);
    
    let xx_val = geometric_xx(theta_2, theta_end);
    let yy_val = geometric_yy(theta_2, theta_end);
    let xxy_val = geometric_xxy(theta_2, theta_end);
    let xyy_val = geometric_xyy(theta_2, theta_end);
    let xxx_val = geometric_xxx(theta_2, theta_end);
    let yyy_val = geometric_yyy(theta_2, theta_end);

    for k in 0..3 {
        // println!("-----------------------------");
        // println!("interp const: {:?}, {:?}, {:?}", interpolation_constants[[k, 0]], interpolation_constants[[k, 1]], interpolation_constants[[k, 2]]);
        let i1 = second_fundamental_form[[0, 0]] * interpolation_constants[[k, 0]] * vertex_2_norm * sin_theta_2 * xx_val;
        let i2 = second_fundamental_form[[1, 1]] * interpolation_constants[[k, 0]] * vertex_2_norm * sin_theta_2 * yy_val;
        let i3 = 0.5 * second_fundamental_form[[0, 0]] * interpolation_constants[[k, 2]] * vertex_2_norm_squared * sin_theta_2_squared * xxy_val;
        let i4 = 0.5 * second_fundamental_form[[1, 1]] * interpolation_constants[[k, 1]] * vertex_2_norm_squared * sin_theta_2_squared * xyy_val;
        let i5 = 0.5 * second_fundamental_form[[0, 0]] * interpolation_constants[[k, 1]] * vertex_2_norm_squared * sin_theta_2_squared * xxx_val;
        let i6 = 0.5 * second_fundamental_form[[1, 1]] * interpolation_constants[[k, 2]] * vertex_2_norm_squared * sin_theta_2_squared * yyy_val;
        // println!("i1: {:?}\ni2: {:?}\ni3: {:?}\ni4: {:?}\ni5: {:?}\ni6: {:?}", i1, i2, i3, i4, i5, i6);
        integral_values[k].append(&mut vec![i1, i2, i3, i4, i5, i6]);
    }

    integral_values
}

// geometric integral (integrate in radius first and then theta)
// outputs the weights for gamma as a 1x(number of interpolation nodes for gamma) matrix
pub(crate) fn geometric_method_integrate_integral(triangle: &A2, method: usize, second_fundamental_form: &A2, permutation_vector: Vec<usize>) -> A2 {

    // get interpolation constants
    let interpolation_constants = get_intepolation_constants(&triangle);
    
    // initialize gamma
    let mut gamma_weights = vec![Vec::new(), Vec::new(), Vec::new()];

    // calculate values needed for integral
    let theta_end = atan2(triangle[[2, 1]], triangle[[2, 0]]);
    let theta_2 = get_theta_2(triangle);
    if theta_2 == 0.0 {
        panic!("theta 2 should not be 0 as the triangle is not degenerate")
    }
    let vertex_2_norm = triangle.slice(s![1,..]).l2_dist(&A1::zeros(3)).unwrap();

    // evaluate integrals
    let mut weights = integrate_integral_geometrically(theta_2, theta_end, vertex_2_norm, second_fundamental_form, &interpolation_constants);
    for k in 0..3 {
        gamma_weights[k].append(&mut weights[permutation_vector[k]]);
    }

    // sum up all the values
    let mut final_weights = vec![0.0, 0.0, 0.0];
    if method == 0 {
        for i in 0..3 {
            final_weights[i] = gamma_weights[i].iter().sum();
        }
    } else if method == 1 {
        for i in 0..3 {
            final_weights[i] = special_sum(&gamma_weights[i]);
        }
    } else {
        for i in 0..3 {
            final_weights[i] = compensated_summation(&gamma_weights[i]);
        }
    }
    // sum all the values

    // divide by the 4 pi
    for i in 0..3 {
        final_weights[i] = final_weights[i] / (4.0 * PI);
    }

    if final_weights.contains(&NAN) {
        println!("final weights: {:?}", &final_weights);
        panic!("there is a NaN value");
    }
    // println!("final weights: {:?}", &final_weights);
    
    A2::from_shape_vec((1, 3), final_weights).unwrap()
}

pub(crate) fn geometric_method_nearby_integrate_integral(angle_signs: Vec<i8>, angle_bounds: Vec<&ProjectionPoint>, radius_start: f64, radius_end: f64, c:f64, normal: &A1, interpolation_constants: &A2, second_fundamental_form: &A2) -> Vec<Vec<f64>> {
    let n = angle_signs.len();
    let number_of_gamma_nodes = interpolation_constants.shape()[0];

    // check that n is even
    if (n % 2) != 0 {
        panic!("number of boundaries is not even.")
    }

    let mut integral_vals = Vec::new();
    for _ in 0..number_of_gamma_nodes {
        integral_vals.push(Vec::new());
    }
    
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

        let i0_val = integrate_i0(phi_end, phi_start, c, radius_end, radius_start, d_norm_end, d_norm_start, sign_end, sign_start);
        let ix_val = integrate_ix(phi_end, phi_start, c, radius_end, radius_start, d_norm_end, d_norm_start, sign_end, sign_start);
        let iy_val = integrate_iy(phi_end, phi_start, c, radius_end, radius_start, d_norm_end, d_norm_start, sign_end, sign_start);
        let ixx_val = integrate_ixx(phi_end, phi_start, c, radius_end, radius_start, d_norm_end, d_norm_start, sign_end, sign_start);
        let iyy_val = integrate_iyy(phi_end, phi_start, c, radius_end, radius_start, d_norm_end, d_norm_start, sign_end, sign_start);
        let ixy_val = integrate_ixy(phi_end, phi_start, c, radius_end, radius_start, d_norm_end, d_norm_start, sign_end, sign_start);
        let ixxx_val = integrate_ixxx(phi_end, phi_start, c, radius_end, radius_start, d_norm_end, d_norm_start, sign_end, sign_start);
        let iyyy_val = integrate_iyyy(phi_end, phi_start, c, radius_end, radius_start, d_norm_end, d_norm_start, sign_end, sign_start);
        let ixxy_val = integrate_ixxy(phi_end, phi_start, c, radius_end, radius_start, d_norm_end, d_norm_start, sign_end, sign_start);
        let ixyy_val = integrate_ixyy(phi_end, phi_start, c, radius_end, radius_start, d_norm_end, d_norm_start, sign_end, sign_start);
        
        // different number of integrals need to be computed depending on number of gamma nodes
        if number_of_gamma_nodes == 1 {
            let i1 = c * normal[2] * i0_val;
            let i2 = - normal[0] * ix_val;
            let i3 = - normal[1] * iy_val;
            let i4 = - normal[2]*second_fundamental_form[[0, 0]]/2.0 * ixx_val;
            let i5 = - normal[2]*second_fundamental_form[[0, 1]] * ixy_val;
            let i6 = - normal[2]*second_fundamental_form[[1, 1]]/2.0 * iyy_val;
            
            let mut v = vec![i1, i2, i3, i4, i5, i6];
            integral_vals[0].append(&mut v);
        } else if number_of_gamma_nodes == 3 {
            for i in 0..number_of_gamma_nodes {
                let i1 = c * normal[2] * interpolation_constants[[i, 0]] * i0_val;
                let i2 = (-normal[0] * interpolation_constants[[i, 0]] + c*normal[2]*interpolation_constants[[i, 1]]) * ix_val;
                let i3 = (-normal[1] * interpolation_constants[[i, 0]] + c*normal[2]*interpolation_constants[[i, 2]]) * iy_val;
                let i4 = (-normal[0] * interpolation_constants[[i, 1]] - interpolation_constants[[i, 0]] * normal[2]*second_fundamental_form[[0, 0]]/2.0) * ixx_val;
                let i5 = (-normal[1] * interpolation_constants[[i, 2]] - interpolation_constants[[i, 0]] * normal[2]*second_fundamental_form[[1, 1]]/2.0) * iyy_val;
                let i6 = (-normal[0] * interpolation_constants[[i, 2]] - normal[1] * interpolation_constants[[i, 1]] - interpolation_constants[[i, 0]] * normal[2]*second_fundamental_form[[0, 1]]) * ixy_val; 
                let i7 = (-interpolation_constants[[i, 1]] * normal[2]*second_fundamental_form[[0, 0]] / 2.0) * ixxx_val;
                let i8 = (-interpolation_constants[[i, 2]] * normal[2]*second_fundamental_form[[1, 1]] / 2.0) * iyyy_val;
                let i9 = (-interpolation_constants[[i, 1]] * normal[2]*second_fundamental_form[[0, 1]] / 2.0 - interpolation_constants[[i, 2]] * normal[2]*second_fundamental_form[[0, 0]] / 2.0) * ixxy_val;
                let i10 = (-interpolation_constants[[i, 1]] * normal[2]*second_fundamental_form[[1, 1]] / 2.0 - interpolation_constants[[i, 2]] * normal[2]*second_fundamental_form[[0, 1]] / 2.0) * ixyy_val;
                
                let mut v = vec![i1, i2, i3, i4, i5, i6, i7, i8, i9, i10];
                integral_vals[i].append(&mut v);
            }
        } else {
            panic!("number of gamma nodes is not 1 or 3")
        }

    } else {
        let n2 = n / 2;
        for k in 0..n2 {
            // println!("new region--------------------------------");
            let d_start = angle_bounds.get(2*k).unwrap().to_owned();
            let phi_start = d_start.get_angle();
            let d_norm_start = d_start.get_norm();
            let sign_start = angle_signs.get(2*k).unwrap().to_owned() as f64; // 1.0 or -1.0

            let d_end = angle_bounds.get(2*k + 1).unwrap().to_owned();
            let phi_end = d_end.get_angle();
            let d_norm_end = d_end.get_norm();
            let sign_end = angle_signs.get(2*k + 1).unwrap().to_owned() as f64; // 1.0 or -1.0

            let i0_val = integrate_i0(phi_end, phi_start, c, radius_end, radius_start, d_norm_end, d_norm_start, sign_end, sign_start);
            let ix_val = integrate_ix(phi_end, phi_start, c, radius_end, radius_start, d_norm_end, d_norm_start, sign_end, sign_start);
            let iy_val = integrate_iy(phi_end, phi_start, c, radius_end, radius_start, d_norm_end, d_norm_start, sign_end, sign_start);
            let ixx_val = integrate_ixx(phi_end, phi_start, c, radius_end, radius_start, d_norm_end, d_norm_start, sign_end, sign_start);
            let iyy_val = integrate_iyy(phi_end, phi_start, c, radius_end, radius_start, d_norm_end, d_norm_start, sign_end, sign_start);
            let ixy_val = integrate_ixy(phi_end, phi_start, c, radius_end, radius_start, d_norm_end, d_norm_start, sign_end, sign_start);
            let ixxx_val = integrate_ixxx(phi_end, phi_start, c, radius_end, radius_start, d_norm_end, d_norm_start, sign_end, sign_start);
            let iyyy_val = integrate_iyyy(phi_end, phi_start, c, radius_end, radius_start, d_norm_end, d_norm_start, sign_end, sign_start);
            let ixxy_val = integrate_ixxy(phi_end, phi_start, c, radius_end, radius_start, d_norm_end, d_norm_start, sign_end, sign_start);
            let ixyy_val = integrate_ixyy(phi_end, phi_start, c, radius_end, radius_start, d_norm_end, d_norm_start, sign_end, sign_start);
            
            // println!("interpolation constants: {:?}", interpolation_constants);
            // println!("i0: {:?}\tix: {:?}\tiy: {:?}\tixx: {:?}\tiyy: {:?}\tixy: {:?}\tixxx: {:?}\tiyyy: {:?}\tixxy: {:?}\tixyy: {:?}", i0_val, ix_val, iy_val, ixx_val, iyy_val, ixy_val, ixxx_val, iyyy_val, ixxy_val, ixyy_val);


            // different number of integrals need to be computed depending on number of gamma nodes
            if number_of_gamma_nodes == 1 {
                let i1 = c * normal[2] * i0_val;
                let i2 = - normal[0] * ix_val;
                let i3 = - normal[1] * iy_val;
                let i4 = - normal[2]*second_fundamental_form[[0, 0]]/2.0 * ixx_val;
                let i5 = - normal[2]*second_fundamental_form[[0, 1]] * ixy_val;
                let i6 = - normal[2]*second_fundamental_form[[1, 1]]/2.0 * iyy_val;
                
                let mut v = vec![i1, i2, i3, i4, i5, i6];
                integral_vals[0].append(&mut v);
            } else if number_of_gamma_nodes == 3 {
                for i in 0..number_of_gamma_nodes {
                    // let i1 = c * normal[2] * interpolation_constants[[i, 0]] * i0_val;
                    // let i2 = (-normal[0] * interpolation_constants[[i, 0]] + c*normal[2]*interpolation_constants[[i, 1]]) * ix_val;
                    // let i3 = (-normal[1] * interpolation_constants[[i, 0]] + c*normal[2]*interpolation_constants[[i, 2]]) * iy_val;
                    // let i4 = (-normal[0] * interpolation_constants[[i, 1]] - interpolation_constants[[i, 0]] * normal[2]*second_fundamental_form[[0, 0]]/2.0) * ixx_val;
                    // let i5 = (-normal[1] * interpolation_constants[[i, 2]] - interpolation_constants[[i, 0]] * normal[2]*second_fundamental_form[[1, 1]]/2.0) * iyy_val;
                    // let i6 = (-normal[0] * interpolation_constants[[i, 2]] - normal[1] * interpolation_constants[[i, 1]] - interpolation_constants[[i, 0]] * normal[2]*second_fundamental_form[[0, 1]]) * ixy_val; 
                    // let i7 = (-interpolation_constants[[i, 1]] * normal[2]*second_fundamental_form[[0, 0]] / 2.0) * ixxx_val;
                    // let i8 = (-interpolation_constants[[i, 2]] * normal[2]*second_fundamental_form[[1, 1]] / 2.0) * iyyy_val;
                    // let i9 = (-interpolation_constants[[i, 1]] * normal[2]*second_fundamental_form[[0, 1]] - interpolation_constants[[i, 2]] * normal[2]*second_fundamental_form[[0, 0]] / 2.0) * ixxy_val;
                    // let i10 = (-interpolation_constants[[i, 1]] * normal[2]*second_fundamental_form[[1, 1]] / 2.0 - interpolation_constants[[i, 2]] * normal[2]*second_fundamental_form[[0, 1]]) * ixyy_val;

                    let i1 = 0.0;
                    let i2 = 0.0;
                    let i3 = 0.0;
                    let i4 = (- interpolation_constants[[i, 0]] * second_fundamental_form[[0, 0]] / 2.0) * ixx_val;
                    let i5 = (- interpolation_constants[[i, 0]] * second_fundamental_form[[1, 1]] / 2.0) * iyy_val;
                    let i6 = (- interpolation_constants[[i, 0]] * second_fundamental_form[[0, 1]]) * ixy_val; 
                    let i7 = (- interpolation_constants[[i, 1]] * second_fundamental_form[[0, 0]] / 2.0) * ixxx_val;
                    let i8 = (- interpolation_constants[[i, 2]] * second_fundamental_form[[1, 1]] / 2.0) * iyyy_val;
                    let i9 = (- interpolation_constants[[i, 1]] * second_fundamental_form[[0, 1]] - interpolation_constants[[i, 2]] * second_fundamental_form[[0, 0]] / 2.0) * ixxy_val;
                    let i10 = (- interpolation_constants[[i, 1]] * second_fundamental_form[[1, 1]] / 2.0 - interpolation_constants[[i, 2]] * second_fundamental_form[[0, 1]]) * ixyy_val;
                    
                    println!("d norm start: {:?}, phi start: {:?}, sign start: {:?}\nd norm end: {:?}, phi end: {:?}, sign end: {:?}\nradius start: {:?}, radius end: {:?}\nc: {:?}\ni1: {:?}\ti2: {:?}\ti3: {:?}\ni4: {:?}\ti5: {:?}\ti6: {:?}\ni7: {:?}\ti8: {:?}\ti9: {:?}\ti10:{:?}", 
                        d_norm_start, phi_start, sign_start, d_norm_end, phi_end, sign_end, radius_start, radius_end, &c, i1, i2, i3, i4, i5, i6, i7, i8, i9, i10);
                    

                    let mut v = vec![i1, i2, i3, i4, i5, i6, i7, i8, i9, i10];
                    println!("sum: {:?}-----------", i1+i2+i3+i4+i5+i6+i7+i8+i9+i10);

                    integral_vals[i].append(&mut v);
                }
            } else {
                panic!("number of gamma nodes is not 1 or 3")
            }
        }

    }
    integral_vals
}


pub(crate) fn special_sum(v: &Vec<f64>) -> f64 {
    let mut positive_values = Vec::new();
    let mut negative_values = Vec::new();
    for k in v {
        if *k < 0.0 {
            negative_values.push(-k);
        } else {
            positive_values.push(k)
        }
    }
    let mut pos_val = 0.0;
    for k in positive_values {
        pos_val += k;
    }
    let mut neg_val = 0.0;
    for k in negative_values {
        neg_val += k;
    }
    //println!("positive: {:?}, negative: {:?}", &pos_val, &neg_val);

    pos_val - neg_val
}

pub(crate) fn compensated_summation(v: &Vec<f64>) -> f64 {
    let mut sum = 0.0;
    let mut error = 0.0;
    for k in v {
        let y = *k - error;
        let t = sum + y;
        error = (t - sum) - y;
        sum = t;
    }
    sum
}


// // integration for singular integral 
// // integrates I7, .. I11 3 times each, one for each gamma_i 
// fn integrate_singular_integral_analytically(angle_signs: Vec<i8>, angle_bounds: Vec<&ProjectionPoint>, radius_start: f64, radius_end: f64, normal: &A1, interpolation_constants: &A2) -> Vec<Vec<f64>> {
//     let n = angle_signs.len();
//     // check that n is even
//     if (n % 2) != 0 {
//         panic!("number of boundaries is not even.")
//     }

//     let mut integral_vals = vec![Vec::new(), Vec::new(), Vec::new()];
    
//     if n == 0 {
//         panic!("singular integral should not contain origin");
//     } else {
//         let n2 = n / 2;
//         for k in 0..n2 {
//             let d_start = angle_bounds.get(2*k).unwrap().to_owned();
//             let phi_start = d_start.get_angle();
//             let d_norm_start = d_start.get_norm();
//             let sign_start = angle_signs.get(2*k).unwrap().to_owned() as f64; // 1.0 or -1.0

//             let d_end = angle_bounds.get(2*k + 1).unwrap().to_owned();
//             let phi_end = d_end.get_angle();
//             let d_norm_end = d_end.get_norm();
//             let sign_end = angle_signs.get(2*k + 1).unwrap().to_owned() as f64; // 1.0 or -1.0
            
//             // println!("********************* k = {:} *****************************", &k);
//             // println!("phi start: {:?}, sign start: {:?}, d start: {:?}", &phi_start, &sign_start, &d_norm_start);
//             // println!("phi end: {:?}, sign end: {:?}, d end: {:?}", &phi_end, &sign_end, &d_norm_end);
//             // println!("start radius: {:?}", &radius_start);
//             // println!("end radius: {:?}", &radius_end);

//             let i7_val = integrate_i7(phi_end, phi_start, radius_end, radius_start, d_norm_end, d_norm_start, sign_end, sign_start);
//             let i8_val = integrate_i8(phi_end, phi_start, radius_end, radius_start, d_norm_end, d_norm_start, sign_end, sign_start);
//             let i9_val = integrate_i9(phi_end, phi_start, radius_end, radius_start, d_norm_end, d_norm_start, sign_end, sign_start);
//             let i10_val = integrate_i10(phi_end, phi_start, radius_end, radius_start, d_norm_end, d_norm_start, sign_end, sign_start);
//             let i11_val = integrate_i11(phi_end, phi_start, radius_end, radius_start, d_norm_end, d_norm_start, sign_end, sign_start);
            
//             // println!("test 7: {:?}", i7_val);
//             // println!("test 8: {:?}", i8_val);
//             // println!("test 9: {:?}", i9_val);
//             // println!("test 10: {:?}", i10_val);
//             // println!("test 11: {:?}", i11_val);

//             // compute 6 integrals
//             for i in 0..3 {
//                 let i7 = normal[0] * interpolation_constants[[i, 0]] * i7_val;
//                 let i8 = normal[1] * interpolation_constants[[i, 0]] * i8_val;
//                 let i9 = normal[0] * interpolation_constants[[i, 1]] * i9_val;
//                 let i10 = normal[1] * interpolation_constants[[i, 1]] * i10_val;
//                 let i11 = (normal[0] * interpolation_constants[[i, 1]] + normal[1] * interpolation_constants[[i, 0]]) * i11_val;
                
//                 let mut v = vec![i7, i8, i9, i10, i11];
//                 // println!("{:?}: sum = {:?}", i, i1 + i2 + i3 + i4 + i5 + i6);
//                 integral_vals[i].append(&mut v);
//             }
//         }

//     }
//     //println!("--------integral vals: \n{:?}", &integral_vals);
//     integral_vals
// }

#[allow(dead_code)]
pub fn centroid_method_integrate_integral(triangle: &A2, permutation_vector: Vec<usize>) -> A2 {
    // get interpolation constants
    let interpolation_constants = get_intepolation_constants(&triangle);
    
    // initialize gamma
    let mut gamma_weights = vec![0.0, 0.0, 0.0];

    // get centroid
    let centroid_x = triangle[[0, 0]] + triangle[[1, 0]] + triangle[[2, 0]];
    let centroid_y = triangle[[0, 1]] + triangle[[1, 1]] + triangle[[2, 1]];
    let centroid_z = triangle[[0, 2]] + triangle[[1, 2]] + triangle[[2, 2]];
    let centroid_norm = sqrt(centroid_x.powi(2) + centroid_y.powi(2) + centroid_z.powi(2));


    // get area of triangle
    let a = A1::from_vec(vec![triangle[[1, 0]] - triangle[[0, 0]], triangle[[1, 1]] - triangle[[0, 1]], triangle[[1, 2]] - triangle[[0, 2]]]);
    let b = A1::from_vec(vec![triangle[[2, 0]] - triangle[[0, 0]], triangle[[2, 1]] - triangle[[0, 1]], triangle[[2, 2]] - triangle[[0, 2]]]);

    let c = cross_product(&a, &b);
    let norm = c.l2_dist(&A1::zeros(3)).unwrap();
    
    let area = norm / 2.0;

    // evaluate functions at centroid
    
    // gamma 1
    let mut weights = vec![0.0, 0.0, 0.0];
    weights[0] += interpolation_constants[[0, 0]] * (-centroid_z) / (4.0 * PI * centroid_norm.powi(3)) * area;
    weights[0] += interpolation_constants[[0, 1]] * (-centroid_z * centroid_x) / (4.0 * PI * centroid_norm.powi(3)) * area;
    weights[0] += interpolation_constants[[0, 2]] * (-centroid_z * centroid_y) / (4.0 * PI * centroid_norm.powi(3)) * area;
    
    // gamma 2
    weights[1] += interpolation_constants[[1, 0]] * (-centroid_z) / (4.0 * PI * centroid_norm.powi(3)) * area;
    weights[1] += interpolation_constants[[1, 1]] * (-centroid_z * centroid_x) / (4.0 * PI * centroid_norm.powi(3)) * area;
    weights[1] += interpolation_constants[[1, 2]] * (-centroid_z * centroid_y) / (4.0 * PI * centroid_norm.powi(3)) * area;

    // gamma 3
    weights[2] += interpolation_constants[[2, 0]] * (-centroid_z) / (4.0 * PI * centroid_norm.powi(3)) * area;
    weights[2] += interpolation_constants[[2, 1]] * (-centroid_z * centroid_x) / (4.0 * PI * centroid_norm.powi(3)) * area;
    weights[2] += interpolation_constants[[2, 2]] * (-centroid_z * centroid_y) / (4.0 * PI * centroid_norm.powi(3)) * area;

    for k in 0..3 {
        gamma_weights[k] = weights[permutation_vector[k]];
    }

    A2::from_shape_vec((1, 3), gamma_weights).unwrap()
}