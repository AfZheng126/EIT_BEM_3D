use std::f64::{consts::PI};

use dual_numbers::dual::Dual;
use dual_numbers::{atan2_dual, dual_l2_norm};
use ndarray::s;
use num_complex::Complex64;
use crate::integrals::{integrate_ixxx, integrate_ixxy, integrate_ixyy, integrate_iyyy};
use crate::utils::{get_intepolation_constants, get_theta_2};

use crate::{D1, D2};

use super::{integrals::{integrate_i0, integrate_ix, integrate_iy, integrate_ixx, integrate_iyy, integrate_ixy, integrate_j0, integrate_jx, integrate_jy}, structures::ProjectionPoint};
use super::integrals::{geometric_xx, geometric_yy, geometric_xxy, geometric_xyy, geometric_xxx, geometric_yyy};

// evaluation of the different analytic integrals

// Integral of (Kernal * interpolation polynomial)
pub(crate) fn integrate_kernal_analytically(angle_signs: Vec<i8>, angle_bounds: Vec<&ProjectionPoint>, radius_s: Dual, radius_e: Dual, c:Dual, normal: &D1, interpolation_constants: &D2) -> Vec<Vec<Dual>> {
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
        let phi_s = Dual::constant(Complex64::new(PI / 2., 0.0));
        let d_norm_s = Dual::zero();
        let sign_s = -Dual::one();
        // this makes phi - arccos(0) = 0

        let phi_e = Dual::constant(Complex64::new(3. * PI / 2., 0.0));
        let d_norm_e = Dual::zero();
        let sign_e = Dual::one();
        // this makes phi + arccos(0) = 2pi

        let i1_val = integrate_i0(phi_e.clone(), phi_s.clone(), c.clone(), radius_e.clone(), radius_s.clone(), d_norm_e.clone(), d_norm_s.clone(), sign_e.clone(), sign_s.clone());
        let i2_val = integrate_ix(phi_e.clone(), phi_s.clone(), c.clone(), radius_e.clone(), radius_s.clone(), d_norm_e.clone(), d_norm_s.clone(), sign_e.clone(), sign_s.clone());
        let i3_val = integrate_iy(phi_e.clone(), phi_s.clone(), c.clone(), radius_e.clone(), radius_s.clone(), d_norm_e.clone(), d_norm_s.clone(), sign_e.clone(), sign_s.clone());
        let i4_val = integrate_ixx(phi_e.clone(), phi_s.clone(), c.clone(), radius_e.clone(), radius_s.clone(), d_norm_e.clone(), d_norm_s.clone(), sign_e.clone(), sign_s.clone());
        let i5_val = integrate_iyy(phi_e.clone(), phi_s.clone(), c.clone(), radius_e.clone(), radius_s.clone(), d_norm_e.clone(), d_norm_s.clone(), sign_e.clone(), sign_s.clone());
        let i6_val = integrate_ixy(phi_e.clone(), phi_s.clone(), c.clone(), radius_e.clone(), radius_s.clone(), d_norm_e.clone(), d_norm_s.clone(), sign_e.clone(), sign_s.clone());

        // different number of integrals need to be computed depending on number of gamma nodes
        if number_of_gamma_nodes == 1 {
            let i1 = c * normal[2].clone() * i1_val;
            let i2 = - normal[0].clone() * i2_val;
            let i3 = - normal[1].clone() * i3_val;
            
            let mut v = vec![i1, i2, i3];
            integral_vals[0].append(&mut v);
        } else if number_of_gamma_nodes == 3 {
            for i in 0..number_of_gamma_nodes {
                let i1 = c.clone() * normal[2].clone() * interpolation_constants[[i, 0]].clone() * i1_val.clone();
                let i2 = (-normal[0].clone() * interpolation_constants[[i, 0]].clone() + c.clone()*normal[2].clone()*interpolation_constants[[i, 1]].clone()) * i2_val.clone();
                let i3 = (-normal[1].clone() * interpolation_constants[[i, 0]].clone() + c.clone()*normal[2].clone()*interpolation_constants[[i, 2]].clone()) * i3_val.clone();
                let i4 = (-normal[0].clone() * interpolation_constants[[i, 1]].clone()) * i4_val.clone();
                let i5 = (-normal[1].clone() * interpolation_constants[[i, 2]].clone()) * i5_val.clone();
                let i6 = (-normal[0].clone() * interpolation_constants[[i, 2]].clone() - normal[1].clone() * interpolation_constants[[i, 1]].clone()) * i6_val.clone(); 
                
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
            let phi_s = d_start.get_angle();
            let d_norm_s = d_start.get_norm();
            let sign_s = angle_signs.get(2*k).unwrap().to_owned() as f64; // 1.0 or -1.0
            let sign_s = Dual::constant(Complex64::new(sign_s, 0.0));

            let d_end = angle_bounds.get(2*k + 1).unwrap().to_owned();
            let phi_e = d_end.get_angle();
            let d_norm_e = d_end.get_norm();
            let sign_e = angle_signs.get(2*k + 1).unwrap().to_owned() as f64; // 1.0 or -1.0
            let sign_e = Dual::constant(Complex64::new(sign_e.clone(), 0.0));


            let i0_val = integrate_i0(phi_e.clone(), phi_s.clone(), c.clone(), radius_e.clone(), radius_s.clone(), d_norm_e.clone(), d_norm_s.clone(), sign_e.clone(), sign_s.clone());
            let ix_val = integrate_ix(phi_e.clone(), phi_s.clone(), c.clone(), radius_e.clone(), radius_s.clone(), d_norm_e.clone(), d_norm_s.clone(), sign_e.clone(), sign_s.clone());
            let iy_val = integrate_iy(phi_e.clone(), phi_s.clone(), c.clone(), radius_e.clone(), radius_s.clone(), d_norm_e.clone(), d_norm_s.clone(), sign_e.clone(), sign_s.clone());
            let ixx_val = integrate_ixx(phi_e.clone(), phi_s.clone(), c.clone(), radius_e.clone(), radius_s.clone(), d_norm_e.clone(), d_norm_s.clone(), sign_e.clone(), sign_s.clone());
            let iyy_val = integrate_iyy(phi_e.clone(), phi_s.clone(), c.clone(), radius_e.clone(), radius_s.clone(), d_norm_e.clone(), d_norm_s.clone(), sign_e.clone(), sign_s.clone());
            let ixy_val = integrate_ixy(phi_e.clone(), phi_s.clone(), c.clone(), radius_e.clone(), radius_s.clone(), d_norm_e.clone(), d_norm_s.clone(), sign_e.clone(), sign_s.clone());

            // check for NaN values
            // println!("d norm start: {:?}, phi start: {:?}, sign start: {:?}\nd norm end: {:?}, phi end: {:?}, sign end: {:?}\nradius start: {:?}, radius end: {:?}\nc: {:?}\ni0: {:?}\tix: {:?}\tiy: {:?}\nixx: {:?}\tiyy: {:?}\tixy: {:?}", 
            //         d_norm_s.clone(), phi_s.clone(), sign_s, d_norm_e.clone(), phi_e.clone(), sign_e.clone(), radius_s.clone(), radius_e.clone(), &c.clone(), i0_val, ix_val, iy_val, ixx_val, iyy_val, ixy_val);
            
            // if !i0_val.is_finite() || !ix_val.is_finite() || !iy_val.is_finite() || !ixx_val.is_finite() || !iyy_val.is_finite() || !ixy_val.is_finite() {
            //     println!("d norm start: {:?}, phi start: {:?}, sign start: {:?}\nd norm end: {:?}, phi end: {:?}, sign end: {:?}\nradius start: {:?}, radius end: {:?}\nc: {:?}\ni0: {:?}\tix: {:?}\tiy: {:?}\nixx: {:?}\tiyy: {:?}\tixy: {:?}", 
            //         d_norm_s.clone(), phi_s.clone(), sign_s, d_norm_e.clone(), phi_e.clone(), sign_e.clone(), radius_s.clone(), radius_e.clone(), &c.clone(), i0_val, ix_val, iy_val, ixx_val, iyy_val, ixy_val);
            //     panic!("something is not finite");
            // }

            // different number of integrals need to be computed depending on number of gamma nodes
            if number_of_gamma_nodes == 1 {
                let i1 = c.clone() * normal[2].clone() * i0_val;
                let i2 = - normal[0].clone() * ix_val;
                let i3 = - normal[1].clone() * iy_val;
                
                let mut v = vec![i1, i2, i3];
                integral_vals[0].append(&mut v);
            } else if number_of_gamma_nodes == 3 {
                for i in 0..number_of_gamma_nodes {
                    // println!("i: {:?} ------------", i);
                    let i1 = c.clone() * normal[2].clone() * interpolation_constants[[i, 0]].clone() * i0_val.clone();
                    let i2 = (-normal[0].clone() * interpolation_constants[[i, 0]].clone() + c.clone()*normal[2].clone()*interpolation_constants[[i, 1]].clone()) * ix_val.clone();
                    let i3 = (-normal[1].clone() * interpolation_constants[[i, 0]].clone() + c.clone()*normal[2].clone()*interpolation_constants[[i, 2]].clone()) * iy_val.clone();
                    let i4 = (-normal[0].clone() * interpolation_constants[[i, 1]].clone()) * ixx_val.clone();
                    let i5 = (-normal[1].clone() * interpolation_constants[[i, 2]].clone()) * iyy_val.clone();
                    let i6 = (-normal[0].clone() * interpolation_constants[[i, 2]].clone() - normal[1].clone() * interpolation_constants[[i, 1]].clone()) * ixy_val.clone(); 
                    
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
pub(crate) fn integrate_green_analytically(angle_signs: Vec<i8>, angle_bounds: Vec<&ProjectionPoint>, radius_s: Dual, radius_e: Dual, c:Dual, interpolation_constants: &D2) -> Vec<Vec<Dual>> {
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
        let phi_s = Dual::constant(Complex64::new(PI / 2., 0.0));
        let d_norm_s = Dual::zero();
        let sign_s = -Dual::one();
        // this makes phi - arccos(0) = 0

        let phi_e =Dual::constant(Complex64::new(3. * PI / 2., 0.0));
        let d_norm_e = Dual::zero();
        let sign_e = Dual::one();
        // this makes phi + arccos(0) = 2pi

        let j1_val = integrate_j0(phi_e.clone(), phi_s.clone(), c.clone(), radius_e.clone(), radius_s.clone(), d_norm_e.clone(), d_norm_s.clone(), sign_e.clone(), sign_s.clone());
        let j2_val = integrate_jx(phi_e.clone(), phi_s.clone(), c.clone(), radius_e.clone(), radius_s.clone(), d_norm_e.clone(), d_norm_s.clone(), sign_e.clone(), sign_s.clone());
        let j3_val = integrate_jy(phi_e.clone(), phi_s.clone(), c.clone(), radius_e.clone(), radius_s.clone(), d_norm_e.clone(), d_norm_s.clone(), sign_e.clone(), sign_s.clone());

        // if !j1_val.is_finite() || !j2_val.is_finite() || !j3_val.is_finite() {
        //     println!("d norm start: {:?}, phi start: {:?}, sign start: {:?}\nd norm end: {:?}, phi end: {:?}, sign end: {:?}\nradius start: {:?}, radius end: {:?}\nc: {:?}\nj1: {:?}\tj2: {:?}\tj3: {:?}", 
        //         d_norm_s.clone(), phi_s.clone(), sign_s, d_norm_e.clone(), phi_e.clone(), sign_e.clone(), radius_s.clone(), radius_e.clone(), &c.clone(), j1_val, j2_val, j3_val);
        //     panic!("something is not finite");
        // }

        // different number of integrals need to be computed depending on number of gamma nodes
        if number_of_gamma_nodes == 1 {
            let j1 = j1_val;
            let mut v = vec![j1];
            integral_vals[0].append(&mut v);
        } else if number_of_gamma_nodes == 3 {
            for i in 0..3 {
                let j1 = interpolation_constants[[i, 0]].clone() * j1_val.clone();
                let j2 = interpolation_constants[[i, 1]].clone() * j2_val.clone();
                let j3 = interpolation_constants[[i, 2]].clone() * j3_val.clone();
                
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
            let phi_s = d_start.get_angle();
            let d_norm_s = d_start.get_norm();
            let sign_s = angle_signs.get(2*k).unwrap().to_owned() as f64; // 1.0 or -1.0
            let sign_s = Dual::constant(Complex64::new(sign_s, 0.0));

            let d_end = angle_bounds.get(2*k + 1).unwrap().to_owned();
            let phi_e = d_end.get_angle();
            let d_norm_e = d_end.get_norm();
            let sign_e = angle_signs.get(2*k + 1).unwrap().to_owned() as f64; // 1.0 or -1.0
            let sign_e = Dual::constant(Complex64::new(sign_e, 0.0));

            let j1_val = integrate_j0(phi_e.clone(), phi_s.clone(), c.clone(), radius_e.clone(), radius_s.clone(), d_norm_e.clone(), d_norm_s.clone(), sign_e.clone(), sign_s.clone());
            let j2_val = integrate_jx(phi_e.clone(), phi_s.clone(), c.clone(), radius_e.clone(), radius_s.clone(), d_norm_e.clone(), d_norm_s.clone(), sign_e.clone(), sign_s.clone());
            let j3_val = integrate_jy(phi_e.clone(), phi_s.clone(), c.clone(), radius_e.clone(), radius_s.clone(), d_norm_e.clone(), d_norm_s.clone(), sign_e.clone(), sign_s.clone());
            
            // if !j1_val.is_finite() || !j2_val.is_finite() || !j3_val.is_finite() {
            //     println!("d norm start: {:?}, phi start: {:?}, sign start: {:?}\nd norm end: {:?}, phi end: {:?}, sign end: {:?}\nradius start: {:?}, radius end: {:?}\nc: {:?}\nj1: {:?}\tj2: {:?}\tj3: {:?}", 
            //         d_norm_s.clone(), phi_s.clone(), sign_s, d_norm_e.clone(), phi_e.clone(), sign_e.clone(), radius_s.clone(), radius_e.clone(), &c.clone(), j1_val, j2_val, j3_val);
            //     panic!("something is not finite");
            // }

            // different number of integrals need to be computed depending on number of gamma nodes
            if number_of_gamma_nodes == 1 {
                let mut v = vec![j1_val];
                integral_vals[0].append(&mut v);
            } else if number_of_gamma_nodes == 3 {
                for i in 0..3 {
                    let j1 = interpolation_constants[[i, 0]].clone() * j1_val.clone();
                    let j2 = interpolation_constants[[i, 1]].clone() * j2_val.clone();
                    let j3 = interpolation_constants[[i, 2]].clone() * j3_val.clone();
                    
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
pub(crate) fn integrate_integral_geometrically(theta_2: Dual, theta_end: Dual, vertex_2_norm: Dual, second_fundamental_form: &D2, interpolation_constants: &D2) -> Vec<Vec<Dual>> {

    let mut integral_values = vec![Vec::new(), Vec::new(), Vec::new()];

    let sin_theta_2 = (theta_2).sin();
    let vertex_2_norm_squared = vertex_2_norm.clone().powi(2);
    let sin_theta_2_squared = sin_theta_2.clone().powi(2);
    
    let xx_val = geometric_xx(theta_2.clone(), theta_end.clone());
    let yy_val = geometric_yy(theta_2.clone(), theta_end.clone());
    let xxy_val = geometric_xxy(theta_2.clone(), theta_end.clone());
    let xyy_val = geometric_xyy(theta_2.clone(), theta_end.clone());
    let xxx_val = geometric_xxx(theta_2.clone(), theta_end.clone());
    let yyy_val = geometric_yyy(theta_2.clone(), theta_end.clone());

    for k in 0..3 {
        // println!("-----------------------------");
        // println!("interp const: {:?}, {:?}, {:?}", interpolation_constants[[k, 0]].clone(), interpolation_constants[[k, 1]].clone(), interpolation_constants[[k, 2]].clone());
        let i1 = second_fundamental_form[[0, 0]].clone() * interpolation_constants[[k, 0]].clone() * vertex_2_norm.clone() * sin_theta_2.clone() * xx_val.clone();
        let i2 = second_fundamental_form[[1, 1]].clone() * interpolation_constants[[k, 0]].clone() * vertex_2_norm.clone() * sin_theta_2.clone() * yy_val.clone();
        let i3 = second_fundamental_form[[0, 0]].clone() * interpolation_constants[[k, 2]].clone() * vertex_2_norm_squared.clone() * sin_theta_2_squared.clone() * xxy_val.clone() * 0.5;
        let i4 = second_fundamental_form[[1, 1]].clone() * interpolation_constants[[k, 1]].clone() * vertex_2_norm_squared.clone() * sin_theta_2_squared.clone() * xyy_val.clone() * 0.5;
        let i5 = second_fundamental_form[[0, 0]].clone() * interpolation_constants[[k, 1]].clone() * vertex_2_norm_squared.clone() * sin_theta_2_squared.clone() * xxx_val.clone() * 0.5;
        let i6 = second_fundamental_form[[1, 1]].clone() * interpolation_constants[[k, 2]].clone() * vertex_2_norm_squared.clone() * sin_theta_2_squared.clone() * yyy_val.clone() * 0.5;
        // println!("i1: {:?}\ni2: {:?}\ni3: {:?}\ni4: {:?}\ni5: {:?}\ni6: {:?}", i1, i2, i3, i4, i5, i6);
        integral_values[k].append(&mut vec![i1, i2, i3, i4, i5, i6]);
    }

    integral_values
}

// geometric integral (integrate in radius first and then theta)
// outputs the weights for gamma as a 1x(number of interpolation nodes for gamma) matrix
pub(crate) fn geometric_method_integrate_integral(triangle: &D2, method: usize, second_fundamental_form: &D2, permutation_vector: Vec<usize>) -> D2 {

    // get interpolation constants
    let interpolation_constants = get_intepolation_constants(&triangle);
    
    // initialize gamma
    let mut gamma_weights = vec![Vec::new(), Vec::new(), Vec::new()];

    // calculate values needed for integral
    let theta_end = atan2_dual(&triangle[[2, 1]], &triangle[[2, 0]]);
    let theta_2 = get_theta_2(triangle);
    if theta_2.get_value().re == 0.0 {
        panic!("theta 2 should not be 0 as the triangle is not degenerate")
    }
    let vertex_2_norm = dual_l2_norm(&triangle.slice(s![1,..]).to_owned());

    // evaluate integrals
    let mut weights = integrate_integral_geometrically(theta_2, theta_end, vertex_2_norm, second_fundamental_form, &interpolation_constants);
    for k in 0..3 {
        gamma_weights[k].append(&mut weights[permutation_vector[k]]);
    }

    // sum up all the values
    let mut final_weights = vec![Dual::zero(), Dual::zero(), Dual::zero()];
    if method == 0 {
        for i in 0..3 {
            final_weights[i] = gamma_weights[i].iter().sum();
        }
    } else if method == 1 {
        for i in 0..3 {
            final_weights[i] = special_sum(gamma_weights[i].clone());
        }
    } else {
        for i in 0..3 {
            final_weights[i] = compensated_summation(gamma_weights[i].clone());
        }
    }
    // for i in 0..3 {
    //     final_weights[i] = gamma_weights[i].iter().sum();
    // }
    
    // divide by the 4 pi
    for i in 0..3 {
        final_weights[i] = final_weights[i].clone() / (4.0 * PI);
    }

    // if final_weights.contains(&NAN) {
    //     println!("final weights: {:?}", &final_weights);
    //     panic!("there is a NaN value");
    // }
    // println!("final weights: {:?}", &final_weights);
    
    D2::from_shape_vec((1, 3), final_weights).unwrap()
}

pub(crate) fn geometric_method_nearby_integrate_integral(angle_signs: Vec<i8>, angle_bounds: Vec<&ProjectionPoint>, 
        radius_s: Dual, radius_e: Dual, c: Dual, normal: &D1, interpolation_constants: &D2, second_fundamental_form: &D2) -> Vec<Vec<Dual>> {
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
        let phi_s = Dual::constant(Complex64::new(PI / 2., 0.0));
        let d_norm_s = Dual::zero();
        let sign_s = -Dual::one();
        // this makes phi - arccos(0) = 0

        let phi_e = Dual::constant(Complex64::new(3. * PI / 2., 0.0));
        let d_norm_e = Dual::zero();
        let sign_e = Dual::one();
        // this makes phi + arccos(0) = 2pi

        let i0_val = integrate_i0(phi_e.clone(), phi_s.clone(), c.clone(), radius_e.clone(), radius_s.clone(), d_norm_e.clone(), d_norm_s.clone(), sign_e.clone(), sign_s.clone());
        let ix_val = integrate_ix(phi_e.clone(), phi_s.clone(), c.clone(), radius_e.clone(), radius_s.clone(), d_norm_e.clone(), d_norm_s.clone(), sign_e.clone(), sign_s.clone());
        let iy_val = integrate_iy(phi_e.clone(), phi_s.clone(), c.clone(), radius_e.clone(), radius_s.clone(), d_norm_e.clone(), d_norm_s.clone(), sign_e.clone(), sign_s.clone());
        let ixx_val = integrate_ixx(phi_e.clone(), phi_s.clone(), c.clone(), radius_e.clone(), radius_s.clone(), d_norm_e.clone(), d_norm_s.clone(), sign_e.clone(), sign_s.clone());
        let iyy_val = integrate_iyy(phi_e.clone(), phi_s.clone(), c.clone(), radius_e.clone(), radius_s.clone(), d_norm_e.clone(), d_norm_s.clone(), sign_e.clone(), sign_s.clone());
        let ixy_val = integrate_ixy(phi_e.clone(), phi_s.clone(), c.clone(), radius_e.clone(), radius_s.clone(), d_norm_e.clone(), d_norm_s.clone(), sign_e.clone(), sign_s.clone());
        let ixxx_val = integrate_ixxx(phi_e.clone(), phi_s.clone(), c.clone(), radius_e.clone(), radius_s.clone(), d_norm_e.clone(), d_norm_s.clone(), sign_e.clone(), sign_s.clone());
        let iyyy_val = integrate_iyyy(phi_e.clone(), phi_s.clone(), c.clone(), radius_e.clone(), radius_s.clone(), d_norm_e.clone(), d_norm_s.clone(), sign_e.clone(), sign_s.clone());
        let ixxy_val = integrate_ixxy(phi_e.clone(), phi_s.clone(), c.clone(), radius_e.clone(), radius_s.clone(), d_norm_e.clone(), d_norm_s.clone(), sign_e.clone(), sign_s.clone());
        let ixyy_val = integrate_ixyy(phi_e.clone(), phi_s.clone(), c.clone(), radius_e.clone(), radius_s.clone(), d_norm_e.clone(), d_norm_s.clone(), sign_e.clone(), sign_s.clone());
        
        // different number of integrals need to be computed depending on number of gamma nodes
        if number_of_gamma_nodes == 1 {
            let i1 = c * normal[2].clone() * i0_val;
            let i2 = - normal[0].clone() * ix_val;
            let i3 = - normal[1].clone() * iy_val;
            let i4 = - normal[2].clone()*second_fundamental_form[[0, 0]].clone()/2.0 * ixx_val;
            let i5 = - normal[2].clone()*second_fundamental_form[[0, 1]].clone() * ixy_val;
            let i6 = - normal[2].clone()*second_fundamental_form[[1, 1]].clone()/2.0 * iyy_val;
            
            let mut v = vec![i1, i2, i3, i4, i5, i6];
            integral_vals[0].append(&mut v);
        } else if number_of_gamma_nodes == 3 {
            for i in 0..number_of_gamma_nodes {
                let i1 = c.clone() * normal[2].clone() * interpolation_constants[[i, 0]].clone() * i0_val.clone();
                let i2 = (-normal[0].clone() * interpolation_constants[[i, 0]].clone() + c.clone()*normal[2].clone()*interpolation_constants[[i, 1]].clone()) * ix_val.clone();
                let i3 = (-normal[1].clone() * interpolation_constants[[i, 0]].clone() + c.clone()*normal[2].clone()*interpolation_constants[[i, 2]].clone()) * iy_val.clone();
                let i4 = (-normal[0].clone() * interpolation_constants[[i, 1]].clone() - interpolation_constants[[i, 0]].clone() * normal[2].clone()*second_fundamental_form[[0, 0]].clone()/2.0) * ixx_val.clone();
                let i5 = (-normal[1].clone() * interpolation_constants[[i, 2]].clone() - interpolation_constants[[i, 0]].clone() * normal[2].clone()*second_fundamental_form[[1, 1]].clone()/2.0) * iyy_val.clone();
                let i6 = (-normal[0].clone() * interpolation_constants[[i, 2]].clone() - normal[1].clone() * interpolation_constants[[i, 1]].clone() - interpolation_constants[[i, 0]].clone() * normal[2].clone()*second_fundamental_form[[0, 1]].clone()) * ixy_val.clone(); 
                let i7 = (-interpolation_constants[[i, 1]].clone() * normal[2].clone()*second_fundamental_form[[0, 0]].clone() / 2.0) * ixxx_val.clone();
                let i8 = (-interpolation_constants[[i, 2]].clone() * normal[2].clone()*second_fundamental_form[[1, 1]].clone() / 2.0) * iyyy_val.clone();
                let i9 = (-interpolation_constants[[i, 1]].clone() * normal[2].clone()*second_fundamental_form[[0, 1]].clone() / 2.0 - interpolation_constants[[i, 2]].clone() * normal[2].clone()*second_fundamental_form[[0, 0]].clone() / 2.0) * ixxy_val.clone();
                let i10 = (-interpolation_constants[[i, 1]].clone() * normal[2].clone()*second_fundamental_form[[1, 1]].clone() / 2.0 - interpolation_constants[[i, 2]].clone() * normal[2].clone()*second_fundamental_form[[0, 1]].clone() / 2.0) * ixyy_val.clone();
                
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
            let phi_s = d_start.get_angle();
            let d_norm_s = d_start.get_norm();
            let sign_s = angle_signs.get(2*k).unwrap().to_owned() as f64; // 1.0 or -1.0
            let sign_s = Dual::constant(Complex64::new(sign_s, 0.0));

            let d_end = angle_bounds.get(2*k + 1).unwrap().to_owned();
            let phi_e = d_end.get_angle();
            let d_norm_e = d_end.get_norm();
            let sign_e = angle_signs.get(2*k + 1).unwrap().to_owned() as f64; // 1.0 or -1.0
            let sign_e = Dual::constant(Complex64::new(sign_e, 0.0));

            let i0_val = integrate_i0(phi_e.clone(), phi_s.clone(), c.clone(), radius_e.clone(), radius_s.clone(), d_norm_e.clone(), d_norm_s.clone(), sign_e.clone(), sign_s.clone());
            let ix_val = integrate_ix(phi_e.clone(), phi_s.clone(), c.clone(), radius_e.clone(), radius_s.clone(), d_norm_e.clone(), d_norm_s.clone(), sign_e.clone(), sign_s.clone());
            let iy_val = integrate_iy(phi_e.clone(), phi_s.clone(), c.clone(), radius_e.clone(), radius_s.clone(), d_norm_e.clone(), d_norm_s.clone(), sign_e.clone(), sign_s.clone());
            let ixx_val = integrate_ixx(phi_e.clone(), phi_s.clone(), c.clone(), radius_e.clone(), radius_s.clone(), d_norm_e.clone(), d_norm_s.clone(), sign_e.clone(), sign_s.clone());
            let iyy_val = integrate_iyy(phi_e.clone(), phi_s.clone(), c.clone(), radius_e.clone(), radius_s.clone(), d_norm_e.clone(), d_norm_s.clone(), sign_e.clone(), sign_s.clone());
            let ixy_val = integrate_ixy(phi_e.clone(), phi_s.clone(), c.clone(), radius_e.clone(), radius_s.clone(), d_norm_e.clone(), d_norm_s.clone(), sign_e.clone(), sign_s.clone());
            let ixxx_val = integrate_ixxx(phi_e.clone(), phi_s.clone(), c.clone(), radius_e.clone(), radius_s.clone(), d_norm_e.clone(), d_norm_s.clone(), sign_e.clone(), sign_s.clone());
            let iyyy_val = integrate_iyyy(phi_e.clone(), phi_s.clone(), c.clone(), radius_e.clone(), radius_s.clone(), d_norm_e.clone(), d_norm_s.clone(), sign_e.clone(), sign_s.clone());
            let ixxy_val = integrate_ixxy(phi_e.clone(), phi_s.clone(), c.clone(), radius_e.clone(), radius_s.clone(), d_norm_e.clone(), d_norm_s.clone(), sign_e.clone(), sign_s.clone());
            let ixyy_val = integrate_ixyy(phi_e.clone(), phi_s.clone(), c.clone(), radius_e.clone(), radius_s.clone(), d_norm_e.clone(), d_norm_s.clone(), sign_e.clone(), sign_s.clone());
            
            // println!("interpolation constants: {:?}", interpolation_constants);
            // println!("i0: {:?}\tix: {:?}\tiy: {:?}\tixx: {:?}\tiyy: {:?}\tixy: {:?}\tixxx: {:?}\tiyyy: {:?}\tixxy: {:?}\tixyy: {:?}", i0_val, ix_val, iy_val, ixx_val, iyy_val, ixy_val, ixxx_val, iyyy_val, ixxy_val, ixyy_val);


            // different number of integrals need to be computed depending on number of gamma nodes
            if number_of_gamma_nodes == 1 {
                let i1 = c.clone() * normal[2].clone() * i0_val;
                let i2 = - normal[0].clone() * ix_val;
                let i3 = - normal[1].clone() * iy_val;
                let i4 = - normal[2].clone()*second_fundamental_form[[0, 0]].clone()/2.0 * ixx_val;
                let i5 = - normal[2].clone()*second_fundamental_form[[0, 1]].clone() * ixy_val;
                let i6 = - normal[2].clone()*second_fundamental_form[[1, 1]].clone()/2.0 * iyy_val;
                
                let mut v = vec![i1, i2, i3, i4, i5, i6];
                integral_vals[0].append(&mut v);
            } else if number_of_gamma_nodes == 3 {
                for i in 0..number_of_gamma_nodes {
                    // let i1 = c * normal[2] * interpolation_constants[[i, 0]].clone() * i0_val;
                    // let i2 = (-normal[0].clone() * interpolation_constants[[i, 0]].clone() + c.clone()*normal[2].clone()*interpolation_constants[[i, 1]].clone()) * ix_val;
                    // let i3 = (-normal[1].clone() * interpolation_constants[[i, 0]].clone() + c.clone()*normal[2].clone()*interpolation_constants[[i, 2]].clone()) * iy_val;
                    // let i4 = (-normal[0].clone() * interpolation_constants[[i, 1]].clone() - interpolation_constants[[i, 0]].clone() * normal[2].clone()*second_fundamental_form[[0, 0]].clone()/2.0) * ixx_val;
                    // let i5 = (-normal[1].clone() * interpolation_constants[[i, 2]].clone() - interpolation_constants[[i, 0]].clone() * normal[2].clone()*second_fundamental_form[[1, 1]].clone()/2.0) * iyy_val;
                    // let i6 = (-normal[0].clone() * interpolation_constants[[i, 2]].clone() - normal[1].clone() * interpolation_constants[[i, 1]].clone() - interpolation_constants[[i, 0]].clone() * normal[2].clone()*second_fundamental_form[[0, 1]]) * ixy_val; 
                    // let i7 = (-interpolation_constants[[i, 1]].clone() * normal[2].clone()*second_fundamental_form[[0, 0]].clone() / 2.0) * ixxx_val;
                    // let i8 = (-interpolation_constants[[i, 2]].clone() * normal[2].clone()*second_fundamental_form[[1, 1]].clone() / 2.0) * iyyy_val;
                    // let i9 = (-interpolation_constants[[i, 1]].clone() * normal[2].clone()*second_fundamental_form[[0, 1]] - interpolation_constants[[i, 2]].clone() * normal[2].clone()*second_fundamental_form[[0, 0]].clone() / 2.0) * ixxy_val;
                    // let i10 = (-interpolation_constants[[i, 1]].clone() * normal[2].clone()*second_fundamental_form[[1, 1]].clone() / 2.0 - interpolation_constants[[i, 2]].clone() * normal[2].clone()*second_fundamental_form[[0, 1]]) * ixyy_val;

                    let i1 = Dual::zero();
                    let i2 = Dual::zero();
                    let i3 = Dual::zero();
                    let i4 = (- interpolation_constants[[i, 0]].clone() * second_fundamental_form[[0, 0]].clone() / 2.0) * ixx_val.clone();
                    let i5 = (- interpolation_constants[[i, 0]].clone() * second_fundamental_form[[1, 1]].clone() / 2.0) * iyy_val.clone();
                    let i6 = (- interpolation_constants[[i, 0]].clone() * second_fundamental_form[[0, 1]].clone()) * ixy_val.clone(); 
                    let i7 = (- interpolation_constants[[i, 1]].clone() * second_fundamental_form[[0, 0]].clone() / 2.0) * ixxx_val.clone();
                    let i8 = (- interpolation_constants[[i, 2]].clone() * second_fundamental_form[[1, 1]].clone() / 2.0) * iyyy_val.clone();
                    let i9 = (- interpolation_constants[[i, 1]].clone() * second_fundamental_form[[0, 1]].clone() - interpolation_constants[[i, 2]].clone() * second_fundamental_form[[0, 0]].clone() / 2.0) * ixxy_val.clone();
                    let i10 = (- interpolation_constants[[i, 1]].clone() * second_fundamental_form[[1, 1]].clone() / 2.0 - interpolation_constants[[i, 2]].clone() * second_fundamental_form[[0, 1]].clone()) * ixyy_val.clone();
                    
                    println!("d norm start: {:?}, phi start: {:?}, sign start: {:?}\nd norm end: {:?}, phi end: {:?}, sign end: {:?}\nradius start: {:?}, radius end: {:?}\nc: {:?}\ni1: {:?}\ti2: {:?}\ti3: {:?}\ni4: {:?}\ti5: {:?}\ti6: {:?}\ni7: {:?}\ti8: {:?}\ti9: {:?}\ti10:{:?}", 
                        d_norm_s.clone(), phi_s.clone(), sign_s, d_norm_e.clone(), phi_e.clone(), sign_e.clone(), radius_s.clone(), radius_e.clone(), &c.clone(), i1, i2, i3, i4, i5, i6, i7, i8, i9, i10);
                    

                    let mut v = vec![i1.clone(), i2.clone(), i3.clone(), i4.clone(), i5.clone(), i6.clone(), i7.clone(), i8.clone(), i9.clone(), i10.clone()];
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


pub(crate) fn special_sum(v: Vec<Dual>) -> Dual {
    let mut positive_values = Vec::new();
    let mut negative_values = Vec::new();
    for k in v {
        if k.get_value().re < 0.0 {
            negative_values.push(-k);
        } else {
            positive_values.push(k)
        }
    }
    let mut pos_val = Dual::zero();
    for k in positive_values {
        pos_val += k;
    }
    let mut neg_val = Dual::zero();
    for k in negative_values {
        neg_val += k;
    }
    //println!("positive: {:?}, negative: {:?}", &pos_val, &neg_val);

    pos_val - neg_val
}

pub(crate) fn compensated_summation(v: Vec<Dual>) -> Dual {
    let mut sum = Dual::zero();
    let mut error = Dual::zero();
    for k in v {
        let y = k - error;
        let t = sum.clone() + y.clone();
        error = (t.clone() - sum) - y.clone();
        sum = t;
    }
    sum
}