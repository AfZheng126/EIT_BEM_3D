use std::{sync::Mutex};

use dual_numbers::{atan2_dual, dual::Dual, dual_l2_norm};
use libm::sqrt;
use num_complex::{Complex64, ComplexFloat};
use structures::D1;

pub(crate) fn factorial(x: usize) -> f64 {
    if x == 0 {
        return 1.0;
    }
    let mut v = 1.0;
    for i in 1..=x {
        v = v * i as f64;
    }
    // (1..=x).product::<usize>() as f64
    v
}

// fn double_factorial(n: usize) -> f64 {
//     if n == 0 {
//         return 1.0;
//     }
//     (1..=n).step_by(2).product::<usize>() as f64
// }

// returns Y_n^m(x) / e^im\phi = sqrt((n-|m|)! / (n+|m|)!) * P_n^m(x) for n = 0..=max_n and m = 0..=n 
pub(crate) fn compute_normalized_associated_legendre_functions(max_n: usize, x: Dual) -> Vec<Vec<Dual>> {
    let mut p = vec![vec![Dual::zero(); max_n + 1]; max_n + 1];

    // compute u
    let u = -((Dual::one() -x.clone()) * (x.clone() + 1.0)).sqrt();

    // initialize the base case
    p[0][0] = Dual::one();

    // compute the values for m=0 to m=p
    for m in 0..=max_n {
        if m > 0 {
            p[m][m] = p[m - 1][m - 1].clone() * u.clone() * ((2 * m - 1) as f64 / (2 * m) as f64).sqrt();
        }
        if m < max_n {
            p[m+1][m] = x.clone() * p[m][m].clone() * ((2 * m + 1) as f64).sqrt();
        }
        for n in m + 2..=max_n {
            p[n][m] = (x.clone() * (2 * n - 1) as f64 * p[n - 1][m].clone() - p[n - 2][m].clone() * ((n + m - 1) as f64 * (n - m - 1) as f64).sqrt()) / ((n - m) as f64 * (n + m) as f64).sqrt();
        }
    }

    // // Multiply by sqrt(2n + 1)
    // for n in 0..=max_n {
    //     for m in 0..=n {
    //         p[n][m] *= ((2 * n + 1) as f64).sqrt();
    //     }
    // }

    p
}

// compute both normalized associated legendre functions and their derivatives
// Outputs (P_n^m , dP_n^m/dx) where n=0, ..., p and m = -n, ..., n
pub fn compute_normalized_associated_legendre_functions_and_derivatives(max_n: usize, x: Dual) -> (Vec<Vec<Dual>>, Vec<Vec<Dual>>) {
    // Y_n^m = sqrt(2n+1) sqrt( (n-|m|)! / (n+|m|)! ) P_n^m(x)
    // d Y_n^m(x) / dx = sqrt(2n+1) sqrt( (n - |m|)! / (n+|m|)!) d P_n^m(x)

    // initialize vectors
    let mut p = vec![vec![Dual::zero(); max_n + 1]; max_n + 1];
    let mut d = vec![vec![Dual::zero(); max_n + 1]; max_n + 1];
    
    let u = -((Dual::one() -x.clone()) * (x.clone() + 1.0)).sqrt();        // -sqrt( (1-x) * (1+x) ) = -sqrt(1 - x^2)
    // let du = x / ((1.0 - x) * (1.0 + x)).sqrt(); // was in greengards code but was never used.

    //  for n = 0, P_0^0 = 1 (constant), so derivative is also zero
    p[0][0] = Dual::one();
    d[0][0] = Dual::zero();

    for m in 0..=max_n {
        if m > 0 {
            p[m][m] = p[m-1][m-1].clone() * u.clone() * ((2.0 * m as f64 - 1.0) / (2.0 * m as f64)).sqrt();
            d[m][m] = p[m][m].clone() * (-(m as f64)) * x.clone() / u.clone().powi(2);
        }
        
        if m < max_n {
            p[m+1][m] = x.clone() * p[m][m].clone() * (2.0 * m as f64 + 1.0).sqrt();
            d[m+1][m] = (x.clone() * d[m][m].clone() + p[m][m].clone()) * (2.0 * m as f64 + 1.0).sqrt();
        }
        
        for n in m+2..=max_n {
            p[n][m] = (x.clone() * (2.0 * n as f64 - 1.0) * p[n-1][m].clone() 
                      - p[n-2][m].clone() * ((n + m - 1) as f64 * (n - m - 1) as f64).sqrt())
                     / ((n - m) as f64 * (n + m) as f64).sqrt();
            
            d[n][m] = ((x.clone() * d[n-1][m].clone() + p[n-1][m].clone()) * (2.0 * n as f64 - 1.0)
                     - d[n-2][m].clone() * ((n + m - 1) as f64 * (n - m - 1) as f64).sqrt())
                     / ((n - m) as f64 * (n + m) as f64).sqrt();
        }
    }

    // // normalize
    // for n in 0..=max_n {
    //     for m in 0..=n {
    //         p[n][m] *= (2.0 * n as f64 + 1.0).sqrt();
    //         d[n][m] *= (2.0 * n as f64 + 1.0).sqrt();
    //     }
    // }
    (p, d)
}

// Computes Y_n^{m}(theta, phi) for n = 0, ..., p and m = -n, ..., n
// Y_n^m(theta, phi) = sqrt((n-|m|)! / (n+|m|)!) * P_n^|m|(cos(theta)) * e^(im*phi)
pub fn compute_spherical_harmonics(cos_theta: Dual, phi: Dual, max_n: usize) -> Vec<Vec<Dual>> {
    let normalized_p_nm = compute_normalized_associated_legendre_functions(max_n, cos_theta);
    let mut spherical_harmonics = create_empty_multipole_vector(max_n);
    for n_iter in 0..=max_n {
        let n = n_iter as i8;
        for m in -n..=n {
            let m_abs = m.abs() as usize;
            let ephi = (phi.clone() * m as f64).cos() + (phi.clone() * m as f64).sin() * Complex64::i(); // cos(m phi) + i sin(m phi)

            // update value
            spherical_harmonics[n as usize][(m+n) as usize] = normalized_p_nm[n as usize][m_abs].clone() * ephi;
        }
    }

    spherical_harmonics
}

pub fn compute_spherical_harmonics_2(cos_theta: Dual, phi: Dual, max_n: usize) -> Vec<Vec<Dual>> {

    let normalized_p_nm = compute_normalized_associated_legendre_functions(max_n, cos_theta);
    let spherical_harmonics_m = Mutex::new(create_empty_multipole_vector(max_n));
    let number_of_terms = (max_n + 1).pow(2);
    (1..=number_of_terms).into_iter().for_each(|k_iter| {
        let n = (sqrt(k_iter as f64) - 1.0).ceil() as i8;
        let m  = (k_iter as i8) - n.pow(2) - n - 1;

        let m_abs = m.abs() as usize;
        let ephi = (phi.clone() * m as f64).cos() + (phi.clone() * m as f64).sin() * Complex64::i(); // cos(m phi) + i sin(m phi)

        // update value
        let mut spherical_harmonics_temp = spherical_harmonics_m.lock().expect("p_nm is being used elsewhere");
        spherical_harmonics_temp[n as usize][(m+n) as usize] = normalized_p_nm[n as usize][m_abs].clone() * ephi;
        drop(spherical_harmonics_temp);
    });
    let spherical_harmonics = spherical_harmonics_m.into_inner().unwrap();

    spherical_harmonics
}

// Computes Y_n^{-m}(alpha, beta) * rho^n for a vector x = (rho, alpha, beta)
pub fn compute_multipole_for_source(x: &D1, max_n: usize) -> Vec<Vec<Dual>> {
    // println!("x = {:?}", x);

    // get angles
    let (r, cos_theta, phi) = convert_to_required_spherical_coordinates(x);
    // println!("r = {:?}, cos(theta) = {:?}, phi = {:?}", r, cos_theta, phi);
    let spherical_harmonics = compute_spherical_harmonics(cos_theta, phi, max_n);
    // for i in 0..spherical_harmonics.len() {
    //     println!("n = {:?}", i);
    //     println!("\t{:?}", spherical_harmonics[i]);
    // }

    let mut multipoles = Vec::new();
    for n_iter in 0..=max_n {
        let n = n_iter as i8;
        let mut multipoles_for_n = Vec::new();
        for m in -n..=n {
            // -m as we are calculating Y_n^{-m}
            let shifted_m = (-m + n) as usize;
            let val = spherical_harmonics[n_iter][shifted_m].clone() * r.clone().powi(n as i32);
            multipoles_for_n.push(val);
        }
        multipoles.push(multipoles_for_n);
    }

    multipoles
}

// Computes grad(Y_n^{-m}(alpha, beta) * rho^n) * n(x) for a vector x = (rho, alpha, beta) with normal vector n(x)
pub fn compute_multipole_and_multipole_normal_derivative_for_source(x: &D1, normal_x: &D1, max_n: usize) -> (Vec<Vec<Dual>>, Vec<Vec<Dual>>) {
    
    // get angles
    let (r, theta, phi) = convert_to_spherical_coordinates(x);
    let cos_theta = theta.cos();
    let sin_theta = theta.sin();
    let cos_phi = phi.clone().cos();
    let sin_phi = phi.clone().sin();
    let spherical_harmonics = compute_spherical_harmonics(cos_theta.clone(), phi.clone(), max_n);
    
    // compute the normalized associated legendre functions and their derivatives (derivative in cos(theta)) 
    let (normalized_alf, normalized_alf_derivative) = compute_normalized_associated_legendre_functions_and_derivatives(max_n, cos_theta.clone());

    // precompute r^n and n*r^{n-1} values for different n
    let mut frder = vec![Dual::zero(); max_n + 1];   // stores the n*r^{n-1} terms from n=0 to n=p
    let mut fr = vec![Dual::zero(); max_n + 2];      // stores the r^n terms from n=0 to n=p+1
    fr[0] = Dual::one();    // r^0 = 1
    fr[1] = r.clone();
    
    for i in 2..=max_n + 1 {
        fr[i] = fr[i - 1].clone() * r.clone();
    }

    // skip i=0 as it is zero
    for i in 1..max_n {
        frder[i] = fr[i - 1].clone() * (i as f64);
    }

    // compute coefficients for spherical to cartesian gradients
    let r_x = sin_theta.clone() * cos_phi.clone();
    let theta_x = cos_theta.clone() * cos_phi.clone() / r.clone();
    let phi_x = -sin_phi.clone() / (r.clone() * sin_theta.clone());

    let r_y = sin_theta.clone() * sin_phi.clone();
    let theta_y = cos_theta.clone() * sin_phi.clone() / r.clone();
    let phi_y = cos_phi.clone() / (r.clone() * sin_theta.clone());

    let r_z = cos_theta.clone();
    let theta_z = -sin_theta.clone() / r.clone();
    let phi_z = 0.0;

    // iterate over n and m
    let mut multipoles = Vec::new();
    let mut multipoles_grad = Vec::new();

    // for n = 0 and m = 0, Y_0^0 * rho^0 = 1, so all partial derivatives are zero
    multipoles.push(vec![spherical_harmonics[0][0].clone()]);
    multipoles_grad.push(vec![Dual::zero()]);
    
    for n_iter in 1..=max_n {
        let n = n_iter as i8;
        let mut multipoles_for_n = Vec::new();
        let mut grad_multipoles_for_n = Vec::new();
        for m in -n..=n {
            // -m as we are calculating Y_n^{-m}
            // let m_iter = (-m + n) as usize;
            let m_abs = m.abs() as usize;

            let ephi_term = (phi.clone() * m as f64).cos() - (phi.clone() * m as f64).sin() * Complex64::i(); // cos(-m phi) + i sin(-m phi)

            // multipole: Y_n^{-m}(theta, phi) * r^n = sqrt((n-|m|)! / (n+|m|)!) * P_n^|-m|(cos(theta)) * e^{-im phi} * r^n
            // let val = spherical_harmonics[n_iter][m_iter] * r.powi(n as i32);
            let val = normalized_alf[n_iter][m_abs].clone() * ephi_term.clone() * fr[n_iter].clone();
            multipoles_for_n.push(val);

            // get gradients in polar coordinates
            // contribution to r: sqrt((n-|m|)! / (n+|m|)!) * P_n^|-m|(cos(theta)) * e^{-im phi} * (n * r^{n-1})
            let grad_r = normalized_alf[n_iter][m_abs].clone() * ephi_term.clone() * frder[n_iter].clone();
            // contribution to theta: sqrt((n-|m|)! / (n+|m|)!) * [d/d(cos(theta) P_n^|-m|(cos(theta))] * (-sin(theta)) * e^{-im phi} * r^n
            let grad_theta = (-sin_theta.clone()) * normalized_alf_derivative[n_iter][m_abs].clone() * ephi_term.clone() * fr[n_iter].clone();
            // contribution to phi: sqrt((n-|m|)! / (n+|m|)!) * P_n^|-m|(cos(theta)) * -im e^{-im phi} * r^n
            let grad_phi = normalized_alf[n_iter][m_abs].clone() * Complex64::new(0.0, - m as f64) * ephi_term.clone() * fr[n_iter].clone();
            
            // Combine spherical components into Cartesian gradient
            let grad_x = grad_r.clone() * r_x.clone() + grad_theta.clone() * theta_x.clone() + grad_phi.clone() * phi_x.clone();
            let grad_y = grad_r.clone() * r_y.clone() + grad_theta.clone() * theta_y.clone() + grad_phi.clone() * phi_y.clone();
            let grad_z = grad_r.clone() * r_z.clone() + grad_theta.clone() * theta_z.clone() + grad_phi.clone() * phi_z.clone();

            // compute dot product between gradient and normal
            // it is a dot product and not an inner product because it is a directional derivative.
            // also it doesn't matter since the normal vector is a real vector. 
            let normal_gradient_of_multipole = grad_x * normal_x[0].clone() + grad_y * normal_x[1].clone() + grad_z * normal_x[2].clone();
            grad_multipoles_for_n.push(normal_gradient_of_multipole);

        }
        multipoles.push(multipoles_for_n);
        multipoles_grad.push(grad_multipoles_for_n);
    }

    (multipoles, multipoles_grad)
}

// Computes Y_n^m(theta, phi) / (r^{n+1}) for a vector x = (r, theta, phi)
pub(crate) fn compute_multipole_for_target(x: &D1, max_n: usize) -> Vec<Vec<Dual>> {
    
    let mut multipoles = Vec::new();
    // get angles
    let (r, cos_theta, phi) = convert_to_required_spherical_coordinates(x);
    let spherical_harmonics = compute_spherical_harmonics(cos_theta, phi, max_n);

    for n_iter in 0..=max_n {
        let mut multipoles_for_n = Vec::new();
        let n = n_iter as i8;
        for m in -n..=n {
            let shifted_m = (m + n) as usize;

            let val = spherical_harmonics[n_iter][shifted_m].clone() * ( Dual::one() / r.clone().powi((n + 1) as i32));
            multipoles_for_n.push(val);
        }
        multipoles.push(multipoles_for_n);
    }

    multipoles
}

// compute J_m^m' = (-1)^(min(|m'|, |m|)) if m*m' > 0 and (-1)^m' otherwise
pub(crate) fn calculate_j_factor_m2m(m: i8, m_prime: i8) -> Complex64 {
    // his dissertation
    // if m * m_prime < 0 {
    //     if m.abs() < m_prime.abs() {
    //         return (-1.0_f64).powi(m.abs() as i32);
    //     } else {
    //         return (-1.0_f64).powi(m_prime.abs() as i32);
    //     }
    // } else {
    //     return 1.0
    // }

    // his short course on fmm
    let exponent = (m.abs() - m_prime.abs() - (m - m_prime).abs()) as i32;
    return Complex64::new(0.0, 1.0).powi(exponent);

}

// compute J_m^m' = (-1)^(min(|m'|, |m|)) if m*m' > 0 and (-1)^m' otherwise
pub(crate) fn calculate_j_factor_m2l(n_prime: i8, m: i8, m_prime: i8) -> Complex64 {
    // if m * m_prime > 0 {
    //     if m.abs() < m_prime.abs() {
    //         return (-1.0_f64).powi(n_prime as i32) * (-1.0_f64).powi(m.abs() as i32);
    //     } else {
    //         return (-1.0_f64).powi(n_prime as i32) * (-1.0_f64).powi(m_prime.abs() as i32);
    //     }
    // } else {
    //     return (-1.0_f64).powi(n_prime as i32)
    // }

    // his short course on fmm
    let exponent = ((m - m_prime).abs() - m.abs() - m_prime.abs()) as i32;
    return Complex64::new(0.0, 1.0).powi(exponent) / (-1.0_f64).powi(n_prime as i32);
}

// cinoyte J_{r, s}^t which is 3.54 in Greengard book
pub(crate) fn calculate_j_factor_l2l(j: i8, n: i8, k: i8, m: i8) -> Complex64 {
    // if m * m_prime < 0 {
    //     return (-1.0_f64).powi(n_prime as i32) * (-1.0_f64).powi(m as i32);
    // } else if (m * m_prime > 0) && (m_prime.abs() < m.abs()) {
    //     return (-1.0_f64).powi(n_prime as i32) * (-1.0_f64).powi((m_prime-m) as i32);
    // } else {
    //     return (-1.0_f64).powi(n_prime as i32);
    // }
    
    // his short course on fmm
    let exponent = (m.abs() - (m - k).abs() - k.abs()) as i32;
    return Complex64::new(0.0, 1.0).powi(exponent) / (-1.0_f64).powi((n + j) as i32);
}

pub fn calculate_a_factor(n: i8, m: i8) -> f64 {
    if m.abs() > n.abs() {
        return 0.0;
    }
    // println!("{:?}", (factorial((n-m) as usize)));
    // println!("{:?}", (factorial((n+m) as usize)));
    return (-1.0_f64).powi(n as i32) / (factorial((n-m) as usize) * factorial((n+m) as usize)).sqrt();
}

// returns r, cos(theta), phi
pub(crate) fn convert_to_required_spherical_coordinates(x: &D1) -> (Dual, Dual, Dual) {
    let r = dual_l2_norm(x);
    let cos_theta =  x[2].clone() / r.clone();
    let phi = atan2_dual(&x[1], &x[0]);
    return (r, cos_theta, phi);
}

// returns r, theta, phi
pub(crate) fn convert_to_spherical_coordinates(x: &D1) -> (Dual, Dual, Dual) {
    let r = dual_l2_norm(x);

    let r_abs = r.value.abs();
    if r_abs < 1e-15 {
        return (r, Dual::zero(), Dual::zero());
    }
    let theta =  (x[2].clone() / r.clone()).acos();
    let phi = atan2_dual(&x[1], &x[0]);
    return (r, theta, phi);
}

fn create_empty_multipole_vector(p: usize) -> Vec<Vec<Dual>> {
    let mut multipoles = Vec::new();
    for i in 0..=p { // iterate over the different Legendre polynomial degrees
        let mut multipoles_for_n = Vec::new();
        let n = i as i8;
        for _ in -n..=n {
            let val_for_m = Dual::zero();
            multipoles_for_n.push(val_for_m);
        }
        multipoles.push(multipoles_for_n);
    }
    multipoles
}