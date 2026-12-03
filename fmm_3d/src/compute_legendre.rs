use std::sync::Mutex;

use libm::{acos, atan2, cos, sin, sqrt};
use num_complex::Complex64;
use ndarray_stats::DeviationExt;
use structures::A1;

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
pub(crate) fn compute_normalized_associated_legendre_functions(max_n: usize, x: f64) -> Vec<Vec<f64>> {
    let mut p = vec![vec![0.0; max_n + 1]; max_n + 1];

    // compute u
    let u = -((1.0 - x) * (1.0 + x)).sqrt();

    // initialize the base case
    p[0][0] = 1.0;

    // compute the values for m=0 to m=p
    for m in 0..=max_n {
        if m > 0 {
            p[m][m] = p[m - 1][m - 1] * u * ((2 * m - 1) as f64 / (2 * m) as f64).sqrt();
        }
        if m < max_n {
            p[m+1][m] = x * p[m][m] * ((2 * m + 1) as f64).sqrt();
        }
        for n in m + 2..=max_n {
            p[n][m] = ((2 * n - 1) as f64 * x * p[n - 1][m] - ((n + m - 1) as f64 * (n - m - 1) as f64).sqrt() * p[n - 2][m]) / ((n - m) as f64 * (n + m) as f64).sqrt();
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
pub fn compute_normalized_associated_legendre_functions_and_derivatives(max_n: usize, x: f64) -> (Vec<Vec<f64>>, Vec<Vec<f64>>) {
    // Y_n^m = sqrt(2n+1) sqrt( (n-|m|)! / (n+|m|)! ) P_n^m(x)
    // d Y_n^m(x) / dx = sqrt(2n+1) sqrt( (n - |m|)! / (n+|m|)!) d P_n^m(x)

    // initialize vectors
    let mut p = vec![vec![0.0; max_n + 1]; max_n + 1];
    let mut d = vec![vec![0.0; max_n + 1]; max_n + 1];
    
    let u = -((1.0 - x) * (1.0 + x)).sqrt();        // -sqrt( (1-x) * (1+x) ) = -sqrt(1 - x^2)
    // let du = x / ((1.0 - x) * (1.0 + x)).sqrt(); // was in greengards code but was never used.

    //  for n = 0, P_0^0 = 1 (constant), so derivative is also zero
    p[0][0] = 1.0;
    d[0][0] = 0.0;

    for m in 0..=max_n {
        if m > 0 {
            p[m][m] = p[m-1][m-1] * u * ((2.0 * m as f64 - 1.0) / (2.0 * m as f64)).sqrt();
            d[m][m] = p[m][m] * (-(m as f64)) * x / u.powi(2);
        }
        
        if m < max_n {
            p[m+1][m] = x * p[m][m] * (2.0 * m as f64 + 1.0).sqrt();
            d[m+1][m] = (x * d[m][m] + p[m][m]) * (2.0 * m as f64 + 1.0).sqrt();
        }
        
        for n in m+2..=max_n {
            p[n][m] = ((2.0 * n as f64 - 1.0) * x * p[n-1][m] 
                      - ((n + m - 1) as f64 * (n - m - 1) as f64).sqrt() * p[n-2][m])
                     / ((n - m) as f64 * (n + m) as f64).sqrt();
            
            d[n][m] = ((2.0 * n as f64 - 1.0) * (x * d[n-1][m] + p[n-1][m]) 
                     - ((n + m - 1) as f64 * (n - m - 1) as f64).sqrt() * d[n-2][m])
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
pub fn compute_spherical_harmonics(cos_theta: f64, phi: f64, max_n: usize) -> Vec<Vec<Complex64>> {
    let normalized_p_nm = compute_normalized_associated_legendre_functions(max_n, cos_theta);
    let mut spherical_harmonics = create_empty_multipole_vector(max_n);
    for n_iter in 0..=max_n {
        let n = n_iter as i8;
        for m in -n..=n {
            let m_abs = m.abs() as usize;
            let ephi = Complex64::new(cos(m as f64 * phi), sin(m as f64 * phi));

            // update value
            spherical_harmonics[n as usize][(m+n) as usize] = normalized_p_nm[n as usize][m_abs] * ephi;
        }
    }

    spherical_harmonics
}

pub fn compute_spherical_harmonics_2(cos_theta: f64, phi: f64, max_n: usize) -> Vec<Vec<Complex64>> {

    let normalized_p_nm = compute_normalized_associated_legendre_functions(max_n, cos_theta);
    let spherical_harmonics_m = Mutex::new(create_empty_multipole_vector(max_n));
    let number_of_terms = (max_n + 1).pow(2);
    (1..=number_of_terms).into_iter().for_each(|k_iter| {
        let n = (sqrt(k_iter as f64) - 1.0).ceil() as i8;
        let m  = (k_iter as i8) - n.pow(2) - n - 1;

        let m_abs = m.abs() as usize;
        let ephi = Complex64::new(cos(m as f64 * phi), sin(m as f64 * phi));

        // update value
        let mut spherical_harmonics_temp = spherical_harmonics_m.lock().expect("p_nm is being used elsewhere");
        spherical_harmonics_temp[n as usize][(m+n) as usize] = normalized_p_nm[n as usize][m_abs] * ephi;
        drop(spherical_harmonics_temp);
    });
    let spherical_harmonics = spherical_harmonics_m.into_inner().unwrap();

    spherical_harmonics
}

// Computes Y_n^{-m}(alpha, beta) * rho^n for a vector x = (rho, alpha, beta)
pub fn compute_multipole_for_source(x: &A1, max_n: usize) -> Vec<Vec<Complex64>> {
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
            let val = spherical_harmonics[n_iter][shifted_m] * r.powi(n as i32);
            multipoles_for_n.push(val);
        }
        multipoles.push(multipoles_for_n);
    }

    multipoles
}

// Computes grad(Y_n^{-m}(alpha, beta) * rho^n) * n(x) for a vector x = (rho, alpha, beta) with normal vector n(x)
pub fn compute_multipole_and_multipole_normal_derivative_for_source(x: &A1, normal_x: &A1, max_n: usize) -> (Vec<Vec<Complex64>>, Vec<Vec<Complex64>>) {
    
    // get angles
    let (r, theta, phi) = convert_to_spherical_coordinates(x);
    let cos_theta = cos(theta);
    let sin_theta = sin(theta);
    let cos_phi = cos(phi);
    let sin_phi = sin(phi);
    let spherical_harmonics = compute_spherical_harmonics(cos_theta, phi, max_n);
    
    // compute the normalized associated legendre functions and their derivatives (derivative in cos(theta)) 
    let (normalized_alf, normalized_alf_derivative) = compute_normalized_associated_legendre_functions_and_derivatives(max_n, cos_theta);

    // precompute r^n and n*r^{n-1} values for different n
    let mut frder = vec![0.0; max_n + 1];   // stores the n*r^{n-1} terms from n=0 to n=p
    let mut fr = vec![0.0; max_n + 2];      // stores the r^n terms from n=0 to n=p+1
    fr[0] = 1.0;    // r^0 = 1
    fr[1] = r;
    
    for i in 2..=max_n + 1 {
        fr[i] = fr[i - 1] * r;
    }

    // skip i=0 as it is zero
    for i in 1..max_n {
        frder[i] = (i as f64) * fr[i - 1];
    }

    // compute coefficients for spherical to cartesian gradients
    let r_x = sin_theta * cos_phi;
    let theta_x = cos_theta * cos_phi / r;
    let phi_x = -sin_phi / (r*sin_theta);

    let r_y = sin_theta * sin_phi;
    let theta_y = cos_theta * sin_phi / r;
    let phi_y = cos_phi / (r*sin_theta);

    let r_z = cos_theta;
    let theta_z = -sin_theta / r;
    let phi_z = 0.0;

    // iterate over n and m
    let mut multipoles = Vec::new();
    let mut multipoles_grad = Vec::new();

    // for n = 0 and m = 0, Y_0^0 * rho^0 = 1, so all partial derivatives are zero
    multipoles.push(vec![spherical_harmonics[0][0]]);
    multipoles_grad.push(vec![Complex64::new(0.0, 0.0)]);
    
    for n_iter in 1..=max_n {
        let n = n_iter as i8;
        let mut multipoles_for_n = Vec::new();
        let mut grad_multipoles_for_n = Vec::new();
        for m in -n..=n {
            // -m as we are calculating Y_n^{-m}
            // let m_iter = (-m + n) as usize;
            let m_abs = m.abs() as usize;

            let ephi_term = Complex64::new(cos((m as f64) * phi), - sin((m as f64) * phi)); // cos is even and sin is odd

            // multipole: Y_n^{-m}(theta, phi) * r^n = sqrt((n-|m|)! / (n+|m|)!) * P_n^|-m|(cos(theta)) * e^{-im phi} * r^n
            // let val = spherical_harmonics[n_iter][m_iter] * r.powi(n as i32);
            let val = normalized_alf[n_iter][m_abs] * ephi_term * fr[n_iter];
            multipoles_for_n.push(val);

            // get gradients in polar coordinates
            // contribution to r: sqrt((n-|m|)! / (n+|m|)!) * P_n^|-m|(cos(theta)) * e^{-im phi} * (n * r^{n-1})
            let grad_r = normalized_alf[n_iter][m_abs] * ephi_term * frder[n_iter];
            // contribution to theta: sqrt((n-|m|)! / (n+|m|)!) * [d/d(cos(theta) P_n^|-m|(cos(theta))] * (-sin(theta)) * e^{-im phi} * r^n
            let grad_theta = (-sin_theta) * normalized_alf_derivative[n_iter][m_abs] * ephi_term * fr[n_iter];
            // contribution to phi: sqrt((n-|m|)! / (n+|m|)!) * P_n^|-m|(cos(theta)) * -im e^{-im phi} * r^n
            let grad_phi = Complex64::new(0.0, - m as f64) * normalized_alf[n_iter][m_abs] * ephi_term * fr[n_iter];
            
            // Combine spherical components into Cartesian gradient
            let grad_x = grad_r * r_x + grad_theta * theta_x + grad_phi * phi_x;
            let grad_y = grad_r * r_y + grad_theta * theta_y + grad_phi * phi_y;
            let grad_z = grad_r * r_z + grad_theta * theta_z + grad_phi * phi_z;

            // compute dot product between gradient and normal
            // it is a dot product and not an inner product because it is a directional derivative.
            // also it doesn't matter since the normal vector is a real vector. 
            let normal_gradient_of_multipole = grad_x * normal_x[0] + grad_y * normal_x[1] + grad_z * normal_x[2];
            grad_multipoles_for_n.push(normal_gradient_of_multipole);

        }
        multipoles.push(multipoles_for_n);
        multipoles_grad.push(grad_multipoles_for_n);
    }

    (multipoles, multipoles_grad)
}

// Computes Y_n^m(theta, phi) / (r^{n+1}) for a vector x = (r, theta, phi)
pub(crate) fn compute_multipole_for_target(x: &A1, max_n: usize) -> Vec<Vec<Complex64>> {
    
    let mut multipoles = Vec::new();
    // get angles
    let (r, cos_theta, phi) = convert_to_required_spherical_coordinates(x);
    let spherical_harmonics = compute_spherical_harmonics(cos_theta, phi, max_n);

    for n_iter in 0..=max_n {
        let mut multipoles_for_n = Vec::new();
        let n = n_iter as i8;
        for m in -n..=n {
            let shifted_m = (m + n) as usize;

            let val = spherical_harmonics[n_iter][shifted_m] * ( 1.0 / r.powi((n + 1) as i32));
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
pub(crate) fn convert_to_required_spherical_coordinates(x: &A1) -> (f64, f64, f64) {
    let r = x.l2_dist(&A1::zeros(3)).expect("unable to take norm");
    let cos_theta =  x[2] / r;
    let phi = atan2(x[1], x[0]);
    return (r, cos_theta, phi);
}

// returns r, theta, phi
pub(crate) fn convert_to_spherical_coordinates(x: &A1) -> (f64, f64, f64) {
    let r = x.l2_dist(&A1::zeros(3)).expect("unable to take norm");
    if r.abs() < 1e-15 {
        return (r, 0.0, 0.0);
    }
    let theta =  acos(x[2] / r);
    let phi = atan2(x[1], x[0]);
    return (r, theta, phi);
}

fn create_empty_multipole_vector(p: usize) -> Vec<Vec<Complex64>> {
    let mut multipoles = Vec::new();
    for i in 0..=p { // iterate over the different Legendre polynomial degrees
        let mut multipoles_for_n = Vec::new();
        let n = i as i8;
        for _ in -n..=n {
            let val_for_m = Complex64::new(0.0, 0.0);
            multipoles_for_n.push(val_for_m);
        }
        multipoles.push(multipoles_for_n);
    }
    multipoles
}