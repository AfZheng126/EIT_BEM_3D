

pub mod compute_legendre;

use num_complex::Complex64;
use libm::{cos, sin};
use std::sync::Mutex;
use libm::sqrt;

use compute_legendre::compute_normalized_associated_legendre_functions;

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

// another way to compute spherical harmonics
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