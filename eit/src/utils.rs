use std::sync::atomic::Ordering;

use dual_numbers::{NUMBER_OF_SHAPE_PARAMETERS, dual::Dual};
use num_complex::Complex64;
use problem_inputs::constants::NUMBER_OF_SPHERICAL_HARMONICS;
use structures::{A1, C1, D1};

pub(crate) fn create_real_parameters(number_of_inner_interfaces: usize, centers: Vec<A1>, spherical_harmonic_coefficients: Vec<A1>) -> (Vec<D1>, Vec<D1>) {
    // get total number of parameters
    let total_number_of_shape_parameters = number_of_inner_interfaces * (3 + NUMBER_OF_SPHERICAL_HARMONICS + 1);

    // edit the constant 
    NUMBER_OF_SHAPE_PARAMETERS.store(total_number_of_shape_parameters, Ordering::SeqCst);
    
    let mut new_centers = Vec::new();
    new_centers.push(D1::zeros(3)); // the outer interface
    
    let mut param_iter = 0;
    // create centers
    for i in 1..number_of_inner_interfaces+1 {
        let center_vals = centers[i].clone();
        
        let mut grad_x = C1::zeros(total_number_of_shape_parameters);
        grad_x[param_iter] += 1.0;
        let x = Dual::new(Complex64::new(center_vals[0], 0.0), grad_x);
        param_iter += 1;

        let mut grad_y = C1::zeros(total_number_of_shape_parameters);
        grad_y[param_iter] += 1.0;
        let y = Dual::new(Complex64::new(center_vals[1], 0.0), grad_y);
        param_iter += 1;

        let mut grad_z = C1::zeros(total_number_of_shape_parameters);
        grad_z[param_iter] += 1.0;
        let z = Dual::new(Complex64::new(center_vals[2], 0.0), grad_z);
        param_iter += 1;

        let center = D1::from_vec(vec![x, y, z]);
        new_centers.push(center);
    }

    let mut spherical_harmonics = Vec::new();
    let mut a = D1::zeros(NUMBER_OF_SPHERICAL_HARMONICS + 1);
    a[0] = Dual::one();
    spherical_harmonics.push(a);

    for i in 1..number_of_inner_interfaces+1 {
        let spherical_harmonic_vals = spherical_harmonic_coefficients[i].clone();
        
        let mut s_vec = D1::zeros(NUMBER_OF_SPHERICAL_HARMONICS + 1);
        for j in 0..(NUMBER_OF_SPHERICAL_HARMONICS + 1) {
            let mut grad = C1::zeros(total_number_of_shape_parameters);
            grad[param_iter] += 1.0;
            param_iter += 1;

            let s = Dual::new(Complex64::new(spherical_harmonic_vals[j], 0.0), grad);
            s_vec[j] = s;
        }
        spherical_harmonics.push(s_vec);
    }

    (new_centers, spherical_harmonics)
}