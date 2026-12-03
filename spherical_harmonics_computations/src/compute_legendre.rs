

// returns Y_n^m(x) / e^im\phi = sqrt((n-|m|)! / (n+|m|)!) * P_n^m(x) for n = 0..=max_n and m = 0..=n 
pub fn compute_normalized_associated_legendre_functions(max_n: usize, x: f64) -> Vec<Vec<f64>> {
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

