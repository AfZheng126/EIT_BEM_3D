use libm::sqrt;
use ndarray::s;
use num_complex::Complex64;
use problem_inputs::constants::QR_TOL;
use structures::A2;

// find the real eigenvalues of a matrix
pub fn get_real_eigenvalues(matrix: &A2) -> Vec<f64> {

    let n = matrix.shape()[0];
    let mut eigenvalues;

    if n == 1 {
        eigenvalues = vec![Complex64::new(matrix[[0, 0]], 0.0)];
    } else if n == 2 {
        let (trace, discriminant) = get_trace_dis(&matrix, 2);
        if discriminant > 0.0 {
            // eigenvalues are real

            eigenvalues = Vec::new();

            let sqrt_dis = sqrt(discriminant);

            eigenvalues.push(Complex64::new(sqrt_dis/2.0 + trace/2.0, 0.0));
            eigenvalues.push(Complex64::new(-sqrt_dis/2.0 + trace/2.0, 0.0));
        } else {
            // eigenvalues are complex 
            eigenvalues = Vec::new();

            let sqrt_dis = Complex64::new(0.0, sqrt(discriminant.abs()));

            eigenvalues.push(sqrt_dis/2.0 + trace/2.0);
            eigenvalues.push(-sqrt_dis/2.0 + trace/2.0);
        }
    } else {
        let shur_matrix = qr_algorithm(matrix);
        // println!("matrix = {:?}", shur_matrix);
        eigenvalues = extract_eigenvalues(&shur_matrix);
    }

    let mut real_eigenvalues = Vec::new();
    for v in eigenvalues {
        if v.im.abs() < QR_TOL { // check if each eigenvalue is real or not
            real_eigenvalues.push(v.re);
        }
    }

    real_eigenvalues
}

// qr algorithm with wilkonsin double shift for finding eigenvalues
// also does it recursively
fn qr_algorithm(matrix: &A2) -> A2 {
    let mut m_k = matrix.clone();

    let n = m_k.shape()[0];
    if n <= 1 { // can't do double shift if the matrix is a 1x1 or a 0x0
        return m_k;
    }

    let mut converged = false;

    // iterate 
    while converged == false {
        // println!("\nnew iteration, n = {:?}, m = {:?}", n, m_k);        
        // get the double shifts
        let (trace, discriminant) = get_trace_dis(&m_k, n);

        let shift1;
        let shift2;
        if discriminant > 0.0 {
            // use both real roots as shifts
            let sqrt_dis = sqrt(discriminant);
            shift1 = (trace + sqrt_dis) / 2.0;
            shift2 = (trace - sqrt_dis) / 2.0;
        } else {
            // use the real parts (which are the same)
            shift1 = trace / 2.0;
            shift2 = trace / 2.0;
        }
        // println!("here, n = {:?}", n);


        // shifts
        m_k = perform_shifted_qr(m_k, n, shift1);
        m_k = perform_shifted_qr(m_k, n, shift2);

        // check convergence
        // converged = check_convergence(&m_k, n);
        // println!("checked convergence");
        
        let (is_a_block, v) = check_block(&m_k, n);
        // println!("checked block = {:?}, {:?}", is_a_block, v);
        if is_a_block {
            if v == 1 {
                // real case
                let mut inner_matrix = m_k.slice(s![0..n-1, 0..n-1]).to_owned();
                // println!("r inner matrix = {:?}", inner_matrix);
                // println!("r m = {:?}", m_k);
                
                inner_matrix = qr_algorithm(&inner_matrix);
                // println!("inner matrix after qr = {:?}", inner_matrix);

                m_k.slice_mut(s![0..n-1, 0..n-1]).assign(&inner_matrix);
                converged = true;
            } else {
                // println!("i m = {:?}", m_k);
                // complex case
                let mut inner_matrix = m_k.slice(s![0..n-2, 0..n-2]).to_owned();
                inner_matrix = qr_algorithm(&inner_matrix);

                m_k.slice_mut(s![0..n-2, 0..n-2]).assign(&inner_matrix);
                converged = true;
            }
        }
    }
    return m_k;
}

fn perform_shifted_qr(mut matrix: A2, n: usize, shift: f64) -> A2 {
    matrix = matrix - A2::eye(n) * shift;
    
    let (q, r) = linear_system_solver::qr_factorization::qr_factorization(matrix.clone());
    matrix = r.dot(&q) + A2::eye(n) * shift;
    
    // qr factorization complex version
    // let mut complex_matrix = C2::zeros((n, n));
    // for i in 0..n {
    //     for j in 0..n {
    //         complex_matrix[[i, j]] = Complex64::new(matrix[[i, j]], 0.0);
    //     }
    // }
    // let (q, r) = qr_factorization_complex(complex_matrix);

    // let mut q_real = A2::zeros((n, n));
    // let mut r_real = A2::zeros((n, n));
    // for i in 0..n {
    //     for j in 0..n {
    //         q_real[[i, j]] = q[[i, j]].re;
    //         r_real[[i, j]] = r[[i, j]].re;
    //     }
    // }
    // matrix = r_real.dot(&q_real) + A2::eye(n) * shift;

    matrix
}

// check if the last row or two rows is a block
fn check_block(matrix: &A2, n: usize) -> (bool, u8) {
    // check if last row is zero except for last value

    let mut t = true;
    for i in 0..n-1 {
        if matrix[[n-1, i]].abs() > QR_TOL {
            t = false;
            break;
        }
    }
    

    if t == false {
        // now check if last two rows is just a block
        let mut t = true;
        for i in 0..n-2 {
            if matrix[[n-1, i]].abs() > QR_TOL || matrix[[n-2, i]].abs() > QR_TOL {
                t = false;
                break;
            }
        }

        if t == true {
            // // now check if the block has a negative discriminant (otherwise is should converge to a 1x1 block and not a 2x2 block)
            // let (_trace, discriminant) = get_trace_dis(matrix, n);
            // if discriminant < 0.0 {
            //     return (true, 2);
            // }
            return (true, 2);
        }

    } else {
        // it is a single row of zeros except the last value
        return (true, 1);
    }

    return (false, 0);
}

// helper function for trace, discriminant, and determinant
fn get_trace_dis(matrix: &A2, n: usize) -> (f64, f64) {
    let a = matrix[[n-2, n-2]];
    let b = matrix[[n-2, n-1]];
    let c = matrix[[n-1, n-2]];
    let d = matrix[[n-1, n-1]];
    
    let trace = a + d;
    let determinant = a * d - b * c;
    let discriminant = trace * trace - 4.0 * determinant;

    (trace, discriminant)
}

fn extract_eigenvalues(matrix: &A2) -> Vec<Complex64> {
    let n = matrix.shape()[0];
    let mut eigenvalues = Vec::new();

    let mut i = 0;
    while i < n {
        if i == n-1 {
            // last row must be a 1x1 block
            eigenvalues.push(Complex64::new(matrix[[i, i]], 0.0));
            i += 1;
        } else if matrix[[i+1, i]].abs() > QR_TOL {
            // 2x2 block 
            let inner_block = matrix.slice(s![0..i+2, 0..i+2]).to_owned();
            let (trace, discriminant) = get_trace_dis(&inner_block, i+2);

            if discriminant > 0.0 {
                // discriminant is positive
                let sqrt_dis = sqrt(discriminant);

                eigenvalues.push(Complex64::new(sqrt_dis/2.0 + trace/2.0, 0.0));
                eigenvalues.push(Complex64::new(-sqrt_dis/2.0 + trace/2.0, 0.0));
            } else {
                // discriminant is negative, so first turn it into a complex value
                let sqrt_dis = Complex64::new(0.0, sqrt(discriminant.abs()));

                eigenvalues.push(sqrt_dis/2.0 + trace/2.0);
                eigenvalues.push(-sqrt_dis/2.0 + trace/2.0);
            }


            i += 2;
        } else {
            // 1x1 block
            eigenvalues.push(Complex64::new(matrix[[i, i]], 0.0));
            i += 1;
        }
    }
    eigenvalues
}
