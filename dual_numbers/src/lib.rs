use std::{f64::consts::PI, time::Instant};
use std::sync::atomic::AtomicUsize;

use ndarray::{Array1, Array2};
use num_complex::Complex64;
use num_traits::{One, Zero};

use crate::dual::{Dual};

pub mod dual;
pub mod gaussian_elimination_dual;
mod qr_factorization_dual;
// pub mod dual_test;

type C1 = Array1<Complex64>;
type A1 = Array1<f64>;
type D1 = Array1<Dual>;
type D2 = Array2<Dual>;
type C2 = Array2<Complex64>;
type A2 = Array2<f64>;

// ------------ Number of Real Optimization parameters
pub static NUMBER_OF_SHAPE_PARAMETERS: AtomicUsize = AtomicUsize::new(2);
// to change this 
    // constants::NUMBER_OF_SHAPE_PARAMETERS.store(new_value, Ordering::SeqCst);

// matrix functions for matrices of dual numbers

// get a matrix of f64 values of a matrix
pub fn get_real_values(matrix: &Array2<Dual>) -> Array2<f64> {
    let a = matrix.shape()[0];
    let b = matrix.shape()[1];

    let mut real_matrix = Array2::<f64>::zeros((a, b));
    for i in 0..a {
        for j in 0.. b {
            real_matrix[[i, j]] = matrix[[i, j]].clone().get_value().re;
        }
    }
    real_matrix
}


// l2 norm of a vector of dual numbers
pub fn dual_l2_norm(vector: &D1) -> Dual {    
    // Compute sum of squares without creating intermediate Dual for each multiplication
    let mut sum_squares = Dual::zero();
    for x in vector.iter() {
        let x_sq = x.clone() * x.clone().conj();
        sum_squares = sum_squares + x_sq;
    }
    
    sum_squares.sqrt()
}

// l2 distance between two vectors of dual numbers
pub fn dual_l2_dist(vector: &D1, vector2: &D1) -> Dual {
    let difference = vector.clone() - vector2;
    dual_l2_norm(&difference)
}

// Dot product for vectors
pub fn dot_product(a: &Array1<Dual>, b: &Array1<Dual>) -> Dual {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b.iter())
        .fold(Dual::zero(), |acc, (x, y)| acc + (x.clone() * y.clone()))
}

// Dot product: Array1<Dual> · Array1<Complex64>
pub fn dot_dual_complex(a: &D1, b: &C1) -> Dual {
    assert_eq!(
        a.len(), 
        b.len(), 
        "Vector lengths must match: {} vs {}", 
        a.len(), 
        b.len()
    );
    
    if a.is_empty() {
        return Dual::zero();
    }
    
    let mut result = Dual::zero();
    
    for i in 0..a.len() {
        result = result + a[i].clone() * b[i];
    }
    
    result
}

// Matrix multiplication
pub fn matrix_multiply(a: &Array2<Dual>, b: &Array2<Dual>) -> Array2<Dual> {
    assert_eq!(a.ncols(), b.nrows());
    
    Array2::from_shape_fn((a.nrows(), b.ncols()), |(i, j)| {
        let mut sum = Dual::zero();
        for k in 0..a.ncols() {
            sum = sum + a[[i, k]].clone() * b[[k, j]].clone();
        }
        sum
    })
}

pub fn matrix_multiply_dual_real(a: &Array2<Dual>, b: &Array2<f64>) -> Array2<Dual> {
    assert_eq!(a.ncols(), b.nrows());
    
    Array2::from_shape_fn((a.nrows(), b.ncols()), |(i, j)| {
        let mut sum = Dual::zero();
        for k in 0..a.ncols() {
            sum = sum + a[[i, k]].clone() * b[[k, j]].clone();
        }
        sum
    })
}

// Matrix Vector multiplication
pub fn mat_vec_mul(matrix: &Array2<Dual>, vector: &Array1<Dual>) -> Array1<Dual> {
    assert_eq!(matrix.ncols(), vector.len());
    
    Array1::from_shape_fn(matrix.nrows(), |i| {
        matrix.row(i)
            .iter()
            .zip(vector.iter())
            .fold(Dual::zero(), |acc, (a, b)| acc + a.clone() * b.clone())
    })
}

pub fn mat_vec_mul_dual_complex_iter(matrix: &D2, vector: &C1) -> Array1<Dual> {
    assert_eq!(matrix.ncols(), vector.len());

    Array1::from_shape_fn(matrix.nrows(), |i| {
        matrix.row(i)
            .iter()
            .zip(vector.iter())
            .fold(Dual::zero(), |acc, (dual, &c)| {
                acc + dual.clone() * c
            })
    })
}

pub fn mat_vec_mul_dual_real(matrix: &D2, vector: &A1) -> Array1<Dual> {
    assert_eq!(matrix.ncols(), vector.len());

    Array1::from_shape_fn(matrix.nrows(), |i| {
        matrix.row(i)
            .iter()
            .zip(vector.iter())
            .fold(Dual::zero(), |acc, (dual, &c)| {
                acc + dual.clone() * c
            })
    })
}

// Matrix (Complex64) * Vector (Dual)
pub fn mat_vec_mul_complex_dual(matrix: &C2, vector: &D1) -> D1 {
    assert_eq!(
        matrix.ncols(), 
        vector.len(), 
        "Matrix columns ({}) must match vector length ({})",
        matrix.ncols(), 
        vector.len()
    );
    
    if matrix.is_empty() || vector.is_empty() {
        return Array1::from_elem(0, Dual::zero());
    }
    
    let nrows = matrix.nrows();
    
    D1::from_shape_fn(nrows, |i| {
        let mut sum = Dual::zero();
        for j in 0..matrix.ncols() {
            sum = sum + vector[j].clone() * matrix[[i, j]];
        }
        sum
    })
}

// atan2 for dual numbers
pub fn atan2_dual(y: &Dual, x: &Dual) -> Dual {

    if x.value.re > 0.0 {
        // return atan(y/x)
        let a = y.clone() / x.clone();
        return a.atan();
    } else if x.value.re < 0.0 {
        let a = (y.clone() / x.clone()).atan();
        if y.value.re >= 0.0 {
            return a + PI;
        } else {
            return a - PI;
        }
    } else {
        if y.value.re > 0.0 {
            return Dual::constant(Complex64::new(PI / 2.0, 0.0))
        } else if y.value.re < 0.0 {
            return Dual::constant(Complex64::new(- PI / 2.0, 0.0));
        } else {
            panic!("atan2 on 0.0 / 0.0");
        }
    }
}

// Convert between Array2<Complex64> to Array2<Dual> with zero gradients
pub fn complex_matrix_to_dual(matrix: &C2) -> D2 {
    matrix.mapv(|c| Dual::constant(c))
}

pub fn real_matrix_to_dual(matrix: &A2) -> D2 {
    matrix.mapv(|c| Dual::constant(Complex64::new(c, 0.0)))
}

pub fn dual_matrix_to_real(matrix: &D2) -> A2 {
    matrix.mapv(|c| c.get_value().re)
}

// Convert Array1<Complex64> to Array1<Dual> with zero gradients
pub fn complex_vector_to_dual(vector: &C1) -> D1 {
    vector.mapv(|c| Dual::constant(c))
}

pub fn real_vector_to_dual(vector: &A1) -> D1 {
    vector.mapv(|c| Dual::constant(Complex64::new(c, 0.0)))
}

// this should only be used when the dual value is assumed to be real
pub fn dual_vector_to_real(vector: &D1) -> A1 {
    vector.mapv(|c| c.get_value().re)
}

pub fn dual_vector_to_complex(vector: &D1) -> C1 {
    vector.mapv(|c| c.get_value())
}


pub fn test() {

    let p1 = 1.0;
    let p2 = 2.0;
    let p3 = 2.0;
    
    let time = Instant::now();
    let m = get_matrix(p1, p2, p3);

    display_dual_matrix(&m);

    let b = C1::from_vec(vec![Complex64::new(1.0, 0.0), Complex64::new(1.0, 0.0)]);

    let c = mat_vec_mul_dual_complex_iter(&m, &b);

    display_dual_vector(&c);

    println!("time = {:?}", time.elapsed());
    let time = Instant::now();

    let m = get_matrix_2(p1, p2, p3);

    display_matrix(&m);

    let c = m.dot(&b);

    display_vector(&c);

    let h = 0.01;

    let m1 = get_matrix_2(p1 + h, p2, p3);
    let m2 = get_matrix_2(p1, p2 + h, p3);
    let m3 = get_matrix_2(p1, p2, p3 + h);
    
    let c1 = (m1.dot(&b) - &c) / h;
    let c2 = (m2.dot(&b) - &c) / h;
    let c3 = (m3.dot(&b) - &c) / h;
    
    println!("deriv1 = {:?}\n", c1);
    println!("deriv2 = {:?}\n", c2);
    println!("deriv3 = {:?}\n", c3);

    println!("time = {:?}", time.elapsed());
}

fn get_matrix(p1: f64, p2: f64, p3: f64) -> D2 {
    let e1 = C1::from_vec(vec![Complex64::one(), Complex64::zero(), Complex64::zero()]);
    let e2 = C1::from_vec(vec![Complex64::zero(), Complex64::one(), Complex64::zero()]);
    let e3 = C1::from_vec(vec![Complex64::zero(), Complex64::zero(), Complex64::one()]);

    let d1 = Dual::new(Complex64::new(p1, 0.0), e1);
    let d2 = Dual::new(Complex64::new(p2, 0.0), e2);
    let d3 = Dual::new(Complex64::new(p3, 0.0), e3);

    
    let mut m = D2::zeros((2, 2));

    m[[0, 0]] = d1.clone();
    m[[1, 1]] = d2.clone() * Complex64::new(0.0, 1.0);
    m[[0, 1]] = d3.clone() * d3;
    m[[1, 0]] = d1 / d2;

    m
}

fn get_matrix_2(p1: f64, p2: f64, p3: f64) -> C2 {
    
    let mut m = C2::zeros((2, 2));

    m[[0, 0]] = Complex64::new(p1, 0.0);
    m[[1, 1]] = Complex64::new(0.0, p2);
    m[[0, 1]] = Complex64::new(p3 * p3, 0.0);
    m[[1, 0]] = Complex64::new(p1 / p2, 0.0);
    m
}

fn display_dual_vector(vector: &D1) {
    let n = vector.len();
    
    println!("vector: ");
    for i in 0..n {
        let d = vector[i].get_value();
        println!("{:?} + {:?}i", d.re, d.im);
    }

    println!("derivative: ");
    for i in 0..n {
        let d = vector[i].get_gradient();
        println!("{:?}", d);
    }
}

fn display_vector(vector: &C1) {
    let n = vector.len();
    
    println!("vector: ");
    for i in 0..n {
        let d = vector[i];
        println!("{:?} + {:?}i", d.re, d.im);
    }
}

fn display_dual_matrix(matrix: &D2) {
    let n = matrix.shape()[0];
    let m = matrix.shape()[1];

    println!("matrix: ");
    for i in 0..n {
        for j in 0..m {
            let d = &matrix[[i, j]].get_value();
            print!("{:?} + {:?}i\t", d.re, d.im);
        }
        print!("\n");
    }

    println!("gradient: ");
    for i in 0..n {
        for j in 0..m {
            let d = &matrix[[i, j]].get_gradient();
            print!("{:?}\t", d);
        }
        print!("\n");
    }
}

fn display_matrix(matrix: &C2) {
    let n = matrix.shape()[0];
    let m = matrix.shape()[1];

    println!("matrix: ");
    for i in 0..n {
        for j in 0..m {
            let d = &matrix[[i, j]];
            print!("{:?} + {:?}i\t", d.re, d.im);
        }
        print!("\n");
    }
}

pub fn dual_cross_product(a:&D1, b: &D1) -> D1 {
    let v = vec![a[1].clone() * b[2].clone() - b[1].clone() * a[2].clone(), b[0].clone() * a[2].clone() - a[0].clone() * b[2].clone(), a[0].clone() * b[1].clone() - b[0].clone() * a[1].clone()];
    D1::from_vec(v)
}