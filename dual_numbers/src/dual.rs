use core::sync;
use std::{cmp::Ordering, fmt, ops::{Add, AddAssign, Div, Mul, Neg, Rem, Sub, SubAssign}};
use std::iter::Sum;

use num_complex::Complex64;
use num_traits::{Num, One, Signed, Zero};

use ndarray::{Array1, ScalarOperand};

use crate::{C1, NUMBER_OF_SHAPE_PARAMETERS};

#[derive(Debug, Clone, PartialEq)]
pub struct Dual {
    pub value: Complex64,
    pub gradient: C1,
}

impl Dual {
    pub fn new(value: Complex64, gradient: C1) -> Self {
        Self { value, gradient }
    }

    pub fn zero() -> Self {
        Self {
            value: Complex64::zero(),
            gradient: Array1::zeros(NUMBER_OF_SHAPE_PARAMETERS.load(sync::atomic::Ordering::SeqCst)),
        }
    }

    pub fn one() -> Self {
        Dual::constant(Complex64::ONE)
    }
    
    // Create a constant (zero gradient)
    pub fn constant(value: Complex64) -> Self {
        Self {
            value,
            gradient: Array1::zeros(NUMBER_OF_SHAPE_PARAMETERS.load(sync::atomic::Ordering::SeqCst)),
        }
    }

    pub fn get_value(&self) -> Complex64 {
        self.value
    }

    pub fn get_gradient(&self) -> C1 {
        self.gradient.clone()
    }

    // get dimension of gradient
    pub fn dim(&self) -> usize {
        self.gradient.len()
    }
    
    // Get partial derivative with respect to variable i
    pub fn partial(&self, i: usize) -> Complex64 {
        self.gradient[i]
    }

    // trig functions

    pub fn sin(&self) -> Self {
        let sin_val = self.value.sin();
        let cos_val = self.value.cos();
        Self {
            value: sin_val,
            gradient: self.gradient.mapv(|g| g * cos_val),
        }
    }

    pub fn cos(&self) -> Self {
        let sin_val = self.value.sin();
        let cos_val = self.value.cos();
        Self {
            value: cos_val,
            gradient: self.gradient.mapv(|g| -g * sin_val),
        }
    }

    pub fn tan(&self) -> Self {
        let sin_val = self.value.sin();
        let cos_val = self.value.cos();
        let tan_val = sin_val / cos_val;
        let sec_square = Complex64::one() / (cos_val * cos_val);
        Self {
            value: tan_val,
            gradient: self.gradient.mapv(|g| g * sec_square),
        }
    }

    // arcsine function
    pub fn asin(&self) -> Self {
        let asin_val = self.value.asin();

        let derivative;
        if self.value == Complex64::one() {
            derivative = Complex64::zero(); // not sure if this is the correct thing 
            // idea is you are now multiplying by pi/2 which is a constant 
        } else {
            derivative = Complex64::one() / (Complex64::one() - self.value * self.value).sqrt();
        }
        
        Self {
            value: asin_val,
            gradient: self.gradient.mapv(|g| g * derivative),
        }
    }
    
    // arccosine function
    pub fn acos(&self) -> Self {
        let acos_val = self.value.acos();

        let derivative;
        if acos_val == Complex64::ZERO {
            derivative = Complex64::zero();
        } else {
            derivative = -Complex64::one() / (Complex64::one() - self.value * self.value).sqrt();
        }

        Self {
            value: acos_val,
            gradient: self.gradient.mapv(|g| g * derivative),
        }
    }
    
    // arctangent function
    pub fn atan(&self) -> Self {
        let atan_val = self.value.atan();
        let derivative = Complex64::one() / (Complex64::one() + self.value * self.value);   // 1 / (1 + x^2)
        Self {
            value: atan_val,
            gradient: self.gradient.mapv(|g| g * derivative),
        }
    }

    // Inverse hyperbolic tangent: atanh(z)
    pub fn atanh(&self) -> Self {
        // Formula: atanh(z) = (1/2) * ln((1+z)/(1-z))
        let one = Complex64::one();
        let half = Complex64::new(0.5, 0.0);
        
        let numerator = one + self.value;
        let denominator = one - self.value;
        let quotient = numerator / denominator;
        let ln_val = quotient.ln();
        let atanh_val = half * ln_val;
        
        // Derivative: d(atanh(z))/dz = 1/(1 - z²)
        let z_sq = self.value * self.value;
        let derivative = Complex64::one() / (Complex64::one() - z_sq);
        
        Self {
            value: atanh_val,
            gradient: self.gradient.mapv(|g| g * derivative),
        }
    }
    
    // exponential function
    pub fn exp(&self) -> Self {
        let exp_val = self.value.exp();
        Self {
            value: exp_val,
            gradient: self.gradient.mapv(|g| g * exp_val),
        }
    }

    // logarithm function
    pub fn log(&self) -> Self {
        let log_val = self.value.ln();
        let log_derivative = Complex64::one() / self.value ;
        Self {
            value: log_val,
            gradient: self.gradient.mapv(|g| g * log_derivative),
        }
    }

    // Raises `self` to a floating point power.
    #[inline]
    pub fn powf(self, exp: f64) -> Self {
        if exp.is_zero() {
            return Self::one();
        }
        let value = self.value.powf(exp);
        let gradient = self.gradient.mapv(|g| g * self.value.powf(exp - 1.0) * exp);
        Self { value, gradient }
    }

    // Raises `self` to a integer power.
    #[inline]
    pub fn powi(self, exp: i32) -> Self {
        if exp.is_zero() {
            return Self::one();
        }
        let value = self.value.powi(exp);
        let gradient = self.gradient.mapv(|g| g * self.value.powi(exp - 1) * (exp as f64));
        Self { value, gradient }
    }

    // Complex conjugate
    // the graident also becomes complex conjugate as p is assumed to be real
    pub fn conj(&self) -> Self {
        Self {
            value: self.value.conj(),
            gradient: self.gradient.mapv(|g| g.conj()),
        }
    }

    // Square root (Not sure what to do when the value is equal to zero)
    pub fn sqrt(&self) -> Self {
        let sqrt_val = self.value.sqrt();

        let derivative;
        if sqrt_val == Complex64::zero() {
            derivative = Complex64::zero()
        } else {
            derivative = Complex64::one() / (Complex64::new(2.0, 0.0) * sqrt_val);
        }

        Self {
            value: sqrt_val,
            gradient: self.gradient.mapv(|g| g * derivative),
        }
    }

    // Absolute value (magnitude) for dual numbers that are real
    pub fn abs(&self) -> Self {
        // Ensure we're dealing with a real number
        assert!(self.value.im == 0.0, "abs_real called on complex number");
        
        // if self.value.im != 0.0 {
        //     println!("{:?}", self.value.im);
        // }
        let x = self.value.re;
        let abs_x = x.abs();
        
        // Derivative: d|x|/dx = sign(x) (with sign(0) = 0)
        let derivative = if x > 0.0 {
            1.0
        } else if x < 0.0 {
            -1.0
        } else {
            0.0 // Derivative at 0 is undefined, but we set to 0
        };
        
        Self {
            value: Complex64::new(abs_x, 0.0),
            gradient: self.gradient.mapv(|g| g * derivative),
        }
    }

        
    // Round to nearest integer (ties away from zero)
    pub fn round(&self) -> Self {
        let rounded_re = self.value.re.round();
        let rounded_im = self.value.im.round();
        
        // Derivative of round is 0 almost everywhere (except at half-integers)
        // For AD, we treat it as 0 (gradients don't propagate through rounding)
        
        Self {
            value: Complex64::new(rounded_re, rounded_im),
            gradient: C1::zeros(self.gradient.len()),
        }
    }

    // check if all values are finite
    pub fn is_finite(&self) -> bool {
        if self.value.re.is_finite() == false {
            return false;
        }

        if self.value.im.is_finite() == false {
            return false;
        }

        let derivative = self.gradient.clone();

        for i in derivative {
            if i.re.is_finite() == false {
                return false;
            }
            
            if i.im.is_finite() == false {
                return false;
            }
        }

        return true;
    }
}

impl fmt::Display for Dual {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        // Check for precision in formatter
        let precision = f.precision().unwrap_or(4);
        
        // Format value with specified precision
        let (re, im) = (self.value.re, self.value.im);
        if im == 0.0 {
            write!(f, "{:.*}", precision, re)?;
        } else if im < 0.0 {
            write!(f, "{:.*}{:.*}i", precision, re, precision, im)?;
        } else {
            write!(f, "{:.*}+{:.*}i", precision, re, precision, im)?;
        }
        
        // Show gradient summary
        write!(f, " (∇: ")?;
        for g in self.gradient.iter() {

            write!(f, "\t{} + {}i", g.re, g.im)?;
        }
        write!(f, ")")?;
        
        Ok(())
    }
}

// Negative
impl Neg for Dual {
    type Output = Self;
    
    fn neg(self) -> Self {
        Dual {
            value: -self.value,
            gradient: -self.gradient,  // Negates all elements of the gradient array
        }
    }
}

// += operation
impl AddAssign for Dual {
    fn add_assign(&mut self, rhs: Self) {
        assert_eq!(self.gradient.len(), rhs.gradient.len(), 
                   "Gradient dimensions must match");
        self.value += rhs.value;
        self.gradient = self.gradient.clone() + rhs.gradient;
    }
}

// -= operation
impl SubAssign for Dual {
    fn sub_assign(&mut self, rhs: Self) {
        assert_eq!(self.gradient.len(), rhs.gradient.len(),
                   "Gradient dimensions must match");
        self.value -= rhs.value;
        self.gradient = self.gradient.clone() - rhs.gradient;
    }
}

impl Signed for Dual {
    // Returns the absolute value of the dual complex number, its derivative is piecewise defined
    fn abs(&self) -> Self {
        let magnitude = self.value.norm();
        let derivative = if magnitude == 0.0 {
            Complex64::zero()
        } else {
            self.value / magnitude
        };
        
        Self {
            value: Complex64::new(magnitude, 0.0),
            gradient: self.gradient.mapv(|g| g * derivative),
        }
    }
    
    // Returns the value of |a - b| 
    fn abs_sub(&self, other: &Self) -> Self {
        (self.clone() - other.clone()).abs()
    }
    
    // Returns the sign of the dual number
    // For complex numbers, this is z/|z| (the unit complex number in the same direction)
    fn signum(&self) -> Self {
        let magnitude = self.value.norm();
        if magnitude == 0.0 {
            // Sign of zero is zero
            Self {
                value: Complex64::zero(),
                gradient: Array1::zeros(self.gradient.len()),
            }
        } else {
            let sign_val = self.value / magnitude;
            // Derivative of signum is zero except at branch cuts
            Self {
                value: sign_val,
                gradient: Array1::zeros(self.gradient.len()),
            }
        }
    }
    
    /// Returns true if the number is positive
    /// For complex numbers, this is ambiguous - typically returns true if real part > 0
    fn is_positive(&self) -> bool {
        self.value.re > 0.0
    }
    
    /// Returns true if the number is negative
    /// For complex numbers, this is ambiguous - typically returns true if real part < 0
    fn is_negative(&self) -> bool {
        self.value.re < 0.0
    }
}

impl PartialOrd for Dual {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        // Compare only the real part of the value
        self.value.re.partial_cmp(&other.value.re)
    }
}

impl Eq for Dual {}

impl Ord for Dual {
    fn cmp(&self, other: &Self) -> Ordering {
        // Compare based on the real part of the value
        // This ignores the infinitesimal ε component
        self.value.re.partial_cmp(&other.value.re).unwrap_or(Ordering::Equal)
    }
}

// Addition

// addition between Dual Numbers
impl Add for Dual {
    type Output = Self;
    fn add(self, rhs: Self) -> Self {
        Dual {
            value: self.value + rhs.value,
            gradient: self.gradient + rhs.gradient,
        }
    }
}

// Implement Add for &Dual (required for Sum<&Dual>)
impl Add for &Dual {
    type Output = Dual;
    fn add(self, rhs: Self) -> Dual {
        Dual {
            value: self.value + rhs.value,
            gradient: &self.gradient + &rhs.gradient,
        }
    }
}

// Dual + Scalar
impl<S: Into<Complex64>> Add<S> for Dual {
    type Output = Self;
    
    fn add(self, scalar: S) -> Self {
        let c: Complex64 = scalar.into();
        Dual {
            value: self.value + c,
            gradient: self.gradient,
        }
    }
}
// Can't do the other direction because of generics

// Implement Sum for Dual (owned values)
impl Sum for Dual {
    fn sum<I: Iterator<Item = Self>>(iter: I) -> Self {
        let mut iter = iter;
        let first = match iter.next() {
            Some(first) => first,
            None => return Dual::zero(), // Empty sum is zero
        };
        
        let dim = first.gradient.len();
        iter.fold(first, |acc, x| {
            assert_eq!(x.gradient.len(), dim, "Gradient dimensions must match");
            acc + x
        })
    }
}

// Implement Sum<&Dual> for Dual (sum of references)
impl<'a> Sum<&'a Dual> for Dual {
    fn sum<I: Iterator<Item = &'a Dual>>(iter: I) -> Self {
        let mut iter = iter;
        let first = match iter.next() {
            Some(first) => first,
            None => return Dual::zero(), // Empty sum is zero
        };
        
        let dim = first.gradient.len();
        let mut sum = first.clone();
        
        for x in iter {
            assert_eq!(x.gradient.len(), dim, "Gradient dimensions must match");
            sum = sum + x.clone();
        }
        
        sum
    }
}

// Subtraction

impl Sub for Dual {
    type Output = Self;
    fn sub(self, rhs: Self) -> Self {
        Dual {
            value: self.value - rhs.value,
            gradient: self.gradient - rhs.gradient,
        }
    }
}

// Dual - Scalar
impl<S: Into<Complex64>> Sub<S> for Dual {
    type Output = Self;
    
    fn sub(self, scalar: S) -> Self {
        let c: Complex64 = scalar.into();
        Dual {
            value: self.value - c,
            gradient: self.gradient,
        }
    }
}

// Multiplication

// Dual * Dual of the same type
impl Mul for Dual {
    type Output = Self;   
    fn mul(self, rhs: Self) -> Self {

        Dual {
            value: self.value * rhs.value,
            gradient: self.gradient * rhs.value + rhs.gradient * self.value,
        }
    }
}

// Implement Mul for references
impl<'b> Mul<&'b Dual> for Dual {
    type Output = Dual;
    
    fn mul(self, rhs: &'b Dual) -> Dual {
        assert_eq!(self.gradient.len(), rhs.gradient.len());
        let gradient = &self.gradient.mapv(|g| g * rhs.value) 
                     + &rhs.gradient.mapv(|g| g * self.value);
        Dual {
            value: self.value * rhs.value,
            gradient,
        }
    }
}

// Implement Mul for references
impl<'a, 'b> Mul<&'b Dual> for &'a Dual {
    type Output = Dual;
    
    fn mul(self, rhs: &'b Dual) -> Dual {
        assert_eq!(self.gradient.len(), rhs.gradient.len());
        let gradient = &self.gradient.mapv(|g| g * rhs.value) 
                     + &rhs.gradient.mapv(|g| g * self.value);
        Dual {
            value: self.value * rhs.value,
            gradient,
        }
    }
}

// Dual * Scalar
impl<S: Into<Complex64>> Mul<S> for Dual {
    type Output = Self;
    
    fn mul(self, scalar: S) -> Self {
        let c: Complex64 = scalar.into();
        Dual {
            value: self.value * c,
            gradient: self.gradient * c,
        }
    }
}

// Division

// Dual / Dual
impl Div for Dual {
    type Output = Self;
    
    fn div(self, rhs: Self) -> Self {
        // Check for division by zero (optional, could panic)
        // if rhs.value == Complex64::zero() {
        //     panic!("Division by zero in dual number");
        // }
        
        Dual {
            value: self.value / rhs.value,
            gradient: (self.gradient * rhs.value - rhs.gradient * self.value) / (rhs.value * rhs.value),
        }
    }
}

// Dual / Scalar
impl<S: Into<Complex64>> Div<S> for Dual {
    type Output = Self;
    
    fn div(self, scalar: S) -> Self {
        let c: Complex64 = scalar.into();
        Dual {
            value: self.value / c,
            gradient: self.gradient / c,
        }
    }
}

// Generic Scalar / Dual (more complex - requires division by dual)
impl Div<Dual> for Complex64 {
    type Output = Dual;
    
    fn div(self, dual: Dual) -> Dual {
        let c: Complex64 = self.into();
        // (c) / (a + bε) = c/a - (cb/a²)ε
        let inv_a = Complex64::one() / dual.value;
        Dual {
            value: c * inv_a,
            gradient: dual.gradient.mapv(|g| -c * g * inv_a * inv_a),
        }
    }
}

// Implement Zero for Dual<T> when T is Zero
impl Zero for Dual {
    fn zero() -> Self {
        Dual {
            value: Complex64::zero(),
            gradient: Array1::zeros(NUMBER_OF_SHAPE_PARAMETERS.load(sync::atomic::Ordering::SeqCst)),
        }
    }
    
    fn is_zero(&self) -> bool {
        let mut grad_is_zero = true;
        for i in &self.gradient {
            if i.is_zero() == false {
                grad_is_zero = false;
                break;
            }
        }
        
        self.value.is_zero() && grad_is_zero
    }
}

// Implement One for Dual<T> when T is One and Zero
impl One for Dual {
    fn one() -> Self {
        Dual::constant(Complex64::one())
    }
}

impl Rem for Dual {
    type Output = Self;
    
    fn rem(self, rhs: Self) -> Self {
        assert_eq!(self.gradient.len(), rhs.gradient.len(), 
                   "Gradient dimensions must match");
        
        // For complex numbers, modulo is typically defined as:
        // a % b = a - b * floor(a / b)
        // But floor is not well-defined for complex numbers.
        // Common approach: use real modulo for the real part only,
        // or use magnitude-based modulo.
        
        // Approach 1: Real-only modulo (most common for complex AD)
        let quotient_re = (self.value.re / rhs.value.re).floor();
        let remainder_re = self.value.re - quotient_re * rhs.value.re;
        
        // The derivative of modulo operation is 1 for the real part,
        // and the imaginary part passes through unchanged
        // (since we only modulo the real component)
        
        Self {
            value: Complex64::new(remainder_re, self.value.im),
            gradient: self.gradient.clone(), // Simplified gradient
        }
    }
}

// Main Num trait implementation
impl Num for Dual {
    type FromStrRadixErr = <Complex64 as Num>::FromStrRadixErr;
    
    fn from_str_radix(str: &str, radix: u32) -> Result<Self, Self::FromStrRadixErr> {
        Complex64::from_str_radix(str, radix).map(|val| Dual {
            value: val,
            gradient: Array1::zeros(0),
        })
    }
}

impl ScalarOperand for Dual {}

