use std::sync::OnceLock;

// pub mod adjoint_method;
pub mod adjoint_methods_matrix_version;
pub mod adjoint_methods_dual_version;

// pub mod gradient_descent_matrix_version;
pub mod gradient_decent_dual_version;
pub mod gradient_descent_all;

pub mod cost_functions;
// pub mod line_search_for_conductivity;
mod line_search_for_simple_components;
// mod line_search_for_impedance;
// mod line_search_for_impedance_and_conductivity;
pub mod utils;
pub mod qr_algorithm;
pub mod qr_algorithm_complex;
pub mod line_search_dual;
pub mod line_search_dual_shape;
mod armijo_backtracking;
mod armijo_backtracking_shape;
mod armijo_backtracking_all;
pub mod update_meshes;

pub mod linear_programming;

pub mod topological_derivative;

mod utils_for_simple_components;

use structures::{A2, C1, C2};

pub type CostType = fn(&C2, &C2, usize) -> f64;
pub type CostGradType = fn(&C2, &C2, usize) -> C2;

// Define a static OnceLocks that the cost functions may need
static INJECTION_PATTERNS_PSEUDO_INVERSE: OnceLock<C2> = OnceLock::new();
static CTOV_TRUE_EIGENVECTORS:OnceLock<C2> = OnceLock::new();
static CTOV_TRUE_EIGENVALUES: OnceLock<C1> = OnceLock::new();
static ELECTRODE_LOCATIONS: OnceLock<A2> = OnceLock::new();