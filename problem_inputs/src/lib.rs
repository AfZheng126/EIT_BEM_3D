use ndarray::prelude::*;

// public 
pub mod constants;
pub mod problem_inputs;
pub mod electrode_boundary_specifications;
pub mod distance_functions;
pub mod geometric_properties;

type A1 = Array1<f64>;
type A2 = Array2<f64>;