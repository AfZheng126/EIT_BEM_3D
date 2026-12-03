// file to list all constants that is being used in the code

// if the l2 distance between two points is less than this, they are the same point
pub const TOL_FOR_SIMILAR_NODES: f64 = 1e-8;

// -------------- Distmesh parameters ----------------------------------

// if the total movement after moving the nodes is less than this, the iteration in distmesh has converged
pub const DISTANCE_TOL: f64 = 1e-8;

// scaling factor on how far to move the non-electrode-boundary nodes away from the electrode boundary
// distance away from boundary is desired length / scaling factor;
pub const SCALING_FACTOR: f64 = 2.0;

// tolerance for large movements
pub const TTOL: f64 = 0.1;

// tolerance for when a triangle area is too small to refine
pub const AREA_THRESHOLD: f64 = 1e-10;

pub const F_SCALE:f64 = 1.2;

pub const DELTA_T: f64 = 0.2;

pub const INITIAL_BOX_SIZE: f64 = 10.0;

pub const MAX_ITERATION: usize = 1000;

pub const INNER_INTERFACE_MESH_SIZE: f64 = 0.12;

// ----------------------------------------

// number of Gauss Legendre Nodes
pub const NUMBER_OF_GAUSS_LEGENDRE_NODES: usize = 7;

// how close a triangle needs to be to a node to be labeled as close
pub const CLOSENESS_TOLERANCE: f64 = 0.0005;


// ------------- FMM Parameters ----------------------
pub const MIN_ELEMENTS_PER_BOX: usize = 0;

pub const MIN_CENTROID_DISTANCE: f64 = 1e-2;

pub const NUMBER_OF_TREE_REFINEMENTS: usize = 8;

pub const TERMS_IN_MULTIPOLE_EXPANSION: usize = 10;

// ------------- GMRES Parameters ----------------------
pub const GMRES_TOL: f64 = 1e-10;

pub const RESTART: usize = 50;

pub const MAX_NUMBER_OF_RESTARTS: usize = 100;

pub const MAX_GMRES_ITERATIONS: usize = 150;

// ------------- QR algorithm parameters ---------------
pub const QR_TOL: f64 = 1e-14;

pub const ZERO_TOL: f64 = 1e-6;

// ------------ Other constants ------------------------
pub const PENALTY_CONSTANT: f64 = 10.0;

// ------------ Shape Parameter Controls --------------
pub const NUMBER_OF_SPHERICAL_HARMONICS: usize = 0;

pub const ADJOINT_DELTA: f64 = 0.001;

pub const FINITE_DIFFERENCE_CONVERGENCE_CRITERIA: f64 = 1e-4;

pub const FINITE_DIFFERENCE_MAX_ITERATION: usize = 4;

// ------------ Minimization constants -----------
pub const CONVERGENCE_THRESHOLD: f64 = 1e-8;

pub const MAX_STEPSIZE: f64 = 1.0;

pub const MOMENTUM_COEFFICIENT: f64 = 0.0;

pub const LEARNING_RATE: f64 = 1.0;

pub const MAX_LINESEARCH_ITERATION: usize = 5;

pub const REGENERATE_MESH: bool = false;

pub const NUMBER_OF_GRADIENTS_TO_COMPUTE_IN_SVD: usize = 9;

pub const USE_BFGS: bool = true;

// ------------ DEBUGING -------------
pub const PRINT_ERRORS: bool = false;