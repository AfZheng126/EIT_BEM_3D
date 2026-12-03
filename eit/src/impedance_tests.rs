use std::println;

use cem_model::{cem_model_in_steps};
use cem_model::create_collocation_matrix::{create_identity_coefficients};
use cem_model::preconditioners::{create_block_preconditioner};
use cem_model::write_outputs::{temp_check_array, write_result_into_file, check_nodes_and_triangles};
use data_logger::{DataLogger};
use inverse_eit::gradient_decent_dual_version;
use mesh_generator::spherical_harmonics_dual_method::create_interface_from_spherical_harmonic_dual;
use mesh_generator::{create_inner_mesh, create_interface_from_spherical_harmonic, create_mesh};
use mesh_refiner::refine_mesh::refine_interfaces;
use ndarray::{s};
use num_complex::Complex64;
use problem_inputs::constants::INNER_INTERFACE_MESH_SIZE;
use problem_inputs::problem_inputs::ProblemInputs;


use rayon::iter::{IntoParallelRefIterator, ParallelIterator};
use structures::{A1, C1, C2};

use crate::utils::create_real_parameters;

#[allow(dead_code)]
pub(crate) fn simmulate_impedance_test() {

    let folder_name = "useful_data/simmulation_data_2/".to_string();
    let inner_mesh_size = 0.03;

    // Interfaces: outer boundary
    //  the tori
    //  the spheres
    //  the femur bone
    let height = 0.9;   // height of outer boundary
    let radius = 0.75;  // radius of the outer boundary
    let interface_type = vec![5, 
        2, 4, 2, 
        1, 1, 
        1];
    let interface_params = vec![A1::from_vec(vec![radius, height]), 
        A1::from_vec(vec![0.3, 0.1]), A1::from_vec(vec![0.3, 0.1]), A1::from_vec(vec![0.25, 0.1]), 
        A1::from_vec(vec![0.35]), A1::from_vec(vec![0.3]), 
        A1::from_vec(vec![1.0])];

    let electrical_conductivities = vec![Complex64::new(1.0, 0.0), 
        Complex64::new(3.0, -0.2), Complex64::new(0.5, 0.1), Complex64::new(1.0, 0.0), 
        Complex64::new(2.5, 0.2), Complex64::new(0.1, -0.1), 
        Complex64::new(0.05, 0.05)];
    let centers = vec![A1::zeros(3), 
        A1::from_vec(vec![-0.25, -0.1, -0.3]), A1::from_vec(vec![0.1, -0.15, -0.3]), A1::from_vec(vec![0.3, 0.0, 0.3]),
        A1::from_vec(vec![-0.2, 0.2, 0.3]), A1::from_vec(vec![-0.2, 0.2, 0.3]),
        A1::from_vec(vec![0.0, 0.0, 0.0])];

    let number_of_interfaces = 1;       // first only create mesh for outer boundary
    let electrodes_per_layer = vec![8, 8];       // each electrode can only have 1 boundary (the more complicated ones have not been implemented)

    let translations = A1::linspace(-height, height, electrodes_per_layer.len() + 2);
    let mut translation_of_layers = translations.to_vec();
    // pop the first and last one off as those are on the edge of the cylinder
    translation_of_layers.pop();
    translation_of_layers.remove(0);

    println!("layers = {:?}", translation_of_layers);

    let mut number_of_electrodes = 0;
    for i in &electrodes_per_layer {
        number_of_electrodes += *i;
    }

    println!("number of electrodes = {:?}", number_of_electrodes);

    let contact_impedances = vec![Complex64::new(1.5, 0.2); number_of_electrodes];
    let number_of_electrode_nodes = 14;
    let spherical_harmonic_coefficients = vec![A1::from_vec(vec![1.0]), A1::from_vec(vec![0.25])];

    // let electrode_parameters = A1::from_vec(vec![0.2, 0.55]);        // 0.3 for pillbox, 0.9 for other shapes
    let electrode_parameters = A1::from_vec(vec![0.175, radius]);

    let mut a = 0.1;
    let mesh_sizes = vec![a, 0.05, 0.05];
    let mut problem_inputs = ProblemInputs::new(number_of_interfaces, electrical_conductivities.clone(), interface_type.clone(), interface_params.clone(), centers.clone(), spherical_harmonic_coefficients.clone(),
        mesh_sizes, translation_of_layers, electrodes_per_layer, number_of_electrode_nodes, contact_impedances.clone());

    problem_inputs.display_parameters(true, true, true);

    let (mut list_of_nodes, mut list_of_triangles, mut interface, mut array_of_nodes, mut array_of_triangles, mut electrode_boundary_nodes, mut electrode_boundary_triangles) = 
        create_mesh(&problem_inputs, &electrode_parameters, 0);
    
    let (mut _nodes_on_each_interface, mut _triangles_per_interface, mut _electrical_conductivites) = interface.print_mesh_data(0);

    for i in 0..0 {
        println!("\nrefinement: {:?}-------------------------------", i);
        // println!("nodes per interface: {:?}, triangles per interface: {:?}, array of nodes: {:?}", nodes_per_interface, triangles_per_interface, array_of_nodes.shape()[0]);

        (a, interface, array_of_nodes, array_of_triangles, list_of_nodes, list_of_triangles, _nodes_on_each_interface, _triangles_per_interface, electrode_boundary_nodes, electrode_boundary_triangles) =
            refine_interfaces(true, false, a, array_of_nodes, array_of_triangles, list_of_triangles, 
                &problem_inputs, &electrode_parameters, 
                _nodes_on_each_interface, _triangles_per_interface, electrode_boundary_nodes, electrode_boundary_triangles, interface);
    }
    // inner interfaces
    let mut new_interface_id = 1;

    // // add torus interfaces
    for i in 3..=3 {
        let inner_electrical_conductivity = electrical_conductivities[i];
        let inner_interface_type = interface_type[i];
        let inner_interface_params = interface_params[i].clone();
        let inner_center = centers[i].clone();

        let (child_list_of_nodes, child_list_of_triangles, child_array_of_nodes, child_array_of_triangles, child_interface) = 
            create_inner_mesh(inner_electrical_conductivity, inner_interface_type, &inner_interface_params, &inner_center, inner_mesh_size, new_interface_id);
        (list_of_nodes, list_of_triangles, interface, array_of_nodes, array_of_triangles) = mesh_generator::add_interface_to_parent(interface.clone(), child_interface, 0,
                list_of_nodes, list_of_triangles, child_list_of_nodes, child_list_of_triangles, &array_of_nodes, &array_of_triangles, child_array_of_nodes, child_array_of_triangles);
        new_interface_id += 1;
        problem_inputs.change_number_of_interfaces(problem_inputs.get_number_of_interfaces() + 1);
    }
    
    // add sphere interfaces
    // for i in 4..=5 {
    //     let inner_electrical_conductivity = electrical_conductivities[i];
    //     let inner_interface_type = interface_type[i];
    //     let inner_interface_params = interface_params[i].clone();
    //     let inner_center = centers[i].clone();
    //     let parent_id;
    //     if i == 4 {
    //         parent_id = 0;
    //     } else {
    //         parent_id = new_interface_id - 1;
    //     }
        
    //     let (child_list_of_nodes, child_list_of_triangles, child_array_of_nodes, child_array_of_triangles, child_interface) = 
    //         create_inner_mesh(inner_electrical_conductivity, inner_interface_type, &inner_interface_params, &inner_center, inner_mesh_size, new_interface_id);
    //     (list_of_nodes, list_of_triangles, interface, array_of_nodes, array_of_triangles) = mesh_generator::add_interface_to_parent(interface.clone(), child_interface, parent_id,
    //             list_of_nodes, list_of_triangles, child_list_of_nodes, child_list_of_triangles, &array_of_nodes, &array_of_triangles, child_array_of_nodes, child_array_of_triangles);
    //     new_interface_id += 1;
    //     problem_inputs.change_number_of_interfaces(problem_inputs.get_number_of_interfaces() + 1);
    // }

    // add femur interface
    let mesh_folder = "impedance_meshes/femur/".to_string();
    let (child_list_of_nodes, child_list_of_triangles, child_array_of_nodes, child_array_of_triangles, child_interface) = 
        mesh_generator::read_data::create_an_interface_from_file_and_approximate_second_fundamental_form(&mesh_folder, electrical_conductivities[6], new_interface_id);
    (list_of_nodes, list_of_triangles, interface, array_of_nodes, array_of_triangles) = mesh_generator::add_interface_to_parent(interface.clone(), child_interface, 0,
        list_of_nodes, list_of_triangles, child_list_of_nodes, child_list_of_triangles, &array_of_nodes, &array_of_triangles, child_array_of_nodes, child_array_of_triangles);
    problem_inputs.change_number_of_interfaces(problem_inputs.get_number_of_interfaces() + 1);

    interface.print_mesh_data(0);
    check_nodes_and_triangles(&list_of_nodes, &list_of_triangles, folder_name.clone());

    // save mesh data
    write_result_into_file(&array_of_nodes, &(&(folder_name.clone() + "nodes.txt")));
    temp_check_array(&array_of_triangles, &(&(folder_name.clone() + "triangles.txt")));
    // std::process::exit(0x0100);

    // solve forward problem
    let identity_coefficient = create_identity_coefficients(&interface, &list_of_nodes, None);

    // get block preconditioner
    let (diagonal, flux_block, voltage_block, q, r) = create_block_preconditioner(&interface, &identity_coefficient, &list_of_nodes, &list_of_triangles, &problem_inputs);
    let n = flux_block.shape()[1];  // number of nodes
    let required_blocks = vec![flux_block.clone(), voltage_block.clone(), q.clone(), r.clone()];
    
    // matrix
    let final_matrix = cem_model_in_steps(&interface, &list_of_nodes, &list_of_triangles, &problem_inputs);
    // cem_model::write_outputs::write_result_into_file_3(&final_matrix, &(folder_name.to_string() + "matrix.txt"));

    // perform all tests
    let current = Complex64::new(1.0, 0.0);
    println!("performing solves");

    // Pre-compute all (i, j) pairs and their column indices, so the parallel
    let pairs: Vec<(usize, usize, usize)> = {
        let mut v = Vec::with_capacity(number_of_electrodes * (number_of_electrodes - 1) / 2);
        let mut col = 0;
        for i in 0..number_of_electrodes {
            for j in (i + 1)..number_of_electrodes {
                v.push((i, j, col));
                col += 1;
            }
        }
        v
    };

    let n_cols = pairs.len();
    let mut final_data = C2::zeros((number_of_electrodes, n_cols));

    // Parallel: each iteration produces one column's worth of voltages.
    let results: Vec<(usize, C1)> = pairs
        .par_iter()
        .map(|&(i, j, col)| {
            let mut b = C1::zeros(list_of_nodes.len() + number_of_electrodes);
            b[n + i] = current;
            b[n + j] = -current;

            // let time = Instant::now();
            let final_answer = linear_system_solver::gmres_with_preconditioner::gmres_with_preconditioner(
                &final_matrix, b, &diagonal, &required_blocks, None);
            // println!("({:?}, {:?}): {:?}", i, j, time.elapsed());
            (col, final_answer.slice(s![n..]).to_owned())
        })
        .collect();

    // Write results serially (cheap: just memcpy per column).
    for (col, voltages) in results {
        final_data.column_mut(col).assign(&voltages);
    }
    cem_model::write_outputs::write_result_into_file_3(&final_data, &(folder_name.to_string() + "all_voltages.txt"));
}

#[allow(dead_code)]
pub(crate) fn simmulate_impedance_shape_test() {
let folder_name = "useful_data/simmulation_data_2/".to_string();
    
    // Interfaces: outer boundary
    //  the spheres
    let height = 0.9;   // height of outer boundary
    let radius = 0.75;  // radius of the outer boundary
    let interface_type = vec![5, 
        1];
    let interface_params = vec![A1::from_vec(vec![radius, height]), 
        A1::from_vec(vec![0.2])];

    let electrical_conductivities = vec![Complex64::new(1.0, 0.0), 
        Complex64::new(1.1, 0.5)];
    let centers = vec![A1::zeros(3), 
        A1::from_vec(vec![0.35, -0.35, 0.3])];

    let number_of_interfaces = 1;       // first only create mesh for outer boundary
    let electrodes_per_layer = vec![8, 8];       // each electrode can only have 1 boundary (the more complicated ones have not been implemented)

    let translations = A1::linspace(-height, height, electrodes_per_layer.len() + 2);
    let mut translation_of_layers = translations.to_vec();
    // pop the first and last one off as those are on the edge of the cylinder
    translation_of_layers.pop();
    translation_of_layers.remove(0);

    println!("layers = {:?}", translation_of_layers);

    let mut number_of_electrodes = 0;
    for i in &electrodes_per_layer {
        number_of_electrodes += *i;
    }

    println!("number of electrodes = {:?}", number_of_electrodes);

    let contact_impedances = vec![Complex64::new(1.5, 0.2); number_of_electrodes];
    // let contact_impedances = vec![Complex64::new(1.5, 0.0); number_of_electrodes];
    let number_of_electrode_nodes = 14;
    let spherical_harmonic_coefficients = vec![A1::from_vec(vec![0.75]), A1::from_vec(vec![0.2])];

    // let electrode_parameters = A1::from_vec(vec![0.2, 0.55]);        // 0.3 for pillbox, 0.9 for other shapes
    let electrode_parameters = A1::from_vec(vec![0.175, radius]);

    let mut a = 0.08;
    let mesh_sizes = vec![a, 0.05, 0.05];
    let mut problem_inputs = ProblemInputs::new(number_of_interfaces, electrical_conductivities.clone(), interface_type.clone(), interface_params.clone(), centers.clone(), spherical_harmonic_coefficients.clone(),
        mesh_sizes, translation_of_layers, electrodes_per_layer, number_of_electrode_nodes, contact_impedances.clone());

    problem_inputs.display_parameters(true, true, true);

    let (mut list_of_nodes, mut list_of_triangles, mut interface, mut array_of_nodes, mut array_of_triangles, mut electrode_boundary_nodes, mut electrode_boundary_triangles) = 
        create_mesh(&problem_inputs, &electrode_parameters, 0);
    
    let (mut _nodes_on_each_interface, mut _triangles_per_interface, mut _electrical_conductivites) = interface.print_mesh_data(0);

    for i in 0..3 {
        println!("\nrefinement: {:?}-------------------------------", i);
        // println!("nodes per interface: {:?}, triangles per interface: {:?}, array of nodes: {:?}", nodes_per_interface, triangles_per_interface, array_of_nodes.shape()[0]);

        (a, interface, array_of_nodes, array_of_triangles, list_of_nodes, list_of_triangles, _nodes_on_each_interface, _triangles_per_interface, electrode_boundary_nodes, electrode_boundary_triangles) =
            refine_interfaces(true, false, a, array_of_nodes, array_of_triangles, list_of_triangles, 
                &problem_inputs, &electrode_parameters, 
                _nodes_on_each_interface, _triangles_per_interface, electrode_boundary_nodes, electrode_boundary_triangles, interface);
    }
    // inner interfaces
    for i in 1..=1 {
        let inner_electrical_conductivities = electrical_conductivities[i];
        let inner_spherical_harmonic_coefficients = spherical_harmonic_coefficients[i].clone();
        let inner_center = centers[i].clone();

        // println!("i = {:?}, conductivity = {:?}, shape = {:?}, center = {:?}", i, inner_electrical_conductivities, inner_spherical_harmonic_coefficients, inner_center);

        // let mut a = 0.09;
        let (child_list_of_nodes, child_list_of_triangles, child_array_of_nodes, child_array_of_triangles, child_interface) = 
            create_interface_from_spherical_harmonic(&inner_center, &inner_spherical_harmonic_coefficients, inner_electrical_conductivities, i, INNER_INTERFACE_MESH_SIZE);
        
        child_interface.print_mesh_data(0);
        // std::process::exit(0x0100);

        (list_of_nodes, list_of_triangles, interface, array_of_nodes, array_of_triangles) = mesh_generator::add_interface_to_parent(interface.clone(), child_interface, 0,
                list_of_nodes, list_of_triangles, child_list_of_nodes, child_list_of_triangles, &array_of_nodes, &array_of_triangles, child_array_of_nodes, child_array_of_triangles);

        problem_inputs.change_number_of_interfaces(i+1);
    }

    interface.print_mesh_data(0);
    check_nodes_and_triangles(&list_of_nodes, &list_of_triangles, folder_name.clone());

    // save mesh data
    write_result_into_file(&array_of_nodes, &(&(folder_name.clone() + "nodes.txt")));
    temp_check_array(&array_of_triangles, &(&(folder_name.clone() + "triangles.txt")));
    // std::process::exit(0x0100);

    // solve forward problem
    let identity_coefficient = create_identity_coefficients(&interface, &list_of_nodes, None);

    // get block preconditioner
    let (diagonal, flux_block, voltage_block, q, r) = create_block_preconditioner(&interface, &identity_coefficient, &list_of_nodes, &list_of_triangles, &problem_inputs);
    let n = flux_block.shape()[1];  // number of nodes
    let required_blocks = vec![flux_block.clone(), voltage_block.clone(), q.clone(), r.clone()];
    
    // matrix
    let final_matrix = cem_model_in_steps(&interface, &list_of_nodes, &list_of_triangles, &problem_inputs);
    // cem_model::write_outputs::write_result_into_file_3(&final_matrix, &(folder_name.to_string() + "matrix.txt"));

    // perform all tests
    let current = Complex64::new(1.0, 0.0);
    println!("performing solves");

    // Pre-compute all (i, j) pairs and their column indices, so the parallel
    let pairs: Vec<(usize, usize, usize)> = {
        let mut v = Vec::with_capacity(number_of_electrodes * (number_of_electrodes - 1) / 2);
        let mut col = 0;
        for i in 0..number_of_electrodes {
            for j in (i + 1)..number_of_electrodes {
                v.push((i, j, col));
                col += 1;
            }
        }
        v
    };

    let n_cols = pairs.len();
    let mut final_data = C2::zeros((number_of_electrodes, n_cols));

    // Parallel: each iteration produces one column's worth of voltages.
    let results: Vec<(usize, C1)> = pairs
        .par_iter()
        .map(|&(i, j, col)| {
            let mut b = C1::zeros(list_of_nodes.len() + number_of_electrodes);
            b[n + i] = current;
            b[n + j] = -current;

            // let time = Instant::now();
            let final_answer = linear_system_solver::gmres_with_preconditioner::gmres_with_preconditioner(
                &final_matrix, b, &diagonal, &required_blocks, None);
            // println!("({:?}, {:?}): {:?}", i, j, time.elapsed());
            (col, final_answer.slice(s![n..]).to_owned())
        })
        .collect();

    // Write results serially (cheap: just memcpy per column).
    for (col, voltages) in results {
        final_data.column_mut(col).assign(&voltages);
    }
    cem_model::write_outputs::write_result_into_file_3(&final_data, &(folder_name.to_string() + "all_voltages.txt"));
}

#[allow(dead_code)]
pub(crate) fn impedance_test_tori() {
    let folder_name = "useful_data/simmulation_data_2/".to_string();
    let inner_mesh_size = 0.03;

    // Interfaces: outer boundary
    //  the tori
    //  the spheres
    //  the femur bone
    let height = 0.9;   // height of outer boundary
    let radius = 0.75;  // radius of the outer boundary
    let interface_type = vec![5, 
        2, 4];
    let interface_params = vec![A1::from_vec(vec![radius, height]), 
        A1::from_vec(vec![0.3, 0.1]), A1::from_vec(vec![0.3, 0.1])];

    // true values
    // let electrical_conductivities = vec![Complex64::new(1.0, 0.0), 
    //     Complex64::new(3.0, -0.2), Complex64::new(0.5, 0.1)];
    let electrical_conductivities = vec![Complex64::new(1.0, 0.0), 
        Complex64::new(1.2, 0.0), Complex64::new(0.8, 0.0)];
    // let electrical_conductivities = vec![Complex64::new(0.8, 0.0)];
    let centers = vec![A1::zeros(3), 
        A1::from_vec(vec![-0.25, -0.1, -0.3]), A1::from_vec(vec![0.1, -0.15, -0.3])];

    let number_of_interfaces = 1;       // first only create mesh for outer boundary
    let electrodes_per_layer = vec![8, 8];       // each electrode can only have 1 boundary (the more complicated ones have not been implemented)

    let translations = A1::linspace(-height, height, electrodes_per_layer.len() + 2);
    let mut translation_of_layers = translations.to_vec();
    // pop the first and last one off as those are on the edge of the cylinder
    translation_of_layers.pop();
    translation_of_layers.remove(0);

    println!("layers = {:?}", translation_of_layers);

    let mut number_of_electrodes = 0;
    for i in &electrodes_per_layer {
        number_of_electrodes += *i;
    }
    println!("number of electrodes = {:?}", number_of_electrodes);
    
    let contact_impedances = vec![Complex64::new(1.5, 0.2); number_of_electrodes];
    // let contact_impedances = vec![Complex64::new(1.0, 0.0); number_of_electrodes];
    let number_of_electrode_nodes = 14;
    let spherical_harmonic_coefficients = vec![A1::from_vec(vec![1.0]), A1::from_vec(vec![0.25])];

    // let electrode_parameters = A1::from_vec(vec![0.2, 0.55]);        // 0.3 for pillbox, 0.9 for other shapes
    let electrode_parameters = A1::from_vec(vec![0.175, radius]);
    
    let mut a = 0.1;
    let mesh_sizes = vec![a, 0.05, 0.05];
    let mut problem_inputs = ProblemInputs::new(number_of_interfaces, electrical_conductivities.clone(), interface_type.clone(), interface_params.clone(), centers.clone(), spherical_harmonic_coefficients.clone(),
        mesh_sizes, translation_of_layers, electrodes_per_layer, number_of_electrode_nodes, contact_impedances.clone());
    problem_inputs.display_parameters(true, true, true);

    // read data
    let current = Complex64::new(1.0, 0.0);
    let data_directory = folder_name.clone() + "all_voltages.txt";
    println!("reading from {:?}", data_directory);
    let (current_injections, true_voltages) = data_logger::reader::read_true_voltages(data_directory, number_of_electrodes, current);

    // create mesh
    let (mut list_of_nodes, mut list_of_triangles, mut interface, mut array_of_nodes, mut array_of_triangles, mut electrode_boundary_nodes, mut electrode_boundary_triangles) = 
        create_mesh(&problem_inputs, &electrode_parameters, 0);
    
    let (mut _nodes_on_each_interface, mut _triangles_per_interface, mut _electrical_conductivites) = interface.print_mesh_data(0);

    for i in 0..3 {
        println!("\nrefinement: {:?}-------------------------------", i);
        // println!("nodes per interface: {:?}, triangles per interface: {:?}, array of nodes: {:?}", nodes_per_interface, triangles_per_interface, array_of_nodes.shape()[0]);

        (a, interface, array_of_nodes, array_of_triangles, list_of_nodes, list_of_triangles, _nodes_on_each_interface, _triangles_per_interface, electrode_boundary_nodes, electrode_boundary_triangles) =
            refine_interfaces(true, false, a, array_of_nodes, array_of_triangles, list_of_triangles, 
                &problem_inputs, &electrode_parameters, 
                _nodes_on_each_interface, _triangles_per_interface, electrode_boundary_nodes, electrode_boundary_triangles, interface);
    }
    // inner interfaces
    let mut new_interface_id = 1;

    // add torus interfaces
    for i in 1..=2 {
        let inner_electrical_conductivity = electrical_conductivities[i];
        let inner_interface_type = interface_type[i];
        let inner_interface_params = interface_params[i].clone();
        let inner_center = centers[i].clone();

        // let time = std::time::Instant::now();
        let (child_list_of_nodes, child_list_of_triangles, child_array_of_nodes, child_array_of_triangles, child_interface) = 
            create_inner_mesh(inner_electrical_conductivity, inner_interface_type, &inner_interface_params, &inner_center, inner_mesh_size, new_interface_id);
        // println!("time to create inner mesh = {:?}", time.elapsed());
        (list_of_nodes, list_of_triangles, interface, array_of_nodes, array_of_triangles) = mesh_generator::add_interface_to_parent(interface.clone(), child_interface, 0,
                list_of_nodes, list_of_triangles, child_list_of_nodes, child_list_of_triangles, &array_of_nodes, &array_of_triangles, child_array_of_nodes, child_array_of_triangles);
        new_interface_id += 1;
        problem_inputs.change_number_of_interfaces(problem_inputs.get_number_of_interfaces() + 1);
    }
    interface.print_mesh_data(0);

    // create output file
    let to_optimize = (false, true, false);
    let logger = DataLogger::new(&problem_inputs, folder_name.clone(), to_optimize.clone());

    let list_of_nodes = structures::nodes_to_node_duals(list_of_nodes);
    let list_of_triangles = structures::triangles_to_triangle_duals(list_of_triangles);
    let array_of_nodes = dual_numbers::real_matrix_to_dual(&array_of_nodes);


    // let final_problem_inputs = scratch_test::component_gradient_descent(interface, &true_voltages, array_of_nodes, array_of_triangles, problem_inputs, list_of_nodes, list_of_triangles, 1, &current_injections, logger);
    let final_problem_inputs = gradient_decent_dual_version::component_gradient_descent(interface, &true_voltages, array_of_nodes, array_of_triangles, problem_inputs, 
        list_of_nodes, list_of_triangles, 1, &current_injections, logger, to_optimize);
    // let final_problem_inputs = inverse_eit::gradient_descent_all::gradient_descent(interface, &true_voltages, array_of_nodes, array_of_triangles, problem_inputs, 
    //     list_of_nodes, list_of_triangles, 1, &current_injections, logger, to_optimize);

    let centers = final_problem_inputs.get_centers();
    let spherical_harmonic_coefficients = final_problem_inputs.get_spherical_harmonic_coefficients();
    let conductivities = final_problem_inputs.get_electrical_conductivities();
    println!("final centers = {:?}\nfinal spherical harmonics = {:?}\nfinal conductivities = {:?}", centers, spherical_harmonic_coefficients, conductivities);

}

#[allow(dead_code)]
pub(crate) fn impedance_test_sphere() {
    let folder_name = "useful_data/simmulation_data_2/".to_string();
    let inner_mesh_size = 0.03;

    // Interfaces: outer boundary
    //  the tori
    //  the spheres
    //  the femur bone
    let height = 0.9;   // height of outer boundary
    let radius = 0.75;  // radius of the outer boundary
    let interface_type = vec![5, 
        1, 1];
    let interface_params = vec![A1::from_vec(vec![radius, height]), 
        A1::from_vec(vec![0.35]), A1::from_vec(vec![0.3])];

    // true values
    // let electrical_conductivities = vec![Complex64::new(1.0, 0.0), 
    //     Complex64::new(2.5, 0.2), Complex64::new(0.1, -0.1))];
    let electrical_conductivities = vec![Complex64::new(1.0, 0.0), 
        Complex64::new(1.2, 0.0), Complex64::new(0.8, 0.0)];
    let centers = vec![A1::zeros(3), 
        A1::from_vec(vec![-0.2, 0.2, 0.3]), A1::from_vec(vec![-0.2, 0.2, 0.3])];

    let number_of_interfaces = 1;       // first only create mesh for outer boundary
    let electrodes_per_layer = vec![8, 8];       // each electrode can only have 1 boundary (the more complicated ones have not been implemented)

    let translations = A1::linspace(-height, height, electrodes_per_layer.len() + 2);
    let mut translation_of_layers = translations.to_vec();
    // pop the first and last one off as those are on the edge of the cylinder
    translation_of_layers.pop();
    translation_of_layers.remove(0);

    println!("layers = {:?}", translation_of_layers);

    let mut number_of_electrodes = 0;
    for i in &electrodes_per_layer {
        number_of_electrodes += *i;
    }
    println!("number of electrodes = {:?}", number_of_electrodes);
    
    let contact_impedances = vec![Complex64::new(1.5, 0.2); number_of_electrodes];
    // let contact_impedances = vec![Complex64::new(1.0, 0.0); number_of_electrodes];
    let number_of_electrode_nodes = 14;
    let spherical_harmonic_coefficients = vec![A1::from_vec(vec![0.75]), A1::from_vec(vec![0.25])];

    // let electrode_parameters = A1::from_vec(vec![0.2, 0.55]);        // 0.3 for pillbox, 0.9 for other shapes
    let electrode_parameters = A1::from_vec(vec![0.175, radius]);
    
    let mut a = 0.1;
    let mesh_sizes = vec![a, 0.05, 0.05];
    let mut problem_inputs = ProblemInputs::new(number_of_interfaces, electrical_conductivities.clone(), interface_type.clone(), interface_params.clone(), centers.clone(), spherical_harmonic_coefficients.clone(),
        mesh_sizes, translation_of_layers, electrodes_per_layer, number_of_electrode_nodes, contact_impedances.clone());
    problem_inputs.display_parameters(true, true, true);

    // read data
    let current = Complex64::new(1.0, 0.0);
    let data_directory = folder_name.clone() + "all_voltages.txt";
    println!("reading from {:?}", data_directory);
    let (current_injections, true_voltages) = data_logger::reader::read_true_voltages(data_directory, number_of_electrodes, current);

    // create mesh
    let (mut list_of_nodes, mut list_of_triangles, mut interface, mut array_of_nodes, mut array_of_triangles, mut electrode_boundary_nodes, mut electrode_boundary_triangles) = 
        create_mesh(&problem_inputs, &electrode_parameters, 0);
    
    let (mut _nodes_on_each_interface, mut _triangles_per_interface, mut _electrical_conductivites) = interface.print_mesh_data(0);

    for i in 0..3 {
        println!("\nrefinement: {:?}-------------------------------", i);
        // println!("nodes per interface: {:?}, triangles per interface: {:?}, array of nodes: {:?}", nodes_per_interface, triangles_per_interface, array_of_nodes.shape()[0]);

        (a, interface, array_of_nodes, array_of_triangles, list_of_nodes, list_of_triangles, _nodes_on_each_interface, _triangles_per_interface, electrode_boundary_nodes, electrode_boundary_triangles) =
            refine_interfaces(true, false, a, array_of_nodes, array_of_triangles, list_of_triangles, 
                &problem_inputs, &electrode_parameters, 
                _nodes_on_each_interface, _triangles_per_interface, electrode_boundary_nodes, electrode_boundary_triangles, interface);
    }
    // inner interfaces
    let mut new_interface_id = 1;
    
    // add sphere interfaces
    for i in 1..=2 {
        let inner_electrical_conductivity = electrical_conductivities[i];
        let inner_interface_type = interface_type[i];
        let inner_interface_params = interface_params[i].clone();
        let inner_center = centers[i].clone();
        let parent_id;
        if i == 4 {
            parent_id = 0;
        } else {
            parent_id = new_interface_id - 1;
        }
        
        let (child_list_of_nodes, child_list_of_triangles, child_array_of_nodes, child_array_of_triangles, child_interface) = 
            create_inner_mesh(inner_electrical_conductivity, inner_interface_type, &inner_interface_params, &inner_center, inner_mesh_size, new_interface_id);
        (list_of_nodes, list_of_triangles, interface, array_of_nodes, array_of_triangles) = mesh_generator::add_interface_to_parent(interface.clone(), child_interface, parent_id,
                list_of_nodes, list_of_triangles, child_list_of_nodes, child_list_of_triangles, &array_of_nodes, &array_of_triangles, child_array_of_nodes, child_array_of_triangles);
        new_interface_id += 1;
        problem_inputs.change_number_of_interfaces(problem_inputs.get_number_of_interfaces() + 1);
    }

    interface.print_mesh_data(0);

    // create output file
    let to_optimize = (false, true, false);
    let logger = DataLogger::new(&problem_inputs, folder_name.clone(), to_optimize.clone());

    let list_of_nodes = structures::nodes_to_node_duals(list_of_nodes);
    let list_of_triangles = structures::triangles_to_triangle_duals(list_of_triangles);
    let array_of_nodes = dual_numbers::real_matrix_to_dual(&array_of_nodes);

    // let final_problem_inputs = scratch_test::component_gradient_descent(interface, &true_voltages, array_of_nodes, array_of_triangles, problem_inputs, list_of_nodes, list_of_triangles, 1, &current_injections, logger);
    let final_problem_inputs = gradient_decent_dual_version::component_gradient_descent(interface, &true_voltages, array_of_nodes, array_of_triangles, problem_inputs, 
        list_of_nodes, list_of_triangles, 1, &current_injections, logger, to_optimize);
    // let final_problem_inputs = inverse_eit::gradient_descent_all::gradient_descent(interface, &true_voltages, array_of_nodes, array_of_triangles, problem_inputs, 
    //     list_of_nodes, list_of_triangles, 1, &current_injections, logger, to_optimize);

    let centers = final_problem_inputs.get_centers();
    let spherical_harmonic_coefficients = final_problem_inputs.get_spherical_harmonic_coefficients();
    let conductivities = final_problem_inputs.get_electrical_conductivities();
    println!("final centers = {:?}\nfinal spherical harmonics = {:?}\nfinal conductivities = {:?}", centers, spherical_harmonic_coefficients, conductivities);

}

#[allow(dead_code)]
pub(crate) fn impedance_test_femur() {
    let folder_name = "useful_data/simmulation_data_2/".to_string();
    let inner_mesh_size = 0.03;

    // Interfaces: outer boundary
    //  the tori
    //  the spheres
    //  the femur bone
    let height = 0.9;   // height of outer boundary
    let radius = 0.75;  // radius of the outer boundary
    let interface_type = vec![5, 
        2, 4, 2, 
        1, 1, 
        1];
    let interface_params = vec![A1::from_vec(vec![radius, height]), 
        A1::from_vec(vec![0.25, 0.1]), 
        A1::from_vec(vec![1.0])];

    // true values
    // let electrical_conductivities = vec![Complex64::new(1.0, 0.0), 
    //     Complex64::new(1.0, 0.0), 
    //     Complex64::new(0.05, 0.05)];
    let electrical_conductivities = vec![Complex64::new(1.0, 0.0), 
        Complex64::new(0.8, 0.0), 
        Complex64::new(0.8, 0.0)];
    let centers = vec![A1::zeros(3), 
        A1::from_vec(vec![0.3, 0.0, 0.3]),
        A1::from_vec(vec![0.0, 0.0, 0.0])];

    let number_of_interfaces = 1;       // first only create mesh for outer boundary
    let electrodes_per_layer = vec![8, 8];       // each electrode can only have 1 boundary (the more complicated ones have not been implemented)

    let translations = A1::linspace(-height, height, electrodes_per_layer.len() + 2);
    let mut translation_of_layers = translations.to_vec();
    // pop the first and last one off as those are on the edge of the cylinder
    translation_of_layers.pop();
    translation_of_layers.remove(0);

    println!("layers = {:?}", translation_of_layers);

    let mut number_of_electrodes = 0;
    for i in &electrodes_per_layer {
        number_of_electrodes += *i;
    }
    println!("number of electrodes = {:?}", number_of_electrodes);
    
    let contact_impedances = vec![Complex64::new(1.5, 0.2); number_of_electrodes];
    // let contact_impedances = vec![Complex64::new(1.0, 0.0); number_of_electrodes];
    let number_of_electrode_nodes = 14;
    let spherical_harmonic_coefficients = vec![A1::from_vec(vec![1.0]), A1::from_vec(vec![0.25])];

    // let electrode_parameters = A1::from_vec(vec![0.2, 0.55]);        // 0.3 for pillbox, 0.9 for other shapes
    let electrode_parameters = A1::from_vec(vec![0.175, radius]);
    
    let mut a = 0.1;
    let mesh_sizes = vec![a, 0.05, 0.05];
    let mut problem_inputs = ProblemInputs::new(number_of_interfaces, electrical_conductivities.clone(), interface_type.clone(), interface_params.clone(), centers.clone(), spherical_harmonic_coefficients.clone(),
        mesh_sizes, translation_of_layers, electrodes_per_layer, number_of_electrode_nodes, contact_impedances.clone());
    problem_inputs.display_parameters(true, true, true);

    // read data
    let current = Complex64::new(1.0, 0.0);
    let data_directory = folder_name.clone() + "all_voltages.txt";
    println!("reading from {:?}", data_directory);
    let (current_injections, true_voltages) = data_logger::reader::read_true_voltages(data_directory, number_of_electrodes, current);

    // create mesh
    let (mut list_of_nodes, mut list_of_triangles, mut interface, mut array_of_nodes, mut array_of_triangles, mut electrode_boundary_nodes, mut electrode_boundary_triangles) = 
        create_mesh(&problem_inputs, &electrode_parameters, 0);
    
    let (mut _nodes_on_each_interface, mut _triangles_per_interface, mut _electrical_conductivites) = interface.print_mesh_data(0);

    for i in 0..3 {
        println!("\nrefinement: {:?}-------------------------------", i);
        // println!("nodes per interface: {:?}, triangles per interface: {:?}, array of nodes: {:?}", nodes_per_interface, triangles_per_interface, array_of_nodes.shape()[0]);

        (a, interface, array_of_nodes, array_of_triangles, list_of_nodes, list_of_triangles, _nodes_on_each_interface, _triangles_per_interface, electrode_boundary_nodes, electrode_boundary_triangles) =
            refine_interfaces(true, false, a, array_of_nodes, array_of_triangles, list_of_triangles, 
                &problem_inputs, &electrode_parameters, 
                _nodes_on_each_interface, _triangles_per_interface, electrode_boundary_nodes, electrode_boundary_triangles, interface);
    }
    // inner interfaces
    let mut new_interface_id = 1;

    // add torus interfaces
    for i in 1..=1 {
        let inner_electrical_conductivity = electrical_conductivities[i];
        let inner_interface_type = interface_type[i];
        let inner_interface_params = interface_params[i].clone();
        let inner_center = centers[i].clone();

        let (child_list_of_nodes, child_list_of_triangles, child_array_of_nodes, child_array_of_triangles, child_interface) = 
            create_inner_mesh(inner_electrical_conductivity, inner_interface_type, &inner_interface_params, &inner_center, inner_mesh_size, new_interface_id);
        (list_of_nodes, list_of_triangles, interface, array_of_nodes, array_of_triangles) = mesh_generator::add_interface_to_parent(interface.clone(), child_interface, 0,
                list_of_nodes, list_of_triangles, child_list_of_nodes, child_list_of_triangles, &array_of_nodes, &array_of_triangles, child_array_of_nodes, child_array_of_triangles);
        new_interface_id += 1;
        problem_inputs.change_number_of_interfaces(problem_inputs.get_number_of_interfaces() + 1);
    }

    // add femur interface
    let mesh_folder = "impedance_meshes/femur/".to_string();
    let (child_list_of_nodes, child_list_of_triangles, child_array_of_nodes, child_array_of_triangles, child_interface) = 
        mesh_generator::read_data::create_an_interface_from_file_and_approximate_second_fundamental_form(&mesh_folder, electrical_conductivities[2], new_interface_id);
    (list_of_nodes, list_of_triangles, interface, array_of_nodes, array_of_triangles) = mesh_generator::add_interface_to_parent(interface.clone(), child_interface, 0,
        list_of_nodes, list_of_triangles, child_list_of_nodes, child_list_of_triangles, &array_of_nodes, &array_of_triangles, child_array_of_nodes, child_array_of_triangles);
    problem_inputs.change_number_of_interfaces(problem_inputs.get_number_of_interfaces() + 1);

    interface.print_mesh_data(0);

    // create output file
    let to_optimize = (false, true, false);
    let logger = DataLogger::new(&problem_inputs, folder_name.clone(), to_optimize.clone());

    let list_of_nodes = structures::nodes_to_node_duals(list_of_nodes);
    let list_of_triangles = structures::triangles_to_triangle_duals(list_of_triangles);
    let array_of_nodes = dual_numbers::real_matrix_to_dual(&array_of_nodes);

    // let final_problem_inputs = scratch_test::component_gradient_descent(interface, &true_voltages, array_of_nodes, array_of_triangles, problem_inputs, list_of_nodes, list_of_triangles, 1, &current_injections, logger);
    let final_problem_inputs = gradient_decent_dual_version::component_gradient_descent(interface, &true_voltages, array_of_nodes, array_of_triangles, problem_inputs, 
        list_of_nodes, list_of_triangles, 1, &current_injections, logger, to_optimize);
    // let final_problem_inputs = inverse_eit::gradient_descent_all::gradient_descent(interface, &true_voltages, array_of_nodes, array_of_triangles, problem_inputs, 
    //     list_of_nodes, list_of_triangles, 1, &current_injections, logger, to_optimize);

    let centers = final_problem_inputs.get_centers();
    let spherical_harmonic_coefficients = final_problem_inputs.get_spherical_harmonic_coefficients();
    let conductivities = final_problem_inputs.get_electrical_conductivities();
    println!("final centers = {:?}\nfinal spherical harmonics = {:?}\nfinal conductivities = {:?}", centers, spherical_harmonic_coefficients, conductivities);

}

#[allow(dead_code)]
pub(crate) fn impedance_test_shape() {
    let folder_name = "useful_data/simmulation_data_2/".to_string();
    
    // Interfaces: outer boundary
    //  the spheres
    let height = 0.9;   // height of outer boundary
    let radius = 0.75;  // radius of the outer boundary
    let interface_type = vec![5, 
        1];
    let interface_params = vec![A1::from_vec(vec![radius, height]), 
        A1::from_vec(vec![0.2])];

    let electrical_conductivities = vec![Complex64::new(1.0, 0.0), 
        Complex64::new(1.1, 0.0)];
    let centers = vec![A1::zeros(3), 
        A1::from_vec(vec![0.0, 0.0, 0.0])];

    let number_of_interfaces = 1;       // first only create mesh for outer boundary
    let electrodes_per_layer = vec![8, 8];       // each electrode can only have 1 boundary (the more complicated ones have not been implemented)

    let translations = A1::linspace(-height, height, electrodes_per_layer.len() + 2);
    let mut translation_of_layers = translations.to_vec();
    // pop the first and last one off as those are on the edge of the cylinder
    translation_of_layers.pop();
    translation_of_layers.remove(0);

    println!("layers = {:?}", translation_of_layers);

    let mut number_of_electrodes = 0;
    for i in &electrodes_per_layer {
        number_of_electrodes += *i;
    }

    println!("number of electrodes = {:?}", number_of_electrodes);

    // let contact_impedances = vec![Complex64::new(1.5, 0.0); number_of_electrodes];
    let contact_impedances = vec![Complex64::new(1.5, 0.0); number_of_electrodes];
    let number_of_electrode_nodes = 14;
    let spherical_harmonic_coefficients = vec![A1::from_vec(vec![0.75]), A1::from_vec(vec![0.2])];

    // let electrode_parameters = A1::from_vec(vec![0.2, 0.55]);        // 0.3 for pillbox, 0.9 for other shapes
    let electrode_parameters = A1::from_vec(vec![0.175, radius]);

    let mut a = 0.08;
    let mesh_sizes = vec![a, 0.05, 0.05];
    let mut problem_inputs = ProblemInputs::new(number_of_interfaces, electrical_conductivities.clone(), interface_type.clone(), interface_params.clone(), centers.clone(), spherical_harmonic_coefficients.clone(),
        mesh_sizes, translation_of_layers, electrodes_per_layer, number_of_electrode_nodes, contact_impedances.clone());

    problem_inputs.display_parameters(true, true, true);

    // read data
    let current = Complex64::new(1.0, 0.0);
    let data_directory = folder_name.clone() + "all_voltages_real.txt";
    println!("reading from {:?}", data_directory);
    let (current_injections, true_voltages) = data_logger::reader::read_true_voltages(data_directory, number_of_electrodes, current);

    let (mut list_of_nodes, mut list_of_triangles, mut interface, mut array_of_nodes, mut array_of_triangles, mut electrode_boundary_nodes, mut electrode_boundary_triangles) = 
        create_mesh(&problem_inputs, &electrode_parameters, 0);
    
    let (mut _nodes_on_each_interface, mut _triangles_per_interface, mut _electrical_conductivites) = interface.print_mesh_data(0);

    for i in 0..3 {
        println!("\nrefinement: {:?}-------------------------------", i);
        // println!("nodes per interface: {:?}, triangles per interface: {:?}, array of nodes: {:?}", nodes_per_interface, triangles_per_interface, array_of_nodes.shape()[0]);

        (a, interface, array_of_nodes, array_of_triangles, list_of_nodes, list_of_triangles, _nodes_on_each_interface, _triangles_per_interface, electrode_boundary_nodes, electrode_boundary_triangles) =
            refine_interfaces(true, false, a, array_of_nodes, array_of_triangles, list_of_triangles, 
                &problem_inputs, &electrode_parameters, 
                _nodes_on_each_interface, _triangles_per_interface, electrode_boundary_nodes, electrode_boundary_triangles, interface);
    }
    // inner interfaces

    // Convert to real structures to dual structures so that the inner interfaces (which are dual numbers) can be added 
    let (centers, spherical_harmonic_coefficients) = create_real_parameters(1, centers, spherical_harmonic_coefficients);   // DO THIS FIRST TO DEFINE NUMBER OF SHAPE PARAMETERS

    let mut list_of_nodes = structures::nodes_to_node_duals(list_of_nodes);
    let mut list_of_triangles = structures::triangles_to_triangle_duals(list_of_triangles);
    let mut array_of_nodes = dual_numbers::real_matrix_to_dual(&array_of_nodes);
    
    // inner interfaces
    for i in 1..=1 {
        let inner_electrical_conductivities = electrical_conductivities[i];
        let inner_spherical_harmonic_coefficients = spherical_harmonic_coefficients[i].clone();
        let inner_center = centers[i].clone();

        // println!("i = {:?}, conductivity = {:?}, shape = {:?}, center = {:?}", i, inner_electrical_conductivities, inner_spherical_harmonic_coefficients, inner_center);

        // let mut a = 0.09;
        let (child_list_of_nodes, child_list_of_triangles, child_array_of_nodes, child_array_of_triangles, child_interface) = 
            create_interface_from_spherical_harmonic_dual(&inner_center, &inner_spherical_harmonic_coefficients, inner_electrical_conductivities, i, INNER_INTERFACE_MESH_SIZE);
        
        child_interface.print_mesh_data(0);
        // std::process::exit(0x0100);

        (list_of_nodes, list_of_triangles, interface, array_of_nodes, array_of_triangles) = mesh_generator::add_interface_to_parent_dual(interface.clone(), child_interface, 0,
                list_of_nodes, list_of_triangles, child_list_of_nodes, child_list_of_triangles, &array_of_nodes, &array_of_triangles, child_array_of_nodes, child_array_of_triangles);

        problem_inputs.change_number_of_interfaces(i+1);
    }

    interface.print_mesh_data(0);

    // create output file
    let to_optimize = (false, false, true);
    let logger = DataLogger::new(&problem_inputs, folder_name.clone(), to_optimize.clone());

    // let final_problem_inputs = scratch_test::component_gradient_descent(interface, &true_voltages, array_of_nodes, array_of_triangles, problem_inputs, list_of_nodes, list_of_triangles, 1, &current_injections, logger);
    let final_problem_inputs = gradient_decent_dual_version::component_gradient_descent(interface, &true_voltages, array_of_nodes, array_of_triangles, problem_inputs, 
        list_of_nodes, list_of_triangles, 1, &current_injections, logger, to_optimize);
    // let final_problem_inputs = inverse_eit::gradient_descent_all::gradient_descent(interface, &true_voltages, array_of_nodes, array_of_triangles, problem_inputs, 
    //     list_of_nodes, list_of_triangles, 1, &current_injections, logger, to_optimize);

    let centers = final_problem_inputs.get_centers();
    let spherical_harmonic_coefficients = final_problem_inputs.get_spherical_harmonic_coefficients();
    let conductivities = final_problem_inputs.get_electrical_conductivities();
    println!("final centers = {:?}\nfinal spherical harmonics = {:?}\nfinal conductivities = {:?}", centers, spherical_harmonic_coefficients, conductivities);

}