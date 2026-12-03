use crate::{distance_functions::find_pseudo_distance_function, problem_inputs::ProblemInputs, A1, A2};

pub fn find_shape_operator_function(interface_type: usize) -> fn(&A1, &A1, &A1) -> A2 {
    let shape_operator_function: fn(&A1, &A1, &A1) -> A2;
    match interface_type {
        1 => shape_operator_function = sphere_shape_operator,
        2 => shape_operator_function = torus_xy_shape_operator,
        3 => shape_operator_function = torus_xy_shape_operator, // TODO
        4 => shape_operator_function = torus_xz_shape_operator,
        5 | 55 | 105 => shape_operator_function = capped_cylinder_shape_operator,
        6 => shape_operator_function = intestine_shape_operator,
        7 => shape_operator_function = s_shape_operator,
        _ => panic!("shape operator not implemented for interface type"),
    }
    shape_operator_function
}

// calculate the shape operator for the second fundamental form that is used in the geometric method
pub fn get_shape_operator(node_id: usize, coordinates: &A1, nodes_on_each_interface: &Vec<Vec<usize>>, problem_inputs: &ProblemInputs) -> A2 {
    let interface_type = problem_inputs.get_interface_types();
    let interface_params = problem_inputs.get_interface_params();
    let centers = problem_inputs.get_centers();

    // first find which interface the node is on
    let mut interface_number = 0;
    for n in 0..problem_inputs.get_number_of_interfaces() {
        if nodes_on_each_interface[n].contains(&node_id) {
            interface_number = n;
            break;
        }
    }

    // now calculate the second fundamental form
    let shape_operator;
    if interface_type[interface_number] == 1 {  // sphere
        shape_operator = sphere_shape_operator(coordinates, &interface_params[interface_number], &centers[interface_number]);
    } else if interface_type[interface_number] == 2 {   // torus
        shape_operator = torus_xy_shape_operator(coordinates, &interface_params[interface_number], &centers[interface_number]);
    } else if interface_type[interface_number] == 5 {   // capped cylinder
        shape_operator = capped_cylinder_shape_operator(coordinates, &interface_params[interface_number], &centers[interface_number]);
    } else if interface_type[interface_number] == 6 {   // intestine
        shape_operator = intestine_shape_operator(coordinates, &interface_params[interface_number], &centers[interface_number]);
    } else if interface_type[interface_number] == 7 {   // intestine
        shape_operator = s_shape_operator(coordinates, &interface_params[interface_number], &centers[interface_number]);
    } else {    // everything else that is not implemented (should try using some kind of finite difference scheme, currently very unstable)
        // get the pseudo signed distance function
        let pseudo_signed_distance_function = find_pseudo_distance_function(interface_type[interface_number]);

        let x = coordinates[0];
        let y = coordinates[1];
        let z = coordinates[2];

        let epsilon = 1e-5;

        // approximate gradients using centered difference
        let f_x = (pseudo_signed_distance_function(x + epsilon, y, z, &interface_params[interface_number], &centers[interface_number]) - pseudo_signed_distance_function(x - epsilon, y, z, &interface_params[interface_number], &centers[interface_number])) / (2. * epsilon);
        let f_y = (pseudo_signed_distance_function(x, y + epsilon, z, &interface_params[interface_number], &centers[interface_number]) - pseudo_signed_distance_function(x, y - epsilon, z, &interface_params[interface_number], &centers[interface_number])) / (2. * epsilon);
        let f_z = (pseudo_signed_distance_function(x, y, z + epsilon, &interface_params[interface_number], &centers[interface_number]) - pseudo_signed_distance_function(x, y, z - epsilon, &interface_params[interface_number], &centers[interface_number])) / (2. * epsilon);

        let norm_of_grad = (f_x.powi(2) + f_y.powi(2) + f_z.powi(2)).sqrt();
        
        // approximate hessian with second order centered difference
        let epsilon_square = epsilon * epsilon;
        let f_xx = (pseudo_signed_distance_function(x + epsilon, y, z, &interface_params[interface_number], &centers[interface_number]) + pseudo_signed_distance_function(x - epsilon, y, z, &interface_params[interface_number], &centers[interface_number])) / epsilon_square;
        let f_yy = (pseudo_signed_distance_function(x, y + epsilon, z, &interface_params[interface_number], &centers[interface_number]) + pseudo_signed_distance_function(x, y - epsilon, z, &interface_params[interface_number], &centers[interface_number])) / epsilon_square;
        let f_zz = (pseudo_signed_distance_function(x, y, z + epsilon, &interface_params[interface_number], &centers[interface_number]) + pseudo_signed_distance_function(x, y, z - epsilon, &interface_params[interface_number], &centers[interface_number])) / epsilon_square;
        let f_xy = (
            pseudo_signed_distance_function(x + epsilon, y + epsilon, z, &interface_params[interface_number], &centers[interface_number]) -
            pseudo_signed_distance_function(x - epsilon, y + epsilon, z, &interface_params[interface_number], &centers[interface_number]) - 
            pseudo_signed_distance_function(x + epsilon, y - epsilon, z, &interface_params[interface_number], &centers[interface_number]) + 
            pseudo_signed_distance_function(x - epsilon, y - epsilon, z, &interface_params[interface_number], &centers[interface_number])
            ) / (4.0 * epsilon_square);

        let f_yz = (
            pseudo_signed_distance_function(x, y + epsilon, z + epsilon, &interface_params[interface_number], &centers[interface_number]) -
            pseudo_signed_distance_function(x, y + epsilon, z - epsilon, &interface_params[interface_number], &centers[interface_number]) - 
            pseudo_signed_distance_function(x, y - epsilon, z + epsilon, &interface_params[interface_number], &centers[interface_number]) + 
            pseudo_signed_distance_function(x, y - epsilon, z - epsilon, &interface_params[interface_number], &centers[interface_number])
            ) / (4.0 * epsilon_square);

        let f_xz = (
            pseudo_signed_distance_function(x + epsilon, y, z + epsilon, &interface_params[interface_number], &centers[interface_number]) -
            pseudo_signed_distance_function(x - epsilon, y, z + epsilon, &interface_params[interface_number], &centers[interface_number]) - 
            pseudo_signed_distance_function(x + epsilon, y, z - epsilon, &interface_params[interface_number], &centers[interface_number]) + 
            pseudo_signed_distance_function(x - epsilon, y, z - epsilon, &interface_params[interface_number], &centers[interface_number])
            ) / (4.0 * epsilon_square);

        let hessian_f = A2::from_shape_vec((3, 3), vec![f_xx, f_xy, f_xz, f_xy, f_yy, f_yz, f_xz, f_yz, f_zz]).expect("unable to create hessian");

        shape_operator = - hessian_f / norm_of_grad; 
    }

    shape_operator
}


// for sphere, the shape operator is the same no matter where the point is
fn sphere_shape_operator(_coordinates: &A1, interface_params: &A1, _center: &A1) -> A2 {
    let radius = interface_params[0];
    // norm of grad is 2R and the hessian is 2I, so we get S = - nabla^2 f / norm(nabla f) = -1/R I
    - A2::eye(3) / radius
}

fn torus_xy_shape_operator(coordinates: &A1, interface_params: &A1, center: &A1) -> A2 {
    let coordinates = coordinates - center;
    let rho = (coordinates[0] * coordinates[0] + coordinates[1] * coordinates[1]).sqrt();
    let major_radius = interface_params[0];
    let minor_radius = interface_params[1];

    let norm_of_gradient = 2.0 * minor_radius;

    // get hessian
    let f_xx = 2.0 - 2.0 * major_radius * coordinates[1].powi(2) / rho.powi(3);
    let f_xy = 2.0 * major_radius * coordinates[0] * coordinates[1] / rho.powi(3);
    let f_yy = 2.0 - 2.0 * major_radius * coordinates[0].powi(2) / rho.powi(3);
    let f_zz = 2.0;
    let hessian_f = A2::from_shape_vec((3, 3), vec![f_xx, f_xy, 0.0, f_xy, f_yy, 0.0, 0.0, 0.0, f_zz]).expect("unable to create hessian");

    - hessian_f / norm_of_gradient
}

fn torus_xz_shape_operator(coordinates: &A1, interface_params: &A1, center: &A1) -> A2 {
    let coordinates = coordinates - center;
    let rho = (coordinates[0] * coordinates[0] + coordinates[2] * coordinates[2]).sqrt();
    let major_radius = interface_params[0];
    let minor_radius = interface_params[1];

    let norm_of_gradient = 2.0 * minor_radius;

    // get hessian
    let f_xx = 2.0 - 2.0 * major_radius * coordinates[0].powi(2) / rho.powi(3);
    let f_xz = 2.0 * major_radius * coordinates[0] * coordinates[2] / rho.powi(3);
    let f_zz = 2.0 - 2.0 * major_radius * coordinates[2].powi(2) / rho.powi(3);
    let f_yy = 2.0;
    let hessian_f = A2::from_shape_vec((3, 3), vec![f_xx, 0.0, f_xz, 0.0, f_yy, 0.0, f_xz, 0.0, f_zz]).expect("unable to create hessian");

    - hessian_f / norm_of_gradient
}

fn capped_cylinder_shape_operator(coordinates: &A1, interface_params: &A1, center: &A1) -> A2 {
    let coordinates = coordinates - center;

    let r = interface_params[0];    // radius of cylinder
    let h = interface_params[1];    // half the height of the cylinder

    if coordinates[2].abs() > h {   // on halfsphere, it is the same as the sphere
        - A2::eye(3) / r
    } else {    // on cylinder
        // x^2 + y^2 - r^2
        let mut hessian_f = 2.0 * A2::eye(3);
        hessian_f[[2, 2]] = 0.0;

        let norm_of_gradient = 2.0 * r;

        - hessian_f / norm_of_gradient
    }

}

fn cylinder_x_shape_operator(_coordinates: &A1, interface_params: &A1, _center: &A1) -> A2 {
    let r = interface_params[0];    // radius of cylinder

    let mut hessian_f = 2.0 * A2::eye(3);
    hessian_f[[2, 2]] = 0.0;
    let norm_of_gradient = 2.0 * r;

    - hessian_f / norm_of_gradient
}

fn intestine_shape_operator(coordinates: &A1, interface_params: &A1, center: &A1) -> A2 {
    let r = interface_params[1];      // radius of cylinder (also the minor radius for torus)
    let major_radius = interface_params[0];       
    let h = interface_params[2];

    let recentered_x =  coordinates[0] - center[0];
    let recentered_z =  coordinates[2] - center[2];

    if recentered_x > h {   // right end
        if recentered_z > major_radius { // half sphere cap
            return sphere_shape_operator(coordinates, &A1::from_vec(vec![r]), &(center + A1::from_vec(vec![h, 0.0, 2.0 * major_radius])));
        } else {    // torus cap
            return torus_xz_shape_operator(coordinates, &A1::from_vec(vec![major_radius, r]), &(center + A1::from_vec(vec![h, 0.0, -major_radius])));
        }
    } else if recentered_x < -h {   // left end
        if recentered_z > - major_radius { // torus cap
            return torus_xz_shape_operator(coordinates, &A1::from_vec(vec![major_radius, r]), &(center + A1::from_vec(vec![-h, 0.0, major_radius])));
        } else {    // half sphere cap
            return sphere_shape_operator(coordinates, &A1::from_vec(vec![r]), &(center + A1::from_vec(vec![-h, 0.0, -2.0 * major_radius])));
        }
    } else {    // middle part, only cylinders
        if recentered_z > major_radius {  // top cylinder
            return cylinder_x_shape_operator(coordinates, &A1::from_vec(vec![r]), &(center + A1::from_vec(vec![0.0, 0.0, 2.0 * major_radius])));
        } else if recentered_z < - major_radius { // bottom cylinder
            return cylinder_x_shape_operator(coordinates, &A1::from_vec(vec![r]), &(center + A1::from_vec(vec![0.0, 0.0, - 2.0 * major_radius])));
        } else {    // middle cylinder
            return cylinder_x_shape_operator(coordinates, &A1::from_vec(vec![r]), &(center + A1::from_vec(vec![0.0, 0.0, 0.0])));
        }
    }
}

fn s_shape_operator(coordinates: &A1, interface_params: &A1, center: &A1) -> A2 {
    let r = interface_params[1];      // radius of cylinder (also the minor radius for torus)
    let major_radius = interface_params[0];       
    let h = interface_params[2];

    // orientation is with the cylinder parallel with the x-axis
    let recentered_x =  coordinates[0] - center[0];
    let recentered_z =  coordinates[2] - center[2];

    if recentered_z > major_radius {    // upper third
        if recentered_x > h + major_radius {   // half sphere
            return sphere_shape_operator(coordinates, &A1::from_vec(vec![r]), &(center + A1::from_vec(vec![h + major_radius, 0.0, 2.0 * major_radius])));
        } else if recentered_x < -h {   // torus
            return torus_xz_shape_operator(coordinates, &A1::from_vec(vec![major_radius, r]), &(center + A1::from_vec(vec![-h, 0.0, major_radius])));
        } else {    // cylinder
            return cylinder_x_shape_operator(coordinates, &A1::from_vec(vec![r]), &(center + A1::from_vec(vec![0.0, 0.0, 2.0 * major_radius])));
        }
    } else if recentered_z < - major_radius {   // lower third
        if recentered_x > h {   // torus
            return torus_xz_shape_operator(coordinates, &A1::from_vec(vec![major_radius, r]), &(center + A1::from_vec(vec![h, 0.0, -major_radius])));
        } else if recentered_x < -(h + major_radius) {  // sphere
            return sphere_shape_operator(coordinates, &A1::from_vec(vec![r]), &(center + A1::from_vec(vec![-(h+major_radius), 0.0, -2.0 * major_radius])));
        } else {
            return cylinder_x_shape_operator(coordinates, &A1::from_vec(vec![r]), &(center + A1::from_vec(vec![0.0, 0.0, - 2.0 * major_radius])));
        }
    } else {    // middle third
        if recentered_x > h {   // lower torus
            return torus_xz_shape_operator(coordinates, &A1::from_vec(vec![major_radius, r]), &(center + A1::from_vec(vec![h, 0.0, -major_radius])));
        } else if recentered_x < -h {   // upper torus
            return torus_xz_shape_operator(coordinates, &A1::from_vec(vec![major_radius, r]), &(center + A1::from_vec(vec![-h, 0.0, major_radius])));
        } else {    // cylinder
            return cylinder_x_shape_operator(coordinates, &A1::from_vec(vec![r]), &(center + A1::from_vec(vec![0.0, 0.0, 0.0])));
        }
    }
}