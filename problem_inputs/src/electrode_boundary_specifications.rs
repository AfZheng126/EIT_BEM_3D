use std::f64::consts::PI;

use libm::{cos, sin, sqrt};
use ndarray::{concatenate, s, Axis, Zip};

use crate::{A1, A2};

// calculate distance to electrode boundary specification
pub fn calculate_distance_from_electrode_boundary(array_of_nodes: &A2, boundary_distance_function: fn(f64, f64, f64, &A1, f64, f64) -> f64, boundary_location_value: &A1, angle: f64, translation: f64) -> A1 {
    let mut distance_from_boundary = A1::zeros(array_of_nodes.shape()[0]);

    Zip::from(&mut distance_from_boundary)
        .and(array_of_nodes.slice(s![.., 0]))
        .and(array_of_nodes.slice(s![.., 1]))
        .and(array_of_nodes.slice(s![.., 2])).for_each(|k, x, y, z| {
            *k = boundary_distance_function(*x, *y, *z, boundary_location_value, angle, translation);
        });

    distance_from_boundary
}

// calculate the gradients using finite differences
pub fn calculate_distance_from_electrode_boundary_gradient(array_of_nodes: &A2, epsilon: f64, boundary_distance_function: fn(f64, f64, f64, &A1, f64, f64) -> f64, boundary_location_value: &A1, angle: f64, translation: f64) -> (A1, A1, A1) {
    let n = array_of_nodes.shape()[0];
    let mut gradient_x = A1::zeros(n);
    let mut gradient_y = A1::zeros(n);
    let mut gradient_z = A1::zeros(n);
    let mut original = A1::zeros(n);
    
    let x = array_of_nodes.slice(s![.., 0]).to_owned();
    let y = array_of_nodes.slice(s![.., 1]).to_owned();
    let z = array_of_nodes.slice(s![.., 2]).to_owned();

    Zip::from(&mut original)
        .and(&x)
        .and(&y)
        .and(&z).for_each(|k, x, y, z| {
            *k = boundary_distance_function(*x, *y, *z, boundary_location_value, angle, translation);
    });

    Zip::from(&mut gradient_x)
        .and(&x)
        .and(&y)
        .and(&z).for_each(|k, x, y, z| {
            *k = boundary_distance_function(*x + epsilon, *y, *z, boundary_location_value, angle, translation);
    });

    Zip::from(&mut gradient_y)
        .and(&x)
        .and(&y)
        .and(&z).for_each(|k, x, y, z| {
            *k = boundary_distance_function(*x, *y + epsilon, *z, boundary_location_value, angle, translation);
    });

    Zip::from(&mut gradient_z)
        .and(&x)
        .and(&y)
        .and(&z).for_each(|k, x, y, z| {
            *k = boundary_distance_function(*x, *y, *z + epsilon, boundary_location_value, angle, translation);
    });

    ((gradient_x - &original) / epsilon, (gradient_y - &original) / epsilon, (gradient_z - &original) / epsilon)
}

pub fn find_electrode_boundary_function(interface_type: usize, boundary_type: usize) -> fn(f64, f64, f64, &A1, f64, f64) -> f64 {
    let distance_function: fn(f64, f64, f64, &A1, f64, f64) -> f64;
    if interface_type == 1 {    // sphere
        match boundary_type {
            1 => distance_function = sphere_top_electrode_boundary,
            2 => distance_function = sphere_bottom_electrode_boundary,
            3 => distance_function = sphere_distance_to_electrode_boundary_in_xy_plane,
            _ => panic!("incorrect electrode type")
        }
    } else if interface_type == 2 {     // XY torus
        match boundary_type {
            1 => distance_function = torus_top_electrode_boundary,
            2 => distance_function = torus_bottom_electrode_boundary,
            _ => panic!("incorrect electrode type")
        }
    } else if interface_type == 5 {     // capped cylinder Z
        distance_function = capped_cylinder_circular_boundary;        
    } else if interface_type == 55 {
        distance_function = capped_cylinder_vertical_boundary;
    } else {
        panic!("interface type electrode boundary not yet implemented");
    }
    distance_function
}

fn sphere_top_electrode_boundary(_x: f64, _y: f64, z: f64, boundary_location_value: &A1, _angle: f64, _translation: f64) -> f64 {
    let boundary_location_z_val = boundary_location_value[0];
    (z - boundary_location_z_val).abs()
}

fn sphere_bottom_electrode_boundary(_x: f64, _y: f64, z: f64, boundary_location_value: &A1, _angle: f64, _translation: f64) -> f64 {
    let boundary_location_z_val = boundary_location_value[0];
    (z + boundary_location_z_val).abs()
}

fn sphere_distance_to_electrode_boundary_in_xy_plane(x: f64, y: f64, _z: f64, boundary_location_value: &A1, _angle: f64, _translation: f64) -> f64 {
    let r = boundary_location_value[0];
    (x.powi(2) + y.powi(2) + r.powi(2)).sqrt() - 1.0
}

fn torus_top_electrode_boundary(x: f64, _y: f64, _z: f64, boundary_location_value: &A1, _angle: f64, _translation: f64) -> f64 {
    let boundary_location_val = boundary_location_value[0];
    (x - boundary_location_val).abs()
}

fn torus_bottom_electrode_boundary(x: f64, _y: f64, _z: f64, boundary_location_value: &A1, _angle: f64, _translation: f64) -> f64 {
    let boundary_location_val = boundary_location_value[0];
    (x + boundary_location_val).abs()
}

// the electrode boundary should satisfy x^2 + z^2 = r^2 while being on the cylinder makes it satisfy x^2 + y^2 = R^2
// the true signed distance is a minimization problem over theta, which might be very difficult to compute quickly
#[allow(dead_code)]
fn capped_cylinder_circular_boundary(x: f64, y: f64, z: f64, boundary_location_val: &A1, angle: f64, translation: f64) -> f64 {
    // first rotate points
    let new_x = cos(angle) * x - sin(angle) * y;
    let new_y = sin(angle) * x + cos(angle) * y;

    let x = new_x;
    let y = new_y;

    // then translate in z-direction
    let z = z + translation;

    let boundary_val = boundary_location_val[0];
    let cylinder_radius = boundary_location_val[1];

    let min_y_val = (cylinder_radius.powi(2) - boundary_val.powi(2)).sqrt();
    if y >= min_y_val {   // correct side
        (x.powi(2) + z.powi(2)).sqrt() - boundary_val
    } else {        // incorrect side, so add penalty term
        (x.powi(2) + z.powi(2)).sqrt() - boundary_val + (y - min_y_val).abs()
    }
}

#[allow(dead_code)]
fn capped_cylinder_vertical_boundary(x: f64, y: f64, z: f64, boundary_location_val: &A1, angle: f64, _translation: f64) -> f64 {
    // first rotate points
    let new_x = cos(angle) * x - sin(angle) * y;
    let new_y = sin(angle) * x + cos(angle) * y;

    let x = new_x;
    let y = new_y;

    let width = boundary_location_val[0];
    let min_y_val = (1.0 - width.powi(2)).sqrt();
  
    let cylinder_height = boundary_location_val[1];
    // height of electrode = cylinder_height - h
    // center of the semi sphere = [0, cylinder_height - h]
  
    let dist_value;
    if z > cylinder_height - width { // top semi-circle
        // the circle satisfies x^2 + (z - h)^2 = h^2
        // the cylinder satisfies x^2 + y^2 = 1

        dist_value = (x.powi(2) + (z - cylinder_height + width).powi(2)).sqrt() - width;
    } else if z < - cylinder_height + width {   // bottom semi-circle
        dist_value = (x.powi(2) + (z + cylinder_height - width).powi(2)).sqrt() - width;
    } else {            // rectangular region
        if x > 0.0 {
            dist_value = x - width;
        } else {
            dist_value = x + width;
        }
    }

    if y >= min_y_val {   // correct side
        return dist_value;
    } else {        // incorrect side, so add penalty term
        return libm::sqrt(dist_value.powi(2) + (y - min_y_val).powi(2));
    }
}

// fn capped_cylinder_third_boundary(x: f64, y: f64, z: f64, boundary_location_val: f64) -> f64 {
//     // first rotate points
//     let angle = PI;
//     let new_x = cos(angle) * x - sin(angle) * y;
//     let new_y = sin(angle) * x + cos(angle) * y;

//     let x = new_x;
//     let y = new_y;

//     let min_y_val = (1.0 - boundary_location_val.powi(2)).sqrt();
//     if y >= min_y_val {   // correct side
//         (x.powi(2) + z.powi(2)).sqrt() - boundary_location_val
//     } else {        // incorrect side, so add penalty term
//         (x.powi(2) + z.powi(2)).sqrt() - boundary_location_val + (y - min_y_val).abs()
//     }
// }

// fn capped_cylinder_fourth_boundary(x: f64, y: f64, z: f64, boundary_location_val: f64) -> f64 {
//     // first rotate points
//     let angle = PI / 2.0;
//     let new_x = cos(angle) * x - sin(angle) * y;
//     let new_y = sin(angle) * x + cos(angle) * y;

//     let x = new_x;
//     let y = new_y;

//     let min_y_val = (1.0 - boundary_location_val.powi(2)).sqrt();
//     if y >= min_y_val {   // correct side
//         (x.powi(2) + z.powi(2)).sqrt() - boundary_location_val
//     } else {        // incorrect side, so add penalty term
//         (x.powi(2) + z.powi(2)).sqrt() - boundary_location_val + (y - min_y_val).abs()
//     }
// }


// electrode boundary type: 
//  1: |z| > boundary_location_val
//  2: |x| > boundary_location_val
//  5: |z| < boundary_location_val
pub fn check_if_on_electrode(interface_type: usize, coordinates: &A1, electrode_boundary_location_value: &A1, number_of_electrodes: usize, electrodes_per_layer: &Vec<usize>, translations: &Vec<f64>) -> (bool, u8) {
    if interface_type == 1 {
        let boundary_value = electrode_boundary_location_value[0];
        let z_val = coordinates[2];
        if z_val > boundary_value {
            return (true, 1);
        } else if z_val < - boundary_value {
            return (true, 2);
        } else if (z_val == boundary_value) | (z_val == - boundary_value) {
            return (false, 0);
        } else {
            return (true, 0);
        }
    } else if interface_type == 2 {
        let boundary_value = electrode_boundary_location_value[0];
        let x_val = coordinates[0];
        if x_val > boundary_value {
            return (true, 1);
        } else if x_val < - boundary_value {
            return (true, 2);
        } else if (x_val == boundary_value) | (x_val == - boundary_value) {
            return (false, 0);
        } else {
            return (true, 0);
        }
    } else if interface_type == 5 {    // no need to separate into different type of electrode boundary
        let x_val = coordinates[0];
        let y_val = coordinates[1];
        let z_val = coordinates[2];
        let boundary_value = electrode_boundary_location_value[0];
        let cylinder_radius = electrode_boundary_location_value[1];


        // get distance to each electrode
        // iterate over layers
        let number_of_layers = translations.len();
        let mut electrode_iter = 0;
        for layer in 0..number_of_layers {
            let number_of_electrodes_in_this_layer = electrodes_per_layer[layer];

            let mut angles = (-A1::linspace(0.0, 2.0 * PI, number_of_electrodes_in_this_layer + 1)).to_vec();
            angles.pop();

            for i in 0..number_of_electrodes_in_this_layer {
                let angle = angles[i];
                let new_x = cos(angle) * x_val - sin(angle) * y_val;
                let new_y = sin(angle) * x_val + cos(angle) * y_val;
                let new_z = z_val - translations[layer];
                if new_y > (cylinder_radius.powi(2) - boundary_value.powi(2)).sqrt() - 0.1 {
                    if new_x.powi(2) + new_z.powi(2) < boundary_value.powi(2) {  // inside the electrode
                        return (true, (electrode_iter + 1) as u8);
                    } else if new_x.powi(2) + z_val.powi(2) == boundary_value.powi(2) {  // this should never happen
                        return (false,  0);
                    }
                }
                electrode_iter += 1;
            }
        }
        return (true, 0);  // it is not on the electrode
    } else if interface_type == 55 {    // no need to separate into different type of electrode boundary
        let x_val = coordinates[0];
        let y_val = coordinates[1];
        let z_val = coordinates[2];
        let cylinder_width = electrode_boundary_location_value[0];
        let cylinder_height = electrode_boundary_location_value[1];

        // get distance to each electrode
        let angles = (- A1::linspace(0.0, 2.0 * PI, number_of_electrodes + 1)).to_vec();
        // negative angles as we are mapping backwards

        // can just iterate as no electrodes should overlap
        for i in 0..number_of_electrodes {
            let angle = angles[i];
            let new_x = cos(angle) * x_val - sin(angle) * y_val;
            let new_y = sin(angle) * x_val + cos(angle) * y_val;
            if new_y > (1.0 - cylinder_width.powi(2)).sqrt() - 0.1 { // correct side
                if z_val > cylinder_height - cylinder_width { // top semi-circle

                    if new_x.powi(2) + (z_val - cylinder_height + cylinder_width).powi(2) < cylinder_width.powi(2) {
                        return (true, (i + 1) as u8);
                    } else {
                        return (true , 0);
                    }
                } else if z_val < - cylinder_height + cylinder_width {   // bottom semi-circle
                    if new_x.powi(2) + (z_val + cylinder_height - cylinder_width).powi(2) < cylinder_width.powi(2) {
                        return (true, (i + 1) as u8);
                    } else {
                        return (true, 0);
                    }
                } else {            // rectangular region
                    if new_x.abs() < cylinder_width {
                        // println!("new x = {:?}", new_x);
                        return (true, (i + 1) as u8);
                    } else {
                        return (true, 0);
                    }
                }
            }
        }
        return (true, 0);  // it is not on the electrode
    } else {
        panic!("this electrode boundary type is not yet implemented")
    }
    
}

// create the initial uniformly spaced nodes on the electrode
// type:
// 0: uniform nodes on sphere with fixed z = +- boundary_location_value
// 1: non-uniform nodes on torus with fixed x = +- boundary_location_value
pub fn create_initial_nodes_on_electrode_boundary(electrode_boundary_type: u8, interface_params: &A1, mut number_of_electrode_nodes: usize, boundary_location_value: &A1, electrodes_per_layer: &Vec<usize>) -> (A2, usize, Vec<usize>) {

    if number_of_electrode_nodes == 0 {
        let fixed_nodes = A2::zeros((0, 0));
        return (fixed_nodes, 0, Vec::new());
    }

    if electrode_boundary_type == 1 {
        let theta = A1::linspace(0.0, 2.0 * PI, number_of_electrode_nodes);
        let mut theta_vec = theta.to_vec();
        theta_vec.pop(); // pop last element as it is cyclic
        number_of_electrode_nodes -= 1;
    
        let theta = A1::from_vec(theta_vec);
        let z_val = boundary_location_value[0];
        let r_val:f64 = (1.0 - z_val.powi(2)).sqrt();

        let electrode_x = theta.mapv(|t| r_val * cos(t));
        let electrode_y = theta.mapv(|t| r_val * sin(t));
        let electrode_z = A1::from_elem(number_of_electrode_nodes, z_val);
        
        let e_x = electrode_x.into_shape((number_of_electrode_nodes, 1)).unwrap();
        let e_y = electrode_y.into_shape((number_of_electrode_nodes, 1)).unwrap();
        let e_z = electrode_z.into_shape((number_of_electrode_nodes, 1)).unwrap();
    
        let top_nodes = concatenate(Axis(1), &[e_x.view(), e_y.view(), e_z.view()]).unwrap();
        let bottom_nodes = concatenate(Axis(1), &[e_x.view(), e_y.view(), (- e_z).view()]).unwrap();
    
        let fixed_nodes = concatenate(Axis(0), &[top_nodes.view(), bottom_nodes.view()]).unwrap();
        let total_electrode_nodes = vec![number_of_electrode_nodes, number_of_electrode_nodes];
    
        (fixed_nodes, number_of_electrode_nodes, total_electrode_nodes)
    } else if electrode_boundary_type == 2 {
        let major_radius = interface_params[0];
        let minor_radius = interface_params[1];

        let x_val = boundary_location_value[0];
        
        let electrode_x = A1::from_elem(number_of_electrode_nodes * 2 - 2, x_val);
        let temp = ((major_radius + minor_radius).powi(2) - x_val.powi(2)).sqrt();
        let electrode_y = A1::linspace(-temp, temp, number_of_electrode_nodes);
        let y_clone = electrode_y.clone();
        let mut electrode_z_top = y_clone.mapv(|y| (minor_radius.powi(2) - ((x_val * x_val + y * y).sqrt() - major_radius).powi(2)).sqrt());
        electrode_z_top[0] = 0.0;
        electrode_z_top[number_of_electrode_nodes - 1] = 0.0;
        // now create the bottom of the circle
        let electrode_y_2 = A1::linspace(temp, -temp, number_of_electrode_nodes);   // this changes the order
        let y_clone_2 = electrode_y_2.slice(s![1..number_of_electrode_nodes - 1]); // remove the first and last values as they are when z = 0;
        let electrode_z_bot = y_clone_2.mapv(|y| -(minor_radius.powi(2) - ((x_val * x_val + y * y).sqrt() - major_radius).powi(2)).sqrt());

        let e_y_top = y_clone.into_shape((number_of_electrode_nodes, 1)).unwrap();
        let e_y_bot = y_clone_2.into_shape((number_of_electrode_nodes - 2, 1)).unwrap();
        let e_z_top = electrode_z_top.into_shape((number_of_electrode_nodes, 1)).unwrap();
        let e_z_bot = electrode_z_bot.into_shape((number_of_electrode_nodes - 2, 1)).unwrap();
        
        let e_x = electrode_x.into_shape((number_of_electrode_nodes * 2 - 2, 1)).unwrap();
        let e_y = concatenate(Axis(0), &[e_y_top.view(), e_y_bot.view()]).unwrap();
        let e_z = concatenate(Axis(0), &[e_z_top.view(), e_z_bot.view()]).unwrap();

        // println!("x: {:?}\ny: {:?}\nz:{:?}", e_x, e_y, e_z);

        let top_nodes = concatenate(Axis(1), &[e_x.view(), e_y.view(), e_z.view()]).unwrap();
        let bottom_nodes = concatenate(Axis(1), &[(-e_x).view(), e_y.view(), e_z.view()]).unwrap();

        let fixed_nodes = concatenate(Axis(0), &[top_nodes.view(), bottom_nodes.view()]).unwrap();
        let total_electrode_nodes = vec![number_of_electrode_nodes * 2 - 2, number_of_electrode_nodes * 2 - 2];

        // println!("fixed nodes: {:?}", fixed_nodes);
        
        (fixed_nodes, number_of_electrode_nodes, total_electrode_nodes)
    } else if electrode_boundary_type == 5 {    // helical-like curves wrapped around the cylinder x^2+y^2 = R^2
        let cylinder_radius = interface_params[0];
        let cylinder_height = interface_params[1];

        let theta = A1::linspace(0.0, 2.0 * PI, number_of_electrode_nodes);
        let mut theta_vec = theta.to_vec();
        theta_vec.pop(); // pop last element as it is cyclic
        number_of_electrode_nodes -= 1;
    
        let theta = A1::from_vec(theta_vec);
        let r_val = boundary_location_value[0];

        // first one is at the north direction (x near 0 and y near cylinder radius)
        let electrode_x = theta.mapv(|t| r_val * sin(t));
        let electrode_z = theta.mapv(|t| r_val * cos(t));
        let electrode_y = electrode_x.clone().mapv(|x| sqrt(cylinder_radius.powi(2) - x.powi(2)) );
        
        let e_x = electrode_x.into_shape((number_of_electrode_nodes, 1)).unwrap();
        let e_y = electrode_y.into_shape((number_of_electrode_nodes, 1)).unwrap();
        let e_z = electrode_z.into_shape((number_of_electrode_nodes, 1)).unwrap();
    
        let top_nodes = concatenate(Axis(1), &[e_x.view(), e_y.view(), e_z.view()]).unwrap();
        let mut fixed_nodes = A2::zeros((0, 3));
        let mut number_of_nodes_on_each_electrode = Vec::new();

        // for each layer
        let number_of_layers = electrodes_per_layer.len();
        // the interval is [-height/2, height/2] divided into number_of_layers + 1 intervals
        let translations = A1::linspace(-cylinder_height, cylinder_height, number_of_layers + 2);
        let mut translations_vec = translations.to_vec();
        // pop the first and last one off as those are on the edge of the cylinder
        translations_vec.pop();
        translations_vec.remove(0);

        for layer in 0..number_of_layers {
            // now rotate these nodes along the surface
            let number_of_electrodes_in_current_layer = electrodes_per_layer[layer];
            let angles = A1::linspace(0.0, 2.0 * PI, number_of_electrodes_in_current_layer + 1);
            let mut angles_vec = angles.to_vec();
            angles_vec.pop(); // pop the last element as it is cyclic
            // rotate the coordinates
            for i in 0..number_of_electrodes_in_current_layer {
                let angle = angles_vec[i];
                let rotation_matrix = A2::from_shape_vec((3, 3), vec![cos(angle), -sin(angle), 0.0, sin(angle), cos(angle), 0.0, 0.0, 0.0, 1.0]).unwrap();
                let other_nodes = rotation_matrix.dot(&top_nodes.t());
                let mut other_nodes = other_nodes.t().to_owned();

                // translate the other_nodes
                for j in 0..other_nodes.shape()[0] {
                    other_nodes[[j, 2]] += translations_vec[layer];
                }


                fixed_nodes = concatenate(Axis(0), &[fixed_nodes.view(), other_nodes.view()]).unwrap();
                number_of_nodes_on_each_electrode.push(number_of_electrode_nodes);
            }
        }
    
        (fixed_nodes, number_of_electrode_nodes, number_of_nodes_on_each_electrode)
    } else if electrode_boundary_type == 55 {
        let cylinder_radius = interface_params[0];
        let cylinder_height = interface_params[1];
        let theta = A1::linspace(PI / 2.0, PI + PI / 2.0, number_of_electrode_nodes / 2 );
        let theta_vec = theta.to_vec();
    
        let theta = A1::from_vec(theta_vec);
        let r_val = boundary_location_value[0];

        let electrode_x = theta.mapv(|t| r_val * sin(t));
        let electrode_z = theta.mapv(|t| r_val * cos(t) - cylinder_height + boundary_location_value[0]);
        let electrode_y = electrode_x.clone().mapv(|x| sqrt(cylinder_radius.powi(2) - x.powi(2)) );
        
        let e_x = electrode_x.into_shape((number_of_electrode_nodes / 2, 1)).unwrap();
        let e_y = electrode_y.into_shape((number_of_electrode_nodes / 2, 1)).unwrap();
        let e_z = electrode_z.into_shape((number_of_electrode_nodes / 2, 1)).unwrap();
    
        let bottom_sphere_nodes = concatenate(Axis(1), &[e_x.view(), e_y.view(), e_z.view()]).unwrap();
        let top_sphere_nodes = concatenate(Axis(1), &[(-e_x).view(), e_y.view(), (-e_z).view()]).unwrap();
        
        // now do the sides, which is when theta = pi/2, or when x = +- boundary_val
        let electrode_z = A1::linspace(- cylinder_height + boundary_location_value[0], cylinder_height - boundary_location_value[0], number_of_electrode_nodes / 2);
        let electrode_z = electrode_z.slice(s![1..-1]).to_owned(); // remove the first and last ones otherwise the nodes overlap with the semi-circles
        let electrode_x = A1::from_elem(number_of_electrode_nodes / 2  - 2, boundary_location_value[0]);
        let electrode_y = electrode_x.clone().mapv(|x| sqrt(cylinder_radius.powi(2) - x.powi(2)) );
        
        let e_x = electrode_x.into_shape((number_of_electrode_nodes / 2 - 2, 1)).unwrap();
        let e_y = electrode_y.into_shape((number_of_electrode_nodes / 2 - 2, 1)).unwrap();
        let e_z = -electrode_z.into_shape((number_of_electrode_nodes / 2 - 2, 1)).unwrap();
    
        let right_cylinder_nodes = concatenate(Axis(1), &[e_x.view(), e_y.view(), e_z.view()]).unwrap();
        let left_cylinder_nodes = concatenate(Axis(1), &[(-e_x).view(), e_y.view(), (-e_z).view()]).unwrap();

        let mut fixed_nodes = concatenate(Axis(0), &[bottom_sphere_nodes.view(), left_cylinder_nodes.view(), top_sphere_nodes.view(), right_cylinder_nodes.view()]).unwrap();
        let final_nodes = fixed_nodes.clone();
        let mut number_of_nodes_on_each_electrode = vec![number_of_electrode_nodes + 2 * (number_of_electrode_nodes / 2 - 2)];

        // for each layer
        let number_of_layers = electrodes_per_layer.len();
        // the interval is [-height/2, height/2] divided into number_of_layers + 1 intervals
        let translations = A1::linspace(-cylinder_height/2.0, cylinder_height/2.0, number_of_layers + 1);
        let mut translations_vec = translations.to_vec();
        // pop the first and last one off as those are on the edge of the cylinder
        translations_vec.pop();
        translations_vec.remove(0);

        for layer in 0..number_of_layers {
            // now rotate these nodes along the surface
            let number_of_electrodes_in_current_layer = electrodes_per_layer[layer];
            let angles = A1::linspace(0.0, 2.0 * PI, number_of_electrodes_in_current_layer + 1);
            let mut angles_vec = angles.to_vec();
            angles_vec.pop(); // pop the last element as it is cyclic
            // rotate the coordinates
            for i in 1..number_of_electrodes_in_current_layer {
                let angle = angles_vec[i];
                let rotation_matrix = A2::from_shape_vec((3, 3), vec![cos(angle), -sin(angle), 0.0, sin(angle), cos(angle), 0.0, 0.0, 0.0, 1.0]).unwrap();
                let other_nodes = rotation_matrix.dot(&final_nodes.t());
                let mut other_nodes = other_nodes.t().to_owned();

                // translate the other_nodes
                for j in 0..other_nodes.shape()[0] {
                    other_nodes[[j, 2]] += translations_vec[layer];
                }


                fixed_nodes = concatenate(Axis(0), &[fixed_nodes.view(), other_nodes.view()]).unwrap();
                number_of_nodes_on_each_electrode.push(number_of_electrode_nodes);
            }
        }

        (fixed_nodes, number_of_electrode_nodes, number_of_nodes_on_each_electrode)
    } else if electrode_boundary_type == 105 {    // helical-like curves wrapped around the cylinder x^2+y^2 = R^2 but with 3 layers
        let cylinder_radius = interface_params[0];
        let cylinder_height = interface_params[1];

        let theta = A1::linspace(0.0, 2.0 * PI, number_of_electrode_nodes);
        let mut theta_vec = theta.to_vec();
        theta_vec.pop(); // pop last element as it is cyclic
        number_of_electrode_nodes -= 1;
    
        let theta = A1::from_vec(theta_vec);
        let r_val = boundary_location_value[0];

        // first one is at the north direction (x near 0 and y near cylinder radius)
        let electrode_x = theta.mapv(|t| r_val * sin(t));
        let electrode_z = theta.mapv(|t| r_val * cos(t));
        let electrode_y = electrode_x.clone().mapv(|x| sqrt(cylinder_radius.powi(2) - x.powi(2)) );
        
        let e_x = electrode_x.into_shape((number_of_electrode_nodes, 1)).unwrap();
        let e_y = electrode_y.into_shape((number_of_electrode_nodes, 1)).unwrap();
        let e_z = electrode_z.into_shape((number_of_electrode_nodes, 1)).unwrap();
    
        let top_nodes = concatenate(Axis(1), &[e_x.view(), e_y.view(), e_z.view()]).unwrap();
        let mut fixed_nodes = top_nodes.clone();
        let mut number_of_nodes_on_each_electrode = vec![number_of_electrode_nodes];

        // for each layer
        let number_of_layers = electrodes_per_layer.len();
        // the interval is [-height/2, height/2] divided into number_of_layers + 1 intervals
        let translations = A1::linspace(-cylinder_height/2.0, cylinder_height/2.0, number_of_layers + 1);
        let mut translations_vec = translations.to_vec();
        // pop the first and last one off as those are on the edge of the cylinder
        translations_vec.pop();
        translations_vec.remove(0);

        for layer in 0..number_of_layers {
            // now rotate these nodes along the surface
            let number_of_electrodes_in_current_layer = electrodes_per_layer[layer];
            let angles = A1::linspace(0.0, 2.0 * PI, number_of_electrodes_in_current_layer + 1);
            let mut angles_vec = angles.to_vec();
            angles_vec.pop(); // pop the last element as it is cyclic
            // rotate the coordinates
            for i in 1..number_of_electrodes_in_current_layer {
                let angle = angles_vec[i];
                let rotation_matrix = A2::from_shape_vec((3, 3), vec![cos(angle), -sin(angle), 0.0, sin(angle), cos(angle), 0.0, 0.0, 0.0, 1.0]).unwrap();
                let other_nodes = rotation_matrix.dot(&top_nodes.t());
                let mut other_nodes = other_nodes.t().to_owned();

                // translate the other_nodes
                for j in 0..other_nodes.shape()[0] {
                    other_nodes[[j, 2]] += translations_vec[layer];
                }


                fixed_nodes = concatenate(Axis(0), &[fixed_nodes.view(), other_nodes.view()]).unwrap();
                number_of_nodes_on_each_electrode.push(number_of_electrode_nodes);
            }
        }

        (fixed_nodes, number_of_electrode_nodes, number_of_nodes_on_each_electrode)
    } else {
        panic!("that electrode boundary type is not yet implemented");
    }
    
}
