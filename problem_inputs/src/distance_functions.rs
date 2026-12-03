use libm::sqrt;
use ndarray::{s, Zip};
use ndarray_stats::DeviationExt;

use crate::{A1, A2};

pub fn find_pseudo_distance_function(interface_type: usize) -> fn(f64, f64, f64, &A1, &A1) -> f64 {
    let interface_signed_distance: fn(f64, f64, f64, &A1, &A1) -> f64;
    match interface_type {
        1 => interface_signed_distance = sphere_pseudo_signed_distance,
        2 => interface_signed_distance = torus_xy_pseudo_signed_distance,
        3 => interface_signed_distance = round_cone_pseudo_signed_distance,
        4 => interface_signed_distance = torus_xz_pseudo_signed_distance,
        5 | 55=> interface_signed_distance = capped_cylinder_signed_distance,
        6 => interface_signed_distance = intestine_signed_distance,
        7 => interface_signed_distance = s_shape_signed_distance,
        _ => panic!("incorrect interface type"),
    }
    interface_signed_distance
}

pub fn find_normal_function(interface_type: usize) -> fn(f64, f64, f64, &A1, &A1) -> A1 {
    let normal_function: fn(f64, f64, f64, &A1, &A1) -> A1;
    match interface_type {
        1 => normal_function = sphere_normal,
        2 => normal_function = torux_xy_normal,
        3 => normal_function = torux_xy_normal, // TODO
        4 => normal_function = torus_xz_normal,
        5 | 55 => normal_function = capped_cylinder_normal,
        6 => normal_function = intestine_normal,
        7 => normal_function = s_shape_normal,
        _ => panic!("incorrect interface type"),
    }
    normal_function
}

pub fn calculate_distance_from_interface(list_of_nodes: &A2, params: &A1, center: &A1, interface_signed_distance: fn(f64, f64, f64, &A1, &A1) -> f64) -> A1 {
    let n = list_of_nodes.shape()[0];
    let mut distance_from_interface = A1::zeros(n);

    Zip::from(&mut distance_from_interface)
        .and(list_of_nodes.slice(s![.., 0]))
        .and(list_of_nodes.slice(s![.., 1]))
        .and(list_of_nodes.slice(s![.., 2])).for_each(|k, x, y, z| {
            *k = interface_signed_distance(*x, *y, *z, params, center);
    });
    distance_from_interface
}

// analytically compute gradients and scale it by the distance from the interface
pub fn calculate_distance_gradients_analytically(array_of_nodes: &A2, params: &A1, center: &A1, distance_from_interface: A1, interface_normal_function: fn(f64, f64, f64, &A1, &A1) -> A1) -> A2 {
    let n = array_of_nodes.shape()[0];

    let mut gradient = A2::zeros((n, 3));
    

    for i in 0..n {
        let x = array_of_nodes[[i, 0]];
        let y = array_of_nodes[[i, 1]];
        let z = array_of_nodes[[i, 2]];
        
        let mut test_normal = interface_normal_function(x, y, z, params, center);
        let norm = test_normal.l2_dist(&A1::zeros(3)).unwrap();
        test_normal = test_normal / norm;

        let normal = distance_from_interface[i] * test_normal.clone();
        gradient[[i, 0]] = normal[0];
        gradient[[i, 1]] = normal[1];
        gradient[[i, 2]] = normal[2];
    }
    gradient
}

pub fn calculate_distance_gradients(array_of_nodes: &A2, epsilon: f64, params: &A1, center: &A1, interface_signed_distance: fn(f64, f64, f64, &A1, &A1) -> f64) -> (A1, A1, A1) {
    let n = array_of_nodes.shape()[0];

    let mut gradient_x = A1::zeros(n);
    let mut gradient_y = A1::zeros(n);
    let mut gradient_z = A1::zeros(n);
    let mut original = A1::zeros(n);

    let x = array_of_nodes.slice(s![.., 0]).to_owned();
    let y = array_of_nodes.slice(s![.., 1]).to_owned();
    let z = array_of_nodes.slice(s![.., 2]).to_owned();
    let shift = A1::from_elem(n, epsilon);
    

    Zip::from(&mut original)
        .and(&x)
        .and(&y)
        .and(&z).for_each(|k, x, y, z| {
            *k = interface_signed_distance(*x, *y, *z, params, center);
    });

    Zip::from(&mut gradient_x)
        .and(&(&x + &shift))
        .and(&y)
        .and(&z).for_each(|k, x, y, z| {
            *k = interface_signed_distance(*x, *y, *z, params, center);
    });

    Zip::from(&mut gradient_y)
        .and(&x)
        .and(&(&y + &shift))
        .and(&z).for_each(|k, x, y, z| {
            *k = interface_signed_distance(*x, *y, *z, params, center);
    });

    Zip::from(&mut gradient_z)
        .and(&x)
        .and(&y)
        .and(&(&z + &shift)).for_each(|k, x, y, z| {
            *k = interface_signed_distance(*x, *y, *z, params, center);
    });

    ((gradient_x - &original) / epsilon, (gradient_y - &original) / epsilon, (gradient_z - &original) / epsilon)
}

fn sphere_pseudo_signed_distance(x: f64, y: f64, z: f64, params: &A1, center: &A1) -> f64 {
    let r = params[0];

    sqrt((x - center[0]).powi(2) + (y- center[1]).powi(2) + (z - center[2]).powi(2)) - r
}

fn sphere_normal(x: f64, y: f64, z: f64, _params: &A1, center: &A1) -> A1 {
    let point = A1::from_vec(vec![x, y, z]);
    let result = 2. * (point - center);
    let norm = result.l2_dist(&A1::zeros(3)).unwrap();
    result / norm
}

fn torus_xy_pseudo_signed_distance(x: f64, y: f64, z: f64, params: &A1, center: &A1) -> f64 {
    let r1 = params[0];
    let r2 = params[1];

    ((sqrt((x-center[0]).powi(2) + (y-center[1]).powi(2)) - r1).powi(2) + (z-center[2]).powi(2)).sqrt() - r2
}

// this can probably be simplified
fn torux_xy_normal(x: f64, y: f64, z: f64, params: &A1, center: &A1) -> A1 {
    // as the torus is the level set of the signed distance function, the gradient is perpendicular to the level set, so the normal is simply the gradient.
    // it is pointing outward as the signed distance function is positive outside the torus and negative inside the torus

    // f = ( sqrt(x^2 + y^2) - R)^2 + z^2 - r^2 = 0

    // let rho = ((x - center[0]) * (x - center[0]) + (y - center[1]) * (y - center[1])).sqrt();
    // let major_radius = params[0];
    // let minor_radius = params[1];

    // let f_x = 2. * (x - center[0]) * (rho - major_radius) / rho;
    // let f_y = 2. * (y - center[1]) * (rho - major_radius) / rho;
    // let f_z = 2. * (z - center[2]); 

    // let norm_of_grad = 2. * minor_radius;   // only true if point is on the torus

    // let normal = A1::from_vec(vec![f_x, f_y, f_z]) / norm_of_grad;

    // normal
    
    // polar method
    let new_x = x - center[0];
    let new_y = y - center[1];
    let new_z = z - center[2];
    let major_radius = params[0];
    let minor_radius = params[1];

    let phi = libm::atan2(new_y, new_x);
    let rho = sqrt(new_x.powi(2) + new_y.powi(2));
    let cos_theta = (rho - major_radius) / minor_radius;
    let sin_theta = new_z / minor_radius;
    
    let normal = A1::from_vec(vec![cos_theta * libm::cos(phi), cos_theta * libm::sin(phi), sin_theta]);
    normal
    
    // let r1 = params[0];
    // let val = -(r1 - sqrt((x - center[0]).powi(2) + (y - center[1]).powi(2))) * ((x - center[0]).powi(2) + (y - center[1]).powi(2)).powf(-0.5);
    
    // let mut vector = A1::from_vec(vec![val, val, 1.]);
    // let point = A1::from_vec(vec![x, y, z]);
    
    // vector = 2. * (point - center) * vector;
    // vector = &vector / vector.l2_dist(&A1::zeros(3)).expect("cannot compute l2 norm");
    // vector
}

fn torus_xz_pseudo_signed_distance(x: f64, y: f64, z: f64, params: &A1, center: &A1) -> f64 {
    let r1 = params[0];
    let r2 = params[1];

    ((sqrt((x-center[0]).powi(2) + (z-center[2]).powi(2)) - r1).powi(2) + (y-center[1]).powi(2)).sqrt() - r2
}

fn torus_xz_normal(x: f64, y: f64, z: f64, params: &A1, center: &A1) -> A1 {
    let rho = ((x - center[0]) * (x - center[0]) + (z - center[2]) * (z - center[2])).sqrt();
    let major_radius = params[0];
    let minor_radius = params[1];

    let f_x = 2. * (x - center[0]) * (rho - major_radius) / rho;
    let f_z = 2. * (z - center[2]) * (rho - major_radius) / rho;
    let f_y = 2. * (y - center[1]); 

    let norm_of_grad = 2. * minor_radius;

    let normal = A1::from_vec(vec![f_x, f_y, f_z]) / norm_of_grad;

    normal
}


fn round_cone_pseudo_signed_distance(x: f64, y: f64, z: f64, params: &A1, center: &A1) -> f64 {
    let a = A1::from_vec(vec![params[0], params[1], params[2]]);
    let b = A1::from_vec(vec![params[3], params[4], params[5]]);
    let p = A1::from_vec(vec![x, y, z]) - center;
    let r1 = params[6];
    let r2 = params[7];

    let ba = b - &a;
    let l2 = ba.dot(&ba);
    let rr = r1 - r2;
    let a2 = l2 - rr * rr;
    let il2 = 1.0 / l2;

    let pa = p - &a;
    let y = (&pa).dot(&pa);
    let z = y - l2;
    let x2 = (l2*&pa - y*&ba).dot(&(l2*pa - y*ba));
    let y2 = y * y * l2;
    let z2 = z * z * l2;
    let k = sign(rr) * rr * rr * x2;

    if sign(z)*a2*z2 > k {
        return sqrt(x2 + z2) * il2 - r2;
    } else if sign(y) * a2 * y2 < k {
        return sqrt(x2 + y2)*il2 - r1;
    } else {
        return (sqrt(x2*a2*il2) + y*rr) * il2 - r1;
    }
}

fn cylinder_z_signed_distance(x: f64, y: f64, _z: f64, params: &A1, center: &A1) -> f64 {
    let r = params[0];  // radius of the cylinder

    let recentered_x =  x - center[0];
    let recentered_y =  y - center[1];

    return sqrt(recentered_x.powi(2) + recentered_y.powi(2)) - r;
}

fn cylinder_z_normal(x: f64, y: f64, _z: f64, _params: &A1, center: &A1) -> A1 {
    
    let recentered_x =  x - center[0];
    let recentered_y =  y - center[1];
    // let recentered_z =  z - center[2];

    let v = 2.0 * A1::from_vec(vec![recentered_x, recentered_y , 0.0]);
    let v_norm = v.l2_dist(&A1::zeros(3)).expect("cannot compute l2 norm");
    return v / v_norm;
}

fn cylinder_x_signed_distance(_x: f64, y: f64, z: f64, params: &A1, center: &A1) -> f64 {
    let r = params[0];  // radius of the cylinder

    let recentered_y =  y - center[1];
    let recentered_z =  z - center[2];

    return sqrt(recentered_y.powi(2) + recentered_z.powi(2)) - r;
}

fn cylinder_x_normal(_x: f64, y: f64, z: f64, _params: &A1, center: &A1) -> A1 {
    
    // let recentered_x =  x - center[0];
    let recentered_y =  y - center[1];
    let recentered_z =  z - center[2];

    let v = 2.0 * A1::from_vec(vec![0.0, recentered_y , recentered_z]);
    let v_norm = v.l2_dist(&A1::zeros(3)).expect("cannot compute l2 norm");
    return v / v_norm;
}

// --------------------- Capped cylinder (Pillbox shape thing) -----------------------------------
fn capped_cylinder_signed_distance(x: f64, y: f64, z: f64, params: &A1, center: &A1) -> f64 {
    let r = params[0];  // the radius of the cylinder
    let h = params[1];  // half the height of the cylinder part of the pillbox

    // orientation is with the cylinder parallel with the z-axis
    let recentered_x =  x - center[0];
    let recentered_y =  y - center[1];
    let recentered_z =  z - center[2];

    // if (z - center[2]).abs() > h, it is in the upper or lower half-sphere
    if recentered_z > h {
        return sqrt(recentered_x.powi(2) + recentered_y.powi(2) + (recentered_z - h).powi(2)) - r;
    } else if recentered_z < -h {
        return sqrt(recentered_x.powi(2) + recentered_y.powi(2) + (recentered_z + h).powi(2)) - r;
    } else { // it is in middle cylindrical part
        return cylinder_z_signed_distance(x, y, z, &A1::from_vec(vec![r]), center);
    }
}

fn capped_cylinder_normal(x: f64, y: f64, z: f64, params: &A1, center: &A1) -> A1 {
    let _r = params[0];  // the radius of the cylinder
    let h = params[1];  // half the height of the cylinder part of the pillbox

    let recentered_x =  x - center[0];
    let recentered_y =  y - center[1];
    let recentered_z =  z - center[2];

    let v;
    let v_norm;
    if recentered_z > h {
        v = 2.0 * A1::from_vec(vec![recentered_x, recentered_y , recentered_z - h]);
        v_norm = v.l2_dist(&A1::zeros(3)).expect("cannot compute l2 norm");
        return v / v_norm;
    } else if recentered_z < - h {
        v = 2.0 * A1::from_vec(vec![recentered_x, recentered_y , recentered_z + h]);
        v_norm = v.l2_dist(&A1::zeros(3)).expect("cannot compute l2 norm");
        return v / v_norm;
    } else {
        return cylinder_z_normal(x, y, z, params, center);
    }
}


// ----------- Intestine shape -------------------------
fn intestine_signed_distance(x: f64, y: f64, z: f64, params: &A1, center: &A1) -> f64 {
    let r = params[1];      // radius of cylinder (also the minor radius for torus)
    let major_radius = params[0];       
    let h = params[2];

    // orientation is with the cylinder parallel with the x-axis
    let recentered_x =  x - center[0];
    let recentered_z =  z - center[2];

    if recentered_x > h {   // right end
        if recentered_z > major_radius { // half sphere cap
            return sphere_pseudo_signed_distance(x, y, z, &A1::from_vec(vec![r]), &(center + A1::from_vec(vec![h, 0.0, 2.0 * major_radius])));
        } else {    // torus cap
            return torus_xz_pseudo_signed_distance(x, y, z, &A1::from_vec(vec![major_radius, r]), &(center + A1::from_vec(vec![h, 0.0, -major_radius])));
        }
    } else if recentered_x < -h {   // left end
        if recentered_z > - major_radius { // torus cap
            return torus_xz_pseudo_signed_distance(x, y, z, &A1::from_vec(vec![major_radius, r]), &(center + A1::from_vec(vec![-h, 0.0, major_radius])));
        } else {    // half sphere cap
            return sphere_pseudo_signed_distance(x, y, z, &A1::from_vec(vec![r]), &(center + A1::from_vec(vec![-h, 0.0, -2.0 * major_radius])));
        }
    } else {    // middle part, only cylinders
        if recentered_z > major_radius {  // top cylinder
            return cylinder_x_signed_distance(x, y, z, &A1::from_vec(vec![r]), &(center + A1::from_vec(vec![0.0, 0.0, 2.0 * major_radius])));
        } else if recentered_z < - major_radius { // bottom cylinder
            return cylinder_x_signed_distance(x, y, z, &A1::from_vec(vec![r]), &(center + A1::from_vec(vec![0.0, 0.0, - 2.0 * major_radius])));
        } else {    // middle cylinder
            return cylinder_x_signed_distance(x, y, z, &A1::from_vec(vec![r]), &(center + A1::from_vec(vec![0.0, 0.0, 0.0])));
        }
    }

}

fn intestine_normal(x: f64, y: f64, z: f64, params: &A1, center: &A1) -> A1 {
    let r = params[1];      // radius of cylinder (also the minor radius for torus)
    let major_radius = params[0];       
    let h = params[2];

    let recentered_x =  x - center[0];
    let recentered_z =  z - center[2];

    if recentered_x > h {   // right end
        if recentered_z > major_radius { // half sphere cap
            return sphere_normal(x, y, z, &A1::from_vec(vec![r]), &(center + A1::from_vec(vec![h, 0.0, 2.0 * major_radius])));
        } else {    // torus cap
            return torus_xz_normal(x, y, z, &A1::from_vec(vec![major_radius, r]), &(center + A1::from_vec(vec![h, 0.0, -major_radius])));
        }
    } else if recentered_x < -h {   // left end
        if recentered_z > - major_radius { // torus cap
            return torus_xz_normal(x, y, z, &A1::from_vec(vec![major_radius, r]), &(center + A1::from_vec(vec![-h, 0.0, major_radius])));
        } else {    // half sphere cap
            return sphere_normal(x, y, z, &A1::from_vec(vec![r]), &(center + A1::from_vec(vec![-h, 0.0, -2.0 * major_radius])));
        }
    } else {    // middle part, only cylinders
        if recentered_z > major_radius {  // top cylinder
            return cylinder_x_normal(x, y, z, &A1::from_vec(vec![r]), &(center + A1::from_vec(vec![0.0, 0.0, 2.0 * major_radius])));
        } else if recentered_z < - major_radius { // bottom cylinder
            return cylinder_x_normal(x, y, z, &A1::from_vec(vec![r]), &(center + A1::from_vec(vec![0.0, 0.0, - 2.0 * major_radius])));
        } else {    // middle cylinder
            return cylinder_x_normal(x, y, z, &A1::from_vec(vec![r]), &(center + A1::from_vec(vec![0.0, 0.0, 0.0])));
        }
    }
}

// ----------- S shape -------------------------
fn s_shape_signed_distance(x: f64, y: f64, z: f64, params: &A1, center: &A1) -> f64 {
    let r = params[1];      // radius of cylinder (also the minor radius for torus)
    let major_radius = params[0];       
    let h = params[2];

    // orientation is with the cylinder parallel with the x-axis
    let recentered_x =  x - center[0];
    let recentered_z =  z - center[2];

    if recentered_z > major_radius {    // upper third
        if recentered_x > h + major_radius {   // half sphere
            return sphere_pseudo_signed_distance(x, y, z, &A1::from_vec(vec![r]), &(center + A1::from_vec(vec![h + major_radius, 0.0, 2.0 * major_radius])));
        } else if recentered_x < -h {   // torus
            return torus_xz_pseudo_signed_distance(x, y, z, &A1::from_vec(vec![major_radius, r]), &(center + A1::from_vec(vec![-h, 0.0, major_radius])));
        } else {    // cylinder
            return cylinder_x_signed_distance(x, y, z, &A1::from_vec(vec![r]), &(center + A1::from_vec(vec![0.0, 0.0, 2.0 * major_radius])));
        }
    } else if recentered_z < - major_radius {   // lower third
        if recentered_x > h {   // torus
            return torus_xz_pseudo_signed_distance(x, y, z, &A1::from_vec(vec![major_radius, r]), &(center + A1::from_vec(vec![h, 0.0, -major_radius])));
        } else if recentered_x < -(h + major_radius) {  // sphere
            return sphere_pseudo_signed_distance(x, y, z, &A1::from_vec(vec![r]), &(center + A1::from_vec(vec![-(h+major_radius), 0.0, -2.0 * major_radius])));
        } else {
            return cylinder_x_signed_distance(x, y, z, &A1::from_vec(vec![r]), &(center + A1::from_vec(vec![0.0, 0.0, - 2.0 * major_radius])));
        }
    } else {    // middle third
        if recentered_x > h {   // lower torus
            return torus_xz_pseudo_signed_distance(x, y, z, &A1::from_vec(vec![major_radius, r]), &(center + A1::from_vec(vec![h, 0.0, -major_radius])));
        } else if recentered_x < -h {   // upper torus
            return torus_xz_pseudo_signed_distance(x, y, z, &A1::from_vec(vec![major_radius, r]), &(center + A1::from_vec(vec![-h, 0.0, major_radius])));
        } else {    // cylinder
            return cylinder_x_signed_distance(x, y, z, &A1::from_vec(vec![r]), &(center + A1::from_vec(vec![0.0, 0.0, 0.0])));
        }
    }
}

fn s_shape_normal(x: f64, y: f64, z: f64, params: &A1, center: &A1) -> A1 {
    let r = params[1];      // radius of cylinder (also the minor radius for torus)
    let major_radius = params[0];       
    let h = params[2];

    let recentered_x =  x - center[0];
    let recentered_z =  z - center[2];

    if recentered_z > major_radius {    // upper third
        if recentered_x > h + major_radius {   // half sphere
            return sphere_normal(x, y, z, &A1::from_vec(vec![r]), &(center + A1::from_vec(vec![h + major_radius, 0.0, 2.0 * major_radius])));
        } else if recentered_x < -h {   // torus
            return torus_xz_normal(x, y, z, &A1::from_vec(vec![major_radius, r]), &(center + A1::from_vec(vec![-h, 0.0, major_radius])));
        } else {    // cylinder
            return cylinder_x_normal(x, y, z, &A1::from_vec(vec![r]), &(center + A1::from_vec(vec![0.0, 0.0, 2.0 * major_radius])));
        }
    } else if recentered_z < - major_radius {   // lower third
        if recentered_x > h {   // torus
            return torus_xz_normal(x, y, z, &A1::from_vec(vec![major_radius, r]), &(center + A1::from_vec(vec![h, 0.0, -major_radius])));
        } else if recentered_x < -(h + major_radius) {  // sphere
            return sphere_normal(x, y, z, &A1::from_vec(vec![r]), &(center + A1::from_vec(vec![-(h+major_radius), 0.0, -2.0 * major_radius])));
        } else {
            return cylinder_x_normal(x, y, z, &A1::from_vec(vec![r]), &(center + A1::from_vec(vec![0.0, 0.0, - 2.0 * major_radius])));
        }
    } else {    // middle third
        if recentered_x > h {   // lower torus
            return torus_xz_normal(x, y, z, &A1::from_vec(vec![major_radius, r]), &(center + A1::from_vec(vec![h, 0.0, -major_radius])));
        } else if recentered_x < -h {   // upper torus
            return torus_xz_normal(x, y, z, &A1::from_vec(vec![major_radius, r]), &(center + A1::from_vec(vec![-h, 0.0, major_radius])));
        } else {    // cylinder
            return cylinder_x_normal(x, y, z, &A1::from_vec(vec![r]), &(center + A1::from_vec(vec![0.0, 0.0, 0.0])));
        }
    }
}


// utility functions
fn sign(x:f64) -> f64 {
    if x > 0.0 {
        return 1.0;
    } else if  x == 0.0 {
        return 0.0;
    } else {
        return -1.0;
    }
}