use std::collections::HashMap;

use ndarray::s;

use crate::{A1, A2, A3};

use super::marching_cubes_tables::{CORNERS, EDGE_CONNECTION, EDGE_TABLE, TRIANGLE_TABLE};

#[derive(Debug)]
struct Voxel {
    position: A1,
    value: f64,
}

impl Voxel {
    fn new(x: f64, y: f64, z: f64, value: f64) -> Voxel {
        Voxel { position: A1::from_vec(vec![x, y, z]), value }
    }

    fn get_position(&self) -> A1 {
        self.position.clone()
    }
}

// marching cubes algorithm
pub(crate) fn marching_cubes(x_vals: A3, y_vals: A3, z_vals: A3, voxel_vals: A3, iso_value: f64) -> Vec<A2> {
    let (nx, ny, nz) = x_vals.dim();
    let mut vertices: Vec<A2> = Vec::new();

    // iterate through (march through) the grid
    for x in 0..nx - 1 {
        for y in 0..ny - 1 {
            for z in 0..nz - 1 {
                // get the 8 vertices of the cube
                let mut cube = Vec::new();
                for i in 0..8 {
                    let x_index = x + CORNERS[i][0];
                    let y_index = y + CORNERS[i][1];
                    let z_index = z + CORNERS[i][2];

                    cube.push(Voxel::new(   x_vals[[x_index, y_index, z_index]], 
                                            y_vals[[x_index, y_index, z_index]], 
                                            z_vals[[x_index, y_index, z_index]], 
                                        voxel_vals[[x_index, y_index, z_index]]));
                }

                // calculate the cube index based on the voxel values
                let mut cube_index = 0;
                for i in 0..8 {
                    if cube[i].value <= iso_value {
                        cube_index |= 1 << i;
                    }
                }

                let edge_flags = EDGE_TABLE[cube_index];

                if edge_flags != 0 {
                    // find the vertices where the surface intersects the cube
                    let mut vertex_list = HashMap::new();
                    for edge in 0..12 {
                        if (edge_flags & (1 << edge)) != 0 {
                            let [v1, v2] = EDGE_CONNECTION[edge];
                            let position = interpolate_vertex(&cube[v1 as usize], &cube[v2 as usize], iso_value);
                            vertex_list.insert(edge, position);
                        }
                    }

                    // create the triangles
                    let triangle_indices = TRIANGLE_TABLE[cube_index];
                    let mut i = 0;
                    while TRIANGLE_TABLE[cube_index][i] != -1 {
                        let mut triangle_nodes = A2::zeros((3, 3));
                        for k in 0..3 {
                            let position = vertex_list.get(&(triangle_indices[i + k] as usize)).unwrap();
                            triangle_nodes.slice_mut(s![..,k]).assign(position);
                        }
                        vertices.push(triangle_nodes);
                        i += 3;
                    }
                }
            }
        }
    }
    vertices
}


// linear interpolation to find the position of the vertex
fn interpolate_vertex(v1: &Voxel, v2: &Voxel, iso_value: f64) -> A1 {
    let t = (iso_value - v1.value) / (v2.value - v1.value);
    let result = v1.get_position() * (1. - t) + v2.get_position() * t;
    result
}
