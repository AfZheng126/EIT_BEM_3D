use ndarray::s;
use ndarray_stats::DeviationExt;

use structures::utils::cross_product;
use crate::{A1, A2, I1, I2};

fn calculate_triangle_normal(x: A1, y:A1, z:A1) -> A1 {
    let d1 = &y - &x;
    let d2 = &z - &x;
    let cross = cross_product(&d1, &d2);
    let norm = cross.l2_dist(&A1::zeros(3)).expect("unable to compute l2 norm");
    cross / norm
}

// not sure what this is calculating
fn triangle_qual3(node1: &A1, node2: &A1, node3: &A1) -> f64 {
    let d12 = node2 - node1;
    let d13 = node3 - node1;
    let d23 = node3 - node2;
    let n = cross_product(&d12, &d13);
    let volume = n.l2_dist(&A1::zeros(3)).unwrap() / 2.;
    let den = d12.dot(&d12) + d13.dot(&d13) + d23.dot(&d23);
    6.928203230275509 * volume / den
}

pub(crate) fn update_triangles(nodes: &A2, mut triangles: I2, mut t2t: I2, mut t2n: I2) -> (I2, I2, I2) {
    // update the sides of the triangles, the nodes do not move, and we do not add new triangles

    // constants
    let mod3x1 = I1::from_vec(vec![1, 2, 0]);
    let mod3x2 = I1::from_vec(vec![2, 0, 1]);
    
    let number_of_triangles = triangles.shape()[0]; // nt
    // iterate through triangles
    for t1 in 0..number_of_triangles {
        for n1 in 0..3 {
            let t2 = t2t[[t1, n1]];
            if t2 >= (0 as usize) {
                // find old nodes
                let old_node_1_ids = triangles.slice(s![t1,..]).to_owned();
                let node_old_11 = nodes.slice(s![old_node_1_ids[0] - 1, ..]).to_owned();
                let node_old_12 = nodes.slice(s![old_node_1_ids[1] - 1, ..]).to_owned();
                let node_old_13 = nodes.slice(s![old_node_1_ids[2] - 1, ..]).to_owned();
                let q1 = triangle_qual3(&node_old_11, &node_old_12, &node_old_13);

                // find old nodes
                let old_node_2_ids = triangles.slice(s![t2,..]).to_owned();
                let node_old_21 = nodes.slice(s![old_node_2_ids[0] - 1, ..]).to_owned();
                let node_old_22 = nodes.slice(s![old_node_2_ids[1] - 1, ..]).to_owned();
                let node_old_23 = nodes.slice(s![old_node_2_ids[2] - 1, ..]).to_owned();
                let q2 = triangle_qual3(&node_old_21, &node_old_22, &node_old_23);

                let min_q_old = q1.min(q2);
                if min_q_old < 0.9 {
                    let n2 = t2n[[t1, n1]];
                    let tix11 = mod3x1[n1];
                    let tix12 = mod3x2[n1];
                    let tix21 = mod3x1[n2];
                    let tix22 = mod3x2[n2];

                    let mut new_triangle = I2::from_shape_vec((2, 3), vec![
                        triangles[[t1, 0]], triangles[[t1, 1]], triangles[[t1, 2]],
                        triangles[[t2, 0]], triangles[[t2, 1]], triangles[[t2, 2]]
                    ]).expect("dimensions wrong when creating new triangle when updating triangles");

                    // swap edge
                    new_triangle[[0, tix12]] = new_triangle[[1, n2]];
                    new_triangle[[1, tix22]] = new_triangle[[0, n1]];

                    // find q3 and q4
                    let new_node_1_ids = new_triangle.slice(s![0 as usize,..]).to_owned();
                    let node_new_11 = nodes.slice(s![new_node_1_ids[0] - 1, ..]).to_owned();
                    let node_new_12 = nodes.slice(s![new_node_1_ids[1] - 1, ..]).to_owned();
                    let node_new_13 = nodes.slice(s![new_node_1_ids[2] - 1, ..]).to_owned();
                    let q3 = triangle_qual3(&node_new_11, &node_new_12, &node_new_13);

                    let new_node_2_ids = new_triangle.slice(s![1 as usize,..]).to_owned();
                    let node_new_21 = nodes.slice(s![new_node_2_ids[0] - 1, ..]).to_owned();
                    let node_new_22 = nodes.slice(s![new_node_2_ids[1] - 1, ..]).to_owned();
                    let node_new_23 = nodes.slice(s![new_node_2_ids[2] - 1, ..]).to_owned();
                    let q4 = triangle_qual3(&node_new_21, &node_new_22, &node_new_23);
                    
                    let min_q_new = q3.min(q4);
                    if min_q_new > min_q_old + 0.025 {
                        // compute triangle normals of the 4 triangles
                        let normal1 = calculate_triangle_normal(node_old_11, node_old_12, node_old_13);
                        let normal2 = calculate_triangle_normal(node_old_21, node_old_22, node_old_23);
                        let normal3 = calculate_triangle_normal(node_new_11, node_new_12, node_new_13);
                        let normal4 = calculate_triangle_normal(node_new_21, node_new_22, node_new_23);
                        let flip = (normal1.dot(&normal2) > 0.0) && (normal3.dot(&normal4) > 0.0);
                        if flip {
                            // insert new triangles (the total number of triangles never change)
                            triangles.slice_mut(s![t1,..]).assign(&new_triangle.slice(s![0,..]));
                            triangles.slice_mut(s![t2,..]).assign(&new_triangle.slice(s![1,..]));

                            // update t2t and t2n
                            let nbt = t2t[[t2, tix21]];
                            let nbn = t2n[[t2, tix21]];
                            t2t[[t1, n1]] = nbt;
                            t2n[[t1, n1]] = nbn;
                            if nbt > 0 {
                                t2t[[nbt, nbn]] = t1;
                                t2n[[nbt, nbn]] = n1;
                            }

                            let nbt = t2t[[t1, tix11]];
                            let nbn = t2n[[t1, tix11]];
                            t2t[[t2, n2]] = nbt;
                            t2n[[t2, n2]] = nbn;
                            if nbt > 0 {
                                t2t[[nbt, nbn]] = t2;
                                t2n[[nbt, nbn]] = n2;
                            }

                            t2t[[t1, tix11]] = t2;
                            t2n[[t1, tix11]] = tix21;
                            t2t[[t2, tix21]] = t1;
                            t2n[[t2, tix21]] = tix11;
                        }
                    }
                }
            }
        }
    }
    (triangles, t2t, t2n)
}