use dual_numbers::{mat_vec_mul_dual_real};
use structures::{D1, D2, A1};


// map points from unit simplex to original triangle
pub(crate)  fn affine_transform(s: A1, mapping_matrix: &D2) -> D1 {
    let b =  mat_vec_mul_dual_real(mapping_matrix, &s);
    b
}