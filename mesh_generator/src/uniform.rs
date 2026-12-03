use crate::{A1, A2};

pub(crate) fn h_uniform(list_of_nodes: &A2) -> A1 {
    let h = A1::from_elem(list_of_nodes.shape()[0], 1.0);
    h
}