use ndarray::{concatenate, s, Axis};

use structures::utils::{diff, find, sort, sort_and_output_indices, unique_output_indices};
use crate::{A1, I2};

// compute element connectivities from element indices
pub(crate) fn mk2t(faces: &I2) -> (I2, I2) {
    let nt = faces.shape()[0];
    let dim = faces.shape()[1] - 1;

    let edges = concatenate(Axis(0), &[
        faces.slice(s![.., 1..]).view(),
        faces.slice(s![.., ..;-2]).view(), 
        faces.slice(s![.., ..2]).view()
    ]).expect("could not concatenate in mk2t.");

    //construct ts
    let row1 = A1::range(0., nt as f64, 1.);
    let row1 = row1.to_shape((1, nt)).expect("unable to change from A1 to A2");
    let row1 = concatenate(Axis(1), &[row1.view(), row1.view(), row1.view()]).expect("cannot concatenate in mk2t");

    let mut row2 = I2::from_elem((1, nt), 0);
    for k in 1..3 {
        let temp = I2::from_elem((1, nt), k);
        row2 = concatenate(Axis(1), &[row2.view(), temp.view()]).expect("cannot concatenate in mk2t");
    }
    let row1 = row1.mapv(|v| v as usize);    
    let mut ts = concatenate(Axis(0), &[row1.view(), row2.view()]).expect("cannot concatenate in mk2t").t().to_owned();

    let edges = sort(edges);
    let jx = unique_output_indices(&edges);

    let (jx, ix) = sort_and_output_indices(jx);
    
    let ts_temp = ts.clone();
    
    // permute rows of ts
    for k in 0..ts.shape()[0] {
        ts.slice_mut(s![k,..]).assign(&ts_temp.slice(s![ix[k], ..]).to_owned());
    }
    let ix = find(&diff(&jx), 0);

    // construct ts1 and ts2 
    let mut ts1 = I2::zeros((ix.shape()[0], ts.shape()[1]));
    let mut ts2 = I2::zeros((ix.shape()[0], ts.shape()[1]));
    for i in 0..ix.dim() {
        ts1.slice_mut(s![i, ..]).assign(&ts.slice(s![ix[i], ..]).to_owned());
        ts2.slice_mut(s![i, ..]).assign(&ts.slice(s![ix[i] + 1, ..]).to_owned());
    }

    // construct t2t and t2n
    let mut t2t = I2::zeros((nt, dim + 1));
    let mut t2n = I2::zeros((nt, dim + 1));

    for i in 0..ts1.shape()[0] {
        t2t[[ts1[[i, 0]], ts1[[i, 1]]]] = ts2[[i, 0]];
        t2n[[ts1[[i, 0]], ts1[[i, 1]]]] = ts2[[i, 1]];

        t2t[[ts2[[i, 0]], ts2[[i, 1]]]] = ts1[[i, 0]];
        t2n[[ts2[[i, 0]], ts2[[i, 1]]]] = ts1[[i, 1]];
    }
    (t2t, t2n)
}