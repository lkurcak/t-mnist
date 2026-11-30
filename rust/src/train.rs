//! Training by minibatches, and testing.

use crate::idx::Set;
use crate::matrix::Matrix;
use crate::nn::Layer;
use crate::nn::loss::softmax_cross_entropy;
use crate::rng::Rng;

/// The rows of `set`'s images at `which`, as a batch, and their labels.
fn gather(set: &Set, which: &[usize]) -> (Matrix, Vec<u8>) {
    let mut x = Matrix::zeros(which.len(), set.images.cols());
    let mut labels = vec![0u8; which.len()];
    for (r, &j) in which.iter().enumerate() {
        x.row_mut(r).copy_from_slice(set.images.row(j));
        labels[r] = set.labels[j];
    }
    (x, labels)
}

/// One pass over `set` in an order `rng` shuffles, in batches of `size`,
/// each a step of `rate`. Gives the sum of every batch's loss, as `f64`s.
pub fn epoch(net: &mut dyn Layer, set: &Set, rng: &mut Rng, size: usize, rate: f32) -> f64 {
    let n = set.images.rows();
    let mut order: Vec<usize> = (0..n).collect();
    rng.shuffle(&mut order);
    let mut total = 0.0f64;
    for which in order.chunks(size) {
        let (x, y) = gather(set, which);
        assert_eq!(
            x.cols(),
            net.inputs(),
            "a network for another width of image"
        );
        let z = net.forward(x);
        let (loss, dz) = softmax_cross_entropy(&z, &y);
        total += loss as f64;
        net.learn(dz);
        net.step(rate);
    }
    total
}

/// How many of `set`'s images `net` labels right, in batches of `size`.
pub fn correct(net: &mut dyn Layer, set: &Set, size: usize) -> usize {
    let n = set.images.rows();
    let cols = set.images.cols();
    let mut right = 0;
    let mut start = 0;
    while start < n {
        let end = (start + size).min(n);
        let mut x = Matrix::zeros(end - start, cols);
        x.as_mut_slice()
            .copy_from_slice(&set.images.as_slice()[start * cols..end * cols]);
        assert_eq!(
            x.cols(),
            net.inputs(),
            "a network for another width of image"
        );
        let z = net.forward(x);
        for r in 0..z.rows() {
            if z.argmax(r) == set.labels[start + r] as usize {
                right += 1;
            }
        }
        start = end;
    }
    right
}
