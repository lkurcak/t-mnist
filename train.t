//! Training by minibatches, and testing.

use alloc::list::List;
use matrix::Matrix;
use nn::Layer;
use nn::loss::softmax_cross_entropy;
use rand::Rng;

use crate::idx::Set;

/// The rows of `set`'s images at `which`, as a batch, and their labels.
fn gather(
    set: &Set,
    which: &[{ j: usize | j < set.images.rows() }],
) -> (
    { x: Matrix<f32> | x.rows() == which.len() && x.cols() == set.images.cols() },
    { l: List<u8> | l.len() == which.len() },
) with {alloc, panic} {
    let mut x = Matrix::zeros(which.len(), set.images.cols());
    let mut labels = List::filled(which.len(), 0u8);
    for r in 0..which.len() {
        let j = which[r];
        x.row_mut(r).copy_from_slice(set.images.row(j));
        labels[r] = set.labels[j];
    }
    (x, labels)
}

/// The lesser of `a` and `b`.
fn min(a: usize, b: usize) -> { m: usize | m <= a && m <= b && (m == a || m == b) } with {} {
    if a < b { a } else { b }
}

/// One pass over `set`, in an order `rng` shuffles, in batches of `size`
/// (the last one smaller, if `size` doesn't divide the set), each a step
/// of `rate` down the gradient of the batch's mean loss. Gives the sum of
/// every example's loss, each batch's added as an `f64`.
pub fn epoch<L: Layer<Num = f32>>(
    net: &mut L,
    set: &Set,
    rng: &mut Rng,
    size: { s: usize | s > 0 },
    rate: f32,
) -> f64 with {alloc, panic} {
    let n = set.images.rows();
    // Each example once, by its index, which the list's type says is in
    // range, so taking it needs no check.
    let mut order: List<{ i: usize | i < n }> = List::with_capacity(n);
    let mut i: usize = 0;
    while i < n invariant order.len() == i && i <= n {
        order.push(i);
        i = i + 1;
    }
    rng.shuffle(order.as_mut_slice());
    let mut total: f64 = 0.0;
    let mut start: usize = 0;
    while start < n invariant order.len() == n {
        let end = min(start + size, n);
        let (x, y) = gather(set, order.slice(start..end));
        if x.cols() != net.inputs() {
            panic("a network for another width of image");
        }
        let z = net.forward(x);
        let (loss, dz) = softmax_cross_entropy(&z, y.as_slice());
        total = total + loss as f64;
        net.learn(dz);
        net.step(rate);
        start = end;
    }
    total
}

/// How many of `set`'s images `net` labels right, the greatest of its
/// outputs the label, in batches of `size`.
pub fn correct<L: Layer<Num = f32>>(net: &mut L, set: &Set, size: { s: usize | s > 0 }) -> usize
with {alloc, panic}
{
    let n = set.images.rows();
    let mut right: usize = 0;
    let mut start: usize = 0;
    while start < n {
        let end = min(start + size, n);
        let mut x = Matrix::zeros(end - start, set.images.cols());
        x.as_mut_slice().copy_from_slice(set.images.as_slice().slice(
            start * set.images.cols()..end * set.images.cols(),
        ));
        if x.cols() != net.inputs() {
            panic("a network for another width of image");
        }
        let z = net.forward(x);
        for r in 0..z.rows() {
            if z.argmax(r) == set.labels[start + r] as usize {
                right = right + 1;
            }
        }
        start = end;
    }
    right
}
