//! Losses: what a network's outputs cost, and their gradient.

use crate::matrix::Matrix;

/// The softmax cross-entropy of each row of `logits` against its label,
/// summed over the rows, and its gradient divided by the rows.
pub fn softmax_cross_entropy(logits: &Matrix, labels: &[u8]) -> (f32, Matrix) {
    assert_eq!(logits.rows(), labels.len());
    let mut d = Matrix::zeros(logits.rows(), logits.cols());
    let scale = 1.0 / logits.rows() as f32;
    let mut loss = 0.0f32;
    for ((z, g), &y) in logits.row_iter().zip(d.row_iter_mut()).zip(labels) {
        let y = y as usize;
        assert!(y < z.len(), "a label that isn't one of the outputs");
        let mut m = z[0];
        for &v in &z[1..] {
            if v > m {
                m = v;
            }
        }
        let mut s = 0.0f32;
        for (g, &v) in g.iter_mut().zip(z) {
            let e = exp(v - m);
            *g = e;
            s += e;
        }
        loss += ln(s) - (z[y] - m);
        for (j, g) in g.iter_mut().enumerate() {
            let p = *g / s;
            *g = if j == y { (p - 1.0) * scale } else { p * scale };
        }
    }
    (loss, d)
}

fn exp(x: f32) -> f32 {
    (x as f64).exp() as f32
}

fn ln(x: f32) -> f32 {
    (x as f64).ln() as f32
}
