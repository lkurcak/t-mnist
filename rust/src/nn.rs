//! Neural networks: layers, each with its forward pass and its backward one
//! written out, and models made of them.

pub mod conv;
pub mod dense;
pub mod loss;

use crate::matrix::{Matrix, add};
use crate::rng::Rng;

/// A layer of a network, or several in a row. A batch is a matrix with a
/// row per example.
pub trait Layer {
    /// How many values each row it takes has.
    fn inputs(&self) -> usize;

    /// What it makes of `x`, a row for each of `x`'s. Keeps what its
    /// backward pass needs.
    fn forward(&mut self, x: Matrix) -> Matrix;

    /// The gradient with respect to the last batch `forward` was given,
    /// from `dy`, the gradient with respect to what it made. Adds each
    /// weight's gradient to what it has.
    fn backward(&mut self, dy: Matrix) -> Matrix;

    /// What `backward` does to the weights' gradients, without the gradient
    /// of what it was given: for a network's first layer, whose input is
    /// the data.
    fn learn(&mut self, dy: Matrix) {
        self.backward(dy);
    }

    /// `w + (-rate) * dw` for every weight, then every gradient 0 again.
    fn step(&mut self, rate: f32);
}

/// Layers in a row.
pub struct Seq(pub Vec<Box<dyn Layer>>);

/// `seq![a, b, ..]`: a `Seq` of those layers.
macro_rules! seq {
    ($($layer:expr),+ $(,)?) => {
        $crate::nn::Seq(vec![$(Box::new($layer) as Box<dyn $crate::nn::Layer>),+])
    };
}
pub(crate) use seq;

impl Layer for Seq {
    fn inputs(&self) -> usize {
        self.0[0].inputs()
    }

    fn forward(&mut self, x: Matrix) -> Matrix {
        self.0.iter_mut().fold(x, |x, l| l.forward(x))
    }

    fn backward(&mut self, dy: Matrix) -> Matrix {
        self.0.iter_mut().rev().fold(dy, |dy, l| l.backward(dy))
    }

    fn learn(&mut self, dy: Matrix) {
        let (first, rest) = self.0.split_first_mut().expect("an empty Seq");
        let dh = rest.iter_mut().rev().fold(dy, |dy, l| l.backward(dy));
        first.learn(dh);
    }

    fn step(&mut self, rate: f32) {
        for l in &mut self.0 {
            l.step(rate);
        }
    }
}

/// `x + a(x)`, a residual network's block.
pub struct Residual<L>(pub L);

impl<L: Layer> Layer for Residual<L> {
    fn inputs(&self) -> usize {
        self.0.inputs()
    }

    fn forward(&mut self, x: Matrix) -> Matrix {
        let skip = x.clone();
        let mut y = self.0.forward(x);
        add(y.as_mut_slice(), skip.as_slice());
        y
    }

    fn backward(&mut self, dy: Matrix) -> Matrix {
        let mut dx = self.0.backward(dy.clone());
        add(dx.as_mut_slice(), dy.as_slice());
        dx
    }

    fn step(&mut self, rate: f32) {
        self.0.step(rate);
    }
}

/// A value from `-bound` up to `bound`: `u` is the next number's top 24
/// bits over 2^24 (exact), and `u + u - 1` is exact, so it's one rounding.
pub fn uniform(rng: &mut Rng, bound: f32) -> f32 {
    const TWO_TO_MINUS_24: f32 = 1.0 / 16_777_216.0;
    let u = (rng.next_u64() >> 40) as f32 * TWO_TO_MINUS_24;
    (u + u - 1.0) * bound
}

/// PyTorch's bound for a layer's weights and biases: `1 / sqrt(fan_in)`.
pub fn bound(fan_in: usize) -> f32 {
    1.0 / (fan_in as f32).sqrt()
}

/// Kaiming He's bound, for a layer whose output goes through a ReLU:
/// `sqrt(6 / fan_in)`, the division, then the root.
pub fn he(fan_in: usize) -> f32 {
    (6.0 / fan_in as f32).sqrt()
}

/// `n` values from `uniform(bound)`, in turn.
fn draw(n: usize, bound: f32, rng: &mut Rng) -> Vec<f32> {
    (0..n).map(|_| uniform(rng, bound)).collect()
}
