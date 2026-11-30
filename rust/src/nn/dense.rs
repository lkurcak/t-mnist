//! Dense layers: `Linear`, every output a weighted sum of every input, and
//! `Relu`, which keeps what's positive.

use super::{Layer, bound, draw};
use crate::matrix::{Matrix, axpy, mul, mul_nt, mul_tn_add};
use crate::rng::Rng;

/// `y = x w + b`, `w` `inputs` by `outputs`.
pub struct Linear {
    w: Matrix,
    b: Vec<f32>,
    dw: Matrix,
    db: Vec<f32>,
    /// The last batch `forward` was given.
    x: Matrix,
}

impl Linear {
    /// Weights, then biases, drawn in turn, row by row.
    pub fn new(inputs: usize, outputs: usize, rng: &mut Rng) -> Linear {
        let r = bound(inputs);
        let w = Matrix::from_vec(inputs, outputs, draw(inputs * outputs, r, rng));
        let b = draw(outputs, r, rng);
        Linear {
            w,
            b,
            dw: Matrix::zeros(inputs, outputs),
            db: vec![0.0; outputs],
            x: Matrix::zeros(0, inputs),
        }
    }

    /// `dw += xᵀ dy` and `db += dy`'s rows.
    fn add_gradients(&mut self, dy: &Matrix) {
        assert_eq!(
            dy.rows(),
            self.x.rows(),
            "a batch of another size than forward's"
        );
        mul_tn_add(&self.x, dy, &mut self.dw);
        dy.sum_rows(&mut self.db);
    }
}

impl Layer for Linear {
    fn inputs(&self) -> usize {
        self.w.rows()
    }

    fn forward(&mut self, x: Matrix) -> Matrix {
        let mut y = mul(&x, &self.w);
        y.add_row(&self.b);
        self.x = x;
        y
    }

    fn backward(&mut self, dy: Matrix) -> Matrix {
        self.add_gradients(&dy);
        mul_nt(&dy, &self.w)
    }

    fn learn(&mut self, dy: Matrix) {
        self.add_gradients(&dy);
    }

    fn step(&mut self, rate: f32) {
        let down = -rate;
        axpy(self.w.as_mut_slice(), down, self.dw.as_slice());
        axpy(&mut self.b, down, &self.db);
        self.dw.as_mut_slice().fill(0.0);
        self.db.fill(0.0);
    }
}

/// `max(x, 0)`, element by element.
pub struct Relu {
    width: usize,
    /// Where the last batch was more than 0.
    on: Vec<bool>,
}

impl Relu {
    pub fn new(width: usize) -> Relu {
        Relu {
            width,
            on: Vec::new(),
        }
    }
}

impl Layer for Relu {
    fn inputs(&self) -> usize {
        self.width
    }

    fn forward(&mut self, mut x: Matrix) -> Matrix {
        let s = x.as_mut_slice();
        self.on.resize(s.len(), false);
        for (v, on) in s.iter_mut().zip(&mut self.on) {
            *on = *v > 0.0;
            if !*on {
                *v = 0.0;
            }
        }
        x
    }

    fn backward(&mut self, mut dy: Matrix) -> Matrix {
        let s = dy.as_mut_slice();
        assert_eq!(
            s.len(),
            self.on.len(),
            "a batch of another size than forward's"
        );
        for (d, &on) in s.iter_mut().zip(&self.on) {
            if !on {
                *d = 0.0;
            }
        }
        dy
    }

    fn learn(&mut self, _dy: Matrix) {}

    fn step(&mut self, _rate: f32) {}
}
