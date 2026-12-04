//! Layers over images: `Conv2d`, a convolution, `MaxPool2d`, the greatest
//! of each 2 by 2, and `MeanPool`, each channel's mean.
//!
//! An image is a row of a batch, laid out as PyTorch lays it out: `c`
//! channels, each a plane of `h` by `w` pixels, row by row, so channel
//! `ch`'s pixel at row `y`, column `x` is at `(ch * h + y) * w + x`.

use std::ops::Range;

use super::{Layer, bound, draw};
use crate::matrix::{Matrix, add, axpy, mul, mul_nt};
use crate::rng::Rng;

/// The columns `ox` of an output row `ow` wide whose pixel `kx` across in
/// the kernel is in the input, `w` wide past `pad` zeros: `pad <= ox + kx <
/// w + pad`. `None` if there are none.
fn inside(ow: usize, w: usize, pad: usize, kx: usize) -> Option<Range<usize>> {
    let lo = pad.saturating_sub(kx);
    let hi = (w + pad).saturating_sub(kx).min(ow);
    (lo < hi).then_some(lo..hi)
}

/// A convolution, stride 1, with `pad` zeros past each edge, worked out an
/// image at a time as a product: the weights, `out` by `c * k * k`
/// (PyTorch's `weight.view(out, -1)`), times the image's patches (im2col),
/// a row for each weight of an output channel and a column for each output
/// pixel.
pub struct Conv2d {
    h: usize,
    w: usize,
    c: usize,
    k: usize,
    pad: usize,
    oh: usize,
    ow: usize,
    weights: Matrix,
    b: Vec<f32>,
    dw: Matrix,
    db: Vec<f32>,
    /// Each image's patches, of the last batch.
    patches: Vec<Matrix>,
}

impl Conv2d {
    /// From `c` channels `h` by `w` to `out` channels, by a kernel `k` by
    /// `k`. Its weights are drawn within `bound(c * k * k)`, row by row,
    /// then its biases.
    pub fn new(
        h: usize,
        w: usize,
        c: usize,
        out: usize,
        k: usize,
        pad: usize,
        rng: &mut Rng,
    ) -> Conv2d {
        Conv2d::make(h, w, c, out, k, pad, false, rng)
    }

    /// As `new`, but its weights are drawn within `he(c * k * k)`.
    pub fn he(
        h: usize,
        w: usize,
        c: usize,
        out: usize,
        k: usize,
        pad: usize,
        rng: &mut Rng,
    ) -> Conv2d {
        Conv2d::make(h, w, c, out, k, pad, true, rng)
    }

    #[allow(clippy::too_many_arguments)]
    fn make(
        h: usize,
        w: usize,
        c: usize,
        out: usize,
        k: usize,
        pad: usize,
        he: bool,
        rng: &mut Rng,
    ) -> Conv2d {
        assert!(
            k > 0 && k <= h + 2 * pad && k <= w + 2 * pad,
            "a kernel that doesn't fit"
        );
        let size = c * k * k;
        let r = bound(size);
        let wr = if he { super::he(size) } else { r };
        let weights = Matrix::from_vec(out, size, draw(out * size, wr, rng));
        let b = draw(out, r, rng);
        Conv2d {
            h,
            w,
            c,
            k,
            pad,
            oh: h + 2 * pad - k + 1,
            ow: w + 2 * pad - k + 1,
            weights,
            b,
            dw: Matrix::zeros(out, size),
            db: vec![0.0; out],
            patches: Vec::new(),
        }
    }

    fn out(&self) -> usize {
        self.weights.rows()
    }

    /// `img`'s patches: row `(ch * k + ky) * k + kx`, column `oy * ow + ox`
    /// is channel `ch`'s pixel at row `oy + ky - pad`, column `ox + kx -
    /// pad`, or 0 past the edge.
    fn patches_of(&self, img: &[f32]) -> Matrix {
        let (h, w, k, pad, oh, ow) = (self.h, self.w, self.k, self.pad, self.oh, self.ow);
        let mut m = Matrix::zeros(self.c * k * k, oh * ow);
        for (ch, plane) in img.chunks_exact(h * w).enumerate() {
            for ky in 0..k {
                for kx in 0..k {
                    let row = m.row_mut((ch * k + ky) * k + kx);
                    let Some(r) = inside(ow, w, pad, kx) else {
                        continue;
                    };
                    let from = r.start + kx - pad;
                    for oy in 0..oh {
                        let y = oy + ky;
                        if y >= pad && y - pad < h {
                            let src = &plane[(y - pad) * w..][..w];
                            let dst = &mut row[oy * ow..][..ow];
                            dst[r.clone()].copy_from_slice(&src[from..from + r.len()]);
                        }
                    }
                }
            }
        }
        m
    }

    /// Image `n`'s gradient, `out` by `oh * ow`.
    fn gradient(&self, dy: &Matrix, n: usize) -> Matrix {
        Matrix::from_vec(self.out(), self.oh * self.ow, dy.row(n).to_vec())
    }
}

/// Adds the image's `g pᵀ` to `dw`, each element of it added in order from
/// 0, by transposing `p` and multiplying; and to each bias's gradient, the
/// sum of its channel's, in order from 0.
fn gradients_of(dw: &mut Matrix, db: &mut [f32], g: &Matrix, p: &Matrix) {
    let t = mul_nt(g, p);
    add(dw.as_mut_slice(), t.as_slice());
    for (d, row) in db.iter_mut().zip(g.row_iter()) {
        let mut s = 0.0f32;
        for &v in row {
            s += v;
        }
        *d += s;
    }
}

impl Layer for Conv2d {
    fn inputs(&self) -> usize {
        self.c * self.h * self.w
    }

    fn forward(&mut self, x: Matrix) -> Matrix {
        let mut y = Matrix::zeros(x.rows(), self.out() * self.oh * self.ow);
        self.patches.clear();
        for (img, out) in x.row_iter().zip(y.row_iter_mut()) {
            let p = self.patches_of(img);
            let mut z = mul(&self.weights, &p);
            for (row, &bias) in z.row_iter_mut().zip(&self.b) {
                for v in row {
                    *v += bias;
                }
            }
            out.copy_from_slice(z.as_slice());
            self.patches.push(p);
        }
        y
    }

    fn backward(&mut self, dy: Matrix) -> Matrix {
        assert_eq!(
            dy.rows(),
            self.patches.len(),
            "a batch of another size than forward's"
        );
        let (h, w, k, pad, oh, ow) = (self.h, self.w, self.k, self.pad, self.oh, self.ow);
        let wt = self.weights.transpose();
        let mut dx = Matrix::zeros(dy.rows(), self.inputs());
        for n in 0..dy.rows() {
            let g = self.gradient(&dy, n);
            gradients_of(&mut self.dw, &mut self.db, &g, &self.patches[n]);
            // The patches' gradient, wᵀ g, added back where each came from.
            let dp = mul(&wt, &g);
            for (ch, plane) in dx.row_mut(n).chunks_exact_mut(h * w).enumerate() {
                for ky in 0..k {
                    for kx in 0..k {
                        let row = dp.row((ch * k + ky) * k + kx);
                        let Some(r) = inside(ow, w, pad, kx) else {
                            continue;
                        };
                        let to = r.start + kx - pad;
                        for oy in 0..oh {
                            let y = oy + ky;
                            if y >= pad && y - pad < h {
                                let src = &row[oy * ow..][..ow];
                                let dst = &mut plane[(y - pad) * w..][..w];
                                add(&mut dst[to..to + r.len()], &src[r.clone()]);
                            }
                        }
                    }
                }
            }
        }
        dx
    }

    fn learn(&mut self, dy: Matrix) {
        assert_eq!(
            dy.rows(),
            self.patches.len(),
            "a batch of another size than forward's"
        );
        for n in 0..dy.rows() {
            let g = self.gradient(&dy, n);
            gradients_of(&mut self.dw, &mut self.db, &g, &self.patches[n]);
        }
    }

    fn step(&mut self, rate: f32) {
        let down = -rate;
        axpy(self.weights.as_mut_slice(), down, self.dw.as_slice());
        axpy(&mut self.b, down, &self.db);
        self.dw.as_mut_slice().fill(0.0);
        self.db.fill(0.0);
    }
}

/// The greatest of each 2 by 2 pixels, channel by channel: `h` by `w`
/// becomes `h / 2` by `w / 2`. Of several greatest, the first in the order
/// (0, 0), (0, 1), (1, 0), (1, 1) gets the gradient.
pub struct MaxPool2d {
    h: usize,
    w: usize,
    c: usize,
    /// Where in its image each output of the last batch came from.
    from: Vec<usize>,
    batch: usize,
}

impl MaxPool2d {
    pub fn new(h: usize, w: usize, c: usize) -> MaxPool2d {
        MaxPool2d {
            h,
            w,
            c,
            from: Vec::new(),
            batch: 0,
        }
    }
}

impl Layer for MaxPool2d {
    fn inputs(&self) -> usize {
        self.c * self.h * self.w
    }

    fn forward(&mut self, x: Matrix) -> Matrix {
        let (h, w) = (self.h, self.w);
        let (oh, ow) = (h / 2, w / 2);
        let mut y = Matrix::zeros(x.rows(), self.c * oh * ow);
        self.from.clear();
        for (img, out) in x.row_iter().zip(y.row_iter_mut()) {
            let planes = img.chunks_exact(h * w).zip(out.chunks_exact_mut(oh * ow));
            for (ch, (plane, dst)) in planes.enumerate() {
                for oy in 0..oh {
                    for ox in 0..ow {
                        let p00 = 2 * oy * w + 2 * ox;
                        let mut best = p00;
                        for p in [p00 + 1, p00 + w, p00 + w + 1] {
                            if plane[p] > plane[best] {
                                best = p;
                            }
                        }
                        dst[oy * ow + ox] = plane[best];
                        self.from.push(ch * h * w + best);
                    }
                }
            }
        }
        self.batch = x.rows();
        y
    }

    fn backward(&mut self, dy: Matrix) -> Matrix {
        assert_eq!(
            dy.rows(),
            self.batch,
            "a batch of another size than forward's"
        );
        let mut dx = Matrix::zeros(dy.rows(), self.inputs());
        let mut from = self.from.iter();
        for (g, img) in dy.row_iter().zip(dx.row_iter_mut()) {
            for &v in g {
                img[*from.next().expect("a batch of another size")] = v;
            }
        }
        dx
    }

    fn learn(&mut self, _dy: Matrix) {}

    fn step(&mut self, _rate: f32) {}
}

/// Each channel's mean: its pixels' sum, in order from 0, over `h * w`.
pub struct MeanPool {
    h: usize,
    w: usize,
    c: usize,
}

impl MeanPool {
    pub fn new(h: usize, w: usize, c: usize) -> MeanPool {
        MeanPool { h, w, c }
    }
}

impl Layer for MeanPool {
    fn inputs(&self) -> usize {
        self.c * self.h * self.w
    }

    fn forward(&mut self, x: Matrix) -> Matrix {
        let pixels = self.h * self.w;
        let count = pixels as f32;
        let mut y = Matrix::zeros(x.rows(), self.c);
        for (img, out) in x.row_iter().zip(y.row_iter_mut()) {
            for (o, plane) in out.iter_mut().zip(img.chunks_exact(pixels)) {
                let mut s = 0.0f32;
                for &v in plane {
                    s += v;
                }
                *o = s / count;
            }
        }
        y
    }

    fn backward(&mut self, dy: Matrix) -> Matrix {
        let pixels = self.h * self.w;
        let count = pixels as f32;
        let mut dx = Matrix::zeros(dy.rows(), self.inputs());
        for (g, img) in dy.row_iter().zip(dx.row_iter_mut()) {
            for (&v, plane) in g.iter().zip(img.chunks_exact_mut(pixels)) {
                plane.fill(v / count);
            }
        }
        dx
    }

    fn learn(&mut self, _dy: Matrix) {}

    fn step(&mut self, _rate: f32) {}
}
