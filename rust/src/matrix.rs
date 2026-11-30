//! Row-major `f32` matrices and the products a network needs. Every
//! element of a product is a sum in order, `k` from 0 up, each product
//! rounded and then each sum: the loops run `i`, `k`, `j`, so the
//! innermost runs along a row of `c` and of `b`, which vectorizes without
//! reordering any sum. It takes four `k`s at a time (`axpy4`), so `c` is
//! read and written once for four of them.

#[derive(Clone, Debug)]
pub struct Matrix {
    rows: usize,
    cols: usize,
    data: Vec<f32>,
}

impl Matrix {
    pub fn zeros(rows: usize, cols: usize) -> Matrix {
        Matrix::from_vec(rows, cols, vec![0.0; rows * cols])
    }

    pub fn from_vec(rows: usize, cols: usize, data: Vec<f32>) -> Matrix {
        assert_eq!(data.len(), rows * cols);
        Matrix { rows, cols, data }
    }

    pub fn rows(&self) -> usize {
        self.rows
    }

    pub fn cols(&self) -> usize {
        self.cols
    }

    pub fn as_slice(&self) -> &[f32] {
        &self.data
    }

    pub fn as_mut_slice(&mut self) -> &mut [f32] {
        &mut self.data
    }

    pub fn row(&self, i: usize) -> &[f32] {
        &self.data[i * self.cols..(i + 1) * self.cols]
    }

    pub fn row_mut(&mut self, i: usize) -> &mut [f32] {
        &mut self.data[i * self.cols..(i + 1) * self.cols]
    }

    pub fn row_iter(&self) -> std::slice::ChunksExact<'_, f32> {
        self.data.chunks_exact(self.cols)
    }

    pub fn row_iter_mut(&mut self) -> std::slice::ChunksExactMut<'_, f32> {
        self.data.chunks_exact_mut(self.cols)
    }

    pub fn transpose(&self) -> Matrix {
        let mut t = Matrix::zeros(self.cols, self.rows);
        for i in 0..self.rows {
            for j in 0..self.cols {
                t.data[j * self.rows + i] = self.data[i * self.cols + j];
            }
        }
        t
    }

    /// `self[i][j] += v[j]` for every row `i`.
    pub fn add_row(&mut self, v: &[f32]) {
        for r in self.row_iter_mut() {
            add(r, v);
        }
    }

    /// `sum[j] += self[i][j]`, `i` from 0 up.
    pub fn sum_rows(&self, sum: &mut [f32]) {
        for r in self.row_iter() {
            add(sum, r);
        }
    }

    /// The column of the first greatest element of row `i`.
    pub fn argmax(&self, i: usize) -> usize {
        let r = self.row(i);
        let mut best = 0;
        for j in 1..r.len() {
            if r[j] > r[best] {
                best = j;
            }
        }
        best
    }
}

/// `y[j] += a * x[j]`.
pub fn axpy(y: &mut [f32], a: f32, x: &[f32]) {
    assert_eq!(y.len(), x.len());
    for (y, &x) in y.iter_mut().zip(x) {
        *y += a * x;
    }
}

/// Four `axpy`s, `a[0]` of `x0` first, the same sums in the same order,
/// with `y` read and written once.
pub fn axpy4(y: &mut [f32], a: [f32; 4], x0: &[f32], x1: &[f32], x2: &[f32], x3: &[f32]) {
    let n = y.len();
    let (x0, x1, x2, x3) = (&x0[..n], &x1[..n], &x2[..n], &x3[..n]);
    for j in 0..n {
        y[j] = (((y[j] + a[0] * x0[j]) + a[1] * x1[j]) + a[2] * x2[j]) + a[3] * x3[j];
    }
}

/// `y[j] += x[j]`.
pub fn add(y: &mut [f32], x: &[f32]) {
    assert_eq!(y.len(), x.len());
    for (y, &x) in y.iter_mut().zip(x) {
        *y += x;
    }
}

/// `a b`.
pub fn mul(a: &Matrix, b: &Matrix) -> Matrix {
    let mut c = Matrix::zeros(a.rows, b.cols);
    mul_add(a, b, &mut c);
    c
}

/// `c += a b`: `c[i][j] += a[i][k] * b[k][j]`, `k` from 0 up, four at a
/// time.
pub fn mul_add(a: &Matrix, b: &Matrix, c: &mut Matrix) {
    assert_eq!(a.cols, b.rows);
    assert_eq!((c.rows, c.cols), (a.rows, b.cols));
    let fours = a.cols / 4 * 4;
    for (ai, ci) in a.row_iter().zip(c.row_iter_mut()) {
        for k in (0..fours).step_by(4) {
            let x = [ai[k], ai[k + 1], ai[k + 2], ai[k + 3]];
            axpy4(ci, x, b.row(k), b.row(k + 1), b.row(k + 2), b.row(k + 3));
        }
        for (k, &aik) in ai.iter().enumerate().skip(fours) {
            axpy(ci, aik, b.row(k));
        }
    }
}

/// `c += aᵀ b`: `c[i][j] += a[k][i] * b[k][j]`, `k` from 0 up, four at a
/// time outside and `i` inside.
pub fn mul_tn_add(a: &Matrix, b: &Matrix, c: &mut Matrix) {
    assert_eq!(a.rows, b.rows);
    assert_eq!((c.rows, c.cols), (a.cols, b.cols));
    let fours = a.rows / 4 * 4;
    for k in (0..fours).step_by(4) {
        let (a0, a1, a2, a3) = (a.row(k), a.row(k + 1), a.row(k + 2), a.row(k + 3));
        let (b0, b1, b2, b3) = (b.row(k), b.row(k + 1), b.row(k + 2), b.row(k + 3));
        for (i, ci) in c.row_iter_mut().enumerate() {
            axpy4(ci, [a0[i], a1[i], a2[i], a3[i]], b0, b1, b2, b3);
        }
    }
    for k in fours..a.rows {
        let (ak, bk) = (a.row(k), b.row(k));
        for (i, ci) in c.row_iter_mut().enumerate() {
            axpy(ci, ak[i], bk);
        }
    }
}

/// `a bᵀ`, by transposing `b` first so the product reads along rows.
pub fn mul_nt(a: &Matrix, b: &Matrix) -> Matrix {
    mul(a, &b.transpose())
}
