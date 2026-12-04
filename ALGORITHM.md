# What t-mnist does, exactly

The T program (`main.t`, with t-libs' `matrix` and `nn`), the Rust one
(`rust/`) and the PyTorch one (`torch/train.py`) do what this says. T and
Rust do it to the bit: every operation below is one IEEE 754 operation on
`f32`s, rounded to nearest, in the order given, so the two print the same
`bits` after every epoch. PyTorch starts from the same weights and sees the
batches in the same order, but adds in its own order inside its kernels, so
its numbers are close, not the same.

## Data

- IDX files from `data/get.sh`: `train-*` (60,000 images) and `t10k-*`
  (10,000). An image is 28 by 28 bytes, row by row; a pixel's value is
  `byte as f32 / 255.0`, one division.
- An image is a row of 784 values. A batch is a matrix with a row per image.

## Random numbers

- SplitMix64, seeded with 1, one generator for the whole run (t-libs'
  `rand::Rng`): `state = state + 0x9E3779B97F4A7C15` (wrapping); `z =
  state`; `z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9` (wrapping); `z = (z ^
  (z >> 27)) * 0x94D049BB133111EB` (wrapping); the number is `z ^ (z >> 31)`.
- `below(n)`, a number under `n`: `skip = (0 - n) % n` (wrapping, as
  `u64`s); draw `x` until `x >= skip`; the number is `x % n`.
- `shuffle(s)`, Fisher–Yates: `i = s.len()`; while `i > 1`: `j = below(i)`;
  `i = i - 1`; swap `s[i]` and `s[j]`.
- `uniform(bound)`: `u = ((x >> 40) as f32) * 2^-24` (exact), then `(u + u -
  1.0) * bound`: `u + u - 1.0` is exact, so it's one rounding.
- `bound(fan_in) = 1.0 / sqrt(fan_in as f32)`: `sqrt`, then the division,
  each rounded (PyTorch's default: `kaiming_uniform_(a=√5)` gives the same
  bound for weights, and its biases use it too).

## Layers

Matrices are row by row. Every product `c = a b` is in the order `i`, `k`,
`j`: `c[i][j]` starts at `0.0`, and for `k` from 0 up, `c[i][j] = c[i][j] +
a[i][k] * b[k][j]` (the product rounded, then the sum; no fused
multiply-add anywhere).

- **Linear(inputs, outputs)**: weights `w`, `inputs` by `outputs` (the
  transpose of PyTorch's `weight`), and biases `b`. Made by drawing every
  `w[i][j]` with `uniform(bound(inputs))`, row by row, then every `b[j]`
  the same.
  - forward: `y = x w`, then `y[r][j] = y[r][j] + b[j]`. Keeps `x`.
  - backward: `dw = dw + xᵀ dy`, in the order `k` (the batch's row), `i`,
    `j`: `dw[i][j] = dw[i][j] + x[k][i] * dy[k][j]`, `k` from 0 up. Then
    `db[j] = db[j] + dy[k][j]`, `k` from 0 up. Then `dx = dy wᵀ`, made by
    transposing `w` and multiplying as above: `dx[r][i]` starts at `0.0`
    and adds `dy[r][j] * w[i][j]`, `j` from 0 up.
  - step: `w[i][j] = w[i][j] + (-rate) * dw[i][j]`, the same of `b`; then
    `dw` and `db` are all `0.0` again.
- **Relu**: forward `y = x` where `x > 0.0`, else `0.0` (keeps which);
  backward `dx = dy` where `x > 0.0` was, else `0.0`.
- **Seq(a, b)**: forward `b(a(x))`; backward `a.backward(b.backward(dy))`;
  step `a`'s, then `b`'s.
- **learn**, what training calls instead of backward on the whole model:
  backward without the gradient of the model's input, which nothing uses
  (PyTorch doesn't work it out either). `Seq(a, b)`'s is `a.learn(b.backward(dy))`;
  a Linear's or a Conv2d's adds to `dw` and `db` as its backward does and
  stops there; a layer without weights does nothing; a Residual's is its
  backward. It changes no bits.

### Images

An image is a row of a batch, laid out as PyTorch lays it out: `c` channels,
each a plane of `h` by `w` pixels, row by row, so the value of channel `ch`
at row `y`, column `x` is at `(ch * h + y) * w + x`. A Linear after image
layers takes that row as it is (PyTorch's `flatten`).

- **Conv2d(h, w, c, out, k, pad)**: a `k` by `k` kernel, stride 1, `pad`
  zeros past each edge, so the output is `oh = h + 2 pad - k + 1` by `ow = w
  + 2 pad - k + 1`, with `out` channels. Weights `W`, `out` by `K = c * k *
  k`, column `(ch * k + ky) * k + kx` (PyTorch's `weight.view(out, -1)`),
  and biases `b`. Made by drawing every `W[o][j]` with
  `uniform(bound(K))`, row by row, then every `b[o]`.
  - forward, image by image: the image's patches `P`, `K` by `oh * ow`:
    `P[(ch * k + ky) * k + kx][oy * ow + ox]` is the input at channel `ch`,
    row `oy + ky - pad`, column `ox + kx - pad`, or `0.0` past the edge.
    Then `z = W P` (as every product above: `z[o][p]` from `0.0`, adding
    `W[o][j] * P[j][p]`, `j` from 0 up), then `z[o][p] = z[o][p] + b[o]`;
    the image's output is `z`, row by row. Keeps each image's `P`.
  - backward, image by image, `g` the image's gradient as `out` by `oh *
    ow`: `dw = dw + g Pᵀ`, the image's `g Pᵀ` first (`t[o][j]` from `0.0`,
    adding `g[o][p] * P[j][p]`, `p` from 0 up), then `dw[o][j] = dw[o][j] +
    t[o][j]`; `db[o] = db[o] + s`, `s` from `0.0` adding `g[o][p]`, `p` from
    0 up; each image's sums apart, so a GPU can take every image's at once
    and give the same bits (`gpu/`); then the
    patches' gradient `dP = Wᵀ g` (`dP[j][p]` from `0.0`, adding `W[o][j] *
    g[o][p]`, `o` from 0 up), and the image's gradient, from all `0.0`, adds
    each `dP[j][oy * ow + ox]` to the pixel it came from, `j` from 0 up and
    for each `j`, `oy` and then `ox` from 0 up (past the edge, nothing).
  - step: as a Linear's.
- **Conv2d.he(...)**: the same, but its weights are drawn with
  `uniform(he(K))`, `he(fan_in) = sqrt(6.0 / (fan_in as f32))` (the
  division, then the root, each rounded): Kaiming He's bound, for a layer
  whose output goes through a ReLU (PyTorch's `kaiming_uniform_(w,
  nonlinearity='relu')`). Its biases are drawn as `new`'s, with `bound(K)`.
- **MaxPool2d(h, w, c)**: each channel's 2 by 2 blocks, `h / 2` by `w / 2`
  of them: the greatest of the block's (0, 0), (0, 1), (1, 0), (1, 1), in
  that order, starting with (0, 0) and taking a later one only if it's `>`
  the one so far. backward: `0.0` everywhere but that pixel, which gets
  `dy`.
- **MeanPool(h, w, c)**: each channel's sum, from `0.0`, pixel by pixel in
  order, divided by `(h * w) as f32`. backward: every pixel of channel `ch`
  gets `dy[ch] / (h * w) as f32`.
- **Residual(a)**: forward `y = a(x)`, then `y[i] = y[i] + x[i]`; backward
  `dx = a.backward(dy)`, then `dx[i] = dx[i] + dy[i]`.

### How it's computed

None of this changes a bit; it's what makes it fast, and the Rust program
does it the same way so it's the language that's compared:

- The products' innermost loop runs along a row of the result and of the
  right-hand matrix, four `k`s at a time: `c[j] = (((c[j] + a0 * b0[j]) +
  a1 * b1[j]) + a2 * b2[j]) + a3 * b3[j]`, the same additions in the same
  order as four passes, with `c` read and written once (`axpy4`).
- `dw = dw + xᵀ dy` (Linear) runs `k` (the batch's row) four at a time
  outside, `i` inside, `axpy4` along `dw[i]`.
- `g Pᵀ` (Conv2d) transposes `P` and multiplies; `dx = dy wᵀ` (Linear)
  transposes `w` and multiplies.

## Loss

Softmax cross-entropy of a batch's logits `z` (a row per image) against the
labels, row by row, `y` the label:

1. `m`, the greatest of the row's values: start with `z[0]`, and for `j`
   from 1, take `z[j]` if `z[j] > m`.
2. `e[j] = exp(z[j] - m)`, and `s` their sum, from `0.0`, `j` from 0 up.
3. The row's loss, `ln(s) - (z[y] - m)`, added to the batch's, which
   starts at `0.0`.
4. The gradient, with `scale = 1.0 / (rows as f32)` and `p = e[j] / s`:
   `(p - 1.0) * scale` at `j == y`, else `p * scale`.

`exp` and `ln` are correctly rounded (T's are; Rust's are `(x as f64).exp()
as f32` and `(x as f64).ln() as f32`, which round wrong about once in 2^28
calls, never so far).

## Training

- An epoch: `order = [0, 1, .., 59999]`, shuffled (PyTorch shuffles before
  its clock starts, as Python's loop would be what's timed); then batches of
  `order[start..start + 64]`, the last one 32 images (60,000 isn't a
  multiple of 64). Each batch: forward, loss, `learn`, step with
  the model's rate. The epoch's loss, an `f64`, adds each batch's loss `as
  f64`, from `0.0`.
- Testing: batches of 1,000 images in order; an image is right if the
  first of its greatest logits (as `m` above, but its column) is its label.
- Training calls `learn`, not `backward`, on the model.
- After each epoch it prints `epoch E loss L train S s test N P% bits B`:
  `L` the epoch's loss over 60,000 (`{:.6}`), `S` the seconds the epoch
  took (shuffle included, testing not), `N` how many test images were
  right, `P` that as a percentage (`{:.2}`), and `B` the bits of the
  epoch's loss (`f64::to_bits`, 16 hex digits).

## Models

The generator makes each model's layers in the order written, then
shuffles for each epoch.

| Model | Layers | Rate | Batch | Epochs |
|---|---|---|---|---|
| `linear` | Linear(784, 10) | 0.1 | 64 | 5 |
| `mlp` | Linear(784, 128), Relu, Linear(128, 10) | 0.1 | 64 | 10 |
| `cnn` | LeNet-5: Conv2d(28, 28, 1, 6, 5, 2), Relu, MaxPool2d(28, 28, 6), Conv2d(14, 14, 6, 16, 5, 0), Relu, MaxPool2d(10, 10, 16), Linear(400, 120), Relu, Linear(120, 84), Relu, Linear(84, 10) | 0.1 | 64 | 5 |
| `resnet` | every Conv2d `he`: Conv2d(28, 28, 1, 16, 3, 1), Relu, MaxPool2d(28, 28, 16), Residual(Conv2d(14, 14, 16, 16, 3, 1), Relu, Conv2d(14, 14, 16, 16, 3, 1)), Relu, MaxPool2d(14, 14, 16), Conv2d(7, 7, 16, 32, 3, 1), Relu, Residual(Conv2d(7, 7, 32, 32, 3, 1), Relu, Conv2d(7, 7, 32, 32, 3, 1)), Relu, MeanPool(7, 7, 32), Linear(32, 10) | 0.05 | 64 | 3 |

A model's layers are made, and draw their weights, in the order the table
lists the layers with weights (`cnn`: both convolutions, then the three
Linears).
