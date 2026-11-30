# Friction log

What got in the way of writing t-mnist in T, labelled as t-libs' log is:
**gap**, **by design**, **unsure**, **works**. Most of it was in the
library, and is in t-libs' `FRICTION.md`, "Matrices and neural networks".
Written against `t` 0.116.0.

## Strings — unsure

- An `f".."` is a value that writes itself, not a `String`:
  `String::of(&f"{dir}/{prefix}-images-idx3-ubyte")` makes the path, and
  `fs.read` takes `path.as_str()`, as a `&String` isn't a `&str`.
- `model == "linear"`, of a `String`, is refused ("expected `String`,
  found `&'static str`"): `model.as_str() == "linear"`.

## Bytes — by design

- `<<` panics if it shifts out a bit that's set, so a big-endian `u32`
  built in a loop, `w = (w << 8) | b`, can't prove it doesn't; written out
  as four shifts of a byte each, it does.
- `<<` and `|` have no precedence between them: each shift in parentheses.

## A permutation's elements — works

An epoch's order is a shuffled `List<{ i: usize | i < n }>` of `0..n`:
refined type arguments are kept by parametricity (t 0.76.0), so
`rng.shuffle`, generic, keeps them, and `gather` takes `&[{ j: usize | j <
set.images.rows() }]` and indexes with no check. (A first version checked
each index, before remembering it could say so.)

## A model is a type — works

T has no trait objects, so a model is a nest of `Seq`s, and `run<L:
Layer<Num = f32>>` is copied for each. Each model's layers are checked to
fit where it's made: `Seq::new(c1, Seq::new(Relu::new(4704), ..))` proves
`4704` is what LeNet's first convolution gives, from the literal sizes.

## Bits — works

T and Rust, the same algorithm written the same way, print the same bits
after every epoch of every model, and Rust's port matched on the first
build: T's floats do what IEEE 754 says, one rounding an operation, no
fused multiply-add and no reordered sums, and its `exp` and `ln` are
correctly rounded.
