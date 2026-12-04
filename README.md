# t-mnist

Neural networks trained on [MNIST](https://yann.lecun.com/exdb/mnist/),
written in [T](https://github.com/lkurcak/t-lang) with
[t-libs](https://github.com/lkurcak/t-libs)' `matrix` and `nn`: a linear
model, a two-layer perceptron, LeNet-5 and a small residual network,
trained by plain minibatch SGD from seeded weights. Beside it, the same
algorithm in Rust (`rust/`), which prints the same bits after every epoch,
PyTorch (`torch/`) on one thread, from the same initial weights and the
same batches, and T on an NVIDIA GPU (`gpu/`, with t-libs' `nn_gpu`), which
prints the same bits too.

```text
$ data/get.sh                       # MNIST and Fashion-MNIST, checked
$ t build --release -o target/t-mnist main.t
$ target/t-mnist cnn                # MODEL [DIR] [EPOCHS]
epoch 1 loss 0.520285 train 6.874 s test 9741 97.41% bits 40de7c4723b48000
$ t build --release -o target/t-mnist-gpu gpu/main.t
$ target/t-mnist-gpu cnn            # the same, on the GPU
epoch 1 loss 0.520285 train 0.675 s test 9741 97.41% bits 40de7c4723b48000
```

`ALGORITHM.md` says what it computes, to the operation; `tests/run.sh`
checks T and Rust agree to the bit, and the GPU where it has one.

## Results

Seconds an epoch (60,000 images, batches of 64, shuffle included), one
thread, on a Ryzen 9 7950X; and the test set's accuracy after the last
epoch. T is `t build --release` (0.116.1, clang 23); Rust `cargo build
--release` (rustc 1.102 nightly); both at the baseline x86-64 (SSE2), as each
builds by default. PyTorch 2.15 on one thread, which picks AVX-512 kernels
at run time.

| Model | Epochs | T | Rust | PyTorch | T, GPU | T and Rust | PyTorch |
|---|---|---|---|---|---|---|---|
| linear | 5 | 0.13 | 0.13 | 0.20 | 0.19 | 92.00% | 92.00% |
| mlp, 784–128–10 | 10 | 0.70 | 0.72 | 0.43 | 0.24 | 97.68% | 97.67% |
| cnn, LeNet-5 | 5 | 6.9 | 7.6 | 3.9 | 0.68 | 98.07% | 98.01% |
| resnet | 3 | 33.7 | 35.1 | 10.3 | 1.9 | 96.88% | 95.87% |
| cnn on Fashion-MNIST | 5 | 6.9 | 7.8 | 4.2 | 0.68 | 88.47% | 88.07% |

- **T against Rust** (the same algorithm, written the same way): the same
  bits after every epoch of every model, and as fast or a little faster.
- **Against PyTorch** (the same weights, the same batches, its own
  kernels): the same accuracy, give or take how its sums round, and 1.6 to
  3.3 times as fast once there's real arithmetic; slower on the linear
  model, where its per-batch overhead is most of the time. Its kernels use
  AVX-512 and fused multiply-adds, and block the products for the caches.
  Built `-march=native`, T's LeNet takes 5.6 s an epoch and its MLP 0.47
  (Rust 5.8 and 0.46), the same bits, as nothing fuses or reorders.
- **On the GPU** (an RTX 5070, `nn_gpu`, t 0.123.0): the same bits as the
  CPU after every epoch, as each of its kernels adds in the order the CPU
  does, a thread an element. LeNet-5 ten times as fast as a core, the
  residual net eighteen; the linear model slower, as a batch's launches
  take longer than its arithmetic. Every kernel is the plainest, with no
  shared memory or tiles, so the GPU is busy all the time but each kernel
  uses a little of it.
- The residual net is plain: no batch norm, plain SGD, He's initial
  weights for its convolutions. It learns slower than LeNet at first.

Each epoch's `bits` is the `f64` sum of its losses; T and Rust print the
same, PyTorch close ones. What it cost to write in T, and what T should
learn from it, is in [FRICTION.md](FRICTION.md) and t-libs'.
