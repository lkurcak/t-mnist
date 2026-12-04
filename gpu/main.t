//! Trains a network on MNIST, or Fashion-MNIST, on an NVIDIA GPU, with
//! t-libs' `nn_gpu`: the models of `main.t`, from the same weights, on the
//! same batches, which give the same numbers to the bit, epoch by epoch.
//!
//! ```text
//! t-mnist-gpu MODEL [DIR] [EPOCHS]
//! ```
//!
//! A program of its own, as it links NVIDIA's driver, `libcuda`, which a
//! machine without one hasn't got.

use alloc::list::List;
use alloc::string::String;
use cuda::{Context, Device, Error};
use idx::Set;
use matrix::Matrix as Host;
use nn_gpu::conv::{Conv2d, MaxPool2d, MeanPool};
use nn_gpu::dense::{Linear, Relu};
use nn_gpu::loss::{Loss, softmax_cross_entropy};
use nn_gpu::{Gpu, Labels, Layer, Matrix, Residual, Seq, Shaped};
use rand::Rng;
use std::Os;

/// What to train, and how.
#[derive(Copy, Discard)]
struct Plan { epochs: u32, batch: { b: usize | b > 0 }, rate: f32 }

/// How many classes a data set's labels are of.
const CLASSES: usize = 10;

fn main(os: Os) -> Result<(), std::io::Error> with {alloc, panic} {
    let mut out = os.stdout;
    let mut err = os.stderr;
    let model = match os.args.get(0) {
        Some(m) => String::from(m),
        None => {
            err.line("usage: t-mnist-gpu linear|mlp|cnn|resnet [DIR] [EPOCHS]")?;
            return Ok(());
        },
    };
    let dir = match os.args.get(1) {
        Some(d) => String::from(d),
        None => String::from("data/mnist"),
    };
    let epochs = match os.args.get(2) {
        Some(e) => e.parse::<u32>().ok(),
        None => None,
    };
    let (train, test) = match (
        idx::read(&os.fs, dir.as_str(), "train"),
        idx::read(&os.fs, dir.as_str(), "t10k"),
    )
    {
        (Ok(a), Ok(b)) => (a, b),
        (Err(e), _) | (_, Err(e)) => {
            err.line(&e.message())?;
            return Ok(());
        },
    };
    if let Err(e) = start(model.as_str(), epochs, &train, &test, &os.clock, &mut out) {
        err.line(&f"CUDA: {e}")?;
    }
    Ok(())
}

/// Makes `model` on the GPU, as `main.t` makes it on the CPU, and trains it.
fn start(
    model: &str,
    epochs: Option<u32>,
    train: &Set,
    test: &Set,
    clock: &std::time::Clock,
    out: &mut std::io::Stdout,
) -> Result<(), Error> with {alloc, panic} {
    let ctx = Context::new(Device::get(0)?)?;
    let module = nn_gpu::kernels(&ctx)?;
    let gpu = Gpu::new(&ctx, &module)?;
    let g = &gpu;
    let mut rng = Rng::new(1);
    if model == "linear" {
        let plan = Plan { epochs: epochs.unwrap_or(5), batch: 64, rate: 0.1 };
        let net = Linear::new(g, 784, 10, &mut rng)?;
        run(g, net, train, test, &mut rng, plan, clock, out)?;
    } else if model == "mlp" {
        let plan = Plan { epochs: epochs.unwrap_or(10), batch: 64, rate: 0.1 };
        let l1 = Linear::new(g, 784, 128, &mut rng)?;
        let l2 = Linear::new(g, 128, 10, &mut rng)?;
        let net = Seq::new(l1, Seq::new(Relu::new(g, 128)?, l2));
        run(g, net, train, test, &mut rng, plan, clock, out)?;
    } else if model == "cnn" {
        let plan = Plan { epochs: epochs.unwrap_or(5), batch: 64, rate: 0.1 };
        let c1 = Conv2d::new(g, 28, 28, 1, 6, 5, 2, &mut rng)?;
        let c2 = Conv2d::new(g, 14, 14, 6, 16, 5, 0, &mut rng)?;
        let f1 = Linear::new(g, 400, 120, &mut rng)?;
        let f2 = Linear::new(g, 120, 84, &mut rng)?;
        let f3 = Linear::new(g, 84, 10, &mut rng)?;
        let head = Seq::new(
            f1,
            Seq::new(Relu::new(g, 120)?, Seq::new(f2, Seq::new(Relu::new(g, 84)?, f3))),
        );
        let second = Seq::new(
            c2,
            Seq::new(Relu::new(g, 1600)?, Seq::new(MaxPool2d::new(g, 10, 10, 16)?, head)),
        );
        let net = Seq::new(
            c1,
            Seq::new(Relu::new(g, 4704)?, Seq::new(MaxPool2d::new(g, 28, 28, 6)?, second)),
        );
        run(g, net, train, test, &mut rng, plan, clock, out)?;
    } else if model == "resnet" {
        let plan = Plan { epochs: epochs.unwrap_or(3), batch: 64, rate: 0.05 };
        let c1 = Conv2d::he(g, 28, 28, 1, 16, 3, 1, &mut rng)?;
        let r1a = Conv2d::he(g, 14, 14, 16, 16, 3, 1, &mut rng)?;
        let r1b = Conv2d::he(g, 14, 14, 16, 16, 3, 1, &mut rng)?;
        let c2 = Conv2d::he(g, 7, 7, 16, 32, 3, 1, &mut rng)?;
        let r2a = Conv2d::he(g, 7, 7, 32, 32, 3, 1, &mut rng)?;
        let r2b = Conv2d::he(g, 7, 7, 32, 32, 3, 1, &mut rng)?;
        let fc = Linear::new(g, 32, 10, &mut rng)?;
        let block2 = Residual::new(Seq::new(r2a, Seq::new(Relu::new(g, 1568)?, r2b)));
        let tail = Seq::new(
            block2,
            Seq::new(Relu::new(g, 1568)?, Seq::new(MeanPool::new(g, 7, 7, 32), fc)),
        );
        let block1 = Residual::new(Seq::new(r1a, Seq::new(Relu::new(g, 3136)?, r1b)));
        let middle = Seq::new(
            block1,
            Seq::new(
                Relu::new(g, 3136)?,
                Seq::new(
                    MaxPool2d::new(g, 14, 14, 16)?,
                    Seq::new(c2, Seq::new(Relu::new(g, 1568)?, tail)),
                ),
            ),
        );
        let net = Seq::new(
            c1,
            Seq::new(Relu::new(g, 12544)?, Seq::new(MaxPool2d::new(g, 28, 28, 16)?, middle)),
        );
        run(g, net, train, test, &mut rng, plan, clock, out)?;
    } else {
        let _ = out.line(&f"no model called {model}");
    }
    Ok(())
}

/// A data set in the GPU's memory: its images, a row each, and their
/// labels.
#[derive(Discard)]
struct OnGpu<'g> {
    images: Matrix<'g>,
    labels: { l: Labels<'g> | l.len() == images.rows() && l.classes() == CLASSES },
}

/// `set`, copied to the GPU. Panics if a label isn't less than 10.
fn upload<'g>(gpu: &'g Gpu<'g>, set: &Set) -> Result<OnGpu<'g>, Error> with panic {
    let images = Matrix::from_host(gpu, &set.images)?;
    let labels = Labels::new(gpu, set.labels.as_slice(), CLASSES)?;
    Ok(OnGpu { images, labels })
}

/// Trains `net` on `train` as `plan` says, saying after each epoch how it
/// does on `test`, as `main.t`'s `run` does.
fn run<'g, L: Layer<Batch = Matrix<'g>> + Discard>(
    gpu: &'g Gpu<'g>,
    mut net: L,
    train: &Set,
    test: &Set,
    rng: &mut Rng,
    plan: Plan,
    clock: &std::time::Clock,
    out: &mut std::io::Stdout,
) -> Result<(), Error> with {alloc, panic} {
    let on_train = upload(gpu, train)?;
    let on_test = upload(gpu, test)?;
    let n = train.images.rows();
    for e in 1..plan.epochs + 1 {
        let start = clock.now();
        let loss = epoch(gpu, &mut net, &on_train, rng, plan.batch, plan.rate)?;
        let took = clock.now().since(start).as_nanos();
        let right = correct(gpu, &mut net, &on_test, test, 1000)?;
        let mean = loss / n as f64;
        let secs = took as f64 / 1e9;
        let pct = right as f64 * 100.0 / test.images.rows() as f64;
        let _ = out.line(
            &f"epoch {e} loss {mean:.6} train {secs:.3} s test {right} {pct:.2}% bits {loss.to_bits():016x}",
        );
    }
    Ok(())
}

/// The lesser of `a` and `b`.
fn min(a: usize, b: usize) -> { m: usize | m <= a && m <= b && (m == a || m == b) } with {} {
    if a < b { a } else { b }
}

/// One pass over `set`, in the order `train.t`'s `epoch` takes, from the
/// same `rng`: each batch's rows chosen on the GPU, a step of `rate` down
/// the gradient of its mean loss. Gives the sum of every example's loss,
/// each batch's added as an `f64`, read once the pass is queued.
fn epoch<'g, L: Layer<Batch = Matrix<'g>>>(
    gpu: &'g Gpu<'g>,
    net: &mut L,
    set: &OnGpu<'g>,
    rng: &mut Rng,
    size: { s: usize | s > 0 },
    rate: f32,
) -> Result<f64, Error> with {alloc, panic} {
    let n = set.images.rows();
    if n > 4294967295 {
        panic("a data set of more than 2^32 - 1 examples");
    }
    let mut order: List<{ i: usize | i < n }> = List::with_capacity(n);
    let mut i: usize = 0;
    while i < n invariant order.len() == i && i <= n {
        order.push(i);
        i = i + 1;
    }
    rng.shuffle(order.as_mut_slice());
    let mut which: List<u32> = List::with_capacity(n);
    for j in 0..order.len() {
        which.push(order[j] as u32);
    }
    let rows = nn_gpu::rows(gpu, which.as_slice())?;
    let mut losses: List<Loss<'g>> = List::new();
    let mut start: usize = 0;
    while start < n {
        let end = min(start + size, n);
        if end > rows.len() {
            panic("a batch past the data set's end");
        }
        let x = set.images.select(&rows, start, end)?;
        let y = set.labels.select(gpu, &rows, start, end)?;
        if x.cols() != net.inputs() || net.outputs() != CLASSES {
            panic("a network for another width of image");
        }
        let z = net.forward(x)?;
        let (loss, dz) = softmax_cross_entropy(&z, &y)?;
        losses.push(loss);
        net.learn(dz)?;
        net.step(rate)?;
        start = end;
    }
    let mut total: f64 = 0.0;
    for b in 0..losses.len() {
        total = total + losses[b].value()? as f64;
    }
    Ok(total)
}

/// How many of `set`'s images `net` labels right, the greatest of its
/// outputs the label, in batches of `size`, as `train.t`'s `correct`.
fn correct<'g, L: Layer<Batch = Matrix<'g>>>(
    gpu: &'g Gpu<'g>,
    net: &mut L,
    set: &OnGpu<'g>,
    host: &Set,
    size: { s: usize | s > 0 },
) -> Result<usize, Error> with {alloc, panic} {
    let n = set.images.rows();
    if n > 4294967295 || host.labels.len() != n {
        panic("a test set of more than 2^32 - 1 examples, or not the one on the GPU");
    }
    let mut every: List<u32> = List::with_capacity(n);
    for j in 0..n {
        every.push(j as u32);
    }
    let rows = nn_gpu::rows(gpu, every.as_slice())?;
    let mut right: usize = 0;
    let mut start: usize = 0;
    while start < n {
        let end = min(start + size, n);
        if end > rows.len() {
            panic("a batch past the data set's end");
        }
        let x = set.images.select(&rows, start, end)?;
        if x.cols() != net.inputs() {
            panic("a network for another width of image");
        }
        let z: Host<f32> = net.forward(x)?.to_host()?;
        for r in 0..z.rows() {
            if z.argmax(r) == host.labels[start + r] as usize {
                right = right + 1;
            }
        }
        start = end;
    }
    Ok(right)
}
