//! Trains a network on MNIST, or Fashion-MNIST, and says how it does:
//! each epoch's mean loss, how long it took, and how many of the test
//! set's images it then labels right.
//!
//! ```text
//! t-mnist MODEL [DIR] [EPOCHS]
//! ```
//!
//! `MODEL` is `linear`, `mlp`, `cnn` or `resnet`; `DIR` holds the IDX
//! files (`data/mnist`, from `data/get.sh`, unless it's said); `EPOCHS`
//! is how many passes over the training set. Everything is seeded, so a
//! run gives the same numbers every time, to the bit, and so does
//! `rust/`'s, which does the same in Rust.

mod idx;
mod train;

use alloc::string::String;
use nn::conv::{Conv2d, MaxPool2d, MeanPool};
use nn::dense::{Linear, Relu};
use nn::{Layer, Residual, Seq};
use rand::Rng;
use std::Os;

use crate::idx::Set;

/// What to train, and how.
#[derive(Copy, Discard)]
struct Plan { epochs: u32, batch: { b: usize | b > 0 }, rate: f32 }

fn main(os: Os) -> Result<(), std::io::Error> with {alloc, panic} {
    let mut out = os.stdout;
    let mut err = os.stderr;
    let model = match os.args.get(0) {
        Some(m) => String::from(m),
        None => {
            err.line("usage: t-mnist linear|mlp|cnn|resnet [DIR] [EPOCHS]")?;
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
    let mut rng = Rng::new(1);
    let clock = os.clock;
    if model.as_str() == "linear" {
        let plan = Plan { epochs: epochs.unwrap_or(5), batch: 64, rate: 0.1 };
        let net = Linear::new(784, 10, &mut rng);
        run(net, &train, &test, &mut rng, plan, &clock, &mut out)?;
    } else if model.as_str() == "mlp" {
        let plan = Plan { epochs: epochs.unwrap_or(10), batch: 64, rate: 0.1 };
        let l1 = Linear::new(784, 128, &mut rng);
        let l2 = Linear::new(128, 10, &mut rng);
        let net = Seq::new(l1, Seq::new(Relu::new(128), l2));
        run(net, &train, &test, &mut rng, plan, &clock, &mut out)?;
    } else if model.as_str() == "cnn" {
        // LeNet-5, with ReLUs and max pooling: 28 by 28 by 6, 14 by 14 by 6,
        // 10 by 10 by 16, 5 by 5 by 16, then 120, 84 and 10.
        let plan = Plan { epochs: epochs.unwrap_or(5), batch: 64, rate: 0.1 };
        let c1 = Conv2d::new(28, 28, 1, 6, 5, 2, &mut rng);
        let c2 = Conv2d::new(14, 14, 6, 16, 5, 0, &mut rng);
        let f1 = Linear::new(400, 120, &mut rng);
        let f2 = Linear::new(120, 84, &mut rng);
        let f3 = Linear::new(84, 10, &mut rng);
        let head = Seq::new(
            f1,
            Seq::new(Relu::new(120), Seq::new(f2, Seq::new(Relu::new(84), f3))),
        );
        let second = Seq::new(
            c2,
            Seq::new(Relu::new(1600), Seq::new(MaxPool2d::new(10, 10, 16), head)),
        );
        let net = Seq::new(
            c1,
            Seq::new(Relu::new(4704), Seq::new(MaxPool2d::new(28, 28, 6), second)),
        );
        run(net, &train, &test, &mut rng, plan, &clock, &mut out)?;
    } else if model.as_str() == "resnet" {
        // 16 channels at 28 by 28, pooled to 14, a residual block of two
        // convolutions, pooled to 7, 32 channels, another block, each
        // channel's mean, then 10.
        let plan = Plan { epochs: epochs.unwrap_or(3), batch: 64, rate: 0.05 };
        let c1 = Conv2d::he(28, 28, 1, 16, 3, 1, &mut rng);
        let r1a = Conv2d::he(14, 14, 16, 16, 3, 1, &mut rng);
        let r1b = Conv2d::he(14, 14, 16, 16, 3, 1, &mut rng);
        let c2 = Conv2d::he(7, 7, 16, 32, 3, 1, &mut rng);
        let r2a = Conv2d::he(7, 7, 32, 32, 3, 1, &mut rng);
        let r2b = Conv2d::he(7, 7, 32, 32, 3, 1, &mut rng);
        let fc = Linear::new(32, 10, &mut rng);
        let block2 = Residual::new(Seq::new(r2a, Seq::new(Relu::new(1568), r2b)));
        let tail = Seq::new(
            block2,
            Seq::new(Relu::new(1568), Seq::new(MeanPool::new(7, 7, 32), fc)),
        );
        let block1 = Residual::new(Seq::new(r1a, Seq::new(Relu::new(3136), r1b)));
        let middle = Seq::new(
            block1,
            Seq::new(
                Relu::new(3136),
                Seq::new(MaxPool2d::new(14, 14, 16), Seq::new(c2, Seq::new(Relu::new(1568), tail))),
            ),
        );
        let net = Seq::new(
            c1,
            Seq::new(Relu::new(12544), Seq::new(MaxPool2d::new(28, 28, 16), middle)),
        );
        run(net, &train, &test, &mut rng, plan, &clock, &mut out)?;
    } else {
        err.line(&f"no model called {model}")?;
    }
    Ok(())
}

/// Trains `net` on `train` as `plan` says, saying after each epoch how it
/// does on `test`.
fn run<L: Layer<Num = f32> + Discard>(
    mut net: L,
    train: &Set,
    test: &Set,
    rng: &mut Rng,
    plan: Plan,
    clock: &std::time::Clock,
    out: &mut std::io::Stdout,
) -> Result<(), std::io::Error> with {alloc, panic} {
    let n = train.images.rows();
    for e in 1..plan.epochs + 1 {
        let start = clock.now();
        let loss = train::epoch(&mut net, train, rng, plan.batch, plan.rate);
        let took = clock.now().since(start).as_nanos();
        let right = train::correct(&mut net, test, 1000);
        let mean = loss / n as f64;
        let secs = took as f64 / 1e9;
        let pct = right as f64 * 100.0 / test.images.rows() as f64;
        out.line(
            &f"epoch {e} loss {mean:.6} train {secs:.3} s test {right} {pct:.2}% bits {loss.to_bits():016x}",
        )?;
    }
    Ok(())
}
