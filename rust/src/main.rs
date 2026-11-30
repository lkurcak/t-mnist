//! t-mnist's algorithm (../ALGORITHM.md) in plain Rust: the same
//! operations in the same order as the T program, so it prints the same
//! `bits` after every epoch.
//!
//! ```text
//! t-mnist-rs MODEL [DIR] [EPOCHS]
//! ```
//!
//! `MODEL` is `linear`, `mlp`, `cnn` or `resnet`; `DIR` holds the IDX files
//! (`data/mnist` unless it's said); `EPOCHS` is how many passes over the
//! training set.

mod idx;
mod matrix;
mod nn;
mod rng;
mod train;

use std::process::ExitCode;
use std::time::Instant;

use idx::Set;
use nn::conv::{Conv2d, MaxPool2d, MeanPool};
use nn::dense::{Linear, Relu};
use nn::{Layer, Residual, seq};
use rng::Rng;

/// What to train, and how.
struct Plan {
    epochs: u32,
    batch: usize,
    rate: f32,
}

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let Some(model) = args.first() else {
        eprintln!("usage: t-mnist-rs linear|mlp|cnn|resnet [DIR] [EPOCHS]");
        return ExitCode::SUCCESS;
    };
    let dir = args.get(1).map_or("data/mnist", String::as_str);
    let epochs = args.get(2).and_then(|e| e.parse::<u32>().ok());
    let (train, test) = match (idx::read(dir, "train"), idx::read(dir, "t10k")) {
        (Ok(a), Ok(b)) => (a, b),
        (Err(e), _) | (_, Err(e)) => {
            eprintln!("{e}");
            return ExitCode::FAILURE;
        }
    };
    let mut rng = Rng::new(1);
    // Each model's layers with weights are made first, in the order they
    // draw them.
    let (plan, mut net): (Plan, Box<dyn Layer>) = match model.as_str() {
        "linear" => {
            let plan = Plan {
                epochs: epochs.unwrap_or(5),
                batch: 64,
                rate: 0.1,
            };
            (plan, Box::new(Linear::new(784, 10, &mut rng)))
        }
        "mlp" => {
            let plan = Plan {
                epochs: epochs.unwrap_or(10),
                batch: 64,
                rate: 0.1,
            };
            let l1 = Linear::new(784, 128, &mut rng);
            let l2 = Linear::new(128, 10, &mut rng);
            (plan, Box::new(seq![l1, Relu::new(128), l2]))
        }
        "cnn" => {
            // LeNet-5, with ReLUs and max pooling: 28 by 28 by 6, 14 by 14 by
            // 6, 10 by 10 by 16, 5 by 5 by 16, then 120, 84 and 10.
            let plan = Plan {
                epochs: epochs.unwrap_or(5),
                batch: 64,
                rate: 0.1,
            };
            let c1 = Conv2d::new(28, 28, 1, 6, 5, 2, &mut rng);
            let c2 = Conv2d::new(14, 14, 6, 16, 5, 0, &mut rng);
            let f1 = Linear::new(400, 120, &mut rng);
            let f2 = Linear::new(120, 84, &mut rng);
            let f3 = Linear::new(84, 10, &mut rng);
            let net = seq![
                c1,
                Relu::new(4704),
                MaxPool2d::new(28, 28, 6),
                c2,
                Relu::new(1600),
                MaxPool2d::new(10, 10, 16),
                f1,
                Relu::new(120),
                f2,
                Relu::new(84),
                f3,
            ];
            (plan, Box::new(net))
        }
        "resnet" => {
            // 16 channels at 28 by 28, pooled to 14, a residual block of two
            // convolutions, pooled to 7, 32 channels, another block, each
            // channel's mean, then 10.
            let plan = Plan {
                epochs: epochs.unwrap_or(3),
                batch: 64,
                rate: 0.05,
            };
            let c1 = Conv2d::he(28, 28, 1, 16, 3, 1, &mut rng);
            let r1a = Conv2d::he(14, 14, 16, 16, 3, 1, &mut rng);
            let r1b = Conv2d::he(14, 14, 16, 16, 3, 1, &mut rng);
            let c2 = Conv2d::he(7, 7, 16, 32, 3, 1, &mut rng);
            let r2a = Conv2d::he(7, 7, 32, 32, 3, 1, &mut rng);
            let r2b = Conv2d::he(7, 7, 32, 32, 3, 1, &mut rng);
            let fc = Linear::new(32, 10, &mut rng);
            let net = seq![
                c1,
                Relu::new(12544),
                MaxPool2d::new(28, 28, 16),
                Residual(seq![r1a, Relu::new(3136), r1b]),
                Relu::new(3136),
                MaxPool2d::new(14, 14, 16),
                c2,
                Relu::new(1568),
                Residual(seq![r2a, Relu::new(1568), r2b]),
                Relu::new(1568),
                MeanPool::new(7, 7, 32),
                fc,
            ];
            (plan, Box::new(net))
        }
        _ => {
            eprintln!("no model called {model}");
            return ExitCode::FAILURE;
        }
    };
    run(net.as_mut(), &train, &test, &mut rng, &plan);
    ExitCode::SUCCESS
}

/// Trains `net` on `train` as `plan` says, saying after each epoch how it
/// does on `test`.
fn run(net: &mut dyn Layer, train: &Set, test: &Set, rng: &mut Rng, plan: &Plan) {
    let n = train.images.rows();
    for e in 1..=plan.epochs {
        let start = Instant::now();
        let loss = train::epoch(net, train, rng, plan.batch, plan.rate);
        let secs = start.elapsed().as_secs_f64();
        let right = train::correct(net, test, 1000);
        let mean = loss / n as f64;
        let pct = right as f64 * 100.0 / test.images.rows() as f64;
        println!(
            "epoch {e} loss {mean:.6} train {secs:.3} s test {right} {pct:.2}% bits {:016x}",
            loss.to_bits()
        );
    }
}
