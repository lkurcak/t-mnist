#!/bin/sh
# Checks t-mnist: it type-checks with no warnings and it's formatted; then,
# on MNIST (downloaded by data/get.sh, so it needs the network the first
# time), each model trains for an epoch or two in T and in Rust, and every
# epoch's line must say the same test count and the same bits in both, and
# what tests/expected.txt says. Times differ, so they're left out. Where
# NVIDIA's driver is, the trainer on the GPU, gpu/, must say the same too.
# Run from anywhere; `t` and cargo must be on PATH. BLESS=1 rewrites
# tests/expected.txt from T's run.
set -eu
cd "$(dirname "$0")/.."

t check --deny-warnings main.t
t check --deny-warnings gpu/main.t
t fmt --check ./*.t idx/*.t gpu/*.t

data/get.sh

mkdir -p target
t build --release -o target/t-mnist main.t
(cd rust && cargo build --release --quiet)

# Each line without its seconds: `epoch E loss L test N P% bits B`.
runs() {
    for run in "linear 2" "mlp 1" "cnn 1" "resnet 1"; do
        set -- $run
        echo "== $1"
        "$prog" "$1" data/mnist "$2" | sed 's/ train [0-9.]* s / /'
    done
}

prog=target/t-mnist
runs > target/t.txt
prog=rust/target/release/t-mnist-rs
runs > target/rust.txt

if ! cmp -s target/t.txt target/rust.txt; then
    echo "FAIL: T and Rust differ"
    diff target/t.txt target/rust.txt
    exit 1
fi
if [ "${BLESS:-}" = 1 ]; then
    cp target/t.txt tests/expected.txt
fi
if ! cmp -s target/t.txt tests/expected.txt; then
    echo "FAIL: not what tests/expected.txt says"
    diff tests/expected.txt target/t.txt
    exit 1
fi
cat target/t.txt
echo "T and Rust give the same bits"

# gpu/ links libcuda, which CI hasn't got.
if ldconfig -p 2>/dev/null | grep -q 'libcuda\.so '; then
    t build --release -o target/t-mnist-gpu gpu/main.t
    prog=target/t-mnist-gpu
    runs > target/gpu.txt
    if ! cmp -s target/t.txt target/gpu.txt; then
        echo "FAIL: the GPU's differ"
        diff target/t.txt target/gpu.txt
        exit 1
    fi
    echo "and so does the GPU"
else
    echo "(no libcuda here, so gpu/ isn't run)"
fi
