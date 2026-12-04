# t-mnist

Neural networks trained on MNIST, written in T, the language at
`~/repos/tooling/t-lang` (GitHub: lkurcak/t-lang), with t-libs' `matrix`
and `nn` packages (`~/repos/tooling/t-libs`). Like t-fmt, t-life and the
others, its purpose is to find out what using T is like, here for numeric
code, and how fast it is: the same algorithm in Rust gives the same bits,
and PyTorch, from the same weights, is the library to beat. T's backlog,
for all its programs, is t-lang's `BACKLOG.md` (the ML path:
`backlog/ml-path.md` there).

- `main.t` is the program's root (the command line and the models),
  `train.t` the epochs and testing, `idx/` MNIST's files (a package, so
  both programs read them). `gpu/` is a second program, with its own
  `t.toml`, that trains the same models on an NVIDIA GPU with t-libs'
  `nn_gpu`, the same bits: it links `libcuda`, which CI hasn't got, so
  `tests/run.sh` checks it everywhere and runs it only where it's
  installed. `ALGORITHM.md`
  says what it does to the operation, so `rust/` (a Cargo crate) can do
  the same; a change to what T computes changes ALGORITHM.md and Rust in
  the same change, and `tests/run.sh` checks the bits agree. A change to
  what `nn` computes comes with a pin bump of t-libs: `nn_gpu` changes
  with it, so the GPU agrees too.
- `torch/train.py` is PyTorch's, on one thread, from the same initial
  weights and batches. It needs `python3 -m venv .venv &&
  .venv/bin/pip install torch numpy --index-url
  https://download.pytorch.org/whl/cpu` (the venv is git-ignored), then
  `.venv/bin/python torch/train.py MODEL`.
- `data/get.sh` downloads MNIST and Fashion-MNIST (curl and gunzip; T has
  neither HTTP nor gzip) and checks their sha256s.
- `tests/run.sh` is what CI runs: check, fmt, then a short run of each
  model in T and in Rust, which must print the same bits as each other and
  as `tests/expected.txt` (`BLESS=1` rewrites it).
- Times are of `t build --release`, beside `cargo build --release`, at the
  baseline x86-64 (no `-march=native`), on the owner's Ryzen 9 7950X.
- CI pins a `t` release (`t-version` + `t-sha256` in .github/workflows/t.yml,
  which calls forge's shared t-ci.yml); forge bumps it after each t-lang
  release. t-libs is a git dependency pinned by `rev` in `t.toml`, and
  in `idx/t.toml` and `gpu/t.toml`, all at the same commit.
- What got in the way is in t-libs' `FRICTION.md` (the library's) and
  `FRICTION.md` here (the program's).
- `git` over ssh doesn't work in Claude's shell: push and fetch over https
  with gh's login.
