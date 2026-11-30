"""t-mnist's algorithm (../ALGORITHM.md) in PyTorch, on one CPU thread.

    train.py MODEL [DIR] [EPOCHS]

`MODEL` is `linear`, `mlp`, `cnn` or `resnet`; `DIR` holds the IDX files
(`data/mnist` unless it's said); `EPOCHS` is how many passes over the
training set.

It starts from the same weights as the T and Rust programs, made by the
same SplitMix64, and sees the same batches in the same order; but PyTorch's
kernels add in their own order, so its numbers are close to theirs, not
the same, and so are its `bits`.
"""

import struct
import sys
import time

import torch
import torch.nn.functional as F
from torch import nn

torch.set_num_threads(1)
torch.set_num_interop_threads(1)

MASK = (1 << 64) - 1


class Rng:
    """SplitMix64, as t-libs' `rand::Rng`."""

    def __init__(self, seed):
        self.state = seed

    def u64(self):
        self.state = (self.state + 0x9E3779B97F4A7C15) & MASK
        z = self.state
        z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & MASK
        z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & MASK
        return z ^ (z >> 31)

    def below(self, n):
        """A number under `n`, each as likely: draws again below 2^64 mod `n`."""
        skip = ((1 << 64) - n) % n
        while True:
            x = self.u64()
            if x >= skip:
                return x % n

    def shuffle(self, s):
        """Fisher-Yates."""
        i = len(s)
        while i > 1:
            j = self.below(i)
            i -= 1
            s[i], s[j] = s[j], s[i]

    def signed_unit(self):
        """`u + u - 1`, `u` the top 24 bits over 2^24: exact, in f64 or f32."""
        u = (self.u64() >> 40) * 2.0**-24
        return u + u - 1.0


def bound(fan_in):
    """PyTorch's default bound, `1 / sqrt(fan_in)` in f32: the root, then
    the division."""
    return 1.0 / torch.tensor(float(fan_in)).sqrt()


def he(fan_in):
    """Kaiming He's bound, `sqrt(6 / fan_in)` in f32: the division, then the
    root."""
    return (6.0 / torch.tensor(float(fan_in))).sqrt()


def draw(n, bound, rng):
    """`n` values in turn, each `(u + u - 1) * bound`, one f32 rounding."""
    return torch.tensor([rng.signed_unit() for _ in range(n)]) * bound


def linear(inputs, outputs, rng):
    """An `nn.Linear` whose weights are ALGORITHM.md's: `w`, `inputs` by
    `outputs` (the transpose of `weight`), drawn row by row, then the
    biases."""
    w = draw(inputs * outputs, bound(inputs), rng)
    b = draw(outputs, bound(inputs), rng)
    layer = nn.Linear(inputs, outputs)
    with torch.no_grad():
        layer.weight.copy_(w.view(inputs, outputs).T)
        layer.bias.copy_(b)
    return layer


def conv(c, out, k, pad, rng, kaiming=False):
    """An `nn.Conv2d` whose weights are ALGORITHM.md's: `W`, `out` by `c * k *
    k` (`weight.view(out, -1)`), drawn row by row within `bound` (or `he`, if
    `kaiming`), then the biases within `bound`."""
    size = c * k * k
    w = draw(out * size, he(size) if kaiming else bound(size), rng)
    b = draw(out, bound(size), rng)
    layer = nn.Conv2d(c, out, k, padding=pad)
    with torch.no_grad():
        layer.weight.copy_(w.view(out, c, k, k))
        layer.bias.copy_(b)
    return layer


class Residual(nn.Module):
    """`x + body(x)`, a residual network's block."""

    def __init__(self, *layers):
        super().__init__()
        self.body = nn.Sequential(*layers)

    def forward(self, x):
        return self.body(x) + x


def make_model(name, rng):
    """The model called `name`, its default epochs and its rate. Python
    makes the layers in the order they're written, which is the order they
    draw their weights in."""
    image = nn.Unflatten(1, (1, 28, 28))  # a row of 784 as 1 channel, 28 by 28
    if name == "linear":
        return nn.Sequential(linear(784, 10, rng)), 5, 0.1
    if name == "mlp":
        return nn.Sequential(linear(784, 128, rng), nn.ReLU(), linear(128, 10, rng)), 10, 0.1
    if name == "cnn":
        net = nn.Sequential(
            image,
            conv(1, 6, 5, 2, rng),
            nn.ReLU(),
            nn.MaxPool2d(2),
            conv(6, 16, 5, 0, rng),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Flatten(),
            linear(400, 120, rng),
            nn.ReLU(),
            linear(120, 84, rng),
            nn.ReLU(),
            linear(84, 10, rng),
        )
        return net, 5, 0.1
    if name == "resnet":
        net = nn.Sequential(
            image,
            conv(1, 16, 3, 1, rng, kaiming=True),
            nn.ReLU(),
            nn.MaxPool2d(2),
            Residual(
                conv(16, 16, 3, 1, rng, kaiming=True),
                nn.ReLU(),
                conv(16, 16, 3, 1, rng, kaiming=True),
            ),
            nn.ReLU(),
            nn.MaxPool2d(2),
            conv(16, 32, 3, 1, rng, kaiming=True),
            nn.ReLU(),
            Residual(
                conv(32, 32, 3, 1, rng, kaiming=True),
                nn.ReLU(),
                conv(32, 32, 3, 1, rng, kaiming=True),
            ),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            linear(32, 10, rng),
        )
        return net, 3, 0.05
    return None


def read(dir, prefix):
    """`dir`'s `prefix-images-idx3-ubyte` (each pixel over 255, a row per
    image) and `prefix-labels-idx1-ubyte`."""
    ipath = f"{dir}/{prefix}-images-idx3-ubyte"
    lpath = f"{dir}/{prefix}-labels-idx1-ubyte"
    with open(ipath, "rb") as f:
        i = bytearray(f.read())
    with open(lpath, "rb") as f:
        l = bytearray(f.read())
    im, n, rows, cols = struct.unpack(">IIII", i[:16])
    lm, ln = struct.unpack(">II", l[:8])
    if im != 0x0803 or lm != 0x0801 or ln != n:
        sys.exit(f"{ipath}, {lpath}: not MNIST's IDX files")
    if len(i) - 16 != n * rows * cols or len(l) - 8 != n:
        sys.exit(f"{ipath}: not as long as it says")
    images = torch.frombuffer(i, dtype=torch.uint8, offset=16).view(n, rows * cols)
    labels = torch.frombuffer(l, dtype=torch.uint8, offset=8)
    return images.float() / 255.0, labels.long()


def epoch(model, opt, images, labels, order, size):
    """One pass in `order`, in batches of `size`, each a step down the
    gradient of the batch's mean loss. Gives the sum of every image's loss."""
    total = 0.0
    for start in range(0, len(order), size):
        which = order[start : start + size]
        loss = F.cross_entropy(model(images[which]), labels[which])
        opt.zero_grad()
        loss.backward()
        opt.step()
        total += loss.item() * len(which)
    return total


@torch.no_grad()
def correct(model, images, labels, size):
    """How many images `model` labels right, in batches of `size`."""
    right = 0
    for start in range(0, len(images), size):
        z = model(images[start : start + size])
        right += (z.argmax(1) == labels[start : start + size]).sum().item()
    return right


def main():
    args = sys.argv[1:]
    if not args:
        print("usage: train.py linear|mlp|cnn|resnet [DIR] [EPOCHS]", file=sys.stderr)
        return
    name = args[0]
    dir = args[1] if len(args) > 1 else "data/mnist"
    epochs = int(args[2]) if len(args) > 2 and args[2].isdigit() else None
    train_x, train_y = read(dir, "train")
    test_x, test_y = read(dir, "t10k")
    rng = Rng(1)
    made = make_model(name, rng)
    if made is None:
        sys.exit(f"no model called {name}")
    model, default_epochs, rate = made
    epochs = epochs or default_epochs
    opt = torch.optim.SGD(model.parameters(), lr=rate)
    n = len(train_x)
    for e in range(1, epochs + 1):
        # Each epoch's order is made before its clock starts, unlike T's and
        # Rust's: shuffling 60,000 in pure Python isn't what's compared.
        order = list(range(n))
        rng.shuffle(order)
        order = torch.tensor(order)
        start = time.perf_counter()
        loss = epoch(model, opt, train_x, train_y, order, 64)
        secs = time.perf_counter() - start
        right = correct(model, test_x, test_y, 1000)
        mean = loss / n
        pct = right * 100.0 / len(test_x)
        bits = struct.unpack("<Q", struct.pack("<d", loss))[0]
        print(f"epoch {e} loss {mean:.6f} train {secs:.3f} s test {right} {pct:.2f}% bits {bits:016x}", flush=True)


if __name__ == "__main__":
    main()
