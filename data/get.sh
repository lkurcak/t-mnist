#!/bin/sh
# Downloads MNIST and Fashion-MNIST into data/mnist and data/fashion, as the
# IDX files the programs read: T has no HTTP or gzip, so curl and gunzip do
# it. A file that's already there is kept.
set -eu
cd "$(dirname "$0")"

get() {
    dir=$1
    base=$2
    mkdir -p "$dir"
    for f in train-images-idx3-ubyte train-labels-idx1-ubyte \
        t10k-images-idx3-ubyte t10k-labels-idx1-ubyte; do
        if [ ! -f "$dir/$f" ]; then
            echo "$dir/$f"
            curl -fsSL "$base/$f.gz" | gunzip > "$dir/$f.part"
            mv "$dir/$f.part" "$dir/$f"
        fi
    done
}

get mnist https://ossci-datasets.s3.amazonaws.com/mnist
get fashion http://fashion-mnist.s3-website.eu-central-1.amazonaws.com

# What the files must be, so a mirror that changed is noticed.
sha256sum -c --quiet sha256sums
