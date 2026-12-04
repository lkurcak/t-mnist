//! IDX files, MNIST's format: a magic number, each dimension's size, then
//! the bytes, big-endian. Images are `idx3` (count, rows, columns) and
//! labels `idx1` (count). A package of its own, so the trainer on the CPU,
//! `main.t`, and the one on the GPU, `gpu/main.t`, both read them.

use alloc::list::List;
use alloc::string::String;
use matrix::Matrix;
use std::fs::Fs;

/// What went wrong reading a data set.
#[derive(Discard)]
export enum Error {
    /// The file couldn't be read.
    Io(String, std::io::Error),
    /// The file isn't what it should be.
    Bad(String, String),
}

impl Error {
    /// What went wrong, for a person.
    export fn message(&self) -> String with alloc {
        match self {
            Error::Io(path, e) => String::of(&f"{path}: {e}"),
            Error::Bad(path, why) => String::of(&f"{path}: {why}"),
        }
    }
}

/// The big-endian `u32` at `at` of `b`, or `None` past its end.
fn word(b: &[u8], at: usize) -> Option<u32> with {} {
    if at > b.len() || b.len() - at < 4 {
        return None;
    }
    let w = (b[at] as u32 << 24)
        | (b[at + 1] as u32 << 16)
        | (b[at + 2] as u32 << 8)
        | b[at + 3] as u32;
    Some(w)
}

/// A data set: images, a row of `side * side` values from 0 to 1 each, and
/// their labels.
#[derive(Discard)]
export struct Set {
    export images: Matrix<f32>,
    export labels: { l: List<u8> | l.len() == images.rows() },
}

/// Reads `dir`'s `prefix-images-idx3-ubyte` and `prefix-labels-idx1-ubyte`
/// (`prefix` is `train` or `t10k`), each pixel over 255.
export fn read(fs: &Fs, dir: &str, prefix: &str) -> Result<Set, Error> with {alloc, panic} {
    let ipath = String::of(&f"{dir}/{prefix}-images-idx3-ubyte");
    let lpath = String::of(&f"{dir}/{prefix}-labels-idx1-ubyte");
    let ib = match fs.read(ipath.as_str()) {
        Ok(b) => b,
        Err(e) => return Err(Error::Io(ipath, e)),
    };
    let lb = match fs.read(lpath.as_str()) {
        Ok(b) => b,
        Err(e) => return Err(Error::Io(lpath, e)),
    };
    let i = ib.as_slice();
    let l = lb.as_slice();
    let (Some(im), Some(n), Some(rows), Some(cols)) = (
        word(i, 0),
        word(i, 4),
        word(i, 8),
        word(i, 12),
    ) else {
        return Err(Error::Bad(ipath, String::from("too short")));
    };
    let (Some(lm), Some(ln)) = (word(l, 0), word(l, 4)) else {
        return Err(Error::Bad(lpath, String::from("too short")));
    };
    if im != 0x0803 {
        return Err(Error::Bad(ipath, String::from("not an idx3 file of bytes")));
    }
    if lm != 0x0801 {
        return Err(Error::Bad(lpath, String::from("not an idx1 file of bytes")));
    }
    if ln != n {
        return Err(Error::Bad(lpath, String::of(&f"{ln} labels for {n} images")));
    }
    let n = n as usize;
    let px = rows as usize * cols as usize;
    if i.len() - 16 != n * px || l.len() - 8 != n {
        return Err(Error::Bad(ipath, String::from("not as long as it says")));
    }
    let mut images = Matrix::zeros(n, px);
    let data = images.as_mut_slice();
    let pixels = i.slice(16..i.len());
    for k in 0..data.len() {
        data[k] = pixels[k] as f32 / 255.0;
    }
    let labels = List::from_slice(l.slice(8..l.len()));
    Ok(Set { images, labels })
}
