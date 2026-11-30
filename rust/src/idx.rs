//! IDX files, MNIST's format: a magic number, each dimension's size, then
//! the bytes, big-endian.

use crate::matrix::Matrix;

/// Images, a row of `side * side` values from 0 to 1 each, and labels.
pub struct Set {
    pub images: Matrix,
    pub labels: Vec<u8>,
}

fn word(b: &[u8], at: usize) -> Option<u32> {
    Some(u32::from_be_bytes(b.get(at..at + 4)?.try_into().ok()?))
}

/// Reads `dir`'s `prefix-images-idx3-ubyte` and `prefix-labels-idx1-ubyte`.
pub fn read(dir: &str, prefix: &str) -> Result<Set, String> {
    let ipath = format!("{dir}/{prefix}-images-idx3-ubyte");
    let lpath = format!("{dir}/{prefix}-labels-idx1-ubyte");
    let i = std::fs::read(&ipath).map_err(|e| format!("{ipath}: {e}"))?;
    let l = std::fs::read(&lpath).map_err(|e| format!("{lpath}: {e}"))?;
    let (Some(im), Some(n), Some(rows), Some(cols)) =
        (word(&i, 0), word(&i, 4), word(&i, 8), word(&i, 12))
    else {
        return Err(format!("{ipath}: too short"));
    };
    let (Some(lm), Some(ln)) = (word(&l, 0), word(&l, 4)) else {
        return Err(format!("{lpath}: too short"));
    };
    if im != 0x0803 {
        return Err(format!("{ipath}: not an idx3 file of bytes"));
    }
    if lm != 0x0801 {
        return Err(format!("{lpath}: not an idx1 file of bytes"));
    }
    if ln != n {
        return Err(format!("{lpath}: {ln} labels for {n} images"));
    }
    let n = n as usize;
    let px = rows as usize * cols as usize;
    if i.len() - 16 != n * px || l.len() - 8 != n {
        return Err(format!("{ipath}: not as long as it says"));
    }
    let mut images = Matrix::zeros(n, px);
    for (v, &p) in images.as_mut_slice().iter_mut().zip(&i[16..]) {
        *v = p as f32 / 255.0;
    }
    Ok(Set {
        images,
        labels: l[8..].to_vec(),
    })
}
