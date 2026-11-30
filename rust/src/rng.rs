//! SplitMix64, as t-libs' `rand::Rng`.

pub struct Rng {
    state: u64,
}

impl Rng {
    pub fn new(seed: u64) -> Rng {
        Rng { state: seed }
    }

    pub fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// A number under `n`, each as likely: draws again below 2^64 mod `n`.
    pub fn below(&mut self, n: usize) -> usize {
        assert!(n > 0);
        let m = n as u64;
        let skip = 0u64.wrapping_sub(m) % m;
        loop {
            let x = self.next_u64();
            if x >= skip {
                return (x % m) as usize;
            }
        }
    }

    /// Fisher-Yates.
    pub fn shuffle<T>(&mut self, s: &mut [T]) {
        let mut i = s.len();
        while i > 1 {
            let j = self.below(i);
            i -= 1;
            s.swap(i, j);
        }
    }
}
