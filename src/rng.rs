use std::f64::consts::TAU;

// deterministic xoshiro256 generator seeded through splitmix64
#[derive(Debug, Clone)]
pub struct Rng {
    state: [u64; 4],
    spare_normal: Option<f64>,
}

impl Rng {
    pub fn new(seed: u64) -> Self {
        let mut sm = seed;
        let mut next_sm = || {
            sm = sm.wrapping_add(0x9e37_79b9_7f4a_7c15);
            let mut z = sm;
            z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
            z ^ (z >> 31)
        };
        let state = [next_sm(), next_sm(), next_sm(), next_sm()];
        Self {
            state,
            spare_normal: None,
        }
    }

    pub fn next_u64(&mut self) -> u64 {
        let result = self.state[1].wrapping_mul(5).rotate_left(7).wrapping_mul(9);
        let t = self.state[1] << 17;

        self.state[2] ^= self.state[0];
        self.state[3] ^= self.state[1];
        self.state[1] ^= self.state[2];
        self.state[0] ^= self.state[3];

        self.state[2] ^= t;
        self.state[3] = self.state[3].rotate_left(45);

        result
    }

    // uniform float in [0.0, 1.0)
    pub fn next_f64(&mut self) -> f64 {
        let bits = self.next_u64() >> 11;
        (bits as f64) * (1.0 / ((1u64 << 53) as f64))
    }

    pub fn gen_range_f64(&mut self, low: f64, high: f64) -> f64 {
        low + (high - low) * self.next_f64()
    }

    pub fn gen_usize(&mut self, bound: usize) -> usize {
        debug_assert!(bound > 0, "bound must be positive");
        let bound_u64 = bound as u64;
        let zone = u64::MAX - (u64::MAX % bound_u64);
        loop {
            let v = self.next_u64();
            if v < zone {
                return (v % bound_u64) as usize;
            }
        }
    }

    // standard normal draw via box-muller, caching the second value for the next call
    pub fn next_gaussian(&mut self) -> f64 {
        if let Some(spare) = self.spare_normal.take() {
            return spare;
        }
        let u1 = self.next_f64().max(f64::MIN_POSITIVE);
        let u2 = self.next_f64();
        let radius = (-2.0 * u1.ln()).sqrt();
        let theta = TAU * u2;
        self.spare_normal = Some(radius * theta.sin());
        radius * theta.cos()
    }

    // in-place fisher-yates shuffle
    pub fn shuffle<T>(&mut self, slice: &mut [T]) {
        for i in (1..slice.len()).rev() {
            let j = self.gen_usize(i + 1);
            slice.swap(i, j);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn deterministic_sequence() {
        let mut a = Rng::new(42);
        let mut b = Rng::new(42);
        for _ in 0..100 {
            assert_eq!(a.next_u64(), b.next_u64());
        }
    }

    #[test]
    fn uniform_bounds_hold() {
        let mut rng = Rng::new(7);
        for _ in 0..5_000 {
            let x = rng.next_f64();
            assert!((0.0..1.0).contains(&x));
            let y = rng.gen_range_f64(-2.5, 3.5);
            assert!((-2.5..3.5).contains(&y));
        }
    }

    #[test]
    fn gaussian_moments_are_reasonable() {
        let mut rng = Rng::new(12345);
        let n = 20_000;
        let samples: Vec<f64> = (0..n).map(|_| rng.next_gaussian()).collect();
        let mean = samples.iter().sum::<f64>() / (n as f64);
        let var = samples.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / (n as f64);
        assert!(mean.abs() < 0.03, "mean was {mean}");
        assert!((var - 1.0).abs() < 0.05, "var was {var}");
    }

    #[test]
    fn shuffle_preserves_elements() {
        let mut rng = Rng::new(99);
        let mut data: Vec<usize> = (0..50).collect();
        rng.shuffle(&mut data);
        assert_ne!(data, (0..50).collect::<Vec<_>>());
        data.sort_unstable();
        assert_eq!(data, (0..50).collect::<Vec<_>>());
    }
}
