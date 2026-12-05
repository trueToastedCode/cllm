//! Next-token selection: greedy (temp = 0) or temperature + top-p, seeded and reproducible.

pub fn argmax(v: &[f32]) -> u32 {
    let mut best = 0;
    for (i, &x) in v.iter().enumerate() {
        if x > v[best] {
            best = i;
        }
    }
    best as u32
}

pub struct Sampler {
    pub temp: f32,
    pub top_p: f32,
    /// keep at most this many most likely tokens (0 = no limit)
    pub top_k: usize,
    state: u64,
}

impl Sampler {
    pub fn new(temp: f32, top_p: f32, seed: u64) -> Self {
        Self { temp, top_p, top_k: 0, state: seed.max(1) }
    }

    pub fn with_top_k(mut self, k: usize) -> Self {
        self.top_k = k;
        self
    }

    fn rand(&mut self) -> f32 {
        // xorshift64*
        self.state ^= self.state >> 12;
        self.state ^= self.state << 25;
        self.state ^= self.state >> 27;
        ((self.state.wrapping_mul(0x2545_F491_4F6C_DD1D) >> 40) as f32) / (1u64 << 24) as f32
    }

    pub fn sample(&mut self, logits: &[f32]) -> u32 {
        if self.temp <= 0.0 {
            return argmax(logits);
        }
        let m = logits.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
        let mut p: Vec<(f32, u32)> = logits.iter().enumerate().map(|(i, &l)| (((l - m) / self.temp).exp(), i as u32)).collect();
        let z: f32 = p.iter().map(|x| x.0).sum();
        if self.top_k > 0 && self.top_k < p.len() {
            // only the k most likely tokens can be picked: select them (O(n)) instead of sorting
            // the whole vocabulary (150k entries for Qwen); same result as sorting, then cutting
            p.select_nth_unstable_by(self.top_k - 1, |a, b| b.0.partial_cmp(&a.0).unwrap());
            p.truncate(self.top_k);
        }
        p.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap());
        let mut cum = 0.0;
        let mut cut = p.len();
        for (i, x) in p.iter().enumerate() {
            cum += x.0 / z;
            if cum >= self.top_p {
                cut = i + 1;
                break;
            }
        }
        if self.top_k > 0 && cut > self.top_k {
            cut = self.top_k;
            cum = p[..cut].iter().map(|x| x.0 / z).sum();
        }
        let r = self.rand() * cum;
        let mut acc = 0.0;
        for x in &p[..cut] {
            acc += x.0 / z;
            if acc >= r {
                return x.1;
            }
        }
        p[cut - 1].1
    }
}
