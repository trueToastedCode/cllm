//! Memory planner: what a model program will put on the GPU, against the device's budget.
//!
//! The budget is Metal's `recommendedMaxWorkingSetSize`. On a discrete GPU that is all of VRAM
//! (8.6 GB on an 8 GB RX 5700 XT), but displays and the driver need some of it: measured on the
//! 5700 XT, q3a 13B ran at full speed with 7.99 GB allocated, 20% slower at 8.41 GB (the driver
//! starts paging) and 2.6x slower at 8.83 GB. So on discrete GPUs a reserve (default 512 MiB,
//! env CLLM_VRAM_RESERVE_MB) is kept free. On unified memory exceeding the budget only means
//! paging, so there it is a warning, not an error.

use crate::gpu::Caps;

pub struct MemPlan {
    pub budget: u64,
    pub reserve: u64,
    pub unified: bool,
    pub name: String,
    /// (what, bytes) resident in GPU memory (VRAM on discrete GPUs)
    pub device: Vec<(String, u64)>,
    /// (what, bytes) left in system RAM and read over PCIe (discrete GPUs only)
    pub host: Vec<(String, u64)>,
}

fn gb(b: u64) -> f64 {
    b as f64 / 1e9
}

impl MemPlan {
    pub fn new(caps: &Caps) -> MemPlan {
        let reserve = if caps.unified {
            0
        } else {
            std::env::var("CLLM_VRAM_RESERVE_MB").ok().and_then(|v| v.parse::<u64>().ok()).unwrap_or(512) << 20
        };
        MemPlan { budget: caps.budget, reserve, unified: caps.unified, name: caps.name.clone(), device: Vec::new(), host: Vec::new() }
    }

    pub fn device(&mut self, what: &str, bytes: u64) {
        self.device.push((what.into(), bytes));
    }

    pub fn host(&mut self, what: &str, bytes: u64) {
        self.host.push((what.into(), bytes));
    }

    pub fn device_total(&self) -> u64 {
        self.device.iter().map(|x| x.1).sum()
    }

    pub fn host_total(&self) -> u64 {
        self.host.iter().map(|x| x.1).sum()
    }

    /// Bytes the plan may put on the GPU.
    pub fn available(&self) -> u64 {
        self.budget.saturating_sub(self.reserve)
    }

    pub fn fits(&self) -> bool {
        self.device_total() <= self.available()
    }

    /// One line: "weights 5.44 GB + KV cache 0.84 GB + ... = 6.31 GB of 8.05 GB (VRAM ...)".
    pub fn report(&self) -> String {
        let parts: Vec<String> = self.device.iter().filter(|x| x.1 > 0).map(|(w, b)| format!("{w} {:.2} GB", gb(*b))).collect();
        let mem = if self.unified { "unified memory" } else { "VRAM" };
        let mut s = format!("{} = {:.2} GB of {:.2} GB usable {mem}", parts.join(" + "), gb(self.device_total()), gb(self.available()));
        if self.reserve > 0 {
            s += &format!(" (budget {:.2} GB - {:.2} GB reserve)", gb(self.budget), gb(self.reserve));
        }
        if self.host_total() > 0 {
            let h: Vec<String> = self.host.iter().map(|(w, b)| format!("{w} {:.2} GB", gb(*b))).collect();
            s += &format!("; in system RAM (read over PCIe): {}", h.join(" + "));
        }
        s
    }
}
