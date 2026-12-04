//! SentencePiece-BPE tokenizer (LLaMA 1/2 family), driven by the vocab + scores stored in the
//! `.cq` file. Verified against the Hugging Face tokenizer by `tools/verify.py`.

use std::collections::HashMap;

pub struct Tokenizer {
    pub pieces: Vec<String>,
    scores: Vec<f32>,
    map: HashMap<String, u32>,
    byte0: Option<u32>,
    pub bos: u32,
    pub eos: u32,
}

impl Tokenizer {
    pub fn from_json(v: &serde_json::Value) -> Result<Self, String> {
        let pieces: Vec<String> = serde_json::from_value(v["pieces"].clone()).map_err(|e| format!("tokenizer pieces: {e}"))?;
        let scores: Vec<f32> = serde_json::from_value(v["scores"].clone()).map_err(|e| format!("tokenizer scores: {e}"))?;
        let map: HashMap<String, u32> = pieces.iter().enumerate().map(|(i, p)| (p.clone(), i as u32)).collect();
        let byte0 = map.get("<0x00>").copied();
        Ok(Self {
            bos: v["bos"].as_u64().unwrap_or(1) as u32,
            eos: v["eos"].as_u64().unwrap_or(2) as u32,
            pieces,
            scores,
            map,
            byte0,
        })
    }

    pub fn vocab_size(&self) -> usize {
        self.pieces.len()
    }

    pub fn encode(&self, text: &str, bos: bool) -> Vec<u32> {
        let mut out = Vec::new();
        if bos {
            out.push(self.bos);
        }
        if text.is_empty() {
            return out;
        }
        // add_dummy_prefix + whitespace -> ▁
        let norm = format!("▁{}", text.replace(' ', "▁"));
        let mut toks: Vec<u32> = Vec::new();
        for ch in norm.chars() {
            match self.map.get(ch.encode_utf8(&mut [0u8; 4]) as &str) {
                Some(&id) => toks.push(id),
                None => {
                    let mut b = [0u8; 4];
                    for &x in ch.encode_utf8(&mut b).as_bytes() {
                        toks.push(self.byte0.map(|b0| b0 + x as u32).unwrap_or(0));
                    }
                }
            }
        }
        // greedily merge the highest-scoring adjacent pair until none is in the vocab
        let mut buf = String::new();
        loop {
            let mut best: Option<(f32, usize, u32)> = None;
            for i in 0..toks.len().saturating_sub(1) {
                buf.clear();
                buf.push_str(&self.pieces[toks[i] as usize]);
                buf.push_str(&self.pieces[toks[i + 1] as usize]);
                if let Some(&id) = self.map.get(buf.as_str()) {
                    let sc = self.scores[id as usize];
                    if best.is_none_or(|(b, _, _)| sc > b) {
                        best = Some((sc, i, id));
                    }
                }
            }
            match best {
                Some((_, i, id)) => {
                    toks[i] = id;
                    toks.remove(i + 1);
                }
                None => break,
            }
        }
        out.extend(toks);
        out
    }

    /// Bytes for token `id` (following `prev`). Control tokens decode to nothing.
    pub fn decode(&self, prev: u32, id: u32) -> Vec<u8> {
        if id == self.bos || id == self.eos {
            return Vec::new();
        }
        let p = &self.pieces[id as usize];
        if p.len() == 6 && p.starts_with("<0x") && p.ends_with('>') {
            if let Ok(b) = u8::from_str_radix(&p[3..5], 16) {
                return vec![b];
            }
        }
        let mut s = p.replace('▁', " ");
        if prev == self.bos && s.starts_with(' ') {
            s.remove(0);
        }
        s.into_bytes()
    }
}
