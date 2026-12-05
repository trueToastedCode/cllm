//! Byte-level BPE tokenizer (GPT-2 style; Qwen2, Llama 3, ...), driven by the record that
//! `cllm-convert --hf` builds from a Hugging Face `tokenizer.json`. Same pipeline as the
//! `tokenizers` library for these models:
//!
//! 1. added tokens (`<|im_start|>` ...) are matched in the raw text and become single ids
//! 2. the remaining text is NFC-normalised and split by the pre-tokenizer regex ("Isolated")
//! 3. each piece's UTF-8 bytes start as single-byte tokens and are merged by rank (lowest first,
//!    leftmost on ties) until no merge applies
//!
//! Verified against `tokenizers` by `tools/verify_qwen2.py`.

use fancy_regex::Regex;
use serde_json::{json, Value};
use std::collections::HashMap;
use std::path::Path;
use unicode_normalization::UnicodeNormalization;

/// GPT-2's reversible byte -> printable unicode char map (how tokenizer.json spells bytes).
fn byte_to_char() -> [char; 256] {
    let mut bs: Vec<u32> = (b'!' as u32..=b'~' as u32).chain(0xA1..=0xAC).chain(0xAE..=0xFF).collect();
    let mut cs = bs.clone();
    let mut n = 0;
    for b in 0..256u32 {
        if !bs.contains(&b) {
            bs.push(b);
            cs.push(256 + n);
            n += 1;
        }
    }
    let mut m = ['\0'; 256];
    for (b, c) in bs.iter().zip(&cs) {
        m[*b as usize] = char::from_u32(*c).unwrap();
    }
    m
}

pub struct AddedToken {
    pub id: u32,
    pub content: String,
    /// special tokens (control tokens such as <|im_end|>) decode to nothing for display
    pub special: bool,
}

pub struct ByteBpe {
    /// id -> raw bytes (regular vocabulary)
    vocab: Vec<Vec<u8>>,
    /// (left id, right id) -> (rank, merged id)
    merges: HashMap<(u32, u32), (u32, u32)>,
    byte_id: [u32; 256],
    added: Vec<AddedToken>,
    pre: Regex,
    nfc: bool,
    pub bos: Option<u32>,
    /// generation stops at any of these
    pub eos: Vec<u32>,
}

impl ByteBpe {
    /// Build from the `.cq` tokenizer record (type "byte-bpe").
    pub fn from_json(v: &serde_json::Value) -> Result<Self, String> {
        if v["type"].as_str() != Some("byte-bpe") {
            return Err(format!("tokenizer type {:?} is not byte-bpe", v["type"]));
        }
        let b2c = byte_to_char();
        let mut c2b: HashMap<char, u8> = HashMap::new();
        for (b, c) in b2c.iter().enumerate() {
            c2b.insert(*c, b as u8);
        }
        let strs: Vec<String> = serde_json::from_value(v["vocab"].clone()).map_err(|e| format!("tokenizer vocab: {e}"))?;
        let mut vocab = Vec::with_capacity(strs.len());
        let mut id_of: HashMap<&str, u32> = HashMap::with_capacity(strs.len());
        for (i, s) in strs.iter().enumerate() {
            let bytes: Option<Vec<u8>> = s.chars().map(|c| c2b.get(&c).copied()).collect();
            vocab.push(bytes.ok_or_else(|| format!("vocab entry {i} {s:?} is not byte-level"))?);
            id_of.insert(s.as_str(), i as u32);
        }
        let mut byte_id = [0u32; 256];
        for (b, c) in b2c.iter().enumerate() {
            byte_id[b] = *id_of.get(c.to_string().as_str()).ok_or_else(|| format!("no vocab entry for byte {b}"))?;
        }
        let merge_strs: Vec<String> = serde_json::from_value(v["merges"].clone()).map_err(|e| format!("tokenizer merges: {e}"))?;
        let mut merges = HashMap::with_capacity(merge_strs.len());
        for (rank, m) in merge_strs.iter().enumerate() {
            let (a, b) = m.split_once(' ').ok_or_else(|| format!("bad merge {m:?}"))?;
            let ab = format!("{a}{b}");
            match (id_of.get(a), id_of.get(b), id_of.get(ab.as_str())) {
                (Some(&ia), Some(&ib), Some(&iab)) => {
                    merges.entry((ia, ib)).or_insert((rank as u32, iab));
                }
                _ => return Err(format!("merge {m:?} refers to unknown tokens")),
            }
        }
        let mut added: Vec<AddedToken> = v["added"]
            .as_array()
            .map(|a| {
                a.iter()
                    .map(|t| AddedToken {
                        id: t["id"].as_u64().unwrap_or(0) as u32,
                        content: t["content"].as_str().unwrap_or("").to_string(),
                        special: t["special"].as_bool().unwrap_or(true),
                    })
                    .filter(|t| !t.content.is_empty())
                    .collect()
            })
            .unwrap_or_default();
        added.sort_by(|a, b| b.content.len().cmp(&a.content.len())); // longest match first
        let pat = v["pattern"].as_str().ok_or("tokenizer pattern missing")?;
        let pre = Regex::new(pat).map_err(|e| format!("pre-tokenizer regex: {e}"))?;
        Ok(ByteBpe {
            vocab,
            merges,
            byte_id,
            added,
            pre,
            nfc: v["normalizer"].as_str() == Some("NFC"),
            bos: v["bos"].as_u64().map(|x| x as u32),
            eos: v["eos"].as_array().map(|a| a.iter().filter_map(|x| x.as_u64()).map(|x| x as u32).collect()).unwrap_or_default(),
        })
    }

    /// Number of real token ids (regular + added). Logit rows beyond this are padding.
    pub fn n_tokens(&self) -> usize {
        self.added.iter().map(|t| t.id as usize + 1).max().unwrap_or(0).max(self.vocab.len())
    }

    /// Id of an added token by its text, e.g. "<|im_end|>".
    pub fn added_id(&self, content: &str) -> Option<u32> {
        self.added.iter().find(|t| t.content == content).map(|t| t.id)
    }

    pub fn encode(&self, text: &str) -> Vec<u32> {
        let mut out = Vec::new();
        let mut rest = text;
        while !rest.is_empty() {
            // earliest (then longest) added token in what is left
            let hit = self
                .added
                .iter()
                .filter_map(|t| rest.find(t.content.as_str()).map(|p| (p, t)))
                .min_by(|a, b| a.0.cmp(&b.0).then(b.1.content.len().cmp(&a.1.content.len())));
            match hit {
                Some((p, t)) => {
                    self.encode_plain(&rest[..p], &mut out);
                    out.push(t.id);
                    rest = &rest[p + t.content.len()..];
                }
                None => {
                    self.encode_plain(rest, &mut out);
                    break;
                }
            }
        }
        out
    }

    fn encode_plain(&self, text: &str, out: &mut Vec<u32>) {
        if text.is_empty() {
            return;
        }
        let norm: String = if self.nfc { text.nfc().collect() } else { text.to_string() };
        let mut last = 0;
        for m in self.pre.find_iter(&norm) {
            let m = m.expect("pre-tokenizer regex failed");
            if m.start() > last {
                self.bpe(&norm.as_bytes()[last..m.start()], out); // unmatched gap (Isolated keeps it)
            }
            self.bpe(m.as_str().as_bytes(), out);
            last = m.end();
        }
        if last < norm.len() {
            self.bpe(&norm.as_bytes()[last..], out);
        }
    }

    fn bpe(&self, bytes: &[u8], out: &mut Vec<u32>) {
        let mut syms: Vec<u32> = bytes.iter().map(|&b| self.byte_id[b as usize]).collect();
        loop {
            let mut best: Option<(u32, usize, u32)> = None; // (rank, position, merged id)
            for i in 0..syms.len().saturating_sub(1) {
                if let Some(&(rank, id)) = self.merges.get(&(syms[i], syms[i + 1])) {
                    if best.is_none_or(|(r, _, _)| rank < r) {
                        best = Some((rank, i, id));
                    }
                }
            }
            match best {
                Some((_, i, id)) => {
                    syms[i] = id;
                    syms.remove(i + 1);
                }
                None => break,
            }
        }
        out.extend(syms);
    }

    /// Raw bytes of a token (special tokens: empty, unless `show_special`).
    pub fn token_bytes(&self, id: u32, show_special: bool) -> Vec<u8> {
        if let Some(t) = self.added.iter().find(|t| t.id == id) {
            return if t.special && !show_special { Vec::new() } else { t.content.clone().into_bytes() };
        }
        self.vocab.get(id as usize).cloned().unwrap_or_default()
    }

    pub fn decode(&self, ids: &[u32]) -> String {
        let b: Vec<u8> = ids.iter().flat_map(|&i| self.token_bytes(i, false)).collect();
        String::from_utf8_lossy(&b).into_owned()
    }
}

/// Our tokenizer record (type "byte-bpe", read by [`ByteBpe::from_json`]) from a Hugging Face
/// checkpoint directory (tokenizer.json + generation_config.json / config.json).
/// Unsupported tokenizer features panic with a message.
pub fn record_from_hf(dir: &Path) -> Result<Value, String> {
    let read_json = |p: &Path| -> Result<Value, String> {
        let s = std::fs::read(p).map_err(|e| format!("{}: {e}", p.display()))?;
        serde_json::from_slice(&s).map_err(|e| format!("{}: {e}", p.display()))
    };
    let tj = read_json(&dir.join("tokenizer.json"))?;
    let m = &tj["model"];
    assert_eq!(m["type"].as_str(), Some("BPE"), "tokenizer.json: only BPE models are supported");
    assert!(!m["byte_fallback"].as_bool().unwrap_or(false), "tokenizer.json: byte_fallback BPE is not supported");
    let vmap = m["vocab"].as_object().expect("tokenizer.json model.vocab");
    let mut vocab = vec![String::new(); vmap.len()];
    for (tok, id) in vmap {
        let id = id.as_u64().unwrap() as usize;
        assert!(id < vocab.len(), "vocab ids are not dense");
        vocab[id] = tok.clone();
    }
    // merges are "a b" strings (older files) or ["a", "b"] pairs (newer files)
    let merges: Vec<String> = m["merges"]
        .as_array()
        .expect("tokenizer.json model.merges")
        .iter()
        .map(|x| match x {
            Value::String(s) => s.clone(),
            Value::Array(p) => format!("{} {}", p[0].as_str().unwrap(), p[1].as_str().unwrap()),
            _ => panic!("bad merge entry {x}"),
        })
        .collect();
    let added: Vec<Value> = tj["added_tokens"]
        .as_array()
        .map(|a| a.iter().map(|t| json!({"id": t["id"], "content": t["content"], "special": t["special"]})).collect())
        .unwrap_or_default();
    // pre-tokenizer: a Split(Regex, Isolated) followed by ByteLevel(use_regex = false)
    let pre = &tj["pre_tokenizer"];
    let steps: Vec<&Value> = if pre["type"] == "Sequence" { pre["pretokenizers"].as_array().unwrap().iter().collect() } else { vec![pre] };
    let mut pattern = None;
    for s in &steps {
        match s["type"].as_str() {
            Some("Split") => {
                assert_eq!(s["behavior"].as_str(), Some("Isolated"), "only Isolated splits are supported");
                pattern = s["pattern"]["Regex"].as_str().map(String::from);
            }
            Some("ByteLevel") => assert!(!s["use_regex"].as_bool().unwrap_or(true) || pattern.is_some(), "ByteLevel with its own regex is not supported"),
            t => panic!("unsupported pre-tokenizer step {t:?}"),
        }
    }
    let normalizer = match tj["normalizer"]["type"].as_str() {
        None => Value::Null,
        Some("NFC") => "NFC".into(),
        Some(t) => panic!("unsupported normalizer {t}"),
    };
    // stop tokens: generation_config.json eos_token_id (int or list), else config.json
    let gen = dir.join("generation_config.json");
    let src = if gen.exists() { read_json(&gen)? } else { read_json(&dir.join("config.json"))? };
    let eos: Vec<u64> = match &src["eos_token_id"] {
        Value::Array(a) => a.iter().filter_map(|x| x.as_u64()).collect(),
        Value::Number(n) => vec![n.as_u64().unwrap()],
        _ => vec![],
    };
    let tc = dir.join("tokenizer_config.json");
    let add_bos = tc.exists() && read_json(&tc)?["add_bos_token"].as_bool().unwrap_or(false);
    let bos = if add_bos { read_json(&dir.join("config.json"))?["bos_token_id"].clone() } else { Value::Null };
    Ok(json!({
        "type": "byte-bpe", "vocab": vocab, "merges": merges, "added": added,
        "pattern": pattern.ok_or("no pre-tokenizer regex found")?, "normalizer": normalizer, "eos": eos, "bos": bos,
    }))
}
