//! Streaming little-endian token datasets. See DATASETS.md for the wire format.
use crate::{BatchError, EncodeOptions, Model};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::{
    fs::{self, File},
    io::{self, BufRead, BufReader, BufWriter, Read, Write},
    path::Path,
};

/// Byte limits apply to one source line (excluding its delimiter) and to queued text.
#[derive(Debug, Clone)]
pub struct FileOptions {
    pub workers: usize,
    pub batch_size: usize,
    pub batch_bytes: usize,
    pub record_bytes: usize,
    pub controls: EncodeOptions,
    pub json_field: Option<String>,
    pub progress: Option<fn(u64)>,
}
impl Default for FileOptions {
    fn default() -> Self {
        Self {
            workers: 1,
            batch_size: 4096,
            batch_bytes: 16 << 20,
            record_bytes: 4 << 20,
            controls: Default::default(),
            json_field: None,
            progress: None,
        }
    }
}

#[derive(Serialize, Deserialize, Debug)]
#[serde(deny_unknown_fields)]
pub struct Metadata {
    pub format_version: u8,
    pub model_sha256: String,
    pub model_version: u8,
    pub vocab_size: usize,
    pub token_dtype: String,
    pub offset_dtype: String,
    pub byte_order: String,
    pub source: String,
    pub source_sha256: String,
    pub source_bytes: u64,
    pub json_field: Option<String>,
    pub normalization: String,
    pub add_bos: bool,
    pub add_eos: bool,
    pub source_records: u64,
    pub encoded_records: u64,
    pub tokens: u64,
    pub tokens_bytes: u64,
    pub offsets_bytes: u64,
    pub tokens_sha256: String,
    pub offsets_sha256: String,
}
fn bad(s: impl Into<String>) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, s.into())
}
fn hash(bytes: &[u8]) -> String {
    format!("{:x}", Sha256::digest(bytes))
}
fn digest(path: &Path) -> io::Result<String> {
    let mut h = Sha256::new();
    io::copy(&mut File::open(path)?, &mut h)?;
    Ok(format!("{:x}", h.finalize()))
}
fn model_hash(m: &Model) -> io::Result<String> {
    let mut h = Sha256::new();
    m.write(&mut h)?;
    Ok(format!("{:x}", h.finalize()))
}
fn plus(x: u64, y: u64) -> io::Result<u64> {
    x.checked_add(y).ok_or_else(|| bad("dataset size overflow"))
}
fn length(x: u64, n: u64) -> io::Result<u64> {
    x.checked_mul(n).ok_or_else(|| bad("dataset size overflow"))
}

struct Output {
    ids: BufWriter<File>,
    offsets: BufWriter<File>,
    count: u64,
    records: u64,
}
impl Output {
    fn batch(
        &mut self,
        model: &Model,
        options: &FileOptions,
        rows: &mut Vec<String>,
    ) -> io::Result<()> {
        if rows.is_empty() {
            return Ok(());
        }
        let batch = model
            .encode_batch(rows, options.workers, 0, options.controls)
            .map_err(|e| {
                if let Some(err) = e.get_ref().and_then(|r| r.downcast_ref::<BatchError>()) {
                    bad(format!(
                        "record {}: {}",
                        self.records + err.index as u64 + 1,
                        err.cause
                    ))
                } else {
                    e
                }
            })?;
        for row in batch {
            self.count = plus(self.count, row.len() as u64)?;
            for id in row {
                if id as usize >= model.vocab_size() {
                    return Err(bad("token outside vocabulary"));
                }
                self.ids.write_all(&id.to_le_bytes())?;
            }
            self.offsets.write_all(&self.count.to_le_bytes())?;
            self.records = plus(self.records, 1)?;
        }
        rows.clear();
        if let Some(report) = options.progress {
            report(self.records)
        }
        Ok(())
    }
}

/// Create a new directory. Only a successful run publishes a COMPLETE digest.
pub fn tokenize_file(
    model: &Model,
    input: &Path,
    dir: &Path,
    opts: &FileOptions,
) -> io::Result<Metadata> {
    crate::training::check_workers(opts.workers)?;
    if opts.batch_size == 0
        || opts.record_bytes == 0
        || opts.record_bytes > opts.batch_bytes
        || opts.batch_bytes > isize::MAX as usize
        || opts.json_field.as_deref() == Some("")
    {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "require positive batch size, 0 < record_bytes <= batch_bytes <= isize::MAX and nonempty JSON field",
        ));
    }
    model.encoder().encode_with_options("", opts.controls)?;
    let mut source = BufReader::new(File::open(input)?);
    fs::create_dir(dir)?;
    let ids = dir.join("tokens.bin");
    let offsets = dir.join("offsets.bin");
    let mut out = Output {
        ids: BufWriter::new(File::create_new(&ids)?),
        offsets: BufWriter::new(File::create_new(&offsets)?),
        count: 0,
        records: 0,
    };
    out.offsets.write_all(&0u64.to_le_bytes())?;
    let mut h = Sha256::new();
    let (mut rows, mut queued, mut records, mut source_bytes) = (Vec::new(), 0usize, 0u64, 0u64);
    let mut line = Vec::new();
    loop {
        line.clear();
        let n = source
            .by_ref()
            .take(opts.record_bytes as u64 + 2)
            .read_until(b'\n', &mut line)?;
        if n == 0 {
            break;
        }
        h.update(&line);
        source_bytes = plus(source_bytes, n as u64)?;
        records = plus(records, 1)?;
        if line.last() == Some(&b'\n') {
            line.pop();
            if line.last() == Some(&b'\r') {
                line.pop();
            }
        }
        if line.len() > opts.record_bytes {
            return Err(bad(format!("record {records} exceeds byte limit")));
        }
        let raw = std::str::from_utf8(&line).map_err(|e| bad(format!("record {records}: {e}")))?;
        let text = if let Some(field) = &opts.json_field {
            let value: serde_json::Value =
                serde_json::from_str(raw).map_err(|e| bad(format!("record {records}: {e}")))?;
            value
                .get(field)
                .and_then(|v| v.as_str())
                .ok_or_else(|| bad(format!("record {records}: missing string {field:?}")))?
                .to_owned()
        } else {
            raw.to_owned()
        };
        let size = line.len().max(text.len());
        if size > opts.batch_bytes - queued || rows.len() == opts.batch_size {
            out.batch(model, opts, &mut rows)?;
            queued = 0;
        }
        rows.push(text);
        queued += size;
    }
    out.batch(model, opts, &mut rows)?;
    out.ids.flush()?;
    out.offsets.flush()?;
    let meta = Metadata {
        format_version: 1,
        model_sha256: model_hash(model)?,
        model_version: model.model_version(),
        vocab_size: model.vocab_size(),
        token_dtype: "uint32".into(),
        offset_dtype: "uint64".into(),
        byte_order: "little".into(),
        source: input.display().to_string(),
        source_sha256: format!("{:x}", h.finalize()),
        source_bytes,
        json_field: opts.json_field.clone(),
        normalization: "NFC".into(),
        add_bos: opts.controls.bos,
        add_eos: opts.controls.eos,
        source_records: records,
        encoded_records: out.records,
        tokens: out.count,
        tokens_bytes: length(out.count, 4)?,
        offsets_bytes: length(plus(records, 1)?, 8)?,
        tokens_sha256: digest(&ids)?,
        offsets_sha256: digest(&offsets)?,
    };
    let json = serde_json::to_vec_pretty(&meta)?;
    File::create_new(dir.join("metadata.json"))?.write_all(&json)?;
    File::create_new(dir.join("COMPLETE"))?.write_all(hash(&json).as_bytes())?;
    Ok(meta)
}

/// Stream and verify the dataset against the supplied model, without the source corpus.
pub fn validate(model: &Model, dir: &Path) -> io::Result<Metadata> {
    let json = fs::read(dir.join("metadata.json"))?;
    if fs::read(dir.join("COMPLETE"))? != hash(&json).as_bytes() {
        return Err(bad("incomplete or damaged metadata"));
    }
    let m: Metadata = serde_json::from_slice(&json).map_err(|e| bad(e.to_string()))?;
    if m.model_sha256 != model_hash(model)?
        || m.model_version != model.model_version()
        || m.vocab_size != model.vocab_size()
    {
        return Err(bad("tokenizer model mismatch"));
    }
    if m.format_version != 1
        || m.token_dtype != "uint32"
        || m.offset_dtype != "uint64"
        || m.byte_order != "little"
        || m.normalization != "NFC"
        || m.source_records != m.encoded_records
        || m.tokens_bytes != length(m.tokens, 4)?
        || m.offsets_bytes != length(plus(m.source_records, 1)?, 8)?
    {
        return Err(bad("inconsistent metadata"));
    }
    let ids = dir.join("tokens.bin");
    let offsets = dir.join("offsets.bin");
    for (file, size, sha) in [
        (&ids, m.tokens_bytes, &m.tokens_sha256),
        (&offsets, m.offsets_bytes, &m.offsets_sha256),
    ] {
        if file.metadata()?.len() != size || digest(file)? != *sha {
            return Err(bad(format!("invalid size or checksum: {}", file.display())));
        }
    }
    let mut off = BufReader::new(File::open(offsets)?);
    let mut tokens = BufReader::new(File::open(ids)?);
    let mut prev = 0;
    for i in 0..=m.encoded_records {
        let mut bytes = [0; 8];
        off.read_exact(&mut bytes)?;
        let end = u64::from_le_bytes(bytes);
        if (i == 0 && end != 0) || end < prev || end > m.tokens {
            return Err(bad(format!("bad offset {i}")));
        }
        if i > 0 && end - prev < u64::from(m.add_bos) + u64::from(m.add_eos) {
            return Err(bad("missing controls"));
        }
        for position in prev..end {
            let mut b = [0; 4];
            tokens.read_exact(&mut b)?;
            let id = u32::from_le_bytes(b);
            if id as usize >= m.vocab_size {
                return Err(bad(format!("invalid token at {position}")));
            }
            if m.add_bos && position == prev && model.reserved().map(|r| r.bos()) != Some(id)
                || m.add_eos && position == end - 1 && model.reserved().map(|r| r.eos()) != Some(id)
            {
                return Err(bad("incorrect boundary control"));
            }
        }
        prev = end;
    }
    if prev != m.tokens {
        return Err(bad("wrong final offset"));
    }
    Ok(m)
}
