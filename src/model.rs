mod json;

use crate::bpe::{MergeRule, TokenId, build_training_corpus, train_bpe};
use crate::decoder::{decode, decode_with_policy};
use crate::encoder::Encoder;
use crate::vocabulary::{Vocabulary, build_vocabulary};
use crate::{ReservedTokens, SpecialPolicy, TrainOptions, TrainerBackend, TrainingStats};
use json::{Value, quote};
use std::collections::{BTreeMap, HashMap, HashSet};
use std::fs::{self, File};
use std::io::{self, BufWriter, Write};
use std::path::Path;
use std::time::Instant;

const FORMAT_VERSION: u64 = 2;
fn policies() -> [(&'static str, String); 5] {
    [
        ("algorithm", "grapheme-bpe".into()),
        ("normalization", "NFC".into()),
        (
            "pre_tokenization",
            "first-scalar-word-number-whitespace-symbol-v1".into(),
        ),
        ("segmentation", "extended-grapheme-clusters".into()),
        (
            "unicode_tables",
            format!(
                "nfc={:?}, segmentation={:?}, category={:?}, rust-char={:?}",
                unicode_normalization::UNICODE_VERSION,
                unicode_segmentation::UNICODE_VERSION,
                unicode_general_category::UNICODE_VERSION,
                char::UNICODE_VERSION
            ),
        ),
    ]
}

fn invalid(message: impl Into<String>) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, message.into())
}
fn field(fields: &mut BTreeMap<String, Value>, key: &str) -> io::Result<Value> {
    fields
        .remove(key)
        .ok_or_else(|| invalid(format!("missing field {key}")))
}
fn integer<T: TryFrom<u64>>(value: Value) -> io::Result<T> {
    T::try_from(value.number()?).map_err(|_| invalid("integer out of range"))
}

/// A native text token, raw byte value or named control without angle brackets.
#[derive(Debug, PartialEq, Eq)]
pub enum Token<'a> {
    Text(&'a str),
    Byte(u8),
    Control(&'static str),
}

/// Zero-based failing row and the original error.
#[derive(Debug)]
pub struct BatchError {
    pub index: usize,
    pub cause: io::Error,
}
impl std::fmt::Display for BatchError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "batch item {}: {}", self.index, self.cause)
    }
}
impl std::error::Error for BatchError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        Some(&self.cause)
    }
}
fn indexed(index: usize, cause: io::Error) -> io::Error {
    io::Error::new(cause.kind(), BatchError { index, cause })
}

/// An immutable trained tokenizer. Its optional cache and lazy rank index are runtime-only.
pub struct Model {
    ranks: std::sync::OnceLock<crate::encoder::Ranks>,
    cache: Option<crate::encoder::SharedCache>,
    reserved: Option<ReservedTokens>,
    vocab: Vocabulary,
    base_vocab_size: usize,
    merges: Vec<MergeRule>,
    target_vocab_size: usize,
    min_frequency: u64,
}

impl Model {
    /// Train a format 2 model with the default 500-merge budget.
    pub fn train(path: &str) -> io::Result<Self> {
        Ok(Self::train_with_options(path, TrainOptions::default())?.0)
    }

    #[cfg(test)]
    pub(crate) fn train_legacy(path: &str) -> io::Result<Self> {
        let (mut model, _) = Self::train_with_options(
            path,
            TrainOptions {
                backend: TrainerBackend::Reference,
                ..Default::default()
            },
        )?;
        model.reserved = None;
        Ok(model)
    }

    /// Train from UTF-8 lines. The reference backend accepts one worker. Times exclude saving.
    pub fn train_with_options(path: &str, opts: TrainOptions) -> io::Result<(Self, TrainingStats)> {
        Self::train_selected(path, opts, Default::default())
    }
    /// Total vocabulary takes precedence over TrainOptions::merges and includes 259 reserved IDs.
    pub fn train_selected(
        path: &str,
        opts: TrainOptions,
        selection: crate::Selection,
    ) -> io::Result<(Self, TrainingStats)> {
        crate::training::check_workers(opts.workers)?;
        if selection.min_grapheme_frequency == 0
            || selection.max_record_bytes == Some(0)
            || selection.max_input_bytes == Some(0)
        {
            return Err(invalid("frequency and byte limits must be positive"));
        }
        if let Some(limit) = selection.max_input_bytes
            && fs::metadata(path)?.len() > limit
        {
            return Err(invalid("training file exceeds byte limit"));
        }
        if opts.backend == TrainerBackend::Reference && opts.workers != 1 {
            return Err(invalid("reference training uses one worker"));
        }
        if opts.min_frequency == 0 {
            return Err(invalid("min_frequency must be positive"));
        }
        let start = Instant::now();
        let mut stats = TrainingStats::default();
        let (mut vocab, mut corpus) = match opts.backend {
            TrainerBackend::Reference
                if !selection.jsonl
                    && selection.max_record_bytes.is_none()
                    && selection.min_grapheme_frequency == 1
                    && selection.max_base_graphemes.is_none() =>
            {
                let vocab = build_vocabulary(path)?;
                stats.vocabulary = start.elapsed();
                let stage = Instant::now();
                let corpus = build_training_corpus(path, &vocab)?;
                stats.corpus = stage.elapsed();
                (vocab, corpus)
            }
            _ => crate::corpus::build(path, opts.workers, selection, &mut stats)?,
        };
        let base_vocab_size = vocab.frequencies.len();
        let target_vocab_size = match selection.vocab_size {
            Some(total) => total
                .checked_sub(259)
                .filter(|n| *n >= base_vocab_size)
                .ok_or_else(|| {
                    invalid(format!(
                        "vocab_size {total} cannot fit {base_vocab_size} base and 259 reserved IDs"
                    ))
                })
                .map(Some)?,
            None => base_vocab_size.checked_add(opts.merges),
        }
        .filter(|&n| n <= u32::MAX as usize - 259)
        .ok_or_else(|| invalid("training target exceeds token ID space"))?;
        stats.sequences = corpus.len();
        if let Some(report) = opts.progress {
            report("corpus", stats.sequences);
        }
        let stage = Instant::now();
        let merges = match opts.backend {
            TrainerBackend::Reference => train_bpe(
                &mut vocab,
                &mut corpus,
                target_vocab_size,
                &opts,
                &mut stats,
            )?,
            TrainerBackend::Optimized => {
                crate::incremental::train(&mut vocab, corpus, target_vocab_size, &opts, &mut stats)?
            }
        };
        stats.bpe = stage.elapsed();
        let model = Self {
            ranks: Default::default(),
            cache: None,
            reserved: None,
            vocab,
            base_vocab_size,
            merges,
            target_vocab_size,
            min_frequency: opts.min_frequency,
        }
        .upgrade()?;
        stats.total = start.elapsed();
        Ok((model, stats))
    }

    /// Explicit, append-only conversion. All native IDs and merge ranks survive.
    pub fn upgrade(mut self) -> io::Result<Self> {
        if self.reserved.is_some() {
            return Err(invalid("model is already format 2"));
        }
        self.reserved = Some(ReservedTokens::new(self.vocab.id_to_token.len())?);
        Ok(self)
    }

    /// Format 1 has no reserved IDs. Format 2 includes bytes, BOS, EOS and PAD.
    pub fn reserved(&self) -> Option<ReservedTokens> {
        self.reserved
    }

    /// Total ID count including any byte and control suffix.
    pub fn vocab_size(&self) -> usize {
        self.reserved
            .map_or(self.vocab.id_to_token.len(), |r| r.pad() as usize + 1)
    }

    pub fn contains_base_grapheme(&self, text: &str) -> bool {
        self.vocab
            .token_to_id
            .get(text)
            .is_some_and(|&id| (id as usize) < self.base_vocab_size)
    }

    /// Select the shared FIFO capacity for single-item calls. Zero disables it.
    pub fn with_cache(mut self, capacity: usize) -> Self {
        self.cache = (capacity > 0).then(|| {
            std::sync::Arc::new(std::sync::Mutex::new(crate::cache::ChunkCache::new(
                capacity,
            )))
        });
        self
    }
    /// Reuses the immutable rank index and optional model-local cache.
    pub fn encoder(&self) -> Encoder<'_> {
        Encoder::shared(
            &self.vocab,
            self.ranks
                .get_or_init(|| Encoder::ranks(&self.merges))
                .clone(),
            self.base_vocab_size,
            self.reserved,
            self.cache.clone(),
        )
    }
    /// Encode with no automatic controls.
    pub fn encode(&self, text: &str) -> io::Result<Vec<TokenId>> {
        self.encoder().encode(text)
    }
    /// On-disk format generation.
    pub fn model_version(&self) -> u8 {
        if self.reserved.is_some() { 2 } else { 1 }
    }
    /// Number of learned graphemes before BPE.
    pub fn base_vocab_size(&self) -> usize {
        self.base_vocab_size
    }
    /// Base and merged text tokens, excluding all reserved IDs.
    pub fn native_vocab_size(&self) -> usize {
        self.vocab.id_to_token.len()
    }
    /// Exact native lookup, with no interpretation of control labels.
    pub fn token_to_id(&self, text: &str) -> Option<TokenId> {
        self.vocab.token_to_id.get(text).copied()
    }
    /// Inspect any valid ID without interpreting raw bytes as UTF-8.
    pub fn id_to_token(&self, id: TokenId) -> Option<Token<'_>> {
        if let Some(s) = self.vocab.id_to_token.get(id as usize) {
            return Some(Token::Text(s));
        }
        let layout = self.reserved?;
        if let Some(b) = layout.byte_value(id) {
            return Some(Token::Byte(b));
        }
        layout
            .specials()
            .into_iter()
            .find(|(_, x)| *x == id)
            .map(|(name, _)| Token::Control(name))
    }
    /// Strict decoding in input order. The entire result is returned in memory.
    pub fn decode_batch<T: AsRef<[TokenId]> + Sync>(
        &self,
        rows: &[T],
        workers: usize,
        policy: SpecialPolicy,
    ) -> io::Result<Vec<String>> {
        let parts = crate::corpus::parallel(rows, workers, |start, part| {
            part.iter()
                .enumerate()
                .map(|(i, row)| {
                    self.decode_with_policy(row.as_ref(), policy)
                        .map_err(|e| indexed(start + i, e))
                })
                .collect::<io::Result<Vec<_>>>()
        })?;
        Ok(parts.into_iter().flatten().collect())
    }

    /// Process caller-supplied rows in order. Each worker owns its own optional cache.
    pub fn encode_batch<S: AsRef<str> + Sync>(
        &self,
        rows: &[S],
        workers: usize,
        capacity: usize,
        options: crate::EncodeOptions,
    ) -> io::Result<Vec<Vec<TokenId>>> {
        let parts = crate::corpus::parallel(rows, workers, |start, part| {
            let encoder = self.encoder().with_cache(capacity);
            part.iter()
                .enumerate()
                .map(|(i, s)| {
                    encoder
                        .encode_with_options(s.as_ref(), options)
                        .map_err(|e| indexed(start + i, e))
                })
                .collect::<io::Result<Vec<_>>>()
        })?;
        Ok(parts.into_iter().flatten().collect())
    }

    /// Decode strictly, displaying controls as visible markers.
    pub fn decode(&self, ids: &[TokenId]) -> io::Result<String> {
        self.decode_with_policy(ids, SpecialPolicy::Preserve)
    }

    /// Decode valid byte runs and either preserve or omit control IDs.
    pub fn decode_with_policy(&self, ids: &[TokenId], policy: SpecialPolicy) -> io::Result<String> {
        if self.reserved.is_none() {
            return decode(ids, &self.vocab);
        }
        decode_with_policy(ids, &self.vocab, self.reserved, policy)
    }

    /// Write canonical model JSON, replacing an existing destination.
    pub fn save(&self, path: &Path) -> io::Result<()> {
        self.save_to(path, true)
    }

    /// Write canonical model JSON and fail if the destination exists.
    pub fn save_new(&self, path: &Path) -> io::Result<()> {
        self.save_to(path, false)
    }

    fn save_to(&self, path: &Path, replace: bool) -> io::Result<()> {
        // Stage beside the destination so rename publishes a complete file.
        let parent = path.parent().unwrap_or(Path::new("."));
        for suffix in 0u32.. {
            let temp = parent.join(format!(".neptok-{}-{suffix}.tmp", std::process::id()));
            if temp.file_name() == path.file_name() {
                continue;
            }
            let file = match File::create_new(&temp) {
                Ok(file) => file,
                Err(e) if e.kind() == io::ErrorKind::AlreadyExists => continue,
                Err(e) => return Err(e),
            };
            let result = self.write(BufWriter::new(file)).and_then(|_| {
                if replace {
                    fs::rename(&temp, path)
                } else {
                    fs::hard_link(&temp, path)
                }
            });
            if !replace || result.is_err() {
                let _ = fs::remove_file(temp);
            }
            return result;
        }
        Err(io::Error::other("unable to allocate temporary model file"))
    }

    pub(crate) fn write(&self, mut out: impl Write) -> io::Result<()> {
        let version = if self.reserved.is_some() {
            FORMAT_VERSION
        } else {
            1
        };
        writeln!(out, "{{\n  \"format_version\": {version},")?;
        if let Some(layout) = self.reserved {
            writeln!(out, "  \"total_vocab_size\": {},", self.vocab_size())?;
            writeln!(
                out,
                "  \"special_tokens\": {{\"BOS\": {}, \"EOS\": {}, \"PAD\": {}}},",
                layout.bos(),
                layout.eos(),
                layout.pad()
            )?;
            // Array position is the byte value. Entries are IDs, never text.
            let bytes = std::array::from_fn::<_, 256, _>(|i| layout.byte_id(i as u8));
            writeln!(out, "  \"byte_ids\": {bytes:?},")?;
        }
        for (key, value) in policies() {
            writeln!(out, "  \"{key}\": {},", quote(&value))?;
        }
        writeln!(out, "  \"base_vocab_size\": {},", self.base_vocab_size)?;
        writeln!(out, "  \"target_vocab_size\": {},", self.target_vocab_size)?;
        writeln!(out, "  \"min_frequency\": {},", self.min_frequency)?;
        write!(out, "  \"tokens\": [")?;
        for (i, token) in self.vocab.id_to_token.iter().enumerate() {
            if i > 0 {
                write!(out, ", ")?;
            }
            write!(out, "{}", quote(token))?;
        }
        write!(out, "],\n  \"merges\": [")?;
        for (i, rule) in self.merges.iter().enumerate() {
            if i > 0 {
                write!(out, ",")?;
            }
            write!(
                out,
                "\n    {{\"pair\": [{}, {}], \"new_id\": {}, \"frequency\": {}}}",
                rule.pair.0, rule.pair.1, rule.new_id, rule.frequency
            )?;
        }
        writeln!(out, "\n  ]\n}}")?;
        out.flush()
    }

    /// Validate and load V1 or format 2 JSON without changing the learned IDs.
    pub fn load(path: &Path) -> io::Result<Self> {
        Self::from_json(&fs::read_to_string(path)?)
    }

    fn from_json(input: &str) -> io::Result<Self> {
        let mut fields = json::parse(input)?.object()?;
        let version = field(&mut fields, "format_version")?.number()?;
        if version != 1 && version != FORMAT_VERSION {
            return Err(invalid(format!("unsupported format_version {version}")));
        }
        for (key, expected) in policies() {
            let actual = field(&mut fields, key)?.string()?;
            if actual != expected {
                return Err(invalid(format!("unsupported {key}: {actual:?}")));
            }
        }
        let base_vocab_size: usize = integer(field(&mut fields, "base_vocab_size")?)?;
        let target_vocab_size: usize = integer(field(&mut fields, "target_vocab_size")?)?;
        let min_frequency = field(&mut fields, "min_frequency")?.number()?;
        if min_frequency == 0 {
            return Err(invalid("min_frequency must be positive"));
        }
        let tokens = field(&mut fields, "tokens")?.array()?;
        let rules = field(&mut fields, "merges")?.array()?;
        if tokens.len().checked_sub(base_vocab_size) != Some(rules.len()) {
            return Err(invalid(
                "token count must equal base_vocab_size plus merge count",
            ));
        }
        if target_vocab_size < tokens.len() {
            return Err(invalid("target_vocab_size below final size"));
        }
        let reserved = if version == FORMAT_VERSION {
            Some(read_reserved(&mut fields, tokens.len())?)
        } else {
            None
        };
        if let Some(key) = fields.keys().next() {
            return Err(invalid(format!("unexpected model field {key}")));
        }
        let mut id_to_token = Vec::with_capacity(tokens.len());
        let mut token_to_id = HashMap::with_capacity(tokens.len());
        for (i, value) in tokens.into_iter().enumerate() {
            let id = TokenId::try_from(i).map_err(|_| invalid("too many token IDs"))?;
            let token = value.string()?;
            if i < base_vocab_size
                && (!unicode_normalization::is_nfc(&token)
                    || crate::segmenter::segment(&token).len() != 1)
            {
                return Err(invalid(format!("base token {i} must be one NFC grapheme")));
            }
            if token_to_id.insert(token.clone(), id).is_some() {
                return Err(invalid(format!("duplicate token at ID {i}")));
            }
            id_to_token.push(token);
        }
        let mut merges = Vec::with_capacity(rules.len());
        let mut seen = HashSet::new();
        for (rank, value) in rules.into_iter().enumerate() {
            let mut rule = value.object()?;
            let pair_values: [Value; 2] = field(&mut rule, "pair")?
                .array()?
                .try_into()
                .map_err(|_| invalid(format!("merge {rank} requires two operands")))?;
            let [left, right] = pair_values;
            let pair: (TokenId, TokenId) = (integer(left)?, integer(right)?);
            let new_id: TokenId = integer(field(&mut rule, "new_id")?)?;
            let frequency = field(&mut rule, "frequency")?.number()?;
            if let Some(key) = rule.keys().next() {
                return Err(invalid(format!("unexpected field {key} at merge {rank}")));
            }
            if new_id as usize != base_vocab_size + rank || pair.0 >= new_id || pair.1 >= new_id {
                return Err(invalid(format!(
                    "invalid token reference or result ID at merge {rank}"
                )));
            }
            if !seen.insert(pair) {
                return Err(invalid(format!("duplicate pair at merge {rank}")));
            }
            let result = &id_to_token[new_id as usize];
            if result.strip_prefix(&id_to_token[pair.0 as usize])
                != Some(id_to_token[pair.1 as usize].as_str())
            {
                return Err(invalid(format!(
                    "token text differs from concatenation at merge {rank}"
                )));
            }
            if frequency == 0 || frequency < min_frequency {
                return Err(invalid(format!("invalid frequency at merge {rank}")));
            }
            merges.push(MergeRule {
                pair,
                new_id,
                frequency,
            });
        }
        let vocab = Vocabulary {
            id_to_token,
            token_to_id,
            frequencies: Default::default(),
        };
        Ok(Self {
            ranks: Default::default(),
            cache: None,
            reserved,
            vocab,
            base_vocab_size,
            merges,
            target_vocab_size,
            min_frequency,
        })
    }

    pub fn export_text(&self, directory: &Path) -> io::Result<()> {
        fs::create_dir(directory)?;
        let mut vocab = BufWriter::new(File::create(directory.join("vocab.txt"))?);
        for (id, token) in self.vocab.id_to_token.iter().enumerate() {
            writeln!(vocab, "ID: {} | Token: {:?}", id, token)?;
        }
        if let Some(layout) = self.reserved {
            for byte in 0..=255u8 {
                writeln!(vocab, "ID: {} | Byte: 0x{byte:02X}", layout.byte_id(byte))?;
            }
            for (name, id) in layout.specials() {
                writeln!(vocab, "ID: {id} | Special: {name}")?;
            }
        }
        vocab.flush()?;
        let mut merges = BufWriter::new(File::create(directory.join("merges.txt"))?);
        for (rank, rule) in self.merges.iter().enumerate() {
            writeln!(
                merges,
                "Rank: {} | Pair: ({}, {}) | New ID: {} | Frequency: {}",
                rank, rule.pair.0, rule.pair.1, rule.new_id, rule.frequency
            )?;
        }
        merges.flush()
    }
}

fn read_reserved(
    fields: &mut BTreeMap<String, Value>,
    text_count: usize,
) -> io::Result<ReservedTokens> {
    let layout = ReservedTokens::new(text_count)?;
    let total: usize = integer(field(fields, "total_vocab_size")?)?;
    if total != layout.pad() as usize + 1 {
        return Err(invalid("inconsistent total_vocab_size"));
    }
    let bytes = field(fields, "byte_ids")?.array()?;
    if bytes.len() != 256 {
        return Err(invalid("byte_ids requires exactly 256 IDs"));
    }
    for (value, entry) in bytes.into_iter().enumerate() {
        let id: TokenId = integer(entry)?;
        if id != layout.byte_id(value as u8) {
            return Err(invalid(format!(
                "invalid reserved ID {id} for byte {value}"
            )));
        }
    }
    let mut specials = field(fields, "special_tokens")?.object()?;
    for (name, expected) in layout.specials() {
        let id: TokenId = integer(field(&mut specials, name)?)?;
        if id != expected {
            return Err(invalid(format!("invalid reserved ID {id} for {name}")));
        }
    }
    if !specials.is_empty() {
        return Err(invalid("unsupported special token"));
    }
    Ok(layout)
}

#[cfg(test)]
mod tests;
