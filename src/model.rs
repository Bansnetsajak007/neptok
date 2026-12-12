mod json;

use crate::bpe::{MergeRule, TokenId, build_training_corpus, train_bpe};
use crate::decoder::decode;
use crate::encoder::Encoder;
use crate::vocabulary::{Vocabulary, build_vocabulary};
use json::{Value, quote};
use std::collections::{BTreeMap, HashMap, HashSet};
use std::fs::{self, File};
use std::io::{self, BufWriter, Write};
use std::path::Path;

const FORMAT_VERSION: u64 = 1;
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

pub struct Model {
    vocab: Vocabulary,
    base_vocab_size: usize,
    merges: Vec<MergeRule>,
    target_vocab_size: usize,
    min_frequency: u64,
}

impl Model {
    pub fn train(path: &str) -> io::Result<Self> {
        let mut vocab = build_vocabulary(path)?;
        let base_vocab_size = vocab.id_to_token.len();
        let mut corpus = build_training_corpus(path, &vocab)?;
        let target_vocab_size = base_vocab_size + 500;
        let min_frequency = 2;
        let merges = train_bpe(&mut vocab, &mut corpus, target_vocab_size, min_frequency);
        Ok(Self {
            vocab,
            base_vocab_size,
            merges,
            target_vocab_size,
            min_frequency,
        })
    }

    pub fn contains_base_grapheme(&self, text: &str) -> bool {
        self.vocab
            .token_to_id
            .get(text)
            .is_some_and(|&id| (id as usize) < self.base_vocab_size)
    }

    pub fn encoder(&self) -> Encoder<'_> {
        Encoder::new(&self.vocab, &self.merges, self.base_vocab_size)
    }

    pub fn decode(&self, ids: &[TokenId]) -> io::Result<String> {
        decode(ids, &self.vocab)
    }

    pub fn save(&self, path: &Path) -> io::Result<()> {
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
            let result = self
                .write(BufWriter::new(file))
                .and_then(|_| fs::rename(&temp, path));
            if result.is_err() {
                let _ = fs::remove_file(temp);
            }
            return result;
        }
        Err(io::Error::other("unable to allocate temporary model file"))
    }

    fn write(&self, mut out: impl Write) -> io::Result<()> {
        writeln!(out, "{{\n  \"format_version\": {FORMAT_VERSION},")?;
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

    pub fn load(path: &Path) -> io::Result<Self> {
        Self::from_json(&fs::read_to_string(path)?)
    }

    fn from_json(input: &str) -> io::Result<Self> {
        let mut fields = json::parse(input)?.object()?;
        let version = field(&mut fields, "format_version")?.number()?;
        if version != FORMAT_VERSION {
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

#[cfg(test)]
mod tests;
