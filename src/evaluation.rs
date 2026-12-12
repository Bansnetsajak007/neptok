use crate::{
    bpe::TokenId, encoder::Encoder, model::Model, normalizer::normalize,
    pre_tokenizer::pre_tokenize, segmenter::segment,
};
use std::{
    collections::BTreeMap,
    fs::File,
    hint::black_box,
    io::{self, BufRead, BufReader},
    path::Path,
    time::Instant,
};

#[derive(Default)]
struct Counts {
    records: usize,
    graphemes: usize,
    unknown: BTreeMap<String, usize>,
    supported: Vec<(String, Vec<TokenId>)>,
    words: usize,
    bytes: usize,
    scalars: usize,
    supported_graphemes: usize,
}

impl Counts {
    fn record(&mut self, model: &Model, encoder: &Encoder<'_>, line: String) -> io::Result<()> {
        self.records += 1;
        let normalized = normalize(&line);
        let mut count = 0;
        let mut unknown = false;
        for chunk in pre_tokenize(&normalized) {
            for g in segment(&chunk) {
                count += 1;
                if !model.contains_base_grapheme(g) {
                    *self.unknown.entry(g.to_owned()).or_default() += 1;
                    unknown = true;
                }
            }
        }
        self.graphemes += count;
        let ids = match encoder.encode(&line) {
            Err(e) if unknown && e.kind() == io::ErrorKind::InvalidData => return Ok(()),
            Err(e) => return Err(e),
            Ok(_) if unknown => return Err(io::Error::other("encoder accepted unknown grapheme")),
            Ok(ids) => ids,
        };
        if model.decode(&ids)? != normalized {
            return Err(io::Error::other(format!(
                "round trip failed on record {}",
                self.records
            )));
        }
        self.words += normalized.split_whitespace().count();
        self.scalars += normalized.chars().count();
        self.bytes += normalized.len();
        self.supported_graphemes += count;
        self.supported.push((line, ids));
        Ok(())
    }
}

pub fn run(model: &Model, corpus: &Path) -> io::Result<()> {
    let encoder = model.encoder();
    let mut c = Counts::default();
    for record in BufReader::new(File::open(corpus)?).lines() {
        c.record(model, &encoder, record?)?;
    }
    println!("records,{}", c.records);
    println!("supported_records,{}", c.supported.len());
    println!("graphemes,{}", c.graphemes);
    println!("unknown_graphemes,{}", c.unknown.values().sum::<usize>());
    println!("supported_graphemes,{}", c.supported_graphemes);
    println!("words,{}", c.words);
    println!("normalized_bytes,{}", c.bytes);
    println!("code_points,{}", c.scalars);
    let mut lengths = BTreeMap::new();
    for (_, ids) in &c.supported {
        *lengths.entry(ids.len()).or_insert(0usize) += 1;
    }
    for (length, count) in lengths {
        println!("length_{length},{count}");
    }
    for (g, count) in c.unknown {
        let codes = g
            .chars()
            .map(|c| format!("U+{:04X}", c as u32))
            .collect::<Vec<_>>()
            .join(" ");
        println!("unknown_{codes},{count}");
    }

    // One warm-up and three measured passes over the same in-memory records.
    for pass in 0..4 {
        let start = Instant::now();
        for (line, _) in &c.supported {
            black_box(encoder.encode(black_box(line))?);
        }
        let encode_ns = start.elapsed().as_nanos();
        let start = Instant::now();
        for (_, ids) in &c.supported {
            black_box(model.decode(black_box(ids))?);
        }
        let decode_ns = start.elapsed().as_nanos();
        if pass > 0 {
            println!("encode_ns_{pass},{encode_ns}");
            println!("decode_ns_{pass},{decode_ns}");
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn coverage_counts_entire_failed_records_and_supported_text_separately() -> io::Result<()> {
        let model = Model::train(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/tests/fixtures/tiny_nepali.txt"
        ))?;
        let encoder = model.encoder();
        let mut c = Counts::default();
        for line in ["नेपाल  cafe\u{301}", "नेपाल🦊🦊", ""] {
            c.record(&model, &encoder, line.into())?;
        }
        assert_eq!((c.records, c.supported.len(), c.words), (3, 2, 2));
        assert_eq!(
            (c.graphemes, c.supported_graphemes, c.unknown["🦊"]),
            (14, 9, 2)
        );
        assert_eq!(c.bytes, "नेपाल  café".len());
        Ok(())
    }
    #[test]
    fn unicode_pipeline_reconstructs_nfc_and_preserves_clusters() {
        let input = "क्ष  e\u{301}\t१२ 42?!\n👩‍💻";
        let nfc = normalize(input);
        assert_eq!(normalize(&nfc), nfc);
        assert_eq!(pre_tokenize(&nfc).concat(), nfc);
        assert_eq!(segment("क्ष👩‍💻é"), ["क्ष", "👩‍💻", "é"]);
    }
}
