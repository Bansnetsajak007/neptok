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
    round_trips: usize,
    fallback_bytes: usize,
    tokens: usize,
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
            Err(e)
                if model.reserved().is_none()
                    && unknown
                    && e.kind() == io::ErrorKind::InvalidData =>
            {
                return Ok(());
            }
            Err(e) => return Err(e),
            Ok(_) if unknown && model.reserved().is_none() => {
                return Err(io::Error::other("encoder accepted unknown grapheme"));
            }
            Ok(ids) => ids,
        };
        if model.decode(&ids)? == normalized {
            self.round_trips += 1;
        } else {
            eprintln!("round trip failed on record {}", self.records);
        }
        self.tokens += ids.len();
        if let Some(layout) = model.reserved() {
            self.fallback_bytes += ids
                .iter()
                .filter(|&&id| layout.byte_value(id).is_some())
                .count();
        }
        self.words += normalized.split_whitespace().count();
        self.scalars += normalized.chars().count();
        self.bytes += normalized.len();
        self.supported_graphemes += count;
        self.supported.push((line, ids));
        Ok(())
    }
}

fn ratio(name: &str, numerator: usize, denominator: usize, factor: f64) {
    if denominator == 0 {
        println!("{name},NA");
    } else {
        println!(
            "{name},{:.8}",
            numerator as f64 * factor / denominator as f64
        );
    }
}

pub fn run(path: &Path, corpus: &Path) -> io::Result<()> {
    let model = Model::load(path)?;
    let encoder = model.encoder();
    let mut c = Counts::default();
    for record in BufReader::new(File::open(corpus)?).lines() {
        c.record(&model, &encoder, record?)?;
    }
    let supported = c.supported.len();
    let unseen = c.unknown.values().sum::<usize>();
    println!("model_bytes,{}", std::fs::metadata(path)?.len());
    println!("total_vocab_size,{}", model.vocab_size());
    println!("records,{}", c.records);
    println!("unsupported_records,{}", c.records - supported);
    println!("round_trip_records,{}", c.round_trips);
    ratio("record_coverage_pct", supported, c.records, 100.);
    ratio("round_trip_pct", c.round_trips, supported, 100.);
    ratio(
        "base_grapheme_coverage_pct",
        c.graphemes - unseen,
        c.graphemes,
        100.,
    );
    println!("tokens,{}", c.tokens);
    println!("fallback_byte_tokens,{}", c.fallback_bytes);
    ratio("fallback_pct", c.fallback_bytes, c.tokens, 100.);
    ratio("tokens_per_word", c.tokens, c.words, 1.);
    ratio("bytes_per_token", c.bytes, c.tokens, 1.);
    println!("supported_records,{}", c.supported.len());
    println!("graphemes,{}", c.graphemes);
    println!("unknown_graphemes,{unseen}");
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
    let mut enc_times = Vec::new();
    let mut dec_times = Vec::new();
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
            enc_times.push(encode_ns);
            dec_times.push(decode_ns);
            println!("encode_ns_{pass},{encode_ns}");
            println!("decode_ns_{pass},{decode_ns}");
        }
    }
    for (name, mut times) in [("encode", enc_times), ("decode", dec_times)] {
        times.sort_unstable();
        if times[1] == 0 || c.tokens == 0 {
            println!("{name}_tokens_per_second,NA");
        } else {
            println!(
                "{name}_tokens_per_second,{:.2}",
                c.tokens as f64 * 1e9 / times[1] as f64
            );
        }
    }
    if c.round_trips != supported {
        return Err(io::Error::other("evaluation detected round-trip failures"));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn coverage_counts_entire_failed_records_and_supported_text_separately() -> io::Result<()> {
        let model = Model::train_legacy(concat!(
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
    fn fallback_counts_occurrences_bytes_and_records() -> io::Result<()> {
        let model = Model::train(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/tests/fixtures/tiny_nepali.txt"
        ))?;
        let encoder = model.encoder();
        let mut counts = Counts::default();
        for line in ["नेपाल🦊🦊", "A", ""] {
            counts.record(&model, &encoder, line.into())?;
        }
        assert_eq!(counts.records, 3);
        assert_eq!(counts.round_trips, 3);
        assert_eq!(counts.unknown.values().sum::<usize>(), 3);
        assert_eq!(counts.graphemes, 6);
        assert_eq!(counts.fallback_bytes, 9);
        assert_eq!(counts.tokens, 10);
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
