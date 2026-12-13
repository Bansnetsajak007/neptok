use crate::Selection;
use crate::bpe::TrainingCorpus;
use crate::normalizer::normalized;
use crate::pre_tokenizer::visit_chunks;
use crate::training::{TrainingStats, add, check_workers};
use crate::vocabulary::{Vocabulary, from_frequencies};
use std::collections::{BTreeMap, HashMap};
use std::fs::File;
use std::io::{self, BufRead, BufReader, Read};
use std::thread;
use std::time::Instant;
use unicode_segmentation::UnicodeSegmentation;

pub(crate) fn parallel<T: Sync, R: Send>(
    rows: &[T],
    workers: usize,
    process: impl Fn(usize, &[T]) -> io::Result<R> + Sync,
) -> io::Result<Vec<R>> {
    check_workers(workers)?;
    if workers == 1 || rows.len() < 2 {
        return Ok(vec![process(0, rows)?]);
    }
    thread::scope(|scope| {
        let handles = rows
            .chunks(rows.len().div_ceil(workers))
            .enumerate()
            .map(|(i, part)| {
                let process = &process;
                thread::Builder::new().spawn_scoped(scope, move || {
                    process(i * rows.len().div_ceil(workers), part)
                })
            })
            .collect::<io::Result<Vec<_>>>()?;
        handles
            .into_iter()
            .map(|handle| {
                handle
                    .join()
                    .map_err(|_| io::Error::other("worker panicked"))?
            })
            .collect()
    })
}

type Chunks = HashMap<String, u64>;

fn count(rows: &[String], chunks: &mut Chunks) -> io::Result<()> {
    for line in rows {
        visit_chunks(&normalized(line), |chunk, _| {
            if let Some(n) = chunks.get_mut(chunk) {
                add(n, 1)?;
            } else {
                chunks.insert(chunk.to_owned(), 1);
            }
            Ok(())
        })?;
    }
    Ok(())
}

fn collect(path: &str, workers: usize, policy: Selection) -> io::Result<Chunks> {
    let mut input = BufReader::new(File::open(path)?);
    let mut number = 0u64;
    let max = policy.max_record_bytes.unwrap_or(usize::MAX);
    let mut lines = std::iter::from_fn(|| {
        let mut raw = String::new();
        match input
            .by_ref()
            .take((max as u64).saturating_add(2))
            .read_line(&mut raw)
        {
            Ok(0) => None,
            Err(e) => Some(Err(e)),
            Ok(_) => {
                number += 1;
                if raw.ends_with('\n') {
                    raw.pop();
                    if raw.ends_with('\r') {
                        raw.pop();
                    }
                }
                if raw.len() > max {
                    return Some(Err(io::Error::new(
                        io::ErrorKind::InvalidData,
                        format!("record {number} exceeds byte limit"),
                    )));
                }
                if policy.jsonl {
                    #[derive(serde::Deserialize)]
                    struct Doc {
                        text: String,
                    }
                    Some(
                        serde_json::from_str::<Doc>(&raw)
                            .map(|doc| doc.text)
                            .map_err(|e| {
                                io::Error::new(
                                    io::ErrorKind::InvalidData,
                                    format!("record {number}: {e}"),
                                )
                            }),
                    )
                } else {
                    Some(Ok(raw))
                }
            }
        }
    });
    let mut chunks = Chunks::new();
    loop {
        let mut batch = Vec::new();
        let mut bytes = 0;
        for line in lines.by_ref().take(8192) {
            let line = line?;
            bytes += line.len();
            batch.push(line);
            if bytes >= 4 * 1024 * 1024 {
                break;
            }
        }
        if batch.is_empty() {
            break;
        }
        if workers == 1 {
            count(&batch, &mut chunks)?;
            continue;
        }
        for part in parallel(&batch, workers, |_, rows| {
            let mut local = Chunks::new();
            count(rows, &mut local)?;
            Ok(local)
        })? {
            for (chunk, n) in part {
                add(chunks.entry(chunk).or_default(), n)?;
            }
        }
    }
    Ok(chunks)
}

pub(crate) fn build(
    path: &str,
    workers: usize,
    policy: Selection,
    stats: &mut TrainingStats,
) -> io::Result<(Vocabulary, TrainingCorpus)> {
    let start = Instant::now();
    let chunks = collect(path, workers, policy)?;
    stats.preprocess = start.elapsed();
    let stage = Instant::now();
    let mut frequencies = BTreeMap::<String, u64>::new();
    for (chunk, &weight) in &chunks {
        for g in chunk.graphemes(true) {
            if let Some(n) = frequencies.get_mut(g) {
                add(n, weight)?;
            } else {
                frequencies.insert(g.to_owned(), weight);
            }
        }
    }
    frequencies.retain(|_, n| *n >= policy.min_grapheme_frequency);
    if let Some(cap) = policy.max_base_graphemes
        && cap < frequencies.len()
    {
        let mut ranked: Vec<_> = frequencies.into_iter().collect();
        ranked.sort_unstable_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        frequencies = ranked.into_iter().take(cap).collect();
    }
    let vocab = from_frequencies(frequencies)?;
    stats.vocabulary = stage.elapsed();
    let stage = Instant::now();
    let mut corpus = TrainingCorpus::with_capacity(chunks.len());
    for (chunk, weight) in chunks {
        // A discarded grapheme terminates the native run. Never concatenate across it.
        let mut run = Vec::new();
        for id in chunk
            .graphemes(true)
            .map(|g| vocab.token_to_id.get(g))
            .chain([None])
        {
            if let Some(&id) = id {
                run.push(id);
            } else if !run.is_empty() {
                add(corpus.entry(std::mem::take(&mut run)).or_default(), weight)?;
            }
        }
    }
    stats.corpus = stage.elapsed();
    Ok((vocab, corpus))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{bpe, vocabulary};
    #[test]
    fn weighted_preparation_matches_both_reference_passes() -> io::Result<()> {
        let path = concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/tests/fixtures/tiny_nepali.txt"
        );
        let vocab = vocabulary::build_vocabulary(path)?;
        let expected = bpe::build_training_corpus(path, &vocab)?;
        for workers in [1, 2, 4, 8] {
            let (actual, rows) = build(
                path,
                workers,
                Default::default(),
                &mut TrainingStats::default(),
            )?;
            assert_eq!(actual.frequencies, vocab.frequencies);
            assert_eq!(actual.token_to_id, vocab.token_to_id);
            assert_eq!(rows, expected);
        }
        Ok(())
    }
}
