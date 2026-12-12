use crate::bpe::TrainingCorpus;
use crate::normalizer::normalized;
use crate::pre_tokenizer::visit_chunks;
use crate::training::{TrainingStats, add, check_workers};
use crate::vocabulary::{Vocabulary, from_frequencies};
use std::collections::{BTreeMap, HashMap};
use std::fs::File;
use std::io::{self, BufRead, BufReader};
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

fn collect(path: &str, workers: usize) -> io::Result<Chunks> {
    let mut lines = BufReader::new(File::open(path)?).lines();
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
    stats: &mut TrainingStats,
) -> io::Result<(Vocabulary, TrainingCorpus)> {
    let start = Instant::now();
    let chunks = collect(path, workers)?;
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
    let vocab = from_frequencies(frequencies)?;
    stats.vocabulary = stage.elapsed();
    let stage = Instant::now();
    let mut corpus = TrainingCorpus::with_capacity(chunks.len());
    for (chunk, weight) in chunks {
        let row = chunk
            .graphemes(true)
            .map(|g| vocab.token_to_id[g])
            .collect();
        add(corpus.entry(row).or_default(), weight)?;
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
            let (actual, rows) = build(path, workers, &mut TrainingStats::default())?;
            assert_eq!(actual.frequencies, vocab.frequencies);
            assert_eq!(actual.token_to_id, vocab.token_to_id);
            assert_eq!(rows, expected);
        }
        Ok(())
    }
}
