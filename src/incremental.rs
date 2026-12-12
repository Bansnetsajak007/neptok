use crate::bpe::{MergeRule, Pair, Sequence, TokenId, TrainingCorpus, merge_sequence};
use crate::training::{TrainOptions, TrainingStats, add};
use crate::vocabulary::Vocabulary;
use std::cmp::Reverse;
use std::collections::{BinaryHeap, HashMap, HashSet};
use std::io;
use std::time::Instant;

#[derive(Default)]
struct PairState {
    count: u64,
    rows: HashSet<usize>,
}

type Candidate = (u64, Reverse<Pair>);

struct Index {
    rows: Vec<(Sequence, u64)>,
    pairs: HashMap<Pair, PairState>,
    heap: BinaryHeap<Candidate>,
}

impl Index {
    fn new(corpus: TrainingCorpus) -> io::Result<Self> {
        let rows: Vec<_> = corpus.into_iter().collect();
        let mut pairs = HashMap::<Pair, PairState>::new();
        for (id, (sequence, weight)) in rows.iter().enumerate() {
            for w in sequence.windows(2) {
                let state = pairs.entry((w[0], w[1])).or_default();
                add(&mut state.count, *weight)?;
                state.rows.insert(id);
            }
        }
        let heap = Self::candidates(&pairs);
        Ok(Self { rows, pairs, heap })
    }

    fn candidates(pairs: &HashMap<Pair, PairState>) -> BinaryHeap<Candidate> {
        pairs
            .iter()
            .map(|(&pair, state)| (state.count, Reverse(pair)))
            .collect()
    }

    fn best(&mut self, vocab: &Vocabulary, min: u64) -> Option<(Pair, u64, String)> {
        while let Some((count, Reverse(pair))) = self.heap.pop() {
            if count < min {
                return None;
            }
            if !self.pairs.get(&pair).is_some_and(|s| s.count == count) {
                continue;
            }
            let token = format!(
                "{}{}",
                vocab.id_to_token[pair.0 as usize], vocab.id_to_token[pair.1 as usize]
            );
            if !vocab.token_to_id.contains_key(&token) {
                return Some((pair, count, token));
            }
        }
        None
    }

    fn apply(&mut self, pair: Pair, new_id: TokenId, stats: &mut TrainingStats) -> io::Result<()> {
        // A fresh ID makes the operation injective: expanding it recovers the old row.
        // Input rows are already aggregated, so their indices and weights stay stable.
        let affected =
            std::mem::take(&mut self.pairs.get_mut(&pair).expect("selected live pair").rows);
        stats.affected += affected.len();
        let mut dirty = HashSet::new();
        for id in affected {
            let (sequence, weight) = &mut self.rows[id];
            let merged = merge_sequence(sequence, pair, new_id);
            stats.updates += sequence.len() - 1 + merged.len() - 1;
            for w in sequence.windows(2) {
                let key = (w[0], w[1]);
                let state = self.pairs.get_mut(&key).expect("indexed adjacent pair");
                state.count = state
                    .count
                    .checked_sub(*weight)
                    .ok_or_else(|| io::Error::other("pair frequency underflow"))?;
                state.rows.remove(&id);
                dirty.insert(key);
            }
            for w in merged.windows(2) {
                let key = (w[0], w[1]);
                let state = self.pairs.entry(key).or_default();
                add(&mut state.count, *weight)?;
                state.rows.insert(id);
                dirty.insert(key);
            }
            *sequence = merged;
        }
        for key in dirty {
            let count = self.pairs[&key].count;
            if count == 0 {
                self.pairs.remove(&key);
            } else {
                self.heap.push((count, Reverse(key)));
            }
        }
        stats.heap_peak = stats.heap_peak.max(self.heap.len());
        if self.heap.len() > self.pairs.len().saturating_mul(3).saturating_add(1024) {
            self.heap = Self::candidates(&self.pairs);
            stats.rebuilds += 1;
        }
        Ok(())
    }
}

pub(crate) fn train(
    vocab: &mut Vocabulary,
    corpus: TrainingCorpus,
    target: usize,
    opts: &TrainOptions,
    stats: &mut TrainingStats,
) -> io::Result<Vec<MergeRule>> {
    let start = Instant::now();
    let mut index = Index::new(corpus)?;
    stats.initial = start.elapsed();
    stats.counting = stats.initial;
    stats.pairs = index.pairs.len();
    stats.memberships = index.pairs.values().map(|p| p.rows.len()).sum();
    stats.heap_peak = index.heap.len();
    if let Some(report) = opts.progress {
        report("index", index.pairs.len());
    }
    let mut rules = Vec::new();
    while vocab.id_to_token.len() < target {
        let stage = Instant::now();
        let Some((pair, frequency, token)) = index.best(vocab, opts.min_frequency) else {
            break;
        };
        stats.selection += stage.elapsed();
        let new_id = TokenId::try_from(vocab.id_to_token.len())
            .map_err(|_| io::Error::other("token ID overflow"))?;
        let stage = Instant::now();
        index.apply(pair, new_id, stats)?;
        stats.application += stage.elapsed();
        vocab.token_to_id.insert(token.clone(), new_id);
        vocab.id_to_token.push(token);
        rules.push(MergeRule {
            pair,
            new_id,
            frequency,
        });
        stats.merged(start, opts);
    }
    Ok(rules)
}

#[cfg(test)]
mod tests;
