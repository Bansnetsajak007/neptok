use crate::training::{TrainOptions, TrainingStats, add};
use std::collections::HashMap;
use std::fs::File;
use std::io::{self, BufRead, BufReader};
use std::time::Instant;

use crate::normalizer::normalize;
use crate::pre_tokenizer::pre_tokenize;
use crate::segmenter::segment;
use crate::vocabulary::Vocabulary;

// Type aliases
pub type TokenId = u32;
pub type Pair = (TokenId, TokenId);
pub type Sequence = Vec<TokenId>;
pub type TrainingCorpus = HashMap<Sequence, u64>;
pub type PairFrequencies = HashMap<Pair, u64>;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MergeRule {
    pub pair: Pair,
    pub new_id: TokenId,
    pub frequency: u64,
}

// SECTION 1: Build weighted training corpus

pub fn build_training_corpus(path: &str, vocab: &Vocabulary) -> io::Result<TrainingCorpus> {
    let file = File::open(path)?;
    let reader = BufReader::new(file);

    let mut corpus = TrainingCorpus::new();

    for line in reader.lines() {
        let line = line?;

        let normalized = normalize(&line);
        let chunks = pre_tokenize(&normalized);

        for chunk in &chunks {
            let mut sequence = Sequence::new();

            for grapheme in segment(chunk) {
                let id = vocab.token_to_id.get(grapheme).ok_or_else(|| {
                    io::Error::new(
                        io::ErrorKind::InvalidData,
                        format!("Unknown grapheme: {}", grapheme),
                    )
                })?;

                sequence.push(*id);
            }

            if !sequence.is_empty() {
                add(corpus.entry(sequence).or_default(), 1)?;
            }
        }
    }

    Ok(corpus)
}

// SECTION 2: Count adjacent token pairs

pub fn count_pairs(corpus: &TrainingCorpus) -> io::Result<PairFrequencies> {
    let mut pair_frequencies = PairFrequencies::new();

    for (sequence, frequency) in corpus {
        for window in sequence.windows(2) {
            let pair = (window[0], window[1]);

            add(pair_frequencies.entry(pair).or_default(), *frequency)?;
        }
    }

    Ok(pair_frequencies)
}

// SECTION 3: Find the most frequent pair

pub fn get_best_pair(pair_frequencies: &PairFrequencies) -> Option<(Pair, u64)> {
    pair_frequencies
        .iter()
        .map(|(&pair, &frequency)| (pair, frequency))
        .max_by(|(pair_a, freq_a), (pair_b, freq_b)| {
            freq_a.cmp(freq_b).then_with(|| pair_b.cmp(pair_a))
        })
}

// SECTION 4: Merge a pair within a sequence

pub fn merge_sequence(sequence: &[TokenId], pair: Pair, new_id: TokenId) -> Sequence {
    let mut merged = Vec::with_capacity(sequence.len());

    let mut i = 0;

    while i < sequence.len() {
        if i + 1 < sequence.len() && sequence[i] == pair.0 && sequence[i + 1] == pair.1 {
            merged.push(new_id);

            i += 2;
        } else {
            merged.push(sequence[i]);

            i += 1;
        }
    }

    merged
}

// SECTION 5: Merge a pair throughout the corpus

pub fn merge_corpus(corpus: &mut TrainingCorpus, pair: Pair, new_id: TokenId) -> io::Result<()> {
    let old_corpus = std::mem::take(corpus);

    for (sequence, frequency) in old_corpus {
        let merged_sequence = merge_sequence(&sequence, pair, new_id);

        add(corpus.entry(merged_sequence).or_default(), frequency)?;
    }
    Ok(())
}

// SECTION 6: Complete BPE training loop

pub fn train_bpe(
    vocab: &mut Vocabulary,
    corpus: &mut TrainingCorpus,
    target_vocab_size: usize,
    opts: &TrainOptions,
    stats: &mut TrainingStats,
) -> io::Result<Vec<MergeRule>> {
    let start = Instant::now();
    let mut merge_rules = Vec::new();

    while vocab.id_to_token.len() < target_vocab_size {
        // Step 1: Count adjacent pairs
        let stage = Instant::now();
        let mut pair_frequencies = count_pairs(corpus)?;
        stats.counting += stage.elapsed();
        if merge_rules.is_empty() {
            stats.initial = stats.counting;
            stats.pairs = pair_frequencies.len();
        }
        let stage = Instant::now();

        // Step 2: Select the best eligible pair
        let (pair, frequency, new_token) = loop {
            let Some((pair, frequency)) = get_best_pair(&pair_frequencies) else {
                return Ok(merge_rules);
            };

            if frequency < opts.min_frequency {
                return Ok(merge_rules);
            }

            let left = &vocab.id_to_token[pair.0 as usize];
            let right = &vocab.id_to_token[pair.1 as usize];

            let new_token = format!("{}{}", left, right);

            // Avoid assigning multiple IDs to the same text
            if vocab.token_to_id.contains_key(&new_token) {
                pair_frequencies.remove(&pair);
                continue;
            }

            break (pair, frequency, new_token);
        };

        stats.selection += stage.elapsed();
        // Step 3: Assign a new token ID
        let new_id = vocab.id_to_token.len() as TokenId;

        // Step 4: Update vocabulary
        vocab.token_to_id.insert(new_token.clone(), new_id);
        vocab.id_to_token.push(new_token.clone());

        // Step 5: Apply merge throughout corpus
        let stage = Instant::now();
        merge_corpus(corpus, pair, new_id)?;
        stats.application += stage.elapsed();

        // Step 6: Store merge rule
        merge_rules.push(MergeRule {
            pair,
            new_id,
            frequency,
        });

        stats.merged(start, opts);
    }
    Ok(merge_rules)
}
