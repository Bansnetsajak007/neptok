use std::collections::HashMap;
use std::fs::File;
use std::io::{self, BufRead, BufReader};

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

#[derive(Debug, Clone)]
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
                *corpus.entry(sequence).or_insert(0) += 1;
            }
        }
    }

    Ok(corpus)
}

// SECTION 2: Count adjacent token pairs

pub fn count_pairs(corpus: &TrainingCorpus) -> PairFrequencies {
    let mut pair_frequencies = PairFrequencies::new();

    for (sequence, frequency) in corpus {
        for window in sequence.windows(2) {
            let pair = (window[0], window[1]);

            *pair_frequencies.entry(pair).or_insert(0) += *frequency;
        }
    }

    pair_frequencies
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

pub fn merge_corpus(corpus: &mut TrainingCorpus, pair: Pair, new_id: TokenId) {
    let old_corpus = std::mem::take(corpus);

    for (sequence, frequency) in old_corpus {
        let merged_sequence = merge_sequence(&sequence, pair, new_id);

        *corpus.entry(merged_sequence).or_insert(0) += frequency;
    }
}

// SECTION 6: Complete BPE training loop

pub fn train_bpe(
    vocab: &mut Vocabulary,
    corpus: &mut TrainingCorpus,
    target_vocab_size: usize,
    min_frequency: u64,
) -> Vec<MergeRule> {
    let mut merge_rules = Vec::new();

    while vocab.id_to_token.len() < target_vocab_size {
        // Step 1: Count adjacent pairs
        let mut pair_frequencies = count_pairs(corpus);

        // Step 2: Select the best eligible pair
        let (pair, frequency, new_token) = loop {
            let Some((pair, frequency)) = get_best_pair(&pair_frequencies) else {
                println!("No eligible pairs remaining.");

                return merge_rules;
            };

            if frequency < min_frequency {
                println!("Minimum frequency threshold reached.");

                return merge_rules;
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

        // Step 3: Assign a new token ID
        let new_id = vocab.id_to_token.len() as TokenId;

        // Step 4: Update vocabulary
        vocab.token_to_id.insert(new_token.clone(), new_id);
        vocab.id_to_token.push(new_token.clone());

        // Step 5: Apply merge throughout corpus
        merge_corpus(corpus, pair, new_id);

        // Step 6: Store merge rule
        merge_rules.push(MergeRule {
            pair,
            new_id,
            frequency,
        });

        println!(
            "Merge: {} | Pair: {:?} | Token: {:?} \
             | Frequency: {} | Vocabulary: {}",
            merge_rules.len(),
            pair,
            new_token,
            frequency,
            vocab.id_to_token.len()
        );
    }

    merge_rules
}
