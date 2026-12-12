use std::collections::HashMap;
use std::io;

use crate::bpe::{MergeRule, Pair, TokenId, merge_sequence};
use crate::normalizer::normalize;
use crate::pre_tokenizer::pre_tokenize;
use crate::segmenter::segment;
use crate::vocabulary::Vocabulary;

pub struct Encoder<'a> {
    vocab: &'a Vocabulary,
    base_vocab_size: usize,
    merge_ranks: HashMap<Pair, (usize, TokenId)>,
}

impl<'a> Encoder<'a> {
    pub fn new(vocab: &'a Vocabulary, merge_rules: &[MergeRule], base_vocab_size: usize) -> Self {
        let mut merge_ranks = HashMap::new();

        for (rank, rule) in merge_rules.iter().enumerate() {
            merge_ranks.insert(rule.pair, (rank, rule.new_id));
        }

        Self {
            vocab,
            base_vocab_size,
            merge_ranks,
        }
    }

    // Apply learned BPE merges to a single sequence
    fn apply_bpe(&self, mut sequence: Vec<TokenId>) -> Vec<TokenId> {
        loop {
            let best_merge = sequence
                .windows(2)
                .filter_map(|window| {
                    let pair = (window[0], window[1]);

                    self.merge_ranks
                        .get(&pair)
                        .map(|&(rank, new_id)| (rank, pair, new_id))
                })
                .min_by_key(|(rank, _, _)| *rank);

            match best_merge {
                Some((_, pair, new_id)) => {
                    sequence = merge_sequence(&sequence, pair, new_id);
                }

                None => break,
            }
        }

        sequence
    }

    // Convert raw text into token IDs
    pub fn encode(&self, text: &str) -> io::Result<Vec<TokenId>> {
        let normalized = normalize(text);
        let chunks = pre_tokenize(&normalized);

        let mut token_ids = Vec::new();

        for chunk in &chunks {
            let mut sequence = Vec::new();

            for grapheme in segment(chunk) {
                let id = self
                    .vocab
                    .token_to_id
                    .get(grapheme)
                    .copied()
                    .filter(|&id| (id as usize) < self.base_vocab_size)
                    .ok_or_else(|| {
                        io::Error::new(
                            io::ErrorKind::InvalidData,
                            format!("Unknown grapheme: {:?}", grapheme),
                        )
                    })?;

                sequence.push(id);
            }

            let merged = self.apply_bpe(sequence);

            token_ids.extend(merged);
        }

        Ok(token_ids)
    }
}
