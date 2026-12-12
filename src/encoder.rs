use std::collections::HashMap;
use std::io;

use crate::ReservedTokens;
use crate::bpe::{MergeRule, Pair, TokenId, merge_sequence};
use crate::normalizer::normalize;
use crate::pre_tokenizer::pre_tokenize;
use crate::segmenter::segment;
use crate::vocabulary::Vocabulary;

#[derive(Default, Debug, Clone, Copy)]
pub struct EncodeOptions {
    pub bos: bool,
    pub eos: bool,
}

pub struct Encoder<'a> {
    vocab: &'a Vocabulary,
    base_vocab_size: usize,
    pub(crate) reserved: Option<ReservedTokens>,
    merge_ranks: HashMap<Pair, (usize, TokenId)>,
}

impl<'a> Encoder<'a> {
    pub(crate) fn new(
        vocab: &'a Vocabulary,
        merge_rules: &[MergeRule],
        base_vocab_size: usize,
    ) -> Self {
        let mut merge_ranks = HashMap::new();

        for (rank, rule) in merge_rules.iter().enumerate() {
            merge_ranks.insert(rule.pair, (rank, rule.new_id));
        }

        Self {
            vocab,
            base_vocab_size,
            merge_ranks,
            reserved: None,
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
        self.encode_with_options(text, EncodeOptions::default())
    }

    pub fn encode_with_options(
        &self,
        text: &str,
        options: EncodeOptions,
    ) -> io::Result<Vec<TokenId>> {
        let mut ids = Vec::new();
        if (options.bos || options.eos) && self.reserved.is_none() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "BOS and EOS require format 2",
            ));
        }
        if let Some(layout) = self.reserved
            && options.bos
        {
            ids.push(layout.bos());
        }
        for chunk in pre_tokenize(&normalize(text)) {
            let mut sequence = Vec::new();
            for grapheme in segment(&chunk) {
                if let Some(&id) = self.vocab.token_to_id.get(grapheme)
                    && (id as usize) < self.base_vocab_size
                {
                    sequence.push(id);
                } else if let Some(layout) = self.reserved {
                    // Finish the native span before emitting the entire unknown cluster.
                    ids.extend(self.apply_bpe(std::mem::take(&mut sequence)));
                    ids.extend(grapheme.bytes().map(|byte| layout.byte_id(byte)));
                } else {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidData,
                        format!("Unknown grapheme: {:?}", grapheme),
                    ));
                }
            }
            ids.extend(self.apply_bpe(sequence));
        }
        if let Some(layout) = self.reserved
            && options.eos
        {
            ids.push(layout.eos());
        }
        Ok(ids)
    }
}
