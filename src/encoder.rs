use crate::cache::{CacheStats, ChunkCache};
use crate::normalizer::normalized;
use crate::pre_tokenizer::visit_chunks;
use std::cmp::Reverse;
use std::collections::{BinaryHeap, HashMap};
use std::io;
use std::sync::{Arc, Mutex};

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

pub(crate) type Ranks = Arc<HashMap<Pair, (usize, TokenId)>>;
pub(crate) type SharedCache = Arc<Mutex<ChunkCache>>;

/// Borrows the vocabulary and shares immutable ranks. A cache serializes its users.
pub struct Encoder<'a> {
    vocab: &'a Vocabulary,
    base_vocab_size: usize,
    pub(crate) reserved: Option<ReservedTokens>,
    cache: Option<SharedCache>,
    merge_ranks: Ranks,
}

impl<'a> Encoder<'a> {
    #[cfg(test)]
    pub(crate) fn new(vocab: &'a Vocabulary, rules: &[MergeRule], base: usize) -> Self {
        Self::shared(vocab, Self::ranks(rules), base, None, None)
    }

    pub(crate) fn ranks(rules: &[MergeRule]) -> Ranks {
        Arc::new(
            rules
                .iter()
                .enumerate()
                .map(|(rank, rule)| (rule.pair, (rank, rule.new_id)))
                .collect(),
        )
    }

    pub(crate) fn shared(
        vocab: &'a Vocabulary,
        merge_ranks: Ranks,
        base_vocab_size: usize,
        reserved: Option<ReservedTokens>,
        cache: Option<SharedCache>,
    ) -> Self {
        Self {
            vocab,
            merge_ranks,
            base_vocab_size,
            reserved,
            cache,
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

    /// Original Phase 1 encoder for exact differential comparisons.
    pub fn encode_reference(&self, text: &str, options: EncodeOptions) -> io::Result<Vec<TokenId>> {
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

    /// Enable model-local FIFO caching. Capacity zero disables all cache operations.
    pub fn with_cache(mut self, capacity: usize) -> Self {
        self.cache = (capacity > 0).then(|| Arc::new(Mutex::new(ChunkCache::new(capacity))));
        self
    }

    pub fn cache_stats(&self) -> CacheStats {
        self.cache
            .as_ref()
            .map(|cache| cache.lock().unwrap_or_else(|e| e.into_inner()).stats())
            .unwrap_or_default()
    }

    pub fn encode_with_options(
        &self,
        text: &str,
        options: EncodeOptions,
    ) -> io::Result<Vec<TokenId>> {
        if self.reserved.is_none() && (options.bos || options.eos) {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "BOS and EOS require format 2",
            ));
        }
        let normalized = normalized(text);
        let mut ids = Vec::with_capacity(normalized.len() / 4);
        if let Some(layout) = self.reserved
            && options.bos
        {
            ids.push(layout.bos());
        }
        let mut cache = self
            .cache
            .as_ref()
            .map(|c| {
                c.lock()
                    .map_err(|_| io::Error::other("cache lock poisoned"))
            })
            .transpose()?;
        let mut span = Vec::new();
        visit_chunks(&normalized, |chunk, parts| {
            if let Some(cache) = cache.as_mut()
                && cache.append(chunk, &mut ids)
            {
                return Ok(());
            }
            let start = ids.len();
            for &g in parts {
                if let Some(&id) = self.vocab.token_to_id.get(g)
                    && (id as usize) < self.base_vocab_size
                {
                    span.push(id);
                } else if let Some(layout) = self.reserved {
                    self.emit(&mut span, &mut ids);
                    ids.extend(g.bytes().map(|b| layout.byte_id(b)));
                } else {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidData,
                        format!("Unknown grapheme: {g:?}"),
                    ));
                }
            }
            self.emit(&mut span, &mut ids);
            if let Some(cache) = cache.as_mut() {
                cache.insert(chunk, &ids[start..]);
            }
            Ok(())
        })?;
        if let Some(layout) = self.reserved
            && options.eos
        {
            ids.push(layout.eos());
        }
        Ok(ids)
    }

    fn emit(&self, span: &mut Vec<TokenId>, out: &mut Vec<TokenId>) {
        if span.len() > 64 {
            self.emit_long(span, out);
        } else {
            // Short words reuse the same allocation for all non-overlapping replacements.
            while let Some((_, pair, id)) = span
                .windows(2)
                .filter_map(|w| {
                    let pair = (w[0], w[1]);
                    self.merge_ranks
                        .get(&pair)
                        .map(|&(rank, id)| (rank, pair, id))
                })
                .min_by_key(|v| v.0)
            {
                let mut read = 0;
                let mut write = 0;
                while read < span.len() {
                    if read + 1 < span.len() && (span[read], span[read + 1]) == pair {
                        span[write] = id;
                        read += 2;
                    } else {
                        span[write] = span[read];
                        read += 1;
                    }
                    write += 1;
                }
                span.truncate(write);
            }
            out.extend_from_slice(span);
        }
        span.clear();
    }

    fn emit_long(&self, span: &mut [TokenId], out: &mut Vec<TokenId>) {
        let n = span.len();
        let mut next: Vec<_> = (1..=n).collect();
        let mut prev: Vec<_> = (0..n).map(|i| i.wrapping_sub(1)).collect();
        let mut heap = BinaryHeap::new();
        let candidate = |left: usize, right: usize, tokens: &[TokenId]| {
            let pair = (tokens[left], tokens[right]);
            self.merge_ranks
                .get(&pair)
                .map(|&(rank, id)| Reverse((rank, left, right, pair, id)))
        };
        for i in 0..n - 1 {
            if let Some(item) = candidate(i, i + 1, span) {
                heap.push(item);
            }
        }
        while let Some(Reverse((_, left, right, pair, id))) = heap.pop() {
            // A neighbor may have disappeared or changed token since insertion.
            if next[left] != right || (span[left], span[right]) != pair {
                continue;
            }
            span[left] = id;
            let after = next[right];
            next[left] = after;
            next[right] = n;
            if after < n {
                prev[after] = left;
                if let Some(item) = candidate(left, after, span) {
                    heap.push(item);
                }
            }
            if prev[left] < n
                && let Some(item) = candidate(prev[left], left, span)
            {
                heap.push(item);
            }
        }
        let mut i = 0;
        while i < n {
            out.push(span[i]);
            i = next[i];
        }
    }
}
