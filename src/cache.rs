use crate::TokenId;
use std::collections::{HashMap, VecDeque};
use std::sync::Arc;

#[derive(Clone, Copy, Debug, Default)]
pub struct CacheStats {
    pub hits: u64,
    pub misses: u64,
    pub entries: usize,
}

#[derive(Default)]
pub(crate) struct ChunkCache {
    capacity: usize,
    order: VecDeque<Arc<str>>,
    values: HashMap<Arc<str>, Vec<TokenId>>,
    stats: CacheStats,
}

impl ChunkCache {
    pub(crate) fn new(capacity: usize) -> Self {
        Self {
            capacity,
            ..Default::default()
        }
    }
    pub(crate) fn stats(&self) -> CacheStats {
        CacheStats {
            entries: self.values.len(),
            ..self.stats
        }
    }
    pub(crate) fn append(&mut self, chunk: &str, out: &mut Vec<TokenId>) -> bool {
        if let Some(ids) = self.values.get(chunk) {
            self.stats.hits = self.stats.hits.saturating_add(1);
            out.extend_from_slice(ids);
            true
        } else {
            self.stats.misses = self.stats.misses.saturating_add(1);
            false
        }
    }
    pub(crate) fn insert(&mut self, chunk: &str, ids: &[TokenId]) {
        // One fallback ID per UTF-8 byte is the maximum possible output.
        if chunk.len() > 256 || self.capacity == 0 {
            return;
        }
        if self.order.len() == self.capacity
            && let Some(old) = self.order.pop_front()
        {
            self.values.remove(&old);
        }
        let key: Arc<str> = chunk.into();
        self.order.push_back(key.clone());
        self.values.insert(key, ids.to_owned());
    }
}
