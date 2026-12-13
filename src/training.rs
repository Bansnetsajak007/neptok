use std::io;
use std::time::{Duration, Instant};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TrainerBackend {
    Reference,
    Optimized,
}

#[derive(Clone, Copy, Debug)]
pub struct TrainOptions {
    pub backend: TrainerBackend,
    pub workers: usize,
    pub merges: usize,
    pub min_frequency: u64,
    /// Optional coarse progress hook. Called before BPE, after indexing and every 100 rules.
    pub progress: Option<fn(&str, usize)>,
}

impl Default for TrainOptions {
    fn default() -> Self {
        Self {
            backend: TrainerBackend::Optimized,
            workers: 1,
            merges: 500,
            min_frequency: 2,
            progress: None,
        }
    }
}

pub(crate) fn check_workers(workers: usize) -> io::Result<()> {
    if !(1..=64).contains(&workers) {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "workers must be between 1 and 64",
        ));
    }
    Ok(())
}

#[derive(Debug, Default)]
pub struct TrainingStats {
    pub preprocess: Duration,
    pub vocabulary: Duration,
    pub corpus: Duration,
    pub bpe: Duration,
    pub total: Duration,
    pub initial: Duration,
    pub counting: Duration,
    pub selection: Duration,
    pub application: Duration,
    pub first_select: Duration,
    pub first_apply: Duration,
    pub first_100: Duration,
    pub sequences: usize,
    pub merges: usize,
    pub pairs: usize,
    pub memberships: usize,
    pub heap_peak: usize,
    pub rebuilds: usize,
    pub affected: usize,
    pub updates: usize,
}

impl TrainingStats {
    pub(crate) fn merged(&mut self, begin: Instant, opts: &TrainOptions) {
        self.merges += 1;
        if self.merges == 1 {
            self.first_select = self.selection;
            self.first_apply = self.application;
        }
        if self.merges == 100 {
            self.first_100 = begin.elapsed();
        }
        if self.merges.is_multiple_of(100)
            && let Some(report) = opts.progress
        {
            report("merges", self.merges);
        }
    }
}

pub(crate) fn add(total: &mut u64, weight: u64) -> io::Result<()> {
    *total = total
        .checked_add(weight)
        .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "frequency overflow"))?;
    Ok(())
}

/// Additional selection and resource policies. A total size replaces the merge budget.
#[derive(Clone, Copy, Debug)]
pub struct Selection {
    pub vocab_size: Option<usize>,
    pub min_grapheme_frequency: u64,
    pub max_base_graphemes: Option<usize>,
    /// Read one JSON object with a string "text" per line.
    pub jsonl: bool,
    pub max_record_bytes: Option<usize>,
    pub max_input_bytes: Option<u64>,
}
impl Default for Selection {
    fn default() -> Self {
        Self {
            vocab_size: None,
            min_grapheme_frequency: 1,
            max_base_graphemes: None,
            jsonl: false,
            max_record_bytes: None,
            max_input_bytes: None,
        }
    }
}
