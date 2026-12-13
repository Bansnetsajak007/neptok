//! Grapheme BPE with NFC normalization and strict decoding.
//!
//! [Model] owns the vocabulary. Share it across threads, borrow an [Encoder]
//! for repeated calls, or use ordered batch operations with 1–64 workers.
//! Errors retain [std::io::ErrorKind] and batch failures carry [BatchError].
//!
//! ```no_run
//! # fn main() -> std::io::Result<()> {
//! use neptok::{Model, SpecialPolicy};
//! let model = Model::load("tokenizer-v2.json".as_ref())?;
//! let ids = model.encode("मेरो नाम सजक हो।")?;
//! assert_eq!(model.decode(&ids)?, "मेरो नाम सजक हो।");
//! let rows = model.encode_batch(&["नेपाल", ""], 2, 0, Default::default())?;
//! let texts = model.decode_batch(&rows, 2, SpecialPolicy::Skip)?;
//! # Ok(()) }
//! ```
mod bpe;
mod cache;
pub use cache::CacheStats;
mod corpus;
pub mod dataset;
mod decoder;
mod encoder;
pub mod evaluation;
mod incremental;
mod model;
mod normalizer;
mod pre_tokenizer;
mod reserved;
mod segmenter;
mod training;
mod vocabulary;
pub use training::{Selection, TrainOptions, TrainerBackend, TrainingStats};

pub use bpe::TokenId;
pub use decoder::SpecialPolicy;
pub use encoder::{EncodeOptions, Encoder};
pub use model::{BatchError, Model, Token};
pub use reserved::ReservedTokens;

#[cfg(test)]
mod phase8_tests;
