/*
 * Read a UTF-8 corpus line by line and count each normalized grapheme.
 * Assign IDs starting at zero in sorted token order. Line endings are skipped.
 *
 * Example input file with one line
 *   रघर
 * Returned Vocabulary
 *   token_to_id   {"घ": 0, "र": 1}
 *   id_to_token   ["घ", "र"]
 *   frequencies   {"घ": 1, "र": 2}
 */

use std::collections::{BTreeMap, HashMap};
use std::fs::File;
use std::io::{self, BufRead, BufReader};

use crate::normalizer::normalize;
use crate::pre_tokenizer::pre_tokenize;
use crate::segmenter::segment;

#[derive(Debug)]
pub struct Vocabulary {
    pub token_to_id: HashMap<String, u32>,
    pub id_to_token: Vec<String>,
    pub frequencies: BTreeMap<String, u64>,
}

pub fn build_vocabulary(path: &str) -> io::Result<Vocabulary> {
    let file = File::open(path)?;
    let reader = BufReader::new(file);

    let mut frequencies: BTreeMap<String, u64> = BTreeMap::new();

    // Extract graphemes and calculate frequencies
    for line in reader.lines() {
        let line = line?;

        let normalized = normalize(&line);
        let chunks = pre_tokenize(&normalized);

        for chunk in &chunks {
            for grapheme in segment(chunk) {
                crate::training::add(frequencies.entry(grapheme.to_string()).or_default(), 1)?;
            }
        }
    }

    from_frequencies(frequencies)
}

pub(crate) fn from_frequencies(frequencies: BTreeMap<String, u64>) -> io::Result<Vocabulary> {
    // Construct vocabulary mappings
    let mut token_to_id = HashMap::new();
    let mut id_to_token = Vec::new();

    for (id, token) in frequencies.keys().enumerate() {
        let id = u32::try_from(id)
            .map_err(|_| io::Error::new(io::ErrorKind::InvalidData, "too many base tokens"))?;
        token_to_id.insert(token.clone(), id);
        id_to_token.push(token.clone());
    }

    Ok(Vocabulary {
        token_to_id,
        id_to_token,
        frequencies,
    })
}
