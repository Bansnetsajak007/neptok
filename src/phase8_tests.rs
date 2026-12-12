use crate::{bpe, vocabulary};
use crate::{
    bpe::{build_training_corpus, train_bpe},
    decoder::decode,
    encoder::Encoder,
    vocabulary::build_vocabulary,
};
use bpe::{MergeRule, TokenId};
use std::io;
use vocabulary::Vocabulary;

fn vocabulary(tokens: &[&str]) -> Vocabulary {
    Vocabulary {
        token_to_id: tokens
            .iter()
            .enumerate()
            .map(|(i, &s)| (s.to_owned(), i as TokenId))
            .collect(),
        id_to_token: tokens.iter().map(|&s| s.to_owned()).collect(),
        frequencies: Default::default(),
    }
}

#[test]
fn learned_rank_precedes_position_and_frequency() -> io::Result<()> {
    let vocab = vocabulary(&["a", "b", "c", "bc", "ab"]);
    let rules = [
        MergeRule {
            pair: (1, 2),
            new_id: 3,
            frequency: 1,
        },
        MergeRule {
            pair: (0, 1),
            new_id: 4,
            frequency: 20,
        },
    ];
    assert_eq!(Encoder::new(&vocab, &rules, 3).encode("abc")?, [0, 3]);
    Ok(())
}

#[test]
fn overlapping_pairs_merge_left_to_right() -> io::Result<()> {
    let vocab = vocabulary(&["a", "aa"]);
    let rules = [MergeRule {
        pair: (0, 0),
        new_id: 1,
        frequency: 4,
    }];
    assert_eq!(Encoder::new(&vocab, &rules, 1).encode("aaaaa")?, [1, 1, 0]);
    Ok(())
}

#[test]
fn merges_stop_at_chunk_boundaries() -> io::Result<()> {
    let vocab = vocabulary(&["a", "!", "a!"]);
    let rules = [MergeRule {
        pair: (0, 1),
        new_id: 2,
        frequency: 2,
    }];
    assert_eq!(Encoder::new(&vocab, &rules, 2).encode("a!")?, [0, 1]);
    Ok(())
}

#[test]
fn empty_input_round_trips() -> io::Result<()> {
    let vocab = vocabulary(&[]);
    let ids = Encoder::new(&vocab, &[], 0).encode("")?;
    assert!(ids.is_empty());
    assert_eq!(decode(&ids, &vocab)?, "");
    Ok(())
}

#[test]
fn rejects_unknown_and_non_base_graphemes() {
    let vocab = vocabulary(&["a", "é"]);
    let encoder = Encoder::new(&vocab, &[], 1);
    for text in ["az", "é"] {
        let error = encoder.encode(text).unwrap_err();
        assert_eq!(error.kind(), io::ErrorKind::InvalidData);
        assert!(error.to_string().contains("Unknown grapheme"));
    }
}

#[test]
fn decoding_rejects_invalid_id() {
    let vocab = vocabulary(&["a"]);
    assert_eq!(
        decode(&[0, 1], &vocab).unwrap_err().kind(),
        io::ErrorKind::InvalidData
    );
}

#[test]
fn trained_fixture_round_trips_normalized_text_deterministically() -> io::Result<()> {
    let path = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/fixtures/tiny_nepali.txt"
    );
    let mut vocab = build_vocabulary(path)?;
    let base_size = vocab.id_to_token.len();
    let mut corpus = build_training_corpus(path, &vocab)?;
    let rules = train_bpe(
        &mut vocab,
        &mut corpus,
        base_size + 500,
        &Default::default(),
        &mut Default::default(),
    )?;
    let encoder = Encoder::new(&vocab, &rules, base_size);
    let input = "नेपाल  एक सुन्दर देश हो। cafe\u{301}";
    let ids = encoder.encode(input)?;
    assert_eq!(ids[0], vocab.token_to_id["नेपाल"]);
    assert!(ids[0] as usize >= base_size);
    assert_eq!(encoder.encode(input)?, ids);
    assert_eq!(decode(&ids, &vocab)?, "नेपाल  एक सुन्दर देश हो। café");
    Ok(())
}

#[test]
fn long_rank_queue_discards_stale_neighbors_and_keeps_leftmost_ties() -> io::Result<()> {
    let vocab = vocabulary(&["a", "b", "c", "bc", "ab", "aa", "aaaa", "abc"]);
    let rules: Vec<_> = [(1, 2), (0, 1), (0, 0), (5, 5), (0, 3)]
        .into_iter()
        .enumerate()
        .map(|(i, pair)| MergeRule {
            pair,
            new_id: 3 + i as u32,
            frequency: 2,
        })
        .collect();
    let enc = Encoder::new(&vocab, &rules, 3);
    for length in [63, 64, 65, 129, 1025, 4097] {
        for seed in ["a", "abc", "aabca", "aaabcab", "bca"] {
            let text = seed.repeat(length);
            assert_eq!(
                enc.encode(&text)?,
                enc.encode_reference(&text, Default::default())?
            );
        }
    }
    Ok(())
}
