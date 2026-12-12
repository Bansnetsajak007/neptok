use super::*;

const FIXTURE: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/tests/fixtures/tiny_nepali.txt"
);

#[test]
fn saved_model_matches_trained_model_without_corpus() -> io::Result<()> {
    let dir = std::env::temp_dir().join(format!("neptok-model-test-{}", std::process::id()));
    fs::create_dir(&dir)?;
    let corpus = dir.join("corpus");
    let saved = dir.join("tokenizer.json");
    let second = dir.join("again.json");
    let result = (|| {
        let text = "नेपाल  \t\0\\\" 😀 cafe\u{301}।";
        fs::write(&corpus, format!("{text}\n{text}\n"))?;
        let trained = Model::train(corpus.to_str().unwrap())?;
        fs::remove_file(&corpus)?;
        let ids = trained.encoder().encode(text)?;
        let expected = trained.decode(&ids)?;
        assert_eq!(expected, crate::normalizer::normalize(text));
        trained.save(&saved)?;
        drop(trained);
        let loaded = Model::load(&saved)?;
        let encoder = loaded.encoder();
        assert_eq!(encoder.encode(text)?, ids);
        assert_eq!(encoder.encode(&expected)?, ids);
        assert_eq!(loaded.decode(&ids)?, expected);
        assert!(encoder.encode("\n").is_err());
        assert!(encoder.encode("🦊").is_err());
        loaded.save(&second)?;
        assert_eq!(fs::read(&saved)?, fs::read(&second)?);
        fs::remove_file(&saved)?;
        assert_eq!(
            Model::load(&saved).err().unwrap().kind(),
            io::ErrorKind::NotFound
        );
        Ok(())
    })();
    fs::remove_dir_all(dir)?;
    result
}

#[test]
fn rejects_incompatible_headers_and_corrupt_merges() -> io::Result<()> {
    let mut trained = Model::train(FIXTURE)?;
    // Use a fixed vocabulary to make each corruption independent of fixture ranks.
    trained.vocab.id_to_token = ["a", "b", "ab", "aba"].map(String::from).to_vec();
    trained.base_vocab_size = 2;
    trained.merges = vec![
        MergeRule {
            pair: (0, 1),
            new_id: 2,
            frequency: 3,
        },
        MergeRule {
            pair: (2, 0),
            new_id: 3,
            frequency: 2,
        },
    ];
    let mut bytes = Vec::new();
    trained.write(&mut bytes)?;
    let valid = String::from_utf8(bytes).unwrap();
    Model::from_json(&valid)?;
    for (old, new, expected) in [
        (
            "\"format_version\": 1",
            "\"format_version\": 2",
            "unsupported format_version",
        ),
        ("grapheme-bpe", "other", "unsupported algorithm"),
        ("NFC", "NFKC", "unsupported normalization"),
        (
            "first-scalar-word-number-whitespace-symbol-v1",
            "other",
            "unsupported pre_tokenization",
        ),
        (
            "extended-grapheme-clusters",
            "other",
            "unsupported segmentation",
        ),
        ("nfc=", "unknown=", "unsupported unicode_tables"),
        (
            "\"base_vocab_size\": 2",
            "\"base_vocab_size\": 5",
            "token count",
        ),
        (
            "\"base_vocab_size\": 2",
            "\"base_vocab_size\": 1",
            "token count",
        ),
        ("\"b\"", "\"a\"", "duplicate token"),
        ("[0, 1]", "[0, 2]", "invalid token reference"),
        ("[0, 1]", "[99, 1]", "invalid token reference"),
        ("\"new_id\": 2", "\"new_id\": 3", "result ID"),
        ("[2, 0]", "[0, 1]", "duplicate pair"),
        ("\"aba\"", "\"abb\"", "concatenation"),
    ] {
        let modified = valid.replacen(old, new, 1);
        let err = Model::from_json(&modified)
            .err()
            .expect("accepted corrupt model");
        assert!(err.to_string().contains(expected), "{old} -> {new}: {err}");
    }
    Ok(())
}

#[test]
fn parses_json_escapes_and_rejects_malformed_data() -> io::Result<()> {
    assert_eq!(
        json::parse(r#""\u0928\ud83d\ude00\/\b\f""#)?.string()?,
        "न😀/\x08\x0c"
    );
    for input in [
        "{",
        "{} trailing",
        "[1,]",
        "{\"x\":1,\"x\":2}",
        "01",
        "18446744073709551616",
        r#""\ud800""#,
        r#""\udfff""#,
        r#""\q""#,
        "\"a\nb\"",
    ] {
        assert!(json::parse(input).is_err(), "accepted {input:?}");
    }
    Ok(())
}

#[test]
fn independent_training_produces_identical_models_and_contiguous_ids() -> io::Result<()> {
    let model = Model::train(FIXTURE)?;
    let mut first = Vec::new();
    let mut second = Vec::new();
    model.write(&mut first)?;
    Model::train(FIXTURE)?.write(&mut second)?;
    assert_eq!(first, second);
    let loaded = Model::from_json(std::str::from_utf8(&first).unwrap())?;
    assert_eq!(
        loaded.vocab.id_to_token.len(),
        loaded.vocab.token_to_id.len()
    );
    for (id, token) in loaded.vocab.id_to_token.iter().enumerate() {
        assert_eq!(loaded.vocab.token_to_id[token] as usize, id);
    }
    Ok(())
}
