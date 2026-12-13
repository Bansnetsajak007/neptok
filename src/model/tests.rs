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
        let trained = Model::train_legacy(corpus.to_str().unwrap())?;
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
    let mut trained = Model::train_legacy(FIXTURE)?;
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
    let mislabeled = valid.replacen("\"format_version\": 1", "\"format_version\": 2", 1);
    assert!(Model::from_json(&mislabeled).is_err());
    for (old, new, expected) in [
        (
            "\"format_version\": 1",
            "\"format_version\": 3",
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

fn serialized(model: &Model) -> io::Result<String> {
    let mut bytes = Vec::new();
    model.write(&mut bytes)?;
    Ok(String::from_utf8(bytes).unwrap())
}

#[test]
fn v2_rejects_wrong_sizes_missing_bytes_and_reserved_collisions() -> io::Result<()> {
    let json = serialized(&Model::train(FIXTURE)?)?;
    for (old, new) in [
        ("\"min_frequency\": 2", "\"min_frequency\": 0"),
        ("\"total_vocab_size\": 285", "\"total_vocab_size\": 284"),
        ("\"byte_ids\": [26, 27,", "\"byte_ids\": [26,"),
        ("[26, 27, 28", "[26, 26, 28"),
        ("[26, 27, 28", "[27, 26, 28"),
        ("[26, 27, 28", "[25, 27, 28"),
        ("[26, 27, 28", "[282, 27, 28"),
        ("[26, 27, 28", "[4294967296, 27, 28"),
        ("\"PAD\": 284", "\"PAD\": 283"),
        ("\"EOS\": 283", "\"EOS\": 0"),
        ("\"BOS\": 282", "\"BOS\": 281"),
        ("\"BOS\": 282", "\"UNK\": 282"),
        ("\"format_version\": 2", "\"format_version\": 1"),
        ("\"pair\": [1, 3]", "\"pair\": [26, 3]"),
        ("\"pair\": [1, 3]", "\"pair\": [1, 282]"),
        ("\"new_id\": 18", "\"new_id\": 17"),
    ] {
        let modified = json.replacen(old, new, 1);
        assert_ne!(modified, json, "missing fixture fragment {old}");
        let error = Model::from_json(&modified)
            .err()
            .expect("corruption accepted");
        assert_eq!(error.kind(), io::ErrorKind::InvalidData);
    }
    Ok(())
}

#[test]
fn legacy_upgrade_and_v2_reload_preserve_native_ids_and_controls() -> io::Result<()> {
    use crate::EncodeOptions;
    let v1 = serialized(&Model::train_legacy(FIXTURE)?)?;
    let legacy = Model::from_json(&v1)?;
    assert_eq!(serialized(&legacy)?, v1);
    assert!(legacy.reserved().is_none());
    let options = EncodeOptions {
        bos: true,
        eos: true,
    };
    assert!(
        legacy
            .encoder()
            .encode_with_options("नेपाल", options)
            .is_err()
    );
    assert!(legacy.encoder().encode("Ω").is_err());
    assert!(legacy.decode(&[26]).is_err());
    let old = legacy.encoder().encode("नेपाल एक सुन्दर देश हो।")?;
    let upgraded = legacy.upgrade()?;
    assert_eq!(old, upgraded.encoder().encode("नेपाल एक सुन्दर देश हो।")?);
    let v2 = serialized(&upgraded)?;
    assert_eq!(serialized(&Model::train(FIXTURE)?)?, v2);
    let text = "नेपाल\ncafe\u{301}🦊";
    let ids = upgraded.encoder().encode_with_options(text, options)?;
    for _ in 0..3 {
        let loaded = Model::from_json(&v2)?;
        assert_eq!(loaded.reserved(), upgraded.reserved());
        assert_eq!(ids, loaded.encoder().encode_with_options(text, options)?);
        assert_eq!(loaded.decode(&ids)?, upgraded.decode(&ids)?);
        assert_eq!(serialized(&loaded)?, v2);
        assert!(loaded.upgrade().is_err());
    }
    Ok(())
}

#[test]
fn deterministic_parallel_training_and_batch_errors() -> io::Result<()> {
    use crate::EncodeOptions;
    let data = std::env::temp_dir().join(format!("neptok-workers-{}", std::process::id()));
    let lines = "a b aaa aaaa abab आमा नेपाल। 123 क़\nक्‍षिँ👩‍💻  ababababa\n".repeat(4200);
    fs::write(&data, lines)?;
    let path = data.to_str().unwrap();
    let reference = Model::train_legacy(path)?;
    let rows = ["a", "b", "Ж"];
    assert!(
        reference
            .encode_batch(&rows, 2, 32, EncodeOptions::default())
            .is_err()
    );
    let expected = reference.upgrade()?;
    let options = EncodeOptions {
        bos: true,
        eos: true,
    };
    let rows: Vec<_> = (0..321).map(|i| format!("नेपाल {i}🦊\n")).collect();
    let ids = rows
        .iter()
        .map(|s| expected.encoder().encode_reference(s, options))
        .collect::<io::Result<Vec<_>>>()?;
    for workers in [1, 2, 4, 8] {
        let (actual, _) = Model::train_with_options(
            path,
            TrainOptions {
                workers,
                backend: TrainerBackend::Optimized,
                ..Default::default()
            },
        )?;
        assert_eq!(serialized(&expected)?, serialized(&actual)?);
        assert_eq!(ids, actual.encode_batch(&rows, workers, 0, options)?);
        assert_eq!(ids, actual.encode_batch(&rows, workers, 8, options)?);
    }
    for workers in [0, 65] {
        assert!(expected.encode_batch(&rows, workers, 0, options).is_err());
        assert!(
            Model::train_with_options(
                path,
                TrainOptions {
                    workers,
                    ..Default::default()
                }
            )
            .is_err()
        );
    }
    fs::remove_file(data)
}

#[test]
fn cache_is_bounded_model_local_and_control_free() -> io::Result<()> {
    use crate::EncodeOptions;
    let model = Model::train(FIXTURE)?;
    let enc = model.encoder().with_cache(2);
    let plain = enc.encode("नेपाल")?;
    let controls = EncodeOptions {
        bos: true,
        eos: true,
    };
    let marked = enc.encode_with_options("नेपाल", controls)?;
    assert_eq!(plain, marked[1..marked.len() - 1]);
    assert_eq!(enc.cache_stats().hits, 1);
    enc.encode("a")?;
    enc.encode("b")?;
    enc.encode("नेपाल")?;
    assert_eq!(enc.cache_stats().misses, 4);
    assert_eq!(enc.cache_stats().entries, 2);
    let long = "a".repeat(257);
    enc.encode(&long)?;
    enc.encode(&long)?;
    assert_eq!(enc.cache_stats().hits, 1);
    let off = model.encoder().with_cache(0);
    assert_eq!(off.encode("नेपाल")?, plain);
    assert_eq!(off.cache_stats().entries, 0);
    let (other, _) = Model::train_with_options(
        FIXTURE,
        TrainOptions {
            merges: 0,
            ..Default::default()
        },
    )?;
    let other = other.encoder().with_cache(2);
    assert_ne!(other.encode("नेपाल")?, plain);
    assert_eq!(other.cache_stats().hits, 0);
    Ok(())
}

#[test]
fn pruning_1000_budget_cases() -> io::Result<()> {
    use crate::{Selection, bpe, corpus};
    use std::collections::{BTreeMap, HashMap};
    let path = std::env::temp_dir().join(format!("prune-{}", std::process::id()));
    let file = path.to_str().unwrap();
    let mut state = 0x4e5034_u64;
    let mut random = |n: u64| {
        state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
        (state >> 32) % n
    };
    for _ in 0..1000 {
        let rows: Vec<String> = (0..1 + random(10))
            .map(|_| {
                (0..1 + random(18))
                    .map(|_| (b'a' + random(7) as u8) as char)
                    .collect()
            })
            .collect();
        fs::write(&path, rows.join("\n"))?;
        let cap = random(8) as usize;
        let floor = 1 + random(6);
        let total = 259 + cap + random(12) as usize;
        let policy = Selection {
            min_grapheme_frequency: floor,
            max_base_graphemes: Some(cap),
            vocab_size: Some(total),
            ..Default::default()
        };
        let mut counts = BTreeMap::new();
        for c in rows.iter().flat_map(|s| s.chars()) {
            *counts.entry(c.to_string()).or_insert(0u64) += 1
        }
        let mut ranked: Vec<_> = counts.into_iter().filter(|(_, v)| *v >= floor).collect();
        ranked.sort_by_key(|(_, n)| std::cmp::Reverse(*n));
        let expected: BTreeMap<_, _> = ranked.into_iter().take(cap).collect();
        let (base, seq) = corpus::build(file, 1, policy, &mut Default::default())?;
        assert_eq!(base.frequencies, expected);
        let mut independent = HashMap::new();
        for row in &rows {
            for run in row
                .split(|c: char| !expected.contains_key(&c.to_string()))
                .filter(|s| !s.is_empty())
            {
                let ids: Vec<_> = run
                    .chars()
                    .map(|c| expected.keys().position(|k| *k == c.to_string()).unwrap() as u32)
                    .collect();
                *independent.entry(ids).or_insert(0u64) += 1;
            }
        }
        assert_eq!(seq, independent);
        assert_eq!(bpe::count_pairs(&seq)?, bpe::count_pairs(&independent)?);
        let mut opts = TrainOptions {
            min_frequency: 1 + random(4),
            ..Default::default()
        };
        let (fast, _) = Model::train_selected(file, opts, policy)?;
        opts.backend = TrainerBackend::Reference;
        let (slow, _) = Model::train_selected(file, opts, policy)?;
        assert_eq!(serialized(&slow)?, serialized(&fast)?);
        assert!(fast.vocab_size() <= total);
        for row in rows {
            let ids = fast.encode(&row)?;
            assert_eq!(
                ids,
                slow.encoder().encode_reference(&row, Default::default())?
            );
            assert_eq!(fast.decode(&ids)?, row);
        }
    }
    fs::remove_file(path)
}
