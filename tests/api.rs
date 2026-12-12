//! Consumer-level checks for model sharing, batch indexing and streaming.
use neptok::{BatchError, Model, SpecialPolicy, Token, dataset};
use std::{fs, io, path::Path};

#[test]
fn public_api() -> io::Result<()> {
    let temp = std::env::temp_dir().join(format!("neptok-api-{}", std::process::id()));
    fs::create_dir(&temp)?;
    let file = temp.join("model");
    Model::train("tests/fixtures/tiny_nepali.txt")?.save_new(&file)?;
    let model = Model::load(&file)?.with_cache(4);
    let layout = model.reserved().unwrap();
    assert_eq!(model.model_version(), 2);
    assert_eq!(model.native_vocab_size() + 259, model.vocab_size());
    assert_eq!(
        model.id_to_token(layout.byte_id(255)),
        Some(Token::Byte(255))
    );
    assert_eq!(model.token_to_id("<EOS>"), None);
    assert_eq!(model.id_to_token(u32::MAX), None);
    let rows = ["", "नेपाल", "👩‍💻\0\n"];
    let ids = model.encode_batch(&rows, 3, 2, Default::default())?;
    assert_eq!(model.decode_batch(&ids, 2, SpecialPolicy::Preserve)?, rows);
    std::thread::scope(|scope| {
        for _ in 0..4 {
            scope.spawn(|| assert_eq!(model.encode(rows[2]).unwrap(), ids[2]));
        }
    });
    let err = model
        .decode_batch(&[vec![], vec![], vec![u32::MAX]], 2, SpecialPolicy::Skip)
        .unwrap_err();
    assert_eq!(
        err.get_ref()
            .unwrap()
            .downcast_ref::<BatchError>()
            .unwrap()
            .index,
        2
    );
    assert!(model.decode_batch(&ids, 0, SpecialPolicy::Skip).is_err());
    let src = temp.join("records");
    fs::write(&src, "a\n\nb\r\n")?;
    let dst = temp.join("dataset");
    let opts = dataset::FileOptions {
        batch_size: 1,
        record_bytes: 1,
        batch_bytes: 1,
        ..Default::default()
    };
    dataset::tokenize_file(&model, &src, &dst, &opts)?;
    assert_eq!(dataset::validate(&model, &dst)?.encoded_records, 3);
    fs::remove_dir_all(temp)
}

#[test]
fn legacy_fixture() -> io::Result<()> {
    let path = std::env::temp_dir().join(format!("neptok-v1-{}", std::process::id()));
    Model::train("tests/fixtures/tiny_nepali.txt")?.save_new(&path)?;
    let mut doc: serde_json::Value = serde_json::from_slice(&fs::read(&path)?)?;
    doc["format_version"] = 1.into();
    for k in ["total_vocab_size", "byte_ids", "special_tokens"] {
        doc.as_object_mut().unwrap().remove(k);
    }
    fs::write(&path, doc.to_string())?;
    let legacy = Model::load(Path::new(&path))?;
    assert_eq!(legacy.model_version(), 1);
    assert!(legacy.encode("🦊").is_err());
    assert_eq!(legacy.decode(&legacy.encode("नेपाल")?)?, "नेपाल");
    fs::remove_file(path)
}
