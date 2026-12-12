use neptok::{EncodeOptions, Model, SpecialPolicy};
use std::{collections::HashSet, fs, io, process::Command};
use unicode_normalization::UnicodeNormalization;

const FIXTURE: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/tests/fixtures/tiny_nepali.txt"
);

#[test]
fn every_byte_and_control_has_a_distinct_id() -> io::Result<()> {
    let model = Model::train(FIXTURE)?;
    let layout = model.reserved().unwrap();
    let mut seen = HashSet::new();
    for b in 0..=u8::MAX {
        let id = layout.byte_id(b);
        assert_eq!(layout.byte_value(id), Some(b));
        assert!(seen.insert(id));
        if b.is_ascii() {
            assert_eq!(model.decode(&[id])?, char::from(b).to_string());
        }
    }
    for id in [layout.bos(), layout.eos(), layout.pad()] {
        assert_eq!(layout.byte_value(id), None);
        assert!(seen.insert(id));
    }
    // Fixture has 17 base graphemes and 9 learned merges.
    assert_eq!(model.vocab_size(), 26 + 259);
    assert_eq!(seen, (26..285).collect());
    assert!(model.decode(&[285]).is_err());
    assert!(model.decode(&[u32::MAX]).is_err());
    Ok(())
}

#[test]
fn native_spans_stop_at_fallback_and_preserve_byte_order() -> io::Result<()> {
    let model = Model::train(FIXTURE)?;
    let enc = model.encoder();
    let layout = model.reserved().unwrap();
    let ids = enc.encode("नेपालΩλनेपाल")?;
    let mut expected = vec![25];
    expected.extend("Ωλ".bytes().map(|b| layout.byte_id(b)));
    expected.push(25);
    assert_eq!(ids, expected);
    assert_eq!(model.decode(&ids)?, "नेपालΩλनेपाल");
    // The learned ने + पा rule must never jump across an unknown letter.
    assert_eq!(
        enc.encode("नेΩपा")?,
        [enc.encode("ने")?, enc.encode("Ω")?, enc.encode("पा")?].concat()
    );
    Ok(())
}

#[test]
fn invalid_utf8_fails_even_across_skipped_controls() -> io::Result<()> {
    let model = Model::train(FIXTURE)?;
    let r = model.reserved().unwrap();
    for bytes in [
        &[0x80][..],
        &[0xc0, 0x80],
        &[0xf0, 0x9f],
        &[0xed, 0xa0, 0x80],
        &[0xff],
        &[0xf4, 0x90, 0x80, 0x80],
        &[0xc2, 0x41],
    ] {
        let ids: Vec<_> = bytes.iter().map(|&b| r.byte_id(b)).collect();
        let e = model.decode(&ids).unwrap_err();
        assert_eq!(e.kind(), io::ErrorKind::InvalidData);
        assert!(e.to_string().contains("UTF-8"));
    }
    for barrier in [0, r.bos(), r.eos(), r.pad()] {
        let ids = [r.byte_id(0xc3), barrier, r.byte_id(0xa9)];
        assert!(model.decode_with_policy(&ids, SpecialPolicy::Skip).is_err());
        assert!(model.decode(&ids).is_err());
    }
    Ok(())
}

#[test]
fn controls_are_opt_in_and_literal_text_is_ordinary() -> io::Result<()> {
    let model = Model::train(FIXTURE)?;
    let enc = model.encoder();
    let r = model.reserved().unwrap();
    let text = "<BOS>नेपाल<PAD><EOS><0xFF>";
    let raw = enc.encode(text)?;
    assert!(raw.iter().all(|&id| id < r.bos()));
    assert_eq!(model.decode_with_policy(&raw, SpecialPolicy::Skip)?, text);
    for bos in [false, true] {
        for eos in [false, true] {
            let mut ids = enc.encode_with_options(text, EncodeOptions { bos, eos })?;
            assert_eq!(ids.first() == Some(&r.bos()), bos);
            assert_eq!(ids.last() == Some(&r.eos()), eos);
            ids.push(r.pad());
            assert_eq!(model.decode_with_policy(&ids, SpecialPolicy::Skip)?, text);
            let prefix = if bos { "<BOS>" } else { "" };
            let suffix = if eos { "<EOS>" } else { "" };
            assert_eq!(model.decode(&ids)?, format!("{prefix}{text}{suffix}<PAD>"));
        }
    }
    assert_eq!(
        enc.encode_with_options(
            "",
            EncodeOptions {
                bos: true,
                eos: true
            }
        )?,
        [r.bos(), r.eos()]
    );
    Ok(())
}

#[test]
fn targeted_unicode_and_whitespace_round_trips() -> io::Result<()> {
    let model = Model::train(FIXTURE)?;
    let enc = model.encoder();
    for text in [
        "",
        " \t  नेपाल\r\n\n\r  ",
        "\0\u{1b}\u{7f}\u{85}\u{2028}\u{2029}\u{feff}",
        "क्ष ज्ञ त्र क्‍षिँ क्‌ष क़ क़ १२३ 456",
        "👨‍👩‍👧‍👦👩🏽‍💻🇳🇵🏳️‍🌈1️⃣",
        "\u{0301}\u{034f}a\u{0315}\u{0300} cafe\u{301}",
        "日本語 한국어 العربية हिन्दी English",
        "\u{a0}\u{2003}\u{200b}\u{200d}\u{202f}\u{3000}",
        "\u{10ffff}\u{ffff}\u{e000}",
        "\u{1100}\u{1161}\u{11a8}",
        &"a\u{301}\u{327}".repeat(128),
        &"\u{301}".repeat(1024),
    ] {
        let ids = enc.encode(text)?;
        assert_eq!(ids, enc.encode(text)?);
        assert_eq!(model.decode(&ids)?, text.nfc().collect::<String>());
    }
    assert_eq!(enc.encode("e\u{301}")?, enc.encode("é")?);
    assert!(enc.encode("")?.is_empty());
    Ok(())
}

// Fixed SplitMix64 stream. Generate Unicode scalar values across all planes,
// and bias some positions toward clusters and characters in the fixture.
#[test]
fn nfc_property_10000_cases_seed_0x4e4550544f4b0001() -> io::Result<()> {
    let model = Model::train(FIXTURE)?;
    let enc = model.encoder();
    let cached = model.encoder().with_cache(64);
    let mut state = 0x4e45_5054_4f4b_0001u64;
    let mut next = || {
        state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = state;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    };
    let pieces = [
        "नेपाल",
        "café",
        " ",
        "\r\n",
        "\0",
        "्",
        "क",
        "ि",
        "e\u{301}",
        "\u{200d}",
        "👩🏾‍💻",
        "<EOS>",
    ];
    for case in 0..10_000 {
        let mut text = String::new();
        for _ in 0..(1 + next() % 48) {
            let n = next();
            if next().is_multiple_of(4) {
                text.push_str(pieces[(next() % pieces.len() as u64) as usize]);
            } else {
                let scalar = (n % 0x10f800) as u32;
                let code = if scalar >= 0xd800 {
                    scalar + 0x800
                } else {
                    scalar
                };
                text.push(char::from_u32(code).unwrap());
            }
        }
        let ids = enc.encode(&text)?;
        assert_eq!(
            ids,
            enc.encode_reference(&text, EncodeOptions::default())?,
            "uncached case {case}"
        );
        assert_eq!(ids, cached.encode(&text)?, "cached case {case}");
        assert_eq!(
            model.decode(&ids)?,
            text.nfc().collect::<String>(),
            "case {case}: {text:?}"
        );
    }
    Ok(())
}

#[test]
fn cli_train_reload_controls_and_evaluation() -> io::Result<()> {
    let folder = std::env::temp_dir().join(format!("neptok-cli-{}", std::process::id()));
    fs::create_dir(&folder)?;
    let cli = |args: &[&str]| {
        let output = Command::new(env!("CARGO_BIN_EXE_neptok"))
            .current_dir(&folder)
            .args(args)
            .output()
            .unwrap();
        assert!(
            output.status.success(),
            "{args:?}: {}",
            String::from_utf8_lossy(&output.stderr)
        );
        String::from_utf8(output.stdout).unwrap()
    };
    fs::write(folder.join("train"), "")?;
    cli(&["train", "train", "model"]);
    fs::remove_file(folder.join("train"))?;
    let text = "नेपाल\t🤝\r\nA";
    let encoded = cli(&["encode", "model", "--bos", "--eos", text]);
    let mut args = vec!["decode", "model", "--skip-special"];
    args.extend(encoded.split_whitespace());
    assert_eq!(cli(&args), text);
    args[2] = "--preserve-special";
    assert_eq!(cli(&args), format!("<BOS>{text}<EOS>"));
    let report = cli(&["evaluate", "model", FIXTURE]);
    assert!(report.contains("record_coverage_pct,100.00000000"));
    assert!(report.contains("fallback_pct,100.00000000"));
    assert!(report.contains("total_vocab_size,259\n"));
    fs::remove_dir_all(folder)
}
