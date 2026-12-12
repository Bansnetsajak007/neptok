//! Independent test oracle. Read JSON strings on stdin and emit one JSON ID list per line.
use neptok::{EncodeOptions, Model, SpecialPolicy};
use std::{
    io::{self, BufRead, Write},
    path::Path,
};
use unicode_normalization::UnicodeNormalization;

fn main() -> io::Result<()> {
    let args: Vec<_> = std::env::args().collect();
    let [_, path, bos, eos] = args.as_slice() else {
        return Err(io::Error::other("expected MODEL BOS EOS"));
    };
    let options = EncodeOptions {
        bos: bos == "1",
        eos: eos == "1",
    };
    let model = Model::load(Path::new(path))?;
    let enc = model.encoder();
    let mut out = io::BufWriter::new(io::stdout().lock());
    for line in io::stdin().lock().lines() {
        let text: String = serde_json::from_str(&line?)?;
        let reference = enc.encode_reference(&text, options)?;
        assert_eq!(reference, enc.encode_with_options(&text, options)?);
        assert_eq!(
            model.decode_with_policy(&reference, SpecialPolicy::Skip)?,
            text.nfc().collect::<String>()
        );
        serde_json::to_writer(&mut out, &reference)?;
        writeln!(out)?;
    }
    out.flush()
}
