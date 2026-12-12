use neptok::{EncodeOptions, Model, SpecialPolicy, TokenId, evaluation};
use std::io::{self, Write};
use std::path::Path;

const USAGE: &str = "Usage:
  neptok train <corpus> <model> [--export-text <new-directory>]
  neptok upgrade <v1-model> <new-model>
  neptok info <model>
  neptok encode <model> [--bos] [--eos] [--] <text> [<text> ...]
  neptok decode <model> [--skip-special | --preserve-special] [<id> ...]
  neptok evaluate <model> <records>";

fn main() -> io::Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    match args.as_slice() {
        [cmd, model, corpus] if cmd == "evaluate" => {
            evaluation::run(Path::new(model), Path::new(corpus))?;
        }
        [cmd, input, output] if cmd == "upgrade" => {
            let upgraded = Model::load(Path::new(input))?.upgrade()?;
            upgraded.save_new(Path::new(output))?;
            println!("Saved upgraded model to {output}");
        }
        [cmd, path] if cmd == "info" => {
            let model = Model::load(Path::new(path))?;
            println!("total_vocab_size {}", model.vocab_size());
            if let Some(layout) = model.reserved() {
                println!("byte_ids {}..={}", layout.byte_id(0), layout.byte_id(255));
                println!(
                    "BOS {} EOS {} PAD {}",
                    layout.bos(),
                    layout.eos(),
                    layout.pad()
                );
            }
        }
        [cmd, corpus, model, options @ ..] if cmd == "train" => {
            let export = match options {
                [] => None,
                [flag, dir] if flag == "--export-text" => Some(Path::new(dir)),
                _ => return Err(io::Error::new(io::ErrorKind::InvalidInput, USAGE)),
            };
            let input = std::fs::canonicalize(corpus)?;
            if std::fs::canonicalize(model).is_ok_and(|p| p == input) {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidInput,
                    "model path is the training corpus",
                ));
            }
            let trained = Model::train(corpus)?;
            trained.save(Path::new(model))?;
            println!("Saved model to {model}");
            if let Some(dir) = export {
                trained.export_text(dir)?;
            }
        }
        [cmd, model, texts @ ..] if cmd == "encode" && !texts.is_empty() => {
            let model = Model::load(Path::new(model))?;
            let encoder = model.encoder();
            let mut options = EncodeOptions::default();
            let mut texts = texts;
            while let [flag, rest @ ..] = texts {
                match flag.as_str() {
                    "--bos" => options.bos = true,
                    "--eos" => options.eos = true,
                    "--" => {
                        texts = rest;
                        break;
                    }
                    _ => break,
                }
                texts = rest;
            }
            if texts.is_empty() {
                return Err(io::Error::new(io::ErrorKind::InvalidInput, USAGE));
            }
            for text in texts {
                let ids = encoder.encode_with_options(text, options)?;
                println!(
                    "{}",
                    ids.iter()
                        .map(TokenId::to_string)
                        .collect::<Vec<_>>()
                        .join(" ")
                );
            }
        }
        [cmd, model, ids @ ..] if cmd == "decode" => {
            let model = Model::load(Path::new(model))?;
            let (policy, ids) = match ids {
                [flag, rest @ ..] if flag == "--skip-special" => (SpecialPolicy::Skip, rest),
                [flag, rest @ ..] if flag == "--preserve-special" => {
                    (SpecialPolicy::Preserve, rest)
                }
                _ => (SpecialPolicy::Preserve, ids),
            };
            let ids = ids
                .iter()
                .map(|s| {
                    s.parse::<TokenId>().map_err(|_| {
                        io::Error::new(
                            io::ErrorKind::InvalidInput,
                            format!("invalid token ID: {s:?}"),
                        )
                    })
                })
                .collect::<io::Result<Vec<_>>>()?;
            io::stdout()
                .lock()
                .write_all(model.decode_with_policy(&ids, policy)?.as_bytes())?;
        }
        _ => return Err(io::Error::new(io::ErrorKind::InvalidInput, USAGE)),
    }
    Ok(())
}
