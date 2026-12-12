mod bpe;
mod decoder;
mod encoder;
mod evaluation;
mod model;
mod normalizer;
mod pre_tokenizer;
mod segmenter;
mod vocabulary;

use bpe::TokenId;
use model::Model;
use std::io::{self, Write};
use std::path::Path;

const USAGE: &str = "Usage:\n  neptok train <corpus> <model> [--export-text <new-directory>]\n  neptok encode <model> <text> [<text> ...]\n  neptok decode <model> [<id> ...]\n  neptok evaluate <model> <records>";

fn main() -> io::Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    match args.as_slice() {
        [cmd, model, corpus] if cmd == "evaluate" => {
            evaluation::run(&Model::load(Path::new(model))?, Path::new(corpus))?;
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
            for text in texts {
                let ids = encoder.encode(text)?;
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
                .write_all(model.decode(&ids)?.as_bytes())?;
        }
        _ => return Err(io::Error::new(io::ErrorKind::InvalidInput, USAGE)),
    }
    Ok(())
}

#[cfg(test)]
mod phase8_tests;
