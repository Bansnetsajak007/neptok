use neptok::dataset;
use neptok::{
    EncodeOptions, Model, SpecialPolicy, TokenId, TrainOptions, TrainerBackend, evaluation,
};
use std::io::{self, Read, Write};
use std::path::Path;

const USAGE: &str = "Usage:
  neptok train <corpus> <model> [--backend reference|optimized] [--workers N] [--merges N | --vocab-size N] [--min-grapheme-frequency N] [--max-base-graphemes N] [--jsonl] [--max-record-bytes N] [--max-input-bytes N] [--min-frequency N] [--progress] [--export-text <new-directory>]
  neptok upgrade <v1-model> <new-model>
  neptok info <model>
  neptok encode <model> [--bos] [--eos] [--] <text> [<text> ...]
  neptok decode <model> [--skip-special | --preserve-special] [<id> ...]
  neptok encode-file <model> <path|-> [--bos] [--eos]
  neptok tokenize-file <model> <input> <output-dir> [--workers N] [--batch-size N] [--batch-bytes N] [--record-bytes N] [--json-field KEY] [--bos] [--eos] [--progress]
  neptok validate-dataset <model> <output-dir>
  neptok evaluate <model> <records>";

fn usage() -> io::Error {
    io::Error::new(io::ErrorKind::InvalidInput, USAGE)
}

fn main() -> io::Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    match args.as_slice() {
        [cmd, path, input, flags @ ..] if cmd == "encode-file" => {
            let mut options = EncodeOptions::default();
            for flag in flags {
                match flag.as_str() {
                    "--bos" => options.bos = true,
                    "--eos" => options.eos = true,
                    _ => return Err(usage()),
                }
            }
            let mut text = String::new();
            if input == "-" {
                io::stdin().read_to_string(&mut text)?;
            } else {
                text = std::fs::read_to_string(input)?;
            }
            let ids = Model::load(Path::new(path))?
                .encoder()
                .encode_with_options(&text, options)?;
            println!("{}", serde_json::to_string(&ids)?);
        }
        [cmd, path, input, dir, flags @ ..] if cmd == "tokenize-file" => {
            let mut opt = dataset::FileOptions::default();
            let mut flags = flags.iter();
            while let Some(flag) = flags.next() {
                let mut next = || flags.next().ok_or_else(usage);
                match flag.as_str() {
                    "--bos" => opt.controls.bos = true,
                    "--eos" => opt.controls.eos = true,
                    "--progress" => opt.progress = Some(|n| eprintln!("encoded {n} records")),
                    "--workers" => opt.workers = next()?.parse().map_err(|_| usage())?,
                    "--batch-size" => opt.batch_size = next()?.parse().map_err(|_| usage())?,
                    "--batch-bytes" => opt.batch_bytes = next()?.parse().map_err(|_| usage())?,
                    "--record-bytes" => opt.record_bytes = next()?.parse().map_err(|_| usage())?,
                    "--json-field" => opt.json_field = Some(next()?.clone()),
                    _ => return Err(usage()),
                }
            }
            let meta = dataset::tokenize_file(
                &Model::load(Path::new(path))?,
                Path::new(input),
                Path::new(dir),
                &opt,
            )?;
            println!("{}", serde_json::to_string(&meta)?);
        }
        [cmd, path, dir] if cmd == "validate-dataset" => {
            let meta = dataset::validate(&Model::load(Path::new(path))?, Path::new(dir))?;
            println!("{}", serde_json::to_string(&meta)?);
        }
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
            let mut config = TrainOptions::default();
            let mut selection = neptok::Selection::default();
            let mut explicit = false;
            let mut export = None;
            let mut flags = options.iter();
            while let Some(flag) = flags.next() {
                if flag == "--jsonl" {
                    selection.jsonl = true;
                    continue;
                }
                if flag == "--progress" {
                    config.progress = Some(|stage, n| eprintln!("{stage} {n}"));
                    continue;
                }
                let value = flags.next().ok_or_else(usage)?;
                match flag.as_str() {
                    "--backend" => {
                        config.backend = match value.as_str() {
                            "reference" => TrainerBackend::Reference,
                            "optimized" => TrainerBackend::Optimized,
                            _ => return Err(usage()),
                        }
                    }
                    "--workers" => config.workers = value.parse().map_err(|_| usage())?,
                    "--merges" => {
                        explicit = true;
                        config.merges = value.parse().map_err(|_| usage())?;
                    }
                    "--vocab-size" => {
                        selection.vocab_size = Some(value.parse().map_err(|_| usage())?)
                    }
                    "--min-grapheme-frequency" => {
                        selection.min_grapheme_frequency = value.parse().map_err(|_| usage())?
                    }
                    "--max-base-graphemes" => {
                        selection.max_base_graphemes = Some(value.parse().map_err(|_| usage())?)
                    }
                    "--max-record-bytes" => {
                        selection.max_record_bytes = Some(value.parse().map_err(|_| usage())?)
                    }
                    "--max-input-bytes" => {
                        selection.max_input_bytes = Some(value.parse().map_err(|_| usage())?)
                    }
                    "--min-frequency" => {
                        config.min_frequency = value.parse().map_err(|_| usage())?
                    }
                    "--export-text" => export = Some(Path::new(value)),
                    _ => return Err(usage()),
                }
            }
            let input = std::fs::canonicalize(corpus)?;
            if std::fs::canonicalize(model).is_ok_and(|p| p == input) {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidInput,
                    "model path is the training corpus",
                ));
            }
            if explicit && selection.vocab_size.is_some() {
                return Err(usage());
            }
            let (trained, stats) = Model::train_selected(corpus, config, selection)?;
            let requested = selection
                .vocab_size
                .unwrap_or_else(|| trained.base_vocab_size() + 259 + config.merges);
            eprintln!(
                "requested {requested} actual {} base {} stop {} stats {stats:?}",
                trained.vocab_size(),
                trained.base_vocab_size(),
                if requested == trained.vocab_size() {
                    "budget"
                } else {
                    "no eligible pair"
                }
            );
            eprintln!(
                "{} merges in {:?}, total training {:?}",
                stats.merges, stats.bpe, stats.total
            );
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
