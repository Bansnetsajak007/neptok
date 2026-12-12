# Neptok V1

Neptok is a Nepali tokenizer written in Rust. It turns text into a sequence of numbers called **token IDs** and can turn those IDs back into text. You can train it on your own Nepali text, save the vocabulary and merge rules in a JSON file, and reuse that file whenever you encode or decode.

## How it works

Take the word **नेपाल**. Neptok starts with three pieces called *grapheme clusters*. Each cluster keeps characters that belong together, such as a letter and its vowel sign.

```text
ने + पा + ल  →  नेपा + ल  →  नेपाल
```

This is how the included example learns to represent `नेपाल` with one token. During training, Neptok counts neighboring pairs and repeatedly joins the most frequent eligible pair. This process is called **Byte Pair Encoding (BPE)**. V1 learns up to 500 merges, and a pair must appear at least twice to qualify.

When encoding new text, Neptok applies the learned rules in order. It keeps words, numbers, spaces, and punctuation separate, so a merge never crosses a word boundary. Decoding looks up each ID and joins the pieces back together.

## Try it

You'll need Rust and Cargo with support for the Rust 2024 edition. Run these commands from the directory containing `Cargo.toml`.

Train a small model on the two example lines included in the repository, then encode a sentence.

```bash
cargo run --release -- train tests/fixtures/tiny_nepali.txt target/demo.json
cargo run --release -- encode target/demo.json 'नेपाल एक सुन्दर देश हो।'
```

The example model prints these IDs.

```text
25 0 19 0 23 0 20 0 15 16
```

Here, `25` means `नेपाल`, `0` means a space, and `16` means `।`. Pass each ID as a separate argument to decode the sentence.

```bash
cargo run --release -- decode target/demo.json 25 0 19 0 23 0 20 0 15 16
```

The result is **नेपाल एक सुन्दर देश हो।** Different training data can produce different IDs, so always decode with the same model you used to encode.

## Train and evaluate on your own text

Prepare two UTF-8 text files with one record per line. Use `train.txt` to learn the vocabulary and keep `validation.txt` aside to check how well the model handles new text. Choose a fresh output filename if you already have a `tokenizer.json` you want to keep.

```bash
cargo run --release -- train train.txt tokenizer.json
cargo run --release -- evaluate tokenizer.json validation.txt
```

The evaluation prints CSV rows. Compare `supported_records` with `records` to see how many lines the model could encode and decode correctly. It also counts unseen graphemes and measures encoding and decoding speed.

To inspect what the model learned, append `--export-text inspection` to the training command. Neptok creates a new directory called `inspection` with `vocab.txt` for token IDs and their text, and `merges.txt` for the rules in the order they were learned.

## What V1 can handle

- **New words** can be encoded if the model knows every grapheme in them. A single unknown grapheme causes an `Unknown grapheme` error for the whole input.
- **Repeated spaces and punctuation** survive encoding and decoding. Neptok first applies Unicode NFC normalization, so equivalent spellings such as `e` plus a combining accent and `é` decode to the same text.
- **Line breaks** separate training records. V1 does not learn them as tokens, so encode multiline text one line at a time and keep the line breaks separately.

## File guide

| File | What it does |
| --- | --- |
| [`src/main.rs`](src/main.rs) | Reads command-line arguments and runs `train`, `encode`, `decode`, or `evaluate`. |
| [`src/normalizer.rs`](src/normalizer.rs) | Converts text to the same Unicode form before training and encoding. |
| [`src/pre_tokenizer.rs`](src/pre_tokenizer.rs) | Separates words, numbers, whitespace, and symbols while keeping the original spacing. |
| [`src/segmenter.rs`](src/segmenter.rs) | Splits each piece into grapheme clusters such as `ने`, `पा`, and `ल`. |
| [`src/vocabulary.rs`](src/vocabulary.rs) | Counts graphemes and assigns each one a starting ID. |
| [`src/bpe.rs`](src/bpe.rs) | Counts neighboring pairs, learns which ones to join, and records each merge. |
| [`src/encoder.rs`](src/encoder.rs) | Turns new text into IDs using the vocabulary and learned merges. |
| [`src/decoder.rs`](src/decoder.rs) | Looks up each ID, joins the text, and reports invalid IDs. |
| [`src/model.rs`](src/model.rs) | Runs training, saves the model, checks it when loading, and writes optional text exports. |
| [`src/model/json.rs`](src/model/json.rs) | Reads the model's JSON and handles special characters when saving token text. |
| [`src/evaluation.rs`](src/evaluation.rs) | Checks how much text the model supports, verifies decoded text, and measures speed. |
| [`src/phase8_tests.rs`](src/phase8_tests.rs) | Tests encoding, decoding, merge order, spacing, and error handling. |
| [`src/model/tests.rs`](src/model/tests.rs) | Checks that saved models reload correctly and damaged files are rejected. |
| [`tests/fixtures/tiny_nepali.txt`](tests/fixtures/tiny_nepali.txt) | Supplies the two training lines used by the example and tests. |
| [`Cargo.toml`](Cargo.toml) | Defines the Rust project and lists the libraries it uses. |
| [`Cargo.lock`](Cargo.lock) | Records the exact library versions used to build the project. |
| [`.gitignore`](.gitignore) | Keeps build files and default model outputs out of Git. |

Run `cargo test` to check the tokenizer using the included examples.
