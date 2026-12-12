# Neptok

Neptok is a Nepali tokenizer written in Rust. It turns text into a sequence of numbers called **token IDs** and can turn those IDs back into text. You can train it on your own Nepali text, save the vocabulary and merge rules in a JSON file, and reuse that file whenever you encode or decode.

## How it works

Take the word **नेपाल**. Neptok starts with three pieces called *grapheme clusters*. Each cluster keeps characters that belong together, such as a letter and its vowel sign.

```text
ने + पा + ल  →  नेपा + ल  →  नेपाल
```

This is how the included example learns to represent `नेपाल` with one token. During training, Neptok counts neighboring pairs and repeatedly joins the most frequent eligible pair. This process is called **Byte Pair Encoding (BPE)**. By default the trainer learns up to 500 merges, and a pair must appear at least twice to qualify.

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

Prepare two UTF-8 text files with one record per line. Use `train.txt` to learn the vocabulary and keep `validation.txt` aside to check how well the model handles new text. Training replaces the output file, so choose a fresh name for each model you want to keep.

```bash
cargo run --release -- train train.txt my-model.json
cargo run --release -- evaluate my-model.json validation.txt
```

The evaluation prints CSV rows. Compare `supported_records` with `records` to see how many lines the model could encode and decode correctly. It also counts unseen graphemes and measures encoding and decoding speed.

To inspect what the model learned, append `--export-text inspection` to the training command. Neptok creates a new directory called `inspection` with `vocab.txt` for token IDs and their text, and `merges.txt` for the rules in the order they were learned.

## Training speed and batch encoding

The default trainer counts pairs once and updates only the sequences affected by each merge. It uses one worker. To speed up reading and splitting text, try four workers. Merge decisions still run in order. The reference trainer uses one worker and recounts every pair after each merge. Both commands below should produce identical files.

```bash
cargo run --release -- train train.txt fast.json --workers 4 --merges 500 --min-frequency 2 --progress
cargo run --release -- train train.txt reference.json --backend reference
cmp fast.json reference.json
```

Use 1 to 64 workers. The trainer holds distinct sequences and a pair index in memory, so RAM usage grows with the variety of text. In Rust, `Model::train_with_options` accepts `TrainOptions` and returns the model and `TrainingStats`.

For several inputs, `model.encode_batch(&rows, 4, 0, Default::default())` uses four workers and returns IDs in input order. The third argument sets the number of chunks each worker can cache. Zero turns caching off. To reuse a cache between individual calls, keep an encoder created with `model.encoder().with_cache(4096)` and check `encoder.cache_stats()`. Each cache belongs to one encoder, evicts the oldest entry first and skips chunks longer than 256 bytes. Caching can slow down ordinary news text, so measure it on your inputs.

Run `cargo bench` for a quick comparison on the included example. For a larger benchmark, place your records in `validation.txt` and run the following commands after training. The benchmark prints nanoseconds, ID counts, input bytes and Linux memory readings. The cache run measures an empty cache and a second pass over the same inputs.

```bash
cargo bench --bench performance -- compare validation . fast.json reference.json
cargo bench --bench performance -- infer validation . fast.json 1 0
cargo bench --bench performance -- cache validation . fast.json 1 4096
cargo bench --bench performance -- batch validation . fast.json 4 0
```

## Unicode and byte fallback

New models use **format 2**. Neptok first normalizes text to Unicode NFC. It uses the learned tokens wherever possible. If a whole grapheme is missing, Neptok encodes its UTF-8 bytes in order. For example, an unseen `A` takes one byte token and an unseen `🦊` takes four. The decoder reads consecutive bytes together and reports an error for invalid UTF-8 or an invalid ID.

For ordinary text, decoding the IDs returns the NFC form of the input, including spaces, tabs, line breaks, and emoji. Training and evaluation treat line endings as record separators. The encoder preserves line endings supplied as part of a string. Use the Rust API for embedded NUL characters, which shell arguments cannot carry.

### Upgrade an existing V1 model

V1 files keep their original IDs and return an error for unseen graphemes. To add fallback and special tokens without retraining, write a separate file. The upgrade command requires a new destination.

```bash
cargo run --release -- upgrade tokenizer.json tokenizer-v2.json
cargo run --release -- info tokenizer-v2.json
```

For a model with `N` learned text tokens, byte value `b` gets ID `N + b`. The next three IDs are BOS (beginning of sequence), EOS (end of sequence), and PAD (padding). The total vocabulary size is `N + 259`. The JSON stores text in `tokens`, byte IDs in `byte_ids`, and control IDs in `special_tokens`. Use `total_vocab_size` for the full count. The loader checks the Unicode table versions recorded at training time.

### Use special tokens

With the tiny model from the example, these commands produce `282 25 283`, `<BOS>नेपाल<EOS>`, and `नेपाल`, respectively.

```bash
cargo run --release -- encode target/demo.json --bos --eos 'नेपाल'
cargo run --release -- decode target/demo.json --preserve-special 282 25 283
cargo run --release -- decode target/demo.json --skip-special 282 25 283
```

By default the encoder inserts no controls and the decoder displays any supplied controls. Literal text like `<BOS>` stays ordinary text, even when decoding with `--skip-special`. To encode a CLI flag as text, put `--` before it. Use `info` to find the PAD ID for manual padding.

In Rust, load a model with `neptok::Model::load`. Use `model.vocab_size()` for the full count and `model.reserved()` for the optional layout, which provides `bos()`, `eos()`, `pad()`, and `byte_id(b)`. The encoder accepts `EncodeOptions` through `encode_with_options`. Pass `SpecialPolicy::Skip` or `SpecialPolicy::Preserve` to `model.decode_with_policy`.

### Read evaluation results

`record_coverage_pct` counts complete lines the encoder can represent. `base_grapheme_coverage_pct` counts individual grapheme occurrences known before fallback, including those on failed lines. `fallback_pct` reports the share of output IDs used for fallback. `round_trip_pct` checks NFC reconstruction on encoded lines. Ratios with an empty denominator are reported as `NA`.

## Python installation

Use a virtual environment with standard GIL-enabled CPython 3.11–3.14. The extension builds separately from the Rust core. From the repository root, build a wheel locally and install it.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install maturin==1.10.2
maturin build --release --locked --manifest-path bindings/python/Cargo.toml
python -m pip install bindings/python/target/wheels/neptok-*.whl
python -m pip install numpy
```

NumPy is optional. The Linux x86-64 wheel was tested with CPython 3.11, 3.12 and 3.14. Free-threaded Python, other operating systems and 3.13 are unverified. Use a compatible Rust toolchain for the model's Unicode table versions.

```python
from neptok import Tokenizer

tok = Tokenizer.train("tests/fixtures/tiny_nepali.txt", merges=500,
                      min_frequency=2, workers=2, backend="optimized")
print(tok.training_stats)
tok.save("target/tiny-python.json")
tok = Tokenizer.from_file("target/tiny-python.json", cache_capacity=0)
ids = tok.encode("मेरो नाम सजक हो।", add_bos=True, add_eos=True)
print(ids, tok.decode(ids, skip_special_tokens=True))
texts = ["नेपाल", "", "Hello नेपाल 👩‍💻"]
rows = tok.encode_batch(texts, workers=2)
assert tok.decode_batch(rows, workers=2) == texts
values, offsets = tok.encode_batch_numpy(texts, workers=2)
assert tok.decode_batch_numpy(values, offsets) == texts
assert tok.decode(tok.encode_numpy("नेपाल")) == "नेपाल"
```

- `vocab_size` includes reserved IDs. `native_vocab_size` counts learned text tokens and `base_vocab_size` counts initial graphemes. `model_version` identifies the file format. `bos_token_id`, `eos_token_id` and `pad_token_id` are `None` on V1. `training_stats` is available only on a freshly trained instance.
- `token_to_id` looks up exact native text and returns `None` on a miss. `id_to_token` returns a `Token(kind, value)` with kind `text`, `byte` (integer 0–255) or `control` (BOS, EOS or PAD). Literal markers are ordinary text. Invalid IDs raise an exception.
- The default encoding returns `list[int]`. Use Python strings, including multiline strings or embedded NUL. Lone surrogates are invalid. Decode accepts lists of ordinary Python integers in the model range or compact arrays. Bad types, ranges, UTF-8 or models raise Python errors. Filesystem failures retain OS errors.
- NumPy output is read-only, contiguous little-endian uint32. Flattened batches add uint64 token offsets starting at zero and ending at the ID count. Equal offsets represent empty sequences. Returned arrays retain their backing Python bytes after the tokenizer is released. Rust packs bytes and Python takes a buffer view. Input arrays must have the same dtypes, one dimension and contiguous storage. Use `numpy.ascontiguousarray` on strided slices. Array decoding copies input before native work.
- One tokenizer can serve concurrent Python threads. Native work releases the GIL after input extraction. Result conversion requires the GIL. A positive `cache_capacity` shares a bounded FIFO across ordinary single-string calls. Inspect `cache_stats` for hits, misses and entries. Batch and NumPy operations use fresh worker-local caches. The default is zero. Avoid multiplying parallel jobs by large worker counts. In-memory batches retain inputs, outputs and temporary conversion buffers.

## Rust library and file input

Run `cargo doc --no-deps --open` for API documentation. `Model` owns its vocabulary, lazily shares rank lookups and can be shared across threads. `model.encoder()` borrows it. `Model::save` replaces a destination and `save_new` refuses an existing file. `Model::train_with_options` takes a `TrainOptions` with `TrainerBackend::Reference` or `Optimized`. Use `encoder.encode_reference` for comparison. Errors use `std::io::Result` with zero-based `BatchError` indices on row failures.

```rust
use neptok::{Model, SpecialPolicy};

let model = Model::load("target/demo.json".as_ref())?;
let ids = model.encode("नेपाल")?;
let rows = model.encode_batch(&["नेपाल", ""], 2, 0, Default::default())?;
let texts = model.decode_batch(&rows, 2, SpecialPolicy::Preserve)?;
assert_eq!(texts[0], model.decode(&ids)?);
```

For a single complete UTF-8 string, `encode-file` reads a path or `-` for stdin and returns a JSON ID array. It preserves embedded NUL and line endings and accepts `--bos` and `--eos`. Use the existing `encode` command for separate text arguments. For bounded offline processing, see [dataset format and commands](DATASETS.md).

```bash
printf 'नेपाल\0\n' | cargo run --release -- encode-file target/demo.json -
cargo run --release -- encode-file target/demo.json tests/fixtures/tiny_nepali.txt
cargo run --release -- tokenize-file target/demo.json tests/fixtures/tiny_nepali.txt target/example-dataset --workers 2 --eos
cargo run --release -- validate-dataset target/demo.json target/example-dataset
```

For development, install pytest and NumPy in the virtual environment. Build the CLI and the independent reference executable, then run the tests. The two optional news checks require `NEPTOK_NEWS` pointing at the processed split directory and the historical `tokenizer-v2.json` at the repository root.

```bash
cargo test --release
cargo build --release --locked
cargo build --release --example oracle
maturin develop --release --locked --manifest-path bindings/python/Cargo.toml
python -m pip install pytest numpy
python -m pytest bindings/python/tests
```

## File guide

| File | What it does |
| --- | --- |
| [`src/dataset.rs`](src/dataset.rs) | Writes bounded batches and verifies dataset integrity. |
| [`bindings/python/`](bindings/python/) | Packages the native extension, typed Python API, benchmark and tests. |
| [`examples/oracle.rs`](examples/oracle.rs) | Computes independent reference IDs for cross-language tests. |
| [`tests/api.rs`](tests/api.rs) | Tests the public Rust interface as a consumer. |
| [`src/lib.rs`](src/lib.rs) | Exposes the tokenizer as a Rust library. |
| [`src/reserved.rs`](src/reserved.rs) | Assigns distinct IDs to bytes and control tokens. |
| [`src/main.rs`](src/main.rs) | Reads command-line arguments and runs `train`, `upgrade`, `info`, `encode`, `decode`, or `evaluate`. |
| [`src/normalizer.rs`](src/normalizer.rs) | Converts text to the same Unicode form before training and encoding. |
| [`src/pre_tokenizer.rs`](src/pre_tokenizer.rs) | Separates words, numbers, whitespace, and symbols while keeping the original spacing. |
| [`src/segmenter.rs`](src/segmenter.rs) | Splits each piece into grapheme clusters such as `ने`, `पा`, and `ल`. |
| [`src/vocabulary.rs`](src/vocabulary.rs) | Counts graphemes and assigns each one a starting ID. |
| [`src/bpe.rs`](src/bpe.rs) | Counts neighboring pairs, learns which ones to join, and records each merge. |
| [`src/training.rs`](src/training.rs) | Defines trainer options, progress reporting and timings. |
| [`src/corpus.rs`](src/corpus.rs) | Reads batches of records and counts repeated chunks across workers. |
| [`src/incremental.rs`](src/incremental.rs) | Tracks the sequences containing each pair and updates counts during training. |
| [`src/incremental/tests.rs`](src/incremental/tests.rs) | Checks each merge against full counting on 1,000 generated corpora. |
| [`src/cache.rs`](src/cache.rs) | Saves a limited number of previously encoded chunks. |
| [`benches/performance.rs`](benches/performance.rs) | Measures training, encoding and decoding and checks for identical outputs. |
| [`benches/inputs/mod.rs`](benches/inputs/mod.rs) | Provides repeatable workloads and reads Linux memory usage. |
| [`src/encoder.rs`](src/encoder.rs) | Turns new text into IDs using the vocabulary and learned merges. |
| [`src/decoder.rs`](src/decoder.rs) | Looks up each ID, joins the text, and reports invalid IDs. |
| [`src/model.rs`](src/model.rs) | Runs training, saves the model, checks it when loading, and writes optional text exports. |
| [`src/model/json.rs`](src/model/json.rs) | Reads the model's JSON and handles special characters when saving token text. |
| [`src/evaluation.rs`](src/evaluation.rs) | Checks how much text the model supports, verifies decoded text, and measures speed. |
| [`src/phase8_tests.rs`](src/phase8_tests.rs) | Tests encoding, decoding, merge order, spacing, and error handling. |
| [`src/model/tests.rs`](src/model/tests.rs) | Checks that saved models reload correctly and damaged files are rejected. |
| [`tests/robustness.rs`](tests/robustness.rs) | Tests the CLI, controls, fallback, and 10,000 seeded Unicode inputs. |
| [`tests/fixtures/tiny_nepali.txt`](tests/fixtures/tiny_nepali.txt) | Supplies the two training lines used by the example and tests. |
| [`Cargo.toml`](Cargo.toml) | Defines the Rust project and lists the libraries it uses. |
| [`Cargo.lock`](Cargo.lock) | Records the exact library versions used to build the project. |
| [`.gitignore`](.gitignore) | Keeps build files and default model outputs out of Git. |

Run `cargo test` to check the tokenizer using the included examples.
