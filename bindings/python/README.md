# Neptok

A Rust tokenizer for Nepali text with native CPython bindings. Build with Maturin 1.10.2 and a Rust 2024 toolchain. In a virtual environment run `maturin develop --release` here, or install a built wheel. Install NumPy separately for arrays and memory maps.

```python
from neptok import Tokenizer
tok = Tokenizer.train("train.txt", workers=4)
tok.save("model.json")
tok = Tokenizer.from_file("model.json")
print(tok.decode(tok.encode("मेरो नाम सजक हो।")))
rows = tok.encode_batch(["नेपाल", "🦊"], workers=2)
print(tok.decode_batch(rows))
tok.tokenize_file("records.txt", "dataset", add_eos=True)
print(tok.validate_dataset("dataset"))
```

Use format 2 for arbitrary Unicode. V1 rejects unknown clusters and has no reserved tokens. Ordinary calls preserve NFC text. Controls are opt-in. File tokenization creates a fresh directory and reads one document per line.
