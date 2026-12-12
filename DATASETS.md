# Offline token datasets, version 1

Use an existing model to produce a new directory. Training still needs the distinct sequence corpus and pair index in memory. File tokenization reads one batch at a time.

```bash
cargo run --release -- tokenize-file tokenizer-v2.json records.txt data-out --workers 4 --batch-size 4096 --batch-bytes 16777216 --record-bytes 4194304 --eos --progress
cargo run --release -- validate-dataset tokenizer-v2.json data-out
```

Both commands write a JSON object on stdout. Progress goes to stderr after each batch. Controls default to off. Use `--bos` or `--eos` for one control at the corresponding boundary per record, including empty records. Add `--json-field text` to parse each line as a JSON object containing a string at the named top-level key.

```python
from neptok import Tokenizer

tok = Tokenizer.from_file("tokenizer-v2.json")
stats = tok.tokenize_file("records.jsonl", "json-out", json_field="text",
                          workers=4, batch_size=4096, batch_bytes=16 << 20,
                          record_bytes=4 << 20, add_eos=True)
values, offsets = tok.open_dataset("json-out")
if stats["encoded_records"]:
    print(tok.decode(values[offsets[0]:offsets[1]], skip_special_tokens=True))
```

## Record and resource policy

- UTF-8 only. Each LF terminates a record. A CR immediately before LF belongs to the delimiter. A final unterminated line counts once. Empty input yields zero records. A trailing LF creates no additional record. A blank text line counts as an empty record. Use a JSON string for embedded newlines or to preserve a terminal CR before LF.
- JSONL requires a string even for empty text. Blank JSON lines, missing keys, wrong types, invalid UTF-8 and oversized records fail with a one-based record number. The source hash includes every delimiter. Decoded content follows NFC, grapheme, fallback and control rules of the model. Choose format 2 for arbitrary text.
- Defaults are one worker, 4,096 rows, 16 MiB queued bytes, 4 MiB per source line excluding its delimiter. Require positive values, 1–64 workers and record limit at most batch limit. A bounded read allows two extra delimiter bytes. The queue charges the greater of raw and extracted UTF-8 length. The parser, one pending line, normalized output, ID vectors, worker scratch and model require additional memory. The limits bound the input, not total RSS.
- The parent must exist. The destination must be new. On error a partial directory may remain without a valid `COMPLETE` file. Inspect it and retry with a new name. Do not modify files while writing, validating or mapping. Checksums detect accidental damage and do not authenticate data.

## Layout and validation

| File | Contents |
| --- | --- |
| `tokens.bin` | T consecutive little-endian uint32 IDs, no header, exactly 4T bytes |
| `offsets.bin` | R+1 little-endian uint64 token positions, exactly 8(R+1) bytes |
| `metadata.json` | UTF-8 JSON object described below |
| `COMPLETE` | Lowercase hex SHA-256 of exact metadata bytes, 64 ASCII bytes without newline, written last |

Record i uses the half-open token range from offsets[i] to offsets[i+1]. Offsets start at zero, never decrease and end at T. Adjacent equal offsets represent zero IDs. Without controls, two empty lines yield offsets [0, 0, 0].

Metadata fields are required. Counts and versions are unsigned integers. All digests are lowercase SHA-256 hex strings.

| Fields | Meaning |
| --- | --- |
| `format_version`, `token_dtype`, `offset_dtype`, `byte_order` | 1, "uint32", "uint64", "little" |
| `model_sha256`, `model_version`, `vocab_size` | Digest of the model as serialized by Model::save, model format 1 or 2, total IDs including reserved tokens. Reformatting JSON does not change the canonical digest. |
| `normalization`, `add_bos`, `add_eos` | "NFC" and two booleans |
| `source`, `source_sha256`, `source_bytes`, `json_field` | Supplied input path, digest and byte count of original file, JSON field name or null for plain text |
| `source_records`, `encoded_records`, `tokens` | Equal document counts R and emitted ID count T |
| `tokens_bytes`, `offsets_bytes`, `tokens_sha256`, `offsets_sha256` | Exact lengths and digests of both binary streams |

Check the completion digest, model identity, schema, lengths and binary digests before reading. Check offsets as above, require every ID below `vocab_size`, and check requested BOS/EOS boundaries. `validate_dataset` does this without needing the original input. To verify provenance independently, compare the original source size and hash too. Validation does not re-encode the source.

```python
from pathlib import Path
import numpy as np

path = Path("data-out")
meta = tok.validate_dataset(path)
offsets = np.memmap(path / "offsets.bin", dtype="<u8", mode="r")
values = (np.memmap(path / "tokens.bin", dtype="<u4", mode="r")
          if meta["tokens"] else np.empty(0, dtype="<u4"))
```

Validation scans the binary streams. Memory mapping then permits random record access without materializing all IDs. Many training frameworks need signed 64-bit integer tensors. Convert only the slice you need, for example `values[a:b].astype("int64")`.
