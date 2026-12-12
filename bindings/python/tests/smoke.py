"""Run outside the source tree with two model files and a small training file."""
import importlib.metadata
import sys
import tempfile
from pathlib import Path

import neptok
import numpy as np
from neptok import Tokenizer

print(sys.version, neptok.__file__, np.__version__)
assert Path(neptok.__file__).resolve().is_relative_to(sys.prefix)
assert neptok.__version__ == importlib.metadata.version("neptok") == "0.1.0"
print("neptok", neptok.__version__)
text = "मेरो नाम सजक हो।"
with tempfile.TemporaryDirectory() as d:
    path = Path(d)
    for filename in sys.argv[1:3]:
        tok = Tokenizer.from_file(filename)
        ids = tok.encode(text)
        print(ids)
        print(tok.decode(ids))
        assert tok.decode(ids) == text
        print("model", tok.model_version, tok.vocab_size, tok.native_vocab_size,
              tok.base_vocab_size, tok.bos_token_id, tok.eos_token_id, tok.pad_token_id)
        tok.save(path/"copy.json")
        assert Path(filename).read_bytes() == (path/"copy.json").read_bytes()
    print("fallback", tok.encode("🦊"))
    print("controls", tok.encode("नेपाल", True, True))
    rows = ["नेपाल", "", "🦊"]
    ids = tok.encode_batch(rows, workers=2)
    print(ids, tok.decode_batch(ids, workers=2))
    v, o = tok.encode_batch_numpy(rows, workers=2)
    assert tok.decode_batch_numpy(v, o) == rows
    print(v, v.dtype, o, o.dtype)
    try:
        tok.decode([tok.vocab_size])
    except ValueError as e:
        print("ValueError", e)
    else:
        raise AssertionError()
    small = Tokenizer.train(sys.argv[3], workers=2)
    small.save(path/"tiny.json")
    print("learned", small.training_stats["merges"], "merges")
    small = Tokenizer.from_file(path/"tiny.json")
    print("reloaded", small.encode("नेपाल"))
    meta = small.tokenize_file(sys.argv[3], path/"data", workers=2)
    assert meta == small.validate_dataset(path/"data")
    print("validated", meta["encoded_records"], "records")
