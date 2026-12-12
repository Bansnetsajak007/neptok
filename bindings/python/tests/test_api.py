"""Public package checks. Run against a release development install or installed wheel."""
import gc
import hashlib
import json
import subprocess
import threading
import time
import unicodedata
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pytest
import neptok
from neptok import Tokenizer

ROOT = Path(__file__).resolve().parents[3]
FIXTURE = ROOT / "tests/fixtures/tiny_nepali.txt"
CLI = ROOT / "target/release/neptok"


@pytest.fixture
def tok():
    return Tokenizer.train(FIXTURE, cache_capacity=8)


def test_model(tmp_path, tok):
    assert neptok.__version__ == "0.1.0"
    assert tok.training_stats["merges"] == 9
    assert tok.base_vocab_size + 9 == tok.native_vocab_size == tok.vocab_size - 259
    assert tok.token_to_id("नेपाल") == 25
    assert tok.id_to_token(25) == ("text", "नेपाल")
    assert tok.id_to_token(tok.native_vocab_size + 255) == ("byte", 255)
    assert tok.id_to_token(tok.pad_token_id) == ("control", "PAD")
    assert tok.token_to_id("<EOS>") is None
    path = tmp_path / "tok.json"
    tok.save(path)
    new = Tokenizer.from_file(path)
    assert new.training_stats is None
    assert tok.encode("नेपाली") == new.encode("नेपाली")
    with pytest.raises(FileNotFoundError):
        Tokenizer.from_file(tmp_path / "missing")
    with pytest.raises(FileNotFoundError):
        Tokenizer.train(tmp_path / "missing")
    path.write_text('{"format_version":3}')
    with pytest.raises(ValueError):
        Tokenizer.from_file(path)


def test_legacy(tmp_path, tok):
    path = tmp_path / "legacy.json"
    tok.save(path)
    doc = json.loads(path.read_bytes())
    for field in ("byte_ids", "special_tokens", "total_vocab_size"):
        del doc[field]
    doc["format_version"] = 1
    path.write_text(json.dumps(doc))
    old = Tokenizer.from_file(path)
    assert old.model_version == 1 and old.pad_token_id is None
    assert old.bos_token_id is old.eos_token_id is None
    assert old.encode("नेपाल") == tok.encode("नेपाल")
    with pytest.raises(ValueError, match="batch item 2"):
        old.encode_batch(["", "", "🦊"], 2)
    with pytest.raises(ValueError):
        old.encode("", add_eos=True)
    old.save(path)
    assert json.loads(path.read_bytes()) == doc


def test_single_batch(tok):
    rows = ["", "\0\t\n", "नेपाल", "🦊", "<BOS>e\u0301", "👩🏽‍💻"]
    nfc = [unicodedata.normalize("NFC", s) for s in rows]
    expected = [tok.encode(s, True, True) for s in rows]
    assert tok.decode(expected[0]) == "<BOS><EOS>"
    assert tok.decode(expected[-2], True) == "<BOS>é"
    for w in [1, 2, 4, 8]:
        assert tok.encode_batch(rows, w, True, True) == expected
        assert tok.decode_batch(expected, w, True) == nfc
        assert tok.encode_batch([], w) == tok.decode_batch([], w) == []
    assert tok.decode_batch([[]]) == [""]
    tok.encode("नेपाल")
    tok.encode("नेपाल")
    assert tok.cache_stats["hits"] > 0


@pytest.mark.parametrize("ids", [[-1], [2**32], [2**100], [True], ["1"], [1.0], [None], None, b"123"])
def test_invalid_ids(tok, ids):
    with pytest.raises((TypeError, OverflowError, ValueError)):
        tok.decode(ids)


def test_invalid_arguments(tok):
    with pytest.raises(ValueError, match="UTF-8"):
        tok.decode([tok.native_vocab_size + 255])
    with pytest.raises(ValueError, match="batch item 1"):
        tok.decode_batch([[], [tok.vocab_size]], workers=2)
    with pytest.raises(ValueError):
        tok.id_to_token(tok.vocab_size)
    for bad in [0, -1, 65, 2**70, False, 1.5]:
        with pytest.raises((TypeError, ValueError, OverflowError)):
            tok.encode_batch([], bad)
        with pytest.raises((TypeError, ValueError, OverflowError)):
            tok.decode_batch([], bad)
    for params in [dict(workers=0), dict(min_frequency=0), dict(backend="bad"),
                   dict(backend="reference", workers=2), dict(merges=2**32)]:
        with pytest.raises(ValueError):
            Tokenizer.train(FIXTURE, **params)
    for text in ["\ud800", "x\udfff", b"bad", 123]:
        with pytest.raises((UnicodeError, TypeError)):
            tok.encode(text)


def test_arrays(tok):
    v, o = tok.encode_batch_numpy(["", "🦊", ""], 2)
    assert v.dtype == np.uint32 and o.dtype == np.uint64
    assert v.flags.c_contiguous and o.flags.c_contiguous and not v.flags.writeable
    assert o.tolist() == [0, 0, 4, 4]
    assert tok.decode(v) == "🦊"
    assert tok.decode_batch_numpy(v, o) == ["", "🦊", ""]
    assert tok.encode_batch_numpy([])[1].tolist() == [0]
    assert tok.decode(tok.encode_numpy("")) == ""
    for offsets in ([], [1], [0, 5], [0, 2, 1, 4], [0, 2], [0, 2**64-1]):
        with pytest.raises(ValueError):
            tok.decode_batch_numpy(v, np.array(offsets, dtype="u8"))
    for array in (v[::2], v.reshape(2, 2), v.astype("u2"), v.astype("i8"),
                  np.array([2**32-1], dtype="u4")):
        with pytest.raises((ValueError, TypeError)):
            tok.decode(array)
    with pytest.raises(TypeError):
        tok.decode_batch_numpy(v, o.astype("u4"))
    expected = tok.encode("🦊")
    del tok
    gc.collect()
    assert v.tolist() == expected


def test_threads(tok):
    rows = ["नेपाल" + str(i) for i in range(100)]
    with ThreadPoolExecutor(4) as pool:
        assert list(pool.map(tok.encode, rows)) == tok.encode_batch(rows)
    # Sleep between ticks. A held GIL would prevent ticks inside the call.
    ticks = []
    done = threading.Event()
    def observer():
        while not done.wait(.002):
            ticks.append(time.monotonic())
    thread = threading.Thread(target=observer)
    thread.start()
    try:
        start = time.monotonic()
        tok.encode_batch(["नेपाल " * 100] * 5000)
        end = time.monotonic()
    finally:
        done.set()
        thread.join()
    interior = sum(start + .005 < t < end - .005 for t in ticks)
    print("Python ticks during Rust encoding", interior, "seconds", end-start)
    assert interior > 1


def test_cli(tmp_path, tok):
    model = tmp_path / "tok"
    tok.save(model)
    src = tmp_path / "src"
    src.write_bytes(b"--eos\0\n\nhello\r\n")
    for arg in ("-", src):
        result = subprocess.check_output([CLI,"encode-file",model,arg],input=src.read_bytes())
        assert json.loads(result) == tok.encode(src.read_bytes().decode())
    dst = tmp_path / "out"
    meta = subprocess.check_output([CLI,"tokenize-file",model,src,dst,"--workers","2","--progress"])
    assert json.loads(meta) == json.loads(subprocess.check_output([CLI,"validate-dataset",model,dst]))
    assert json.loads(meta)["encoded_records"] == 3
    assert subprocess.run([CLI,"tokenize-file",model,src,dst,"--bad"],capture_output=True).returncode


def test_offline(tmp_path, tok):
    src = tmp_path / "input"
    src.write_bytes("नेपाल\r\n\nहै\n\0\nlast\r".encode())
    rows = ["नेपाल", "", "है", "\0", "last\r"]
    for w in [1, 4]:
        dst = tmp_path / str(w)
        stats = tok.tokenize_file(src, dst, workers=w, batch_size=2, batch_bytes=18, record_bytes=18)
        assert stats["source_sha256"] == hashlib.sha256(src.read_bytes()).hexdigest()
        assert stats["source_records"] == stats["encoded_records"] == len(rows)
        v, o = tok.open_dataset(dst)
        assert o[1] == o[2]
        assert tok.decode_batch_numpy(v, o) == rows
        with pytest.raises(FileExistsError):
            tok.tokenize_file(src, dst)
    for f in ["tokens.bin", "offsets.bin", "metadata.json", "COMPLETE"]:
        assert (tmp_path/"1"/f).read_bytes() == (tmp_path/"4"/f).read_bytes()
    with pytest.raises(ValueError, match="model mismatch"):
        Tokenizer.train(FIXTURE,merges=0).validate_dataset(dst)
    src.write_bytes(b"")
    tok.tokenize_file(src,tmp_path/"empty")
    assert tok.open_dataset(tmp_path/"empty")[1].tolist() == [0]


@pytest.mark.parametrize("file", ["tokens.bin", "offsets.bin", "metadata.json", "COMPLETE"])
def test_corruption(tmp_path,tok,file):
    out = tmp_path/"dataset"
    tok.tokenize_file(FIXTURE,out)
    f = out/file
    f.write_bytes(f.read_bytes()[:-1])
    with pytest.raises(ValueError):
        tok.validate_dataset(out)


def test_limits(tmp_path,tok):
    src = tmp_path/"source"
    for i, (raw,key) in enumerate([(b"ok\n\xff", None),(b"ok\nabcd", None),
                                    (b"{}\n","t"),(b"xx\n","t")]):
        src.write_bytes(raw)
        out = tmp_path/str(i)
        with pytest.raises(ValueError,match="record"):
            tok.tokenize_file(src,out,batch_size=1,batch_bytes=3,record_bytes=3,json_field=key)
        assert not (out/"COMPLETE").exists()
        with pytest.raises(OSError):
            tok.validate_dataset(out)
    for kw in [dict(batch_size=0),dict(record_bytes=0),dict(batch_bytes=10),dict(workers=0)]:
        with pytest.raises(ValueError):
            tok.tokenize_file(src,tmp_path/"bad",**kw)
    with pytest.raises(OSError):
        tok.tokenize_file(src,src)
    with pytest.raises(OSError):
        tok.tokenize_file(src,tmp_path/"missing"/"child")



@pytest.mark.parametrize("key", ["tokens", "offsets"])
def test_invalid_binary_with_updated_checksums(tmp_path, tok, key):
    out = tmp_path/"data"
    stats = tok.tokenize_file(FIXTURE, out)
    binary = out/(key+".bin")
    data = bytearray(binary.read_bytes())
    data[:4] = (2**32-1).to_bytes(4, "little")
    binary.write_bytes(data)
    stats[key+"_sha256"] = hashlib.sha256(data).hexdigest()
    metadata = json.dumps(stats).encode()
    (out/"metadata.json").write_bytes(metadata)
    (out/"COMPLETE").write_text(hashlib.sha256(metadata).hexdigest())
    with pytest.raises(ValueError, match="invalid token|bad offset"):
        tok.validate_dataset(out)
