"""The Rust oracle executable uses the retained Phase 1 encoder directly."""
import hashlib
import json
import os
import random
import subprocess
import unicodedata
from pathlib import Path

import numpy as np
import pytest
from neptok import Tokenizer

ROOT = Path(__file__).resolve().parents[3]
FIXTURE = ROOT/"tests/fixtures/tiny_nepali.txt"
ORACLE = ROOT/"target/release/examples/oracle"
NEWS = os.getenv("NEPTOK_NEWS")
SEED = 0x4E455033


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check(rows, model, tmp, source=None, bos=False, eos=False):
    payload = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows).encode()
    rust = subprocess.check_output([ORACLE, model, str(int(bos)), str(int(eos))], input=payload)
    expected = [json.loads(line) for line in rust.splitlines()]
    assert len(rows) == len(expected)
    tok = Tokenizer.from_file(model)
    cached = Tokenizer.from_file(model, cache_capacity=128)
    texts = [unicodedata.normalize("NFC", s) for s in rows]
    for text, ids, normal in zip(rows, expected, texts):
        assert ids == tok.encode(text, bos, eos) == cached.encode(text, bos, eos)
        assert tok.encode_numpy(text, bos, eos).tolist() == ids
        assert tok.decode(ids, True) == normal
    for workers in (1, 4):
        for enc in (tok, cached):
            assert enc.encode_batch(rows, workers, bos, eos) == expected
        assert tok.decode_batch(expected, workers, True) == texts
    values, offsets = tok.encode_batch_numpy(rows, 4, bos, eos)
    assert offsets.tolist() == np.cumsum([0] + list(map(len, expected))).tolist()
    assert values.tolist() == [i for row in expected for i in row]
    assert tok.decode_batch_numpy(values, offsets, 4, True) == texts
    field = None
    if source is None:
        field = "body"
        source = tmp/"in.jsonl"
        source.write_text("".join(json.dumps({"body": s})+"\n" for s in rows))
    dst = tmp/"out"
    stats = tok.tokenize_file(source, dst, workers=4, batch_size=257, batch_bytes=65536,
                              record_bytes=32768, json_field=field, add_bos=bos, add_eos=eos)
    assert stats["source_sha256"] == sha(source)
    assert stats["model_sha256"] == sha(model)
    assert stats["tokens"] == len(values)
    assert stats["encoded_records"] == stats["source_records"] == len(rows)
    assert sha(dst/"metadata.json") == (dst/"COMPLETE").read_text()
    for key, dtype, array in [("tokens", "<u4", values), ("offsets", "<u8", offsets)]:
        path = dst/(key+".bin")
        assert sha(path) == stats[key+"_sha256"]
        assert path.stat().st_size == stats[key+"_bytes"] == array.nbytes
        np.testing.assert_array_equal(np.fromfile(path, dtype), array)
    stored, starts = tok.open_dataset(dst)
    assert tok.decode_batch_numpy(stored, starts, 4, True) == texts
    print("zero mismatches, NFC exact", json.dumps(stats))
    return len(values)


def test_generated(tmp_path):
    rng = random.Random(SEED)
    print("seed", hex(SEED))
    model = tmp_path/"tiny.json"
    Tokenizer.train(FIXTURE).save(model)
    pieces = ["नेपाल","e\u0301", "\u0301"*40, "क्‍ष", "😅", "👩🏽‍💻", "\0", "\t\n\r", "<BOS>", " ", "ंँि"]
    for group in range(4):
        sub = tmp_path/str(group)
        sub.mkdir()
        rows = []
        for i in range(2500):
            row = []
            for _ in range(rng.randrange(35)):
                n = rng.randrange(0x110000-0x800)
                row.append(rng.choice(pieces) if rng.randrange(2) else chr(n+(0x800 if n>=0xd800 else 0)))
            if i % 500 == 0:
                row.append("नेपाल"*257)
            rows.append("".join(row))
        check(rows, model, sub, bos=bool(group & 1), eos=bool(group & 2))


def test_training(tmp_path):
    models = []
    for backend, workers in [("reference", 1), ("optimized", 4)]:
        path = tmp_path/backend
        subprocess.run([ROOT/"target/release/neptok", "train", FIXTURE, path, "--backend", backend,
                        "--workers", str(workers), "--merges", "500"], check=True)
        models.append(path.read_bytes())
        tok = Tokenizer.train(FIXTURE, workers=workers, backend=backend)
        tok.save(tmp_path/"python")
        models.append((tmp_path/"python").read_bytes())
    assert len(set(models)) == 1
    print("4 identical model files", sha(path), "merges", len(json.loads(models[0])["merges"]))


@pytest.mark.skipif(not NEWS, reason="set NEPTOK_NEWS to the processed data directory")
@pytest.mark.parametrize("name,count,digest", [
    ("validation",761463,"90dac1286f114985b7519279b84a7148900738b1ddd781fca625ecf98a8f56c4"),
    ("test",757017,"e24bfae8cf1f3b4ddfb450a049250dd2ce98ff76c7df2ac8ca0ff61c21dfa186")])
def test_news(tmp_path, name, count, digest):
    source = Path(NEWS)/(name+".txt")
    model = ROOT/"tokenizer-v2.json"
    assert sha(source) == digest
    assert sha(model) == "c1c05daae5cb226dc0aac0ecff9fa8097483ec71e5c5285241ac884a77d8d3dd"
    rows = source.read_text().split("\n")
    if rows[-1] == "":
        rows.pop()
    assert len(rows) == 15414
    assert check(rows, model, tmp_path, source) == count
