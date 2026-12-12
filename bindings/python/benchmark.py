"""From repository root, run with an installed release wheel and news files.
Each workload/mode uses a fresh process, one warm-up and five timed passes.
"""
import json
import resource
import subprocess
import sys
import tempfile
import time
from pathlib import Path

DATA = Path("../data/processed")
MODEL = Path("tokenizer-v2.json")
MODES = ["list", "numpy", "decode", "batch1", "batch8", "array1", "array8", "decode1", "decode8"]


def records(name):
    fixed = {"short": "मेरो नाम सजक हो।", "mixed": "नेपाली AI २०२६ abc", "fallback": "👩‍💻🦊🧑🏽‍💻Ωλ"}
    if name in fixed:
        return [fixed[name]] * 4096
    if name == "long":
        rows = records("validation")
        return ["\n".join(rows[i:i+128]) for i in range(0,len(rows),128)]
    return (DATA/(name+".txt")).read_text().removesuffix("\n").split("\n")


def bench(name, mode):
    from neptok import Tokenizer
    import numpy
    offline = mode.startswith("offline")
    texts = [] if offline else records(name)
    source = DATA/(name+".txt")
    size = source.stat().st_size if offline else sum(len(t.encode()) for t in texts)
    for i in range(6):
        start = time.perf_counter_ns()
        t = Tokenizer.from_file(MODEL)
        load = time.perf_counter_ns() - start
        if i == 0 and not offline:
            ids = t.encode_batch(texts)
            count = sum(map(len,ids))
            if not mode.startswith("decode"):
                del ids
        with tempfile.TemporaryDirectory() as tmp:
            start = time.perf_counter_ns()
            if offline:
                _, w, n = mode.split("-")
                out = t.tokenize_file(source, Path(tmp)/"dataset", workers=int(w), batch_size=int(n))
            elif mode == "list":
                out = [t.encode(s) for s in texts]
            elif mode == "numpy":
                out = [t.encode_numpy(s) for s in texts]
            elif mode == "decode":
                out = [t.decode(row) for row in ids]
            elif mode.startswith("batch"):
                out = t.encode_batch(texts, int(mode[-1]))
            elif mode.startswith("array"):
                out = t.encode_batch_numpy(texts, int(mode[-1]))
            else:
                out = t.decode_batch(ids, int(mode[-1]))
            ns = time.perf_counter_ns() - start
            if offline:
                count = out["tokens"]
            print(json.dumps(dict(name=name, mode=mode, sample=i, ns=ns, load_ns=load, tokens=count,
                  size=size, binary_bytes=out["tokens_bytes"]+out["offsets_bytes"] if offline else 0,
                  rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)),flush=True)
            del out, t


if __name__ == "__main__":
    if len(sys.argv) == 3:
        bench(*sys.argv[1:])
    else:
        for name in ("validation","test","short","long","mixed","fallback"):
            extra = [f"offline-{w}-{n}" for w in (1,4) for n in (128,4096)] if name in ("validation","test") else []
            for mode in MODES + extra:
                subprocess.run([sys.executable,__file__,name,mode],check=True)
