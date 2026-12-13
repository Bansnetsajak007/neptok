"""Recompute split decisions, hashes, disjointness and nested membership."""
from prepare import RAW,D,E,allocation,sample,sha,digest
import json
audit=json.loads((E/'audit.json').read_bytes())
assert allocation("नेपाल १२ ।")==allocation("नेपाल ३४ !")
seen={};ids=set()
files={name:(D/(name+'.jsonl')).open('rb') for name in ['pilot','small','train','validation','test']}
with RAW.open('rb') as src,(D/'manifest.jsonl').open() as manifest:
    for i,(line,meta) in enumerate(zip(src,manifest,strict=True)):
        row=json.loads(line)
        key,k=allocation(row['text'])
        assert seen.setdefault(key,k)==k and row['id'] not in ids
        ids.add(row['id'])
        names=sample(key) if k=='train' else [k]
        assert [i,row['id'],sha(row['text'].encode()),key,names]==json.loads(meta)
        for name in names:assert next(files[name])==line
for name,file in files.items():
    assert not file.read(1)
    assert digest(file.name)==audit['splits'][name]['sha']
assert digest(D/'manifest.jsonl')==audit['manifest']
print(len(ids),'unique IDs',len(seen),'unique groups, all assignments identical, no cross-group leakage')
