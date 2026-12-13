"""Publish one local immutable-by-policy selection. Run only after validation."""
import json,subprocess,shutil
from metrics import A,D,E,digest,Path
from train import train
from neptok import Tokenizer
def shell(*cmd):return subprocess.check_output(cmd,text=True).strip()
assert not A.exists()
assert (E/'external-validation.json').exists() and (E/'slm.csv').exists()
data=json.loads(Path('research/phase4/dataset-provenance.json').read_text())
assert digest(D/'pilot.jsonl')==data['splits']['pilot']['sha']
train('refit','pilot',16384,1)
assert (D/'refit.json').read_bytes()==(D/'allbase.json').read_bytes()
t=Tokenizer.train(D/'pilot.jsonl',jsonl=True,vocab_size=16384,workers=2)
t.save(D/'python.json')
assert digest(D/'python.json')==digest(D/'refit.json')
print('Python two workers and CLI four workers identical')
A.mkdir(parents=True)
shutil.copy(D/'refit.json', A/'tokenizer.json')
m=json.loads((A/'tokenizer.json').read_bytes())
tokens=m.pop('tokens')
merges=m.pop('merges')
(A/'vocab.txt').write_text(''.join(f'{i}\t{json.dumps(t.id_to_token(i),ensure_ascii=False)}\n' for i in range(t.vocab_size)))
(A/'merges.txt').write_text(''.join(json.dumps(rule)+'\n' for rule in merges))
files=sorted(p for d in ['src','bindings/python/src','bindings/python/python','research/phase4'] for p in Path(d).rglob('*') if p.suffix in ('.rs','.py','.md','.json'))
files+=list(map(Path,['Cargo.toml','Cargo.lock','bindings/python/Cargo.toml','bindings/python/Cargo.lock']))
runs=list(map(json.loads,(E/'runs.jsonl').read_text().splitlines()))
for r in runs:
    assert digest(D/(r['name']+'.json'))==r['sha']
    r['training_sha256']=data['splits'][r['sample']]['sha']
manifest=dict(selection='refit',dataset=data,model=m,model_sha256=digest(A/'tokenizer.json'),runs=runs,
    implementation='neptok 0.1.0 optimized Rust',revision=shell('git','rev-parse','HEAD'),
    rust=shell('rustc','-Vv'),hardware=shell('lscpu'),dependencies=shell('cargo','tree','--locked'),
    environment=shell('python','-m','pip','freeze'),files={str(p):digest(p) for p in files},
    external={f:digest(D/f) for f in ['hf.json','bpe.model','unigram.model']})
(A/'provenance.json').write_text(json.dumps(manifest,indent=2)+'\n')
(A/'model-card.md').write_text("""# Neptok Phase 4 research candidate

NFC grapheme BPE, 16,384 IDs including 6,219 base, 9,906 merges, 256 bytes and BOS/EOS/PAD. Controls are opt-in. Trained on the 6,487-document hash sample without pruning. Selected for a hypothetical 50M tied 512-wide model. No language model quality claims. Web bias, personal information and memorized substrings are possible. Keep local pending review.

Derived from brograrnmer/nepali-fineweb2-pretraining-90k and FineWeb2 by Penedo et al. (Common Crawl, ODC-By 1.0). See provenance.json for the revision, sample, source hashes and rules. vocab.txt contains tab-separated ID and JSON typed token. merges.txt contains one JSON rule per line in learned order.
""")
(A/'SHA256SUMS').write_text(''.join(f'{digest(p)}  {p.name}\n' for p in sorted(A.iterdir())))
print((A/'SHA256SUMS').read_text())
