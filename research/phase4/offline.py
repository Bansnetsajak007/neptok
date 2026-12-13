"""Tokenize only after freeze. Validate using Rust plus independently mapped slices."""
from metrics import D,A,E,digest,texts
from neptok import Tokenizer
import numpy as np,sys,json,resource,time,shutil
split=sys.argv[1]
assert split in ('train', 'validation', 'test')
import subprocess
subprocess.run(['sha256sum','-c','SHA256SUMS'],cwd=A,check=True)
m=A/'tokenizer.json'
tok=Tokenizer.from_file(m)
out=A/'tokenized'/split
out.parent.mkdir(exist_ok=True)
src=D/(split+'.jsonl')
# NFC was checked. At most one ID per byte, one EOS per row, plus offsets.
r=json.loads((E/'audit.json').read_bytes())['splits'][split]
assert digest(src)==r['sha']
estimate=4*(r['bytes']+r['docs'])+8*(r['docs']+1)
assert shutil.disk_usage(A).free>estimate+2**30
start=time.monotonic()
meta=tok.tokenize_file(src,out,workers=4,batch_size=512,add_eos=True,json_field='text')
sec=time.monotonic()-start
peak=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
assert meta==tok.validate_dataset(out)
assert meta['model_sha256']==digest(m) and digest(src)==meta['source_sha256']==r['sha']
assert (out/'COMPLETE').read_text()==digest(out/'metadata.json')
for key in ('tokens','offsets'):
    assert digest(out/(key+'.bin'))==meta[key+'_sha256']
v=np.memmap(out/'tokens.bin','<u4','r')
o=np.memmap(out/'offsets.bin','<u8','r')
assert len(o)==r['docs']+1 and o[0]==0 and o[-1]==len(v) and np.all(o[1:]>o[:-1])
fallback=0
for start in range(0,len(v),1000000):
    x=v[start:start+1000000]
    assert np.all(x<tok.vocab_size)
    fallback+=int(np.count_nonzero((x>=tok.native_vocab_size)&(x<tok.bos_token_id)))
for i,s in enumerate(texts(split)):
    assert v[int(o[i+1])-1]==tok.eos_token_id
    if i%97==0 or i+1==r['docs']:
        row=v[o[i]:o[i+1]]
        assert tok.decode(row,True)==s and tok.encode(s,add_eos=True)==row.tolist()
meta.update(estimate=estimate,sec=sec,peak=peak,fallback=fallback,ordinary=len(v)-r['docs'],storage=sum(f.stat().st_size for f in out.iterdir()))
(E/('offline-'+split+'.json')).write_text(json.dumps(meta))
print(split,meta)
