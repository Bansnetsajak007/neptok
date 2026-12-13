"""Evaluate frozen arms. Never run test before checking the freeze manifest."""
from prepare import D,E,digest
import json,sys,time,subprocess,statistics
from neptok import Tokenizer
import numpy as np
import regex as re
from pathlib import Path
A=Path('artifacts/phase4')
suite=['नेपाल','नेपाली','नेपालीहरू','विद्यालय','विद्यालयहरूमा','विश्वविद्यालय','विद्यार्थीहरू','स्वतन्त्रता','क्षेत्र','प्रविधि','कृत्रिम बुद्धिमत्ता','म नेपालमा बस्छु।','हामी नेपाली भाषा प्रयोग गर्छौँ।','नेपालको AI अनुसन्धान','प्रधानमन्त्रीज्यू','आउनुहोस्','अविश्वसनीयता','संस्कृति','चाँदनी','१२३४५','सजक बस्नेत','काठमाडौं','काठमाडौँ','ऋग्वेद','दुर्लभ ज्ञानी ङ्क क्ष त्र श्र','के छ साथी? 😊','ठीकै छ नि!','क्‍ष क्‌ष','सूचना प्रकाशित गरिएको छ।']
def texts(name):
    with (D/(name+'.jsonl')).open() as f:
        for line in f:yield json.loads(line)['text']
def summary(x):
    return [float(v) for v in (np.mean(x),np.std(x),*np.percentile(x,[50,95,99,100]))]
def totals(rows):
    return np.array([[len(s.split()),len(s.encode()),len(s),len(re.findall(r'\X',s))] for s in rows])
def compare(name,split,rows,sizes):
    path=A/'tokenizer.json' if name=='final' else Path('tokenizer-v2.json') if name=='news' else D/(name+'.json')
    t=Tokenizer.from_file(path)
    j=json.loads(path.read_bytes())
    base=set(j['tokens'][:t.base_vocab_size])
    stats=dict(name=name,split=split,sha=digest(path),V=t.vocab_size,G=len(base))
    freq=json.loads((D/(split+'.grams')).read_bytes())
    stats['coverage']=sum(n for g,n in freq.items() if g in base)/sum(freq.values())
    def encode(workers):return t.encode_batch_numpy(rows,workers)
    v,o=encode(1)
    assert t.decode_batch_numpy(v,o,4)==rows
    for op,fn in [('enc',lambda:encode(1)),('parallel',lambda:encode(4)),('dec',lambda:t.decode_batch_numpy(v,o))]:
        samples=[]
        for _ in range(3):
            start=time.perf_counter()
            result=fn()
            samples.append(time.perf_counter()-start)
            if op=='dec':assert result==rows
            else:assert np.array_equal(v,result[0]) and np.array_equal(o,result[1])
            del result
        stats[op]=samples
    payload=''.join(json.dumps(s,ensure_ascii=False)+'\n' for s in rows).encode()
    oracle=subprocess.check_output(['target/release/examples/oracle',path,'0','0'],input=payload)
    lines=oracle.splitlines()
    assert len(lines)==len(rows)
    for i,line in enumerate(lines):assert json.loads(line)==v[o[i]:o[i+1]].tolist()
    assert t.decode(t.encode('🦊',True,True),True)=='🦊'
    try:t.decode([t.vocab_size])
    except ValueError:pass
    else:raise AssertionError()
    lengths=np.diff(o).astype(float)
    counts=np.bincount(v,minlength=t.vocab_size)
    np.save(E/(name+'-'+split+'-counts.npy'),counts)
    W,B,C,H=map(int,sizes.sum(axis=0));T=len(v)
    ratios=np.column_stack([lengths/sizes[:,0],sizes[:,1:]/lengths[:,None],lengths/sizes[:,1]])
    stats.update(T=T,W=W,B=B,C=C,H=H,tw=T/W,bt=B/T,ct=C/T,gt=H/T,tb=T/B,
        length=summary(lengths),mean_square=float(np.mean(lengths**2)),
        tails=[float(np.mean(lengths>k)) for k in [128,256,512,1024,2048]],
        ratios=[summary(a) for a in ratios.T],used=int(np.count_nonzero(counts)),unused=int(sum(counts==0)),
        singleton=int(sum(counts==1)),top100=float(sum(sorted(counts)[-100:])/T),
        types=[int(np.count_nonzero(x)) for x in (counts[:len(base)],counts[len(base):t.native_vocab_size],counts[t.native_vocab_size:])],
        byte=float(counts[t.native_vocab_size:].sum()/T))
    for group,mask in [('latin',[bool(re.search(r'\p{Latin}',s)) for s in rows]),('other',[not re.search(r'\p{Latin}',s) for s in rows])]:
        stats[group]=float(lengths[mask].sum()/sizes[mask,0].sum())
    probes=[]
    for s in suite:
        ids=t.encode(s)
        assert t.decode(ids)==s
        probes.append([s,len(ids),[[i,'base' if i<len(base) else 'merge' if i<t.native_vocab_size else 'byte',t.id_to_token(i).value] for i in ids]])
    stats['probe_bytes']=sum(item[1]=='byte' for _,_,parts in probes for item in parts)
    (E/(name+'-suite.json')).write_text(json.dumps(probes,ensure_ascii=False))
    (E/(name+'-'+split+'.json')).write_text(json.dumps(stats))
    print(name,T,T/W,stats['byte'],stats['probe_bytes'],stats['coverage'],flush=True)
def guard(split):
    assert split in ['validation','test']
    if split=='test':subprocess.run(['sha256sum','-c','SHA256SUMS'],cwd=A,check=True)
    assert digest(D/(split+'.jsonl'))==json.loads((E/'audit.json').read_bytes())['splits'][split]['sha']
if __name__=='__main__':
    split=sys.argv[1];guard(split)
    rows=list(texts(split)); sizes=totals(rows)
    for name in sys.argv[2:]:compare(name,split,rows,sizes)
