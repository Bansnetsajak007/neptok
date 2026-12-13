"""Audit the pinned export, then group and sample whole records. Run from repository root."""
from collections import Counter
from pathlib import Path
import hashlib,json,unicodedata as u,regex as re,numpy as np
D=Path('target/p4')
E=Path('review-docs/evidence/phase-4')
RAW=D/'raw/Training_data.jsonl'
def sha(b):return hashlib.sha256(b).hexdigest()
def digest(p):
    with open(p,'rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def describe(a):
    return dict(zip(['min','median','p95','p99','max'],np.percentile(a,[0,50,95,99,100]).tolist()))
def allocation(t):
    # Collapse case, punctuation, digits and space only for grouping.
    key=sha(re.sub(r'[\p{P}\p{N}\s]+','',u.normalize('NFC',t).casefold()).encode())
    r=int(sha(('neptok4:'+key).encode()),16)%100
    return key, 'train' if r<90 else ('validation' if r<95 else 'test')
def sample(key):
    r=int(sha(('sample4:'+key).encode()),16)%100
    return ['train']+(['small'] if r<40 else [])+(['pilot'] if r<8 else [])
def main():
    assert digest(RAW)=='0161035d3dc1cf3d78f86a1cd201530213a98f666e5da01799f81a9d679fa55f'
    ids=set(); exact=set(); groups={}; chars=Counter(); words=set(); lengths=[]; wl=Counter()
    stats=Counter(); sizes=Counter(); docs=Counter(); grams={}
    files={k:(D/(k+'.jsonl')).open('wb') for k in ['train','validation','test','small','pilot']}
    x=re.compile(r'\X')
    with RAW.open('rb') as f,(D/'manifest.jsonl').open('w') as log:
        for i,line in enumerate(f):
            row=json.loads(line.decode())
            assert set(row)=={'id','text'} and isinstance(row['id'],str)
            t=row['text']; b=t.encode(); h=sha(b); key,k=allocation(t)
            assert groups.setdefault(key,k)==k
            stats['reused_ids']+=row['id'] in ids; ids.add(row['id'])
            stats['exact_duplicates']+=h in exact;exact.add(h)
            chars.update(t); lengths.append(len(b))
            w=t.split();words.update(map(hash,w));wl.update(map(len,w))
            stats['words']+=len(w);stats['non_nfc']+=not u.is_normalized('NFC',t)
            stats['empty']+=not w;stats['under20']+=len(w)<20;stats['over64KiB']+=len(b)>65536
            stats['markup']+=bool(re.search(r'</?[A-Za-z][^>]{0,80}>',t))
            stats['contact']+=bool(re.search(r'[\w.-]+@[\w.-]+\.\w+|9[78]\d{8}',t))
            stats['multi']+='\n' in t
            stats['repetitive']+=len(set(w))*5<len(w)
            dev=bool(re.search(r'\p{Devanagari}',t))
            stats['no_dev']+=not dev;stats['mixed']+=dev and bool(re.search(r'\p{Latin}',t))
            names=sample(key) if k=='train' else [k]
            g=Counter(x.findall(t))
            grams.setdefault('all',Counter()).update(g)
            for name in names:
                docs[name]+=1;sizes[name]+=len(b)
                files[name].write(line)
                grams.setdefault(name,Counter()).update(g)
            print(json.dumps([i,row['id'],h,key,names]),file=log)
    for f in files.values():f.close()
    assert sum(docs[k] for k in ('train','test','validation'))==89644
    scripts=Counter()
    for c,n in chars.items():
        scripts[next((s for s in ['Devanagari','Latin','Common','Inherited','Arabic','Bengali'] if re.fullmatch(r'\p{'+s+'}',c)),'other')]+=n
    report=dict(stats=stats,unicode=u.unidata_version,regex=re.__version__,scripts=scripts,documents=len(lengths),
        group_duplicates=len(lengths)-len(groups),bytes=sum(lengths),codepoints=chars.total(),doc_bytes=describe(lengths),
        approx_words=len(words),word_codepoint_hist=wl,whitespace=sum(n for c,n in chars.items() if c.isspace()),
        marks=sum(n for c,n in chars.items() if u.category(c).startswith('M')),controls=sum(n for c,n in chars.items() if u.category(c)=='Cc'),
        zwj=chars['\u200d'],zwnj=chars['\u200c'],replacement=chars['\ufffd'],singleton_chars=sum(n==1 for n in chars.values()),
        manifest=digest(D/'manifest.jsonl'),splits={})
    for name,g in grams.items():
        (D/(name+'.grams')).write_text(json.dumps(g,ensure_ascii=False))
        info=dict(unique=len(g),total=g.total(),singletons=sum(n==1 for n in g.values()),
                  lengths=Counter(),freq=Counter(g.values()),bytes_per_grapheme=(sizes[name] or sum(lengths))/g.total())
        for c,n in g.items():info['lengths'][len(c)]+=n
        if name!='all':info.update(docs=docs[name],bytes=sizes[name],sha=digest(D/(name+'.jsonl')))
        report['splits'][name]=info
    (E/'audit.json').write_text(json.dumps(report))
    print(stats,docs,sizes)
if __name__=='__main__':main()
