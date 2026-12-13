"""External competitors only. All use the same whole NFC documents."""
from metrics import D,E,A,suite,texts,guard,summary,digest
from tokenizers import Tokenizer,Regex,pre_tokenizers,models,trainers,decoders
import sentencepiece as sp
import sys,json,time,resource
import numpy as np

def train(kind,sample,v):
    start=time.monotonic()
    if kind=='hf':
        t=Tokenizer(models.BPE())
        p=pre_tokenizers
        t.pre_tokenizer=p.Sequence([p.Split(Regex(r'\s+'),behavior='isolated'),p.ByteLevel(add_prefix_space=False,use_regex=False)])
        t.decoder=decoders.ByteLevel()
        t.train_from_iterator(texts(sample),trainer=trainers.BpeTrainer(vocab_size=v,min_frequency=2,
            initial_alphabet=p.ByteLevel.alphabet(),special_tokens=['<BOS>','<EOS>','<PAD>'],show_progress=False))
        t.save(str(D/'hf.json'))
    else:
        sp.SentencePieceTrainer.train(sentence_iterator=texts(sample),model_prefix=str(D/kind),model_type=kind,
            vocab_size=v,character_coverage=.9995,byte_fallback=True,normalization_rule_name='identity',
            remove_extra_whitespaces=False,add_dummy_prefix=False,hard_vocab_limit=False,shuffle_input_sentence=False,
            max_sentence_length=1000000,num_threads=2,pad_id=3,minloglevel=1)
    print(kind,sample,v,time.monotonic()-start,resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)

def evaluate(split):
    guard(split)
    rows=list(texts(split))
    models_={}
    t=Tokenizer.from_file(str(D/'hf.json'))
    models_['hf']=(t.get_vocab_size(),lambda x:t.encode(x,add_special_tokens=False).ids,lambda x:t.decode(x,skip_special_tokens=False),t.id_to_token)
    for kind in ['bpe','unigram']:
        tok=sp.SentencePieceProcessor(model_file=str(D/(kind+'.model')))
        models_[kind]=(len(tok),tok.encode,tok.decode,tok.id_to_piece)
    results={};shared=np.ones(len(rows),dtype=bool)
    for kind,(size,enc,dec,piece) in models_.items():
        lens=[];ok=[];start=time.monotonic()
        samples=[]
        special={i for i in range(size) if kind!='hf' and piece(i).startswith('<0x')}
        fallback=0;unknown=0
        for s in rows:
            ids=enc(s)
            fallback+=sum(i in special for i in ids)
            unknown+=ids.count(0)
            lens.append(len(ids));ok.append(dec(ids)==s)
        results[kind]=dict(size=size,seconds=time.monotonic()-start,correct=sum(ok),total=len(ok),tokens=sum(lens),length=summary(lens),lens=lens)
        for _ in range(3):
            start=time.monotonic()
            assert sum(len(enc(s)) for s in rows)==sum(lens)
            samples.append(time.monotonic()-start)
        results[kind].update(enc=samples,byte_ids=fallback,unknown=unknown)
        shared &= ok
        probes=[]
        for s in suite:
            ids=enc(s)
            probes.append([s,len(ids),list(zip(ids,map(piece,ids))),dec(ids)==s])
        (E/(kind+'-probes.json')).write_text(json.dumps(probes,ensure_ascii=False))
    words=sum(len(s.split()) for s,keep in zip(rows,shared) if keep)
    nbytes=sum(len(s.encode()) for s,keep in zip(rows,shared) if keep)
    for val in results.values():
        count=int(sum(np.array(val.pop('lens'))[shared]))
        val.update(shared=count,tw=count/words,bt=nbytes/count)
    from neptok import Tokenizer as Native
    m=Native.from_file(A/'tokenizer.json' if split=='test' else D/sys.argv[2])
    n=sum(len(m.encode(s)) for s,keep in zip(rows,shared) if keep)
    results['neptok']=dict(shared=n,tw=n/words,bt=nbytes/n,records=int(sum(shared)))
    print(results)
    (E/('external-'+split+'.json')).write_text(json.dumps(results))
if sys.argv[1]=='train':train(sys.argv[2],sys.argv[3],int(sys.argv[4]))
else:evaluate(sys.argv[1])
