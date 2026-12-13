"""Launch and record one release run with RSS snapshots."""
from prepare import D,E,digest
import json,sys,subprocess,time,shutil
def train(name,sample,size,floor,cap=0):
    out=D/(name+'.json')
    assert not out.exists() and shutil.disk_usage(D).free>2**30
    cmd=['target/release/neptok','train',str(D/(sample+'.jsonl')),str(out),'--jsonl','--workers','4','--vocab-size',str(size),'--min-grapheme-frequency',str(floor),'--max-record-bytes','4194304','--max-input-bytes','1073741824','--progress']
    if cap:cmd+=['--max-base-graphemes',str(cap)]
    print(cmd,flush=True)
    start=time.monotonic()
    with (E/(name+'.log')).open('w') as log:
        child=subprocess.Popen(cmd,stdout=log,stderr=log)
        samples=[]
        while child.poll() is None:
            try:
                for line in open(f'/proc/{child.pid}/status'):
                    if line.startswith('VmHWM:'):samples.append([round(time.monotonic()-start,3),int(line.split()[1])])
            except (OSError,ProcessLookupError):pass
            time.sleep(.03)
    record=dict(name=name,cmd=cmd,sample=sample,size=size,floor=floor,cap=cap,seconds=time.monotonic()-start,exit=child.returncode,peak=max([s[1] for s in samples],default=0))
    (E/(name+'.rss')).write_text(json.dumps(samples))
    if child.returncode==0:
        m=json.loads(out.read_bytes())
        record.update(sha=digest(out),base=m['base_vocab_size'],actual=m['total_vocab_size'],merges=len(m['merges']),bytes=out.stat().st_size)
    print(record,flush=True)
    with (E/'runs.jsonl').open('a') as f:print(json.dumps(record),file=f)
if __name__=='__main__':
    for spec in sys.argv[1:]:
        name,sample,*params=spec.split(',')
        train(name,sample,*map(int,params))
