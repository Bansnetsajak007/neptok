"""Analytical costs only. No language model is trained."""
import csv,json
from prepare import E
with (E/'slm.csv').open('w') as f:
    w=csv.writer(f)
    w.writerow('V d tied untied tied_pct_50M untied_pct_50M tied_fp16_bytes untied_fp16_bytes mean_tokens projection_MACs context1024_bytes mean_T_squared'.split())
    for n in ['v8','allbase','v32']:
        m=json.loads((E/(n+'-validation.json')).read_bytes())
        for d in [256,384,512,768]:
            p=m['V']*d
            w.writerow([m['V'],d,p,p*2,p/500000,p/250000,p*2,p*4,m['length'][0],p*m['length'][0],1024*m['bt'],m['mean_square']])
