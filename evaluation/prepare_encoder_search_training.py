"""Select a deterministic, bounded subset of the existing codec training corpus."""
import argparse
import hashlib
import json
from pathlib import Path
from omegaconf import OmegaConf
from training.data import encode_text,load_base_tokenizer,sha256_file


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for n in ('config','output'): p.add_argument('--'+n,required=True)
    p.add_argument('--limit',type=int,default=512); p.add_argument('--seed',default='encoder-search-v1')
    args=p.parse_args(); out=Path(args.output)
    if out.exists() or out.with_suffix('.manifest.json').exists(): raise SystemExit('Output exists')
    if args.limit<1: p.error('limit must be positive')
    cfg=OmegaConf.load(args.config); OmegaConf.resolve(cfg)
    source=Path(cfg.data.input); cache=json.loads((Path(cfg.data.cache_dir)/'manifest.json').read_text())
    if cache['source_sha256']!=sha256_file(source): raise SystemExit('Training source and cache differ')
    tok=load_base_tokenizer(cfg.tokenizer); context=int(cfg.model.context_length); eligible=[]
    for i,line in enumerate(source.read_text(encoding='utf-8').splitlines()):
        if not line.strip(): continue
        row=json.loads(line); text=row.get('text'); path=str(row.get('source',''))
        if not isinstance(text,str) or not text or not path.endswith('.cs'): continue
        if len(encode_text(tok,text,True))>context: continue
        digest=hashlib.sha256((args.seed+'\0'+str(i)+'\0'+text).encode()).hexdigest()
        eligible.append((digest,{'id':digest[:24],'target':text,'source':path}))
    eligible.sort(key=lambda x:x[0]); rows=[r for _,r in eligible[:args.limit]]
    if len(rows)<args.limit or len({r['id'] for r in rows})!=len(rows): raise SystemExit('Insufficient or duplicate training records')
    out.parent.mkdir(parents=True,exist_ok=True)
    with out.open('x',encoding='utf-8') as f:
        for row in rows: f.write(json.dumps(row,ensure_ascii=False)+'\n')
    manifest={'examples':len(rows),'eligible':len(eligible),'seed':args.seed,'training_source_sha256':sha256_file(source),
              'selected_sha256':sha256_file(out),'config_sha256':sha256_file(args.config),
              'scope':'Deterministic sample from the existing codec training corpus only; no validation or confirmation targets selected.'}
    with out.with_suffix('.manifest.json').open('x',encoding='utf-8') as f: json.dump(manifest,f,indent=2); f.write('\n')
    print(json.dumps(manifest,indent=2),flush=True)


if __name__=='__main__': main()
