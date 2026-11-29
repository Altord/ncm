"""Measure searched VQ targets against deterministic encoding at the same offset."""
import argparse
import json
import time
from pathlib import Path
import torch
from evaluation.codec_latent_refiner_screen import load_codec
from evaluation.ensemble_codec_methods import load_rows
from training.data import encode_text,load_base_tokenizer,sha256_file


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for n in ('config','checkpoint','input','search','output'): p.add_argument('--'+n,required=True)
    p.add_argument('--device',default='cuda'); args=p.parse_args(); out=Path(args.output)
    if out.exists(): raise SystemExit('Output exists')
    source,search=load_rows(args.input),load_rows(args.search)
    meta=json.loads(Path(args.search).with_suffix('.report.json').read_text())
    if source.keys()!=search.keys() or meta['input_sha256']!=sha256_file(args.input) or meta['codec_sha256']!=sha256_file(args.checkpoint):
        raise SystemExit('Input or codec differs')
    device=torch.device(args.device)
    if device.type=='cuda' and not torch.cuda.is_available(): raise SystemExit('GPU unavailable')
    cfg,model=load_codec(args.config,args.checkpoint,device); tok=load_base_tokenizer(cfg.tokenizer)
    length=int(cfg.model.context_length); pad=int(tok.pad_token_id)
    levels=[int(n) for n in model.vq.levels]; changes=[0]*len(levels); total=[0]*len(levels)
    rows=[]; start=time.perf_counter()
    with torch.inference_mode():
        for key,row in source.items():
            s=search[key]; offset=int(s.get('offset',0)); ids=encode_text(tok,row['target'],True)
            if offset<0 or len(ids)+offset>length: raise SystemExit('Offset or length invalid')
            x=torch.full((1,length),pad,device=device,dtype=torch.long)
            x[0,offset:offset+len(ids)]=torch.tensor(ids,device=device)
            original=model.encode(x)[0]; selected=torch.tensor(s['codes'],device=device)
            if selected.shape!=original.shape: raise SystemExit('Code length differs')
            diff=original!=selected; j=0
            for i,n in enumerate(levels):
                changes[i]+=int(diff[j:j+n].sum()); total[i]+=n; j+=n
            rows.append({'id':key,'offset':offset,'different_indices':int(diff.sum()),'indices':int(diff.numel())})
    report={'examples':len(rows),'indices_per_example':sum(levels),'different_indices':sum(changes),
            'total_indices':sum(total),'different_fraction':sum(changes)/sum(total),
            'examples_with_nonzero_offset':sum(r['offset']!=0 for r in rows),
            'per_level':[{'level':i,'different':a,'total':b} for i,(a,b) in enumerate(zip(changes,total))],
            'seconds':time.perf_counter()-start,'input_sha256':sha256_file(args.input),
            'search_sha256':sha256_file(args.search),'checkpoint_sha256':sha256_file(args.checkpoint),
            'scope':'Compare fixed selected codes to deterministic encoding of the same known source and chosen offset.',
            'limitations':'This is a target-distribution diagnostic, not generator training, speed, or quality. Offset selection and search require original text.'}
    out.parent.mkdir(parents=True,exist_ok=True)
    with out.open('x',encoding='utf-8') as f: json.dump(report,f,indent=2); f.write('\n')
    print(json.dumps({k:v for k,v in report.items() if k!='per_level'},indent=2),flush=True)


if __name__=='__main__': main()
