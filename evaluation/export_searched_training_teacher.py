"""Verify gradient-searched training indices and export compact tensor labels."""
import argparse
import json
from pathlib import Path
import torch
from evaluation.codec_latent_refiner_screen import load_codec
from evaluation.ensemble_codec_methods import load_rows
from evaluation.godot_csharp_codec_eval import visible_text
from training.data import encode_text,load_base_tokenizer,sha256_file


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for n in ('config','checkpoint','input','search','output'): p.add_argument('--'+n,required=True)
    p.add_argument('--device',default='cuda'); args=p.parse_args(); out=Path(args.output)
    if any(x.exists() for x in (out,out.with_suffix('.report.json'),out.with_suffix('.codes.pt'))): raise SystemExit('Output exists')
    source,search=load_rows(args.input),load_rows(args.search)
    report=json.loads(Path(args.search).with_suffix('.report.json').read_text())
    if source.keys()!=search.keys() or report['input_sha256']!=sha256_file(args.input) or report['codec_sha256']!=sha256_file(args.checkpoint):
        raise SystemExit('Search provenance differs')
    device=torch.device(args.device)
    if device.type=='cuda' and not torch.cuda.is_available(): raise SystemExit('GPU unavailable')
    cfg,model=load_codec(args.config,args.checkpoint,device); tok=load_base_tokenizer(cfg.tokenizer)
    eos,pad=int(tok.eos_token_id),int(tok.pad_token_id); context=int(cfg.model.context_length)
    rows=[]; codes=[]
    with torch.inference_mode():
        for key,row in source.items():
            s=search[key]; offset=int(s.get('offset',0))
            if offset!=0: raise SystemExit('This teacher design requires offset-zero training codes')
            ids=encode_text(tok,row['target'],True)
            if len(ids)>context: raise SystemExit('Truncated input')
            indices=torch.tensor([s['codes']],device=device,dtype=torch.long)
            pred=model.decode(indices).argmax(-1)[0]
            if visible_text(tok,pred.tolist(),eos,pad)!=s['selected']: raise SystemExit('Selected indices do not decode')
            rows.append({'id':key,'selected':s['selected'],'selected_exact':s['selected_exact']})
            codes.append({'id':key,'indices':indices[0].cpu(),'valid_length':len(ids)})
        print(f'Verified {len(rows)} searched teacher streams',flush=True)
    out.parent.mkdir(parents=True,exist_ok=True)
    with out.open('x',encoding='utf-8') as f:
        for row in rows: f.write(json.dumps(row,ensure_ascii=False)+'\n')
    torch.save(codes,out.with_suffix('.codes.pt'))
    summary={'examples':len(rows),'input_sha256':sha256_file(args.input),'codec_sha256':sha256_file(args.checkpoint),
             'search_sha256':sha256_file(args.search),'selected_exact':sum(r['selected_exact'] for r in rows),
             'scope':'Known-training-input search codes independently re-decoded before encoder alignment.',
             'limitations':'Optimized code labels require original training targets. No generator performance claim.'}
    with out.with_suffix('.report.json').open('x',encoding='utf-8') as f: json.dump(summary,f,indent=2); f.write('\n')
    print(json.dumps(summary,indent=2),flush=True)


if __name__=='__main__': main()
