"""Compare original and changed decoder on the same saved searched streams."""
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
    for n in ('config','checkpoint','candidate','input','search','output'): p.add_argument('--'+n,required=True)
    p.add_argument('--device',default='cuda'); a=p.parse_args(); out=Path(a.output)
    if out.exists(): raise SystemExit('Output exists')
    source,search=load_rows(a.input),load_rows(a.search)
    meta=json.loads(Path(a.search).with_suffix('.report.json').read_text())
    if source.keys()!=search.keys() or meta['input_sha256']!=sha256_file(a.input) or meta['codec_sha256']!=sha256_file(a.checkpoint):
        raise SystemExit('Search provenance mismatch')
    candidate_meta=json.loads(Path(a.candidate).with_suffix('.report.json').read_text())
    if candidate_meta['base_sha256']!=sha256_file(a.checkpoint) or candidate_meta['output_sha256']!=sha256_file(a.candidate):
        raise SystemExit('Candidate provenance mismatch')
    device=torch.device(a.device); cfg,base=load_codec(a.config,a.checkpoint,device); _,candidate=load_codec(a.config,a.candidate,device)
    tok=load_base_tokenizer(cfg.tokenizer); eos,pad=int(tok.eos_token_id),int(tok.pad_token_id); context=int(cfg.model.context_length)
    stats={'examples':len(source),'base_exact':0,'candidate_exact':0,'base_errors':0,'candidate_errors':0,'gained_exact':0,'lost_exact':0}
    with torch.inference_mode():
        for key,row in source.items():
            s=search[key]; ids=encode_text(tok,row['target'],True); offset=int(s.get('offset',0))
            if offset<0 or offset+len(ids)>context: raise SystemExit(f'Invalid length: {key}')
            idx=torch.tensor([s['codes']],device=device,dtype=torch.long); truth=torch.tensor(ids,device=device)
            bp=base.decode(idx).argmax(-1)[0,offset:]; cp=candidate.decode(idx).argmax(-1)[0,offset:]
            bt=visible_text(tok,bp.tolist(),eos,pad); ct=visible_text(tok,cp.tolist(),eos,pad)
            if bt!=s['selected']: raise SystemExit(f'Original stream mismatch: {key}')
            be,ce=bt==row['target'],ct==row['target']
            stats['base_exact']+=be; stats['candidate_exact']+=ce
            stats['gained_exact']+=not be and ce; stats['lost_exact']+=be and not ce
            stats['base_errors']+=int((bp[:len(ids)]!=truth).sum()); stats['candidate_errors']+=int((cp[:len(ids)]!=truth).sum())
    result={**stats,'input_sha256':sha256_file(a.input),'search_sha256':sha256_file(a.search),'candidate_sha256':sha256_file(a.candidate),
            'scope':'Same known-input searched indices decoded by the original and trained decoder; targets score offline.',
            'limitations':'Search was optimized for original decoder; reused 60-method data, not generation or independent confirmation.'}
    out.parent.mkdir(parents=True,exist_ok=True)
    with out.open('x',encoding='utf-8') as f: json.dump(result,f,indent=2); f.write('\n')
    print(json.dumps(result,indent=2),flush=True)


if __name__=='__main__': main()
