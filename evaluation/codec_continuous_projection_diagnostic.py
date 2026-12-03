"""Diagnose whether optimized continuous latents survive discrete VQ projection."""
import argparse
import json
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from evaluation.codec_index_search import score
from evaluation.codec_latent_refiner_screen import load_codec
from evaluation.ensemble_codec_methods import load_rows
from evaluation.godot_csharp_codec_eval import visible_text
from training.data import encode_text, fixed_sequence, load_base_tokenizer, sha256_file


@torch.inference_mode()
def metrics(logits, x, mask):
    errors,ce=score(logits,x,mask)
    return int(errors[0]),float(ce[0])


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('config','checkpoint','input','search','output'): p.add_argument('--'+name,required=True)
    p.add_argument('--steps',type=int,default=64); p.add_argument('--lr',type=float,default=.05)
    p.add_argument('--project-every',type=int,default=16); p.add_argument('--limit',type=int,default=0)
    a=p.parse_args(); out=Path(a.output); report=out.with_suffix('.report.json')
    if out.exists() or report.exists(): raise SystemExit('Output exists')
    if min(a.steps,a.project_every)<1 or a.lr<=0 or a.limit<0: p.error('Invalid settings')
    source,search=load_rows(a.input),load_rows(a.search)
    meta=json.loads(Path(a.search).with_suffix('.report.json').read_text())
    if source.keys()!=search.keys() or meta['input_sha256']!=sha256_file(a.input) or meta['codec_sha256']!=sha256_file(a.checkpoint):
        raise SystemExit('Search provenance mismatch')
    if not torch.cuda.is_available(): raise SystemExit('GPU unavailable')
    device=torch.device('cuda'); cfg,model=load_codec(a.config,a.checkpoint,device)
    tok=load_base_tokenizer(cfg.tokenizer); eos,pad=int(tok.eos_token_id),int(tok.pad_token_id)
    length=int(cfg.model.context_length); output=[]; started=time.perf_counter()
    for key,row in source.items():
        saved=search[key]
        if saved['selected_token_errors']==0: continue
        ids=encode_text(tok,row['target'],True); offset=int(saved.get('offset',0))
        if offset<0 or offset+len(ids)>length: raise SystemExit('Invalid offset or truncated target')
        packed,valid=fixed_sequence(ids,length,pad,eos)
        x=torch.tensor([packed],device=device,dtype=torch.long); mask=torch.tensor([valid],device=device,dtype=torch.bool)
        if offset:
            n=int(mask.sum()); shifted=torch.full_like(x,pad); shifted[:,offset:offset+n]=x[:,:n]
            shifted_mask=torch.zeros_like(mask); shifted_mask[:,offset:offset+n]=True; x,mask=shifted,shifted_mask
        indices=torch.tensor([saved['codes']],device=device,dtype=torch.long)
        with torch.no_grad():
            initial=model.decode(indices); initial_score=metrics(initial,x,mask)
            if initial_score[0]!=saved['selected_token_errors'] or visible_text(tok,initial[0].argmax(-1)[offset:].tolist(),eos,pad)!=saved['selected']:
                raise SystemExit(f'Saved prediction mismatch: {key}')
            z=model.vq.idx_to_z_q(indices).detach().clone().requires_grad_(True)
        optimizer=torch.optim.Adam([z],lr=a.lr)
        best_cont=initial_score; best_discrete=initial_score; continuous_exact=False; projected_exact=False
        for step in range(1,a.steps+1):
            optimizer.zero_grad(set_to_none=True); logits=model.decoder(z)
            per=F.cross_entropy(logits.float().transpose(1,2),x,reduction='none'); loss=(per*mask).sum()/mask.sum().clamp_min(1)
            if not torch.isfinite(loss): raise RuntimeError('Nonfinite loss')
            current=metrics(logits,x,mask)
            if current<best_cont:
                best_cont=current; continuous_exact=visible_text(tok,logits[0].argmax(-1)[offset:].tolist(),eos,pad)==row['target']
            loss.backward(); torch.nn.utils.clip_grad_norm_([z],1.0); optimizer.step()
            if step%a.project_every==0 or step==a.steps:
                with torch.no_grad():
                    candidate=model.vq.z_to_idx(z); projection=model.decode(candidate); current_discrete=metrics(projection,x,mask)
                    if current_discrete<best_discrete:
                        best_discrete=current_discrete; projected_exact=visible_text(tok,projection[0].argmax(-1)[offset:].tolist(),eos,pad)==row['target']
        output.append({'id':key,'initial_errors':initial_score[0],'continuous_errors':best_cont[0],
                       'projected_errors':best_discrete[0],'continuous_exact':continuous_exact,'projected_exact':projected_exact})
        print(f'Processed {len(output)} failures',flush=True)
        if a.limit and len(output)>=a.limit: break
    if not output: raise SystemExit('No failing examples')
    result={'examples':len(output),'initial_errors':sum(r['initial_errors'] for r in output),
            'continuous_errors':sum(r['continuous_errors'] for r in output),'projected_errors':sum(r['projected_errors'] for r in output),
            'continuous_exact':sum(r['continuous_exact'] for r in output),'projected_exact':sum(r['projected_exact'] for r in output),
            'continuous_improved':sum(r['continuous_errors']<r['initial_errors'] for r in output),
            'projected_improved':sum(r['projected_errors']<r['initial_errors'] for r in output),
            'steps':a.steps,'lr':a.lr,'project_every':a.project_every,'seconds':time.perf_counter()-started,
            'input_sha256':sha256_file(a.input),'codec_sha256':sha256_file(a.checkpoint),'search_sha256':sha256_file(a.search),
            'scope':'Known-target encoder-side diagnostic on previously failing searched streams; ground truth drives optimization and selects best predictions.',
            'limitations':'Continuous vectors are not discrete VQ streams and are not transmitted; projection candidates are sampled periodically. Reused data; no packing, compilation, generation or behavioral test. No inference-time oracle is claimed.'}
    out.parent.mkdir(parents=True,exist_ok=True)
    with out.open('x',encoding='utf-8') as f:
        for row in output: f.write(json.dumps(row)+'\n')
    with report.open('x',encoding='utf-8') as f: json.dump(result,f,indent=2); f.write('\n')
    print(json.dumps(result,indent=2),flush=True)


if __name__=='__main__': main()
