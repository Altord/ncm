"""Optimize a small set of index switches while preserving a saved VQ stream."""
import argparse
import json
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from evaluation.codec_index_search import propose_all_levels, score
from evaluation.codec_latent_refiner_screen import load_codec
from evaluation.ensemble_codec_methods import load_rows
from evaluation.godot_csharp_codec_eval import visible_text
from training.data import encode_text, fixed_sequence, load_base_tokenizer, sha256_file


def distinct_changes(base, proposals, limit):
    """Keep one proposed replacement per index position in gradient rank order."""
    if limit<1: raise ValueError('Invalid limit')
    seen=set(); chosen=[]
    for candidate in proposals:
        positions=(candidate!=base).nonzero(as_tuple=False)
        if positions.shape[0]!=1 or int(positions[0,0])!=0: raise ValueError('Not a single-index proposal')
        pos=int(positions[0,1])
        if pos in seen: continue
        seen.add(pos); chosen.append((pos,int(candidate[0,pos])))
        if len(chosen)>=limit: break
    return chosen


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('config','checkpoint','input','baseline','initial-search','output'): p.add_argument('--'+name,required=True)
    p.add_argument('--steps',type=int,default=64); p.add_argument('--lr',type=float,default=.25)
    p.add_argument('--candidates',type=int,default=16); p.add_argument('--proposal-budget',type=int,default=128)
    p.add_argument('--limit',type=int,default=0)
    a=p.parse_args(); out=Path(a.output); report=out.with_suffix('.report.json')
    if out.exists() or report.exists(): raise SystemExit('Output exists')
    if min(a.steps,a.candidates,a.proposal_budget)<1 or a.lr<=0 or a.limit<0: p.error('Invalid settings')
    source,baseline,initial=(load_rows(v) for v in (a.input,a.baseline,a.initial_search))
    meta=json.loads(Path(a.initial_search).with_suffix('.report.json').read_text())
    bmeta=json.loads(Path(a.baseline).with_suffix('.report.json').read_text())
    if (source.keys()!=baseline.keys() or source.keys()!=initial.keys() or meta['input_sha256']!=sha256_file(a.input)
        or meta['codec_sha256']!=sha256_file(a.checkpoint) or bmeta['input_sha256']!=sha256_file(a.input)
        or Path(bmeta['checkpoint']).resolve()!=Path(a.checkpoint).resolve()): raise SystemExit('Input or checkpoint mismatch')
    if not torch.cuda.is_available(): raise SystemExit('GPU unavailable')
    device=torch.device('cuda'); cfg,model=load_codec(a.config,a.checkpoint,device)
    tok=load_base_tokenizer(cfg.tokenizer); eos,pad=int(tok.eos_token_id),int(tok.pad_token_id)
    length=int(cfg.model.context_length); output=[]; start=time.perf_counter(); attempted=0
    for key,row in source.items():
        saved=initial[key]; ids=encode_text(tok,row['target'],True); offset=int(saved.get('offset',0))
        if baseline[key]['target']!=row['target'] or offset<0 or offset+len(ids)>length: raise SystemExit('Invalid target or offset')
        packed,valid=fixed_sequence(ids,length,pad,eos)
        x=torch.tensor([packed],device=device,dtype=torch.long); mask=torch.tensor([valid],device=device,dtype=torch.bool)
        if offset:
            n=int(mask.sum()); shifted=torch.full_like(x,pad); shifted[:,offset:offset+n]=x[:,:n]
            shifted_mask=torch.zeros_like(mask); shifted_mask[:,offset:offset+n]=True; x,mask=shifted,shifted_mask
        codes=torch.tensor([saved['codes']],device=device,dtype=torch.long)
        with torch.no_grad():
            original=model.decode(codes); errors,ce=score(original,x,mask)
            text=visible_text(tok,original[0].argmax(-1)[offset:].tolist(),eos,pad)
            if text!=saved['selected'] or int(errors[0])!=saved['selected_token_errors']: raise SystemExit(f'Initial stream mismatch: {key}')
            initial_error=int(errors[0]); best=(initial_error,float(ce[0])); best_codes=codes.clone(); best_text=text
        changes=[]; explored=0
        if initial_error:
            singles=propose_all_levels(model,codes,x,mask,a.proposal_budget)
            changes=distinct_changes(codes,singles,a.candidates)
            if changes:
                with torch.no_grad():
                    base=model.vq.idx_to_z_q(codes).detach(); deltas=[]
                    for pos,token in changes:
                        candidate=codes.clone(); candidate[0,pos]=token
                        deltas.append(model.vq.idx_to_z_q(candidate).detach()-base)
                    deltas=torch.stack(deltas,dim=0)
                gates=torch.full((len(changes),),-2.,device=device,requires_grad=True)
                opt=torch.optim.Adam([gates],lr=a.lr); last_pattern=None
                for _ in range(a.steps):
                    opt.zero_grad(set_to_none=True); soft=gates.sigmoid(); hard=(soft>=.5).float()
                    switches=soft+(hard-soft).detach()
                    latent=base+(deltas*switches.view(-1,1,1,1)).sum(0)
                    logits=model.decoder(latent)
                    per=F.cross_entropy(logits.float().transpose(1,2),x,reduction='none')
                    loss=(per*mask).sum()/mask.sum().clamp_min(1)
                    if not torch.isfinite(loss): raise RuntimeError('Nonfinite gate loss')
                    pattern=tuple(int(v) for v in hard.detach().cpu().tolist())
                    if pattern!=last_pattern:
                        with torch.no_grad():
                            candidate=codes.clone()
                            for enabled,(pos,token) in zip(pattern,changes):
                                if enabled: candidate[0,pos]=token
                            reconstructed=model.vq.idx_to_z_q(candidate)
                            if not torch.allclose(latent.detach(),reconstructed,atol=2e-4,rtol=1e-5):
                                raise SystemExit('Latent switch does not match actual discrete projection')
                            actual=model.decode(candidate); err,ce=score(actual,x,mask); rank=(int(err[0]),float(ce[0]))
                            if rank<best:
                                best=rank; best_codes=candidate.clone()
                                best_text=visible_text(tok,actual[0].argmax(-1)[offset:].tolist(),eos,pad)
                            explored+=1; attempted+=1; last_pattern=pattern
                    if best[0]==0: break
                    loss.backward(); opt.step()
        with torch.no_grad():
            confirmed=visible_text(tok,model.decode(best_codes)[0].argmax(-1)[offset:].tolist(),eos,pad)
            if confirmed!=best_text: raise SystemExit('Discrete verification mismatch')
        output.append({'id':key,'selected':best_text,'selected_exact':best_text==row['target'],
                       'initial_exact':saved['selected']==row['target'],'initial_token_errors':initial_error,
                       'selected_token_errors':best[0],'candidate_positions':len(changes),'distinct_patterns':explored,
                       'offset':offset,'codes':best_codes[0].tolist()})
        if len(output)%16==0 or len(output)==len(source): print(f'Processed {len(output)}/{len(source)}; patterns={attempted}',flush=True)
        if a.limit and len(output)>=a.limit: break
    summary={'examples':len(output),'initial_exact':sum(r['initial_exact'] for r in output),
             'selected_exact':sum(r['selected_exact'] for r in output),'initial_token_errors':sum(r['initial_token_errors'] for r in output),
             'selected_token_errors':sum(r['selected_token_errors'] for r in output),'distinct_patterns':attempted,
             'steps':a.steps,'lr':a.lr,'candidates':a.candidates,'proposal_budget':a.proposal_budget,'seconds':time.perf_counter()-start,
             'input_sha256':sha256_file(a.input),'codec_sha256':sha256_file(a.checkpoint),'initial_search_sha256':sha256_file(a.initial_search),
             'scope':'Known-input search optimizes straight-through switches on selected VQ indices; each selected candidate is decoded from real indices.',
             'limitations':'Reused development methods; known target drives proposals and selection. Candidate positions are gradient-selected and may exclude useful changes. Full VQ stream remains; no generation, packing, compilation or behavioral test.'}
    out.parent.mkdir(parents=True,exist_ok=True)
    with out.open('x',encoding='utf-8') as f:
        for row in output: f.write(json.dumps(row,ensure_ascii=False)+'\n')
    with report.open('x',encoding='utf-8') as f: json.dump(summary,f,indent=2); f.write('\n')
    print(json.dumps(summary,indent=2),flush=True)


if __name__=='__main__': main()
