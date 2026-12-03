"""Bounded beam search over discrete VQ index substitutions on known source."""
import argparse
import json
import time
from pathlib import Path

import torch
from evaluation.codec_index_search import propose_all_levels, score
from evaluation.codec_latent_refiner_screen import load_codec
from evaluation.ensemble_codec_methods import load_rows
from evaluation.godot_csharp_codec_eval import visible_text
from training.data import encode_text, fixed_sequence, load_base_tokenizer, sha256_file


def best_beam(candidates, width):
    """Keep the best unique index streams, ordered by errors then CE."""
    if width<1: raise ValueError('Invalid beam width')
    ordered=sorted(candidates,key=lambda item:(item['errors'],item['ce']))
    unique=[]; seen=set()
    for item in ordered:
        if item['key'] in seen: continue
        unique.append(item); seen.add(item['key'])
        if len(unique)>=width: break
    return unique


def code_key(codes):
    return codes.detach().cpu().numpy().tobytes()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('config','checkpoint','input','baseline','initial-search','output'): p.add_argument('--'+name,required=True)
    p.add_argument('--beam-width',type=int,default=2); p.add_argument('--budget',type=int,default=8)
    p.add_argument('--depth',type=int,default=3); p.add_argument('--limit',type=int,default=0)
    a=p.parse_args(); out=Path(a.output); report=out.with_suffix('.report.json')
    if out.exists() or report.exists(): raise SystemExit('Output exists')
    if min(a.beam_width,a.budget,a.depth)<1 or a.limit<0: p.error('Invalid budget')
    source,baseline,initial=(load_rows(v) for v in (a.input,a.baseline,a.initial_search))
    meta=json.loads(Path(a.initial_search).with_suffix('.report.json').read_text())
    bmeta=json.loads(Path(a.baseline).with_suffix('.report.json').read_text())
    if (source.keys()!=baseline.keys() or source.keys()!=initial.keys() or meta['input_sha256']!=sha256_file(a.input)
        or meta['codec_sha256']!=sha256_file(a.checkpoint) or bmeta['input_sha256']!=sha256_file(a.input)
        or Path(bmeta['checkpoint']).resolve()!=Path(a.checkpoint).resolve()): raise SystemExit('Input or checkpoint mismatch')
    if not torch.cuda.is_available(): raise SystemExit('GPU unavailable')
    device=torch.device('cuda'); cfg,model=load_codec(a.config,a.checkpoint,device)
    tok=load_base_tokenizer(cfg.tokenizer); eos,pad=int(tok.eos_token_id),int(tok.pad_token_id)
    length=int(cfg.model.context_length); output=[]; started=time.perf_counter(); attempts=0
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
            logits=model.decode(codes); errors,ce=score(logits,x,mask)
            text=visible_text(tok,logits[0].argmax(-1)[offset:].tolist(),eos,pad)
            if text!=saved['selected'] or int(errors[0])!=saved['selected_token_errors']: raise SystemExit(f'Initial stream mismatch: {key}')
        initial_error=int(errors[0]); beam=[{'codes':codes,'key':code_key(codes),'errors':initial_error,'ce':float(ce[0])}]
        visited={beam[0]['key']}; record_attempts=0
        if initial_error:
            for _ in range(a.depth):
                candidates=list(beam)
                for parent in beam:
                    for proposal in propose_all_levels(model,parent['codes'],x,mask,a.budget):
                        fingerprint=code_key(proposal)
                        if fingerprint in visited: continue
                        visited.add(fingerprint); candidates.append({'codes':proposal,'key':fingerprint})
                unseen=[c for c in candidates if 'errors' not in c]
                with torch.no_grad():
                    for start in range(0,len(unseen),16):
                        batch=unseen[start:start+16]; logits=model.decode(torch.cat([c['codes'] for c in batch]))
                        errs,ces=score(logits,x,mask)
                        for i,item in enumerate(batch): item['errors']=int(errs[i]); item['ce']=float(ces[i])
                attempts+=len(unseen); record_attempts+=len(unseen)
                beam=best_beam(candidates,a.beam_width)
                if beam[0]['errors']==0 or not unseen: break
        best=beam[0]
        with torch.no_grad():
            text=visible_text(tok,model.decode(best['codes'])[0].argmax(-1)[offset:].tolist(),eos,pad)
        output.append({'id':key,'selected':text,'selected_exact':text==row['target'],
                       'initial_exact':saved['selected']==row['target'],'initial_token_errors':initial_error,
                       'selected_token_errors':best['errors'],'attempts':record_attempts,'offset':offset,'codes':best['codes'][0].tolist()})
        if len(output)%16==0 or len(output)==len(source): print(f'Processed {len(output)}/{len(source)}; candidates={attempts}',flush=True)
        if a.limit and len(output)>=a.limit: break
    summary={'examples':len(output),'initial_exact':sum(r['initial_exact'] for r in output),
             'selected_exact':sum(r['selected_exact'] for r in output),'initial_token_errors':sum(r['initial_token_errors'] for r in output),
             'selected_token_errors':sum(r['selected_token_errors'] for r in output),'attempts':attempts,
             'beam_width':a.beam_width,'budget':a.budget,'depth':a.depth,'seconds':time.perf_counter()-started,
             'input_sha256':sha256_file(a.input),'codec_sha256':sha256_file(a.checkpoint),'initial_search_sha256':sha256_file(a.initial_search),
             'scope':'Known-input beam search retains multiple candidate VQ streams and uses original target to score them.',
             'limitations':'Reused development set, bounded gradient-proposed changes, no guarantee of optimality. Full VQ stream remains. No generation, packed size, compilation or behavioral test.'}
    out.parent.mkdir(parents=True,exist_ok=True)
    with out.open('x',encoding='utf-8') as f:
        for row in output: f.write(json.dumps(row,ensure_ascii=False)+'\n')
    with report.open('x',encoding='utf-8') as f: json.dump(summary,f,indent=2); f.write('\n')
    print(json.dumps(summary,indent=2),flush=True)


if __name__=='__main__': main()
