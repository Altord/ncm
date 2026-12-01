"""Score saved tiny predictors without feeding them original target tokens."""
import argparse
import json
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from omegaconf import OmegaConf
from evaluation.godot_csharp_codec_eval import visible_text
from evaluation.train_hierarchy_predictability_probe import Probe,ranks
from training.data import encode_text,load_base_tokenizer,sha256_file


def generation_schedule(length,mode):
    rank=ranks(length,mode)
    return [[i for i,r in enumerate(rank) if r==level] for level in sorted(set(rank))]


@torch.no_grad()
def generate(model,prompt,prompt_mask,target_mask,pad,mode):
    """Only previous generated tokens enter target slots; length is supplied."""
    target=torch.full(target_mask.shape,pad,dtype=torch.long,device=target_mask.device)
    calls=0
    for group in generation_schedule(target.shape[1],mode):
        positions=torch.tensor(group,device=target.device,dtype=torch.long)
        active=target_mask.index_select(1,positions)
        if not bool(active.any()): continue
        predicted=model(prompt,prompt_mask,target,target_mask,query_positions=positions).argmax(-1)
        previous=target.index_select(1,positions)
        target[:,positions]=torch.where(active,predicted,previous)
        calls+=1
    return target,calls


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('config','input','models','output'): p.add_argument('--'+name,required=True)
    p.add_argument('--limit',type=int,default=12); p.add_argument('--batch-size',type=int,default=4); p.add_argument('--device',default='cuda')
    a=p.parse_args(); out=Path(a.output)
    if out.exists(): raise SystemExit('Output exists')
    if min(a.limit,a.batch_size)<1: p.error('Invalid limits')
    device=torch.device(a.device)
    if device.type=='cuda' and not torch.cuda.is_available(): raise SystemExit('GPU unavailable')
    cfg=OmegaConf.load(a.config); OmegaConf.resolve(cfg); tok=load_base_tokenizer(cfg.tokenizer)
    vocab=int(cfg.vqvae.in_vocab_size); eos,pad=int(tok.eos_token_id),int(tok.pad_token_id); n=256; plen=64
    rows=[]; sources=set(); ids=set()
    for line in Path(a.input).read_text(encoding='utf-8').splitlines():
        if not line.strip(): continue
        row=json.loads(line)
        if row['id'] in ids: raise SystemExit('Duplicate ID')
        ids.add(row['id']); src=row['source']; prompt=encode_text(tok,row['prompt'],False); target=encode_text(tok,row['target'],True)
        if src in sources or not target or len(target)>n or len(prompt)>plen or any(x<0 or x>=vocab for x in prompt+target): continue
        sources.add(src); rows.append((row,prompt,target))
        if len(rows)==a.limit: break
    if not rows: raise SystemExit('No usable examples')
    def batch(items):
        prompt=torch.tensor([p+[pad]*(plen-len(p)) for _,p,_ in items],device=device)
        pmask=torch.tensor([[1]*len(p)+[0]*(plen-len(p)) for _,p,_ in items],device=device,dtype=torch.bool)
        truth=torch.tensor([t+[pad]*(n-len(t)) for _,_,t in items],device=device)
        tmask=torch.tensor([[1]*len(t)+[0]*(n-len(t)) for _,_,t in items],device=device,dtype=torch.bool)
        return prompt.long(),pmask,truth.long(),tmask
    results={}; predictions=[]
    for seed in (42,1337,2026):
        for mode in ('causal','hierarchy'):
            name=f'seed{seed}-{mode}'; path=Path(a.models)/f'{name}.pt'; reportpath=Path(a.models)/f'{name}.json'
            training=json.loads(reportpath.read_text())
            if training['checkpoint_sha256']!=sha256_file(path) or training['validation_sha256']!=sha256_file(a.input):
                raise SystemExit(f'Checkpoint or dataset mismatch: {name}')
            checkpoint=torch.load(path,map_location='cpu',weights_only=True)
            if checkpoint['mode']!=mode or checkpoint['seed']!=seed: raise SystemExit(f'Checkpoint metadata mismatch: {name}')
            model=Probe(vocab,mode=mode).to(device); model.load_state_dict(checkpoint['model'],strict=True); model.eval()
            total=correct=exact=teacher_correct=teacher_count=calls=0; elapsed=0.0
            for start in range(0,len(rows),a.batch_size):
                group=rows[start:start+a.batch_size]; prompt,pmask,truth,tmask=batch(group)
                with torch.no_grad():
                    teacher=model(prompt,pmask,truth,tmask).argmax(-1)
                    teacher_correct+=int(((teacher==truth)&tmask).sum()); teacher_count+=int(tmask.sum())
                    if device.type=='cuda': torch.cuda.synchronize(device)
                    clock=time.perf_counter(); generated,ncalls=generate(model,prompt,pmask,tmask,pad,mode)
                    if device.type=='cuda': torch.cuda.synchronize(device)
                    elapsed+=time.perf_counter()-clock; calls+=ncalls
                    correct+=int(((generated==truth)&tmask).sum()); total+=int(tmask.sum())
                    for i,(row,_,_) in enumerate(group):
                        text=visible_text(tok,generated[i].tolist(),eos,pad); match=text==row['target']; exact+=match
                        predictions.append({'id':row['id'],'model':name,'generated':text,'exact_text':match})
            results[name]={'examples':len(rows),'token_accuracy':correct/total,'teacher_forced_token_accuracy':teacher_correct/teacher_count,
                           'exact_text':exact,'generation_seconds':elapsed,'forward_calls':calls}
            print(f'Finished {name}',flush=True)
            del model
    predpath=out.with_suffix('.jsonl')
    if predpath.exists(): raise SystemExit('Prediction output exists')
    out.parent.mkdir(parents=True,exist_ok=True)
    with predpath.open('x',encoding='utf-8') as f:
        for row in predictions: f.write(json.dumps(row,ensure_ascii=False)+'\n')
    report={'results':results,'examples':len(rows),'source_files':len(sources),'input_sha256':sha256_file(a.input),
            'scope':'Greedy predictions conditioned on a synthetic target signature and true target length; target tokens never enter free-running model inputs.',
            'limitations':'Twelve source-grouped examples selected from reused validation data; no guarantee of independence or behavior. Tiny models trained 3000 steps; no VQ, NCM concept generation, compile, or semantic evaluation. Timing includes forward passes and model token choices, excludes prompt tokenization, checkpoint loading and text decoding.'}
    with out.open('x',encoding='utf-8') as f: json.dump(report,f,indent=2); f.write('\n')
    print(f'Free-running screen complete: {out}',flush=True)


if __name__=='__main__': main()
