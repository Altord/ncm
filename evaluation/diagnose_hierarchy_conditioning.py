"""Measure sensitivity of saved teacher-forced probes to prompt and target context."""
import argparse
import json
from pathlib import Path

import torch
import torch.nn.functional as F
from omegaconf import OmegaConf
from evaluation.train_hierarchy_predictability_probe import Probe
from training.data import encode_text,load_base_tokenizer,sha256_file


def reverse_valid(tokens,valid):
    """Reverse each valid prefix while keeping the padding untouched."""
    result=tokens.clone()
    for i in range(tokens.shape[0]):
        n=int(valid[i].sum())
        if not torch.all(valid[i,:n]) or torch.any(valid[i,n:]): raise ValueError('Expected prefix mask')
        result[i,:n]=tokens[i,:n].flip(0)
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for n in ('config','input','models','output'): p.add_argument('--'+n,required=True)
    p.add_argument('--batch-size',type=int,default=4); p.add_argument('--limit',type=int,default=0); p.add_argument('--device',default='cuda')
    a=p.parse_args(); out=Path(a.output)
    if out.exists(): raise SystemExit('Output exists')
    if a.batch_size<1 or a.limit<0: p.error('Invalid batch size or limit')
    device=torch.device(a.device)
    if device.type=='cuda' and not torch.cuda.is_available(): raise SystemExit('GPU unavailable')
    cfg=OmegaConf.load(a.config); OmegaConf.resolve(cfg); tok=load_base_tokenizer(cfg.tokenizer)
    vocab=int(cfg.vqvae.in_vocab_size); pad=int(tok.pad_token_id); n=256; plen=64
    rows=[]; seen=set(); skipped=0
    for line in Path(a.input).read_text(encoding='utf-8').splitlines():
        if not line.strip(): continue
        row=json.loads(line)
        if row['id'] in seen: raise SystemExit('Duplicate ID')
        seen.add(row['id']); prompt=encode_text(tok,row['prompt'],False); target=encode_text(tok,row['target'],True)
        if not target or len(target)>n or len(prompt)>plen or any(x<0 or x>=vocab for x in prompt+target): skipped+=1; continue
        rows.append((prompt,target))
        if a.limit and len(rows)>=a.limit: break
    if not rows: raise SystemExit('No usable examples')
    def batch(items):
        prompt=torch.tensor([p+[pad]*(plen-len(p)) for p,_ in items],device=device)
        pmask=torch.tensor([[1]*len(p)+[0]*(plen-len(p)) for p,_ in items],device=device,dtype=torch.bool)
        truth=torch.tensor([t+[pad]*(n-len(t)) for _,t in items],device=device)
        tmask=torch.tensor([[1]*len(t)+[0]*(n-len(t)) for _,t in items],device=device,dtype=torch.bool)
        return prompt.long(),pmask,truth.long(),tmask
    results={}; data_hash=sha256_file(a.input)
    for seed in (42,1337,2026):
        for mode in ('causal','hierarchy'):
            name=f'seed{seed}-{mode}'; path=Path(a.models)/f'{name}.pt'; rp=Path(a.models)/f'{name}.json'
            trained=json.loads(rp.read_text())
            if trained['checkpoint_sha256']!=sha256_file(path) or trained['validation_sha256']!=data_hash: raise SystemExit(f'Provenance differs: {name}')
            ckpt=torch.load(path,map_location='cpu',weights_only=True)
            if ckpt['mode']!=mode or ckpt['seed']!=seed: raise SystemExit('Checkpoint metadata differs')
            model=Probe(vocab,mode=mode).to(device); model.load_state_dict(ckpt['model'],strict=True); model.eval()
            sums={k:0.0 for k in ('intact','reversed_context','empty_prompt')}; flips={k:0 for k in ('reversed_context','empty_prompt')}
            count=changed=0
            with torch.no_grad():
                for start in range(0,len(rows),a.batch_size):
                    prompt,pmask,truth,tmask=batch(rows[start:start+a.batch_size]); rev=reverse_valid(truth,tmask)
                    changed+=int(((rev!=truth)&tmask).sum()); count+=int(tmask.sum())
                    full=model(prompt,pmask,truth,tmask).float()
                    base=full.argmax(-1); sums['intact']+=float((F.cross_entropy(full.transpose(1,2),truth,reduction='none')*tmask).sum())
                    del full
                    for label,prompt_in,pmask_in,context in (
                        ('reversed_context',prompt,pmask,rev),
                        ('empty_prompt',torch.full_like(prompt,pad),torch.zeros_like(pmask),truth)):
                        logits=model(prompt_in,pmask_in,context,tmask).float(); pred=logits.argmax(-1)
                        sums[label]+=float((F.cross_entropy(logits.transpose(1,2),truth,reduction='none')*tmask).sum())
                        flips[label]+=int(((pred!=base)&tmask).sum())
                        del logits
            results[name]={'examples':len(rows),'tokens':count,'changed_context_positions':changed,
                           'mean_cross_entropy_nats':{k:v/count for k,v in sums.items()},
                           'argmax_change_fraction':{k:v/count for k,v in flips.items()}}
            print(f'Finished {name}',flush=True); del model
    report={'results':results,'input_sha256':data_hash,'skipped':skipped,'limit':a.limit,
            'scope':'Teacher-forced model-input ablation: compare intact prompt/context to empty prompt or reversed known target context, keeping original targets only for scoring.',
            'limitations':'Reversed contexts and missing prompts may be out of distribution. A prediction change does not prove correct reasoning or free-running quality. Previously used validation data; no VQ, generation, compilation or behavior test.'}
    out.parent.mkdir(parents=True,exist_ok=True)
    with out.open('x',encoding='utf-8') as f: json.dump(report,f,indent=2); f.write('\n')
    print(f'Conditioning diagnosis complete: {out}',flush=True)


if __name__=='__main__': main()
