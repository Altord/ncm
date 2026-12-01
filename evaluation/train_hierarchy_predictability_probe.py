"""Matched tiny teacher-forced probes for token hierarchy versus left-to-right order.

The target length and synthetic method-signature prompt are supplied. This is
not free-running generation, an NCM VQ model, or a code-quality benchmark.
"""
import argparse
import json
import math
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from omegaconf import OmegaConf

from evaluation.measure_lossless_token_hierarchy import hierarchy_order
from training.data import encode_text,load_base_tokenizer,sha256_file
from training.engine import seed_all


def ranks(length,mode):
    if mode=='causal': return list(range(length))
    if mode!='hierarchy': raise ValueError('Unknown ordering')
    order=hierarchy_order(length); result=[0]*length
    # Equal dyadic scales form one parallel group.
    for position in order:
        x=position+1; result[position]=length.bit_length()-1-((x & -x).bit_length()-1)
    return result


def attention_mask(target_length,prompt_length,mode):
    """True blocks attention. Queries cannot read target tokens at same/later rank."""
    n=target_length; p=prompt_length; c=1+p; q=c+n; total=q+n
    mask=torch.ones(total,total,dtype=torch.bool)
    # BOS and prompt tokens can see BOS and all prompt tokens, never target.
    mask[:c,:c]=False
    rank=torch.tensor(ranks(n,mode))
    # Token-context slots may use their own and earlier completed ranks.
    mask[c:q,:c]=False
    mask[c:q,c:q]=rank[None,:]>rank[:,None]
    # Query slots have no target-token embedding; they see prior ranks and self.
    mask[q:,:c]=False
    mask[q:,c:q]=rank[None,:]>=rank[:,None]
    mask[q:,q:]=~torch.eye(n,dtype=torch.bool)
    return mask


class Probe(nn.Module):
    def __init__(self,vocab,width=128,layers=2,heads=4,target_length=256,prompt_length=64,mode='hierarchy'):
        super().__init__()
        self.target_length=target_length; self.prompt_length=prompt_length
        self.tokens=nn.Embedding(vocab,width); self.target_pos=nn.Embedding(target_length,width)
        nn.init.normal_(self.tokens.weight,std=0.02)
        self.prompt_pos=nn.Embedding(prompt_length,width); self.query=nn.Parameter(torch.zeros(width)); self.bos=nn.Parameter(torch.zeros(width))
        block=nn.TransformerEncoderLayer(width,heads,4*width,dropout=0.0,batch_first=True,norm_first=True,activation='gelu')
        self.transformer=nn.TransformerEncoder(block,layers,enable_nested_tensor=False)
        self.norm=nn.LayerNorm(width)
        self.register_buffer('attention',attention_mask(target_length,prompt_length,mode),persistent=False)

    def forward(self,prompt,prompt_valid,target,target_valid,query_positions=None):
        batch=target.shape[0]; p=self.prompt_length; n=self.target_length
        tp=self.target_pos(torch.arange(n,device=target.device))
        pp=self.prompt_pos(torch.arange(p,device=target.device))
        x=torch.cat([self.bos.view(1,1,-1).expand(batch,1,-1),self.tokens(prompt)+pp,
                     self.tokens(target)+tp,self.query.view(1,1,-1).expand(batch,n,-1)+tp],dim=1)
        padding=torch.cat([torch.zeros(batch,1,device=target.device,dtype=torch.bool),~prompt_valid,~target_valid,
                           torch.zeros(batch,n,device=target.device,dtype=torch.bool)],dim=1)
        hidden=self.transformer(x,mask=self.attention,src_key_padding_mask=padding)
        result=hidden[:,1+p+n:]
        if query_positions is not None:
            result=result.index_select(1,query_positions)
        return F.linear(self.norm(result),self.tokens.weight)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for n in ('config','train','validation','output','mode'): p.add_argument('--'+n,required=True)
    p.add_argument('--steps',type=int,default=500); p.add_argument('--batch-size',type=int,default=4)
    p.add_argument('--eval-every',type=int,default=250); p.add_argument('--seed',type=int,default=42); p.add_argument('--device',default='cuda')
    a=p.parse_args(); out=Path(a.output); modelpath=out.with_suffix('.pt')
    if out.exists() or modelpath.exists(): raise SystemExit('Output exists')
    if a.mode not in ('causal','hierarchy') or min(a.steps,a.batch_size,a.eval_every)<1: p.error('Invalid arguments')
    device=torch.device(a.device)
    if device.type=='cuda' and not torch.cuda.is_available(): raise SystemExit('GPU unavailable')
    cfg=OmegaConf.load(a.config); OmegaConf.resolve(cfg); tok=load_base_tokenizer(cfg.tokenizer)
    vocab=int(cfg.vqvae.in_vocab_size); eos,pad=int(tok.eos_token_id),int(tok.pad_token_id); target_length=256; prompt_length=64
    def load(path):
        result=[]; skipped=0; seen=set()
        for line in Path(path).read_text(encoding='utf-8').splitlines():
            if not line.strip(): continue
            row=json.loads(line); key=row['id']
            if key in seen: raise SystemExit(f'Duplicate id: {key}')
            seen.add(key); prompt=encode_text(tok,row['prompt'],False); target=encode_text(tok,row['target'],True)
            if not target or len(target)>target_length or len(prompt)>prompt_length or any(x<0 or x>=vocab for x in prompt+target):
                skipped+=1; continue
            result.append((prompt+[pad]*(prompt_length-len(prompt)),[1]*len(prompt)+[0]*(prompt_length-len(prompt)),
                           target+[pad]*(target_length-len(target)),[1]*len(target)+[0]*(target_length-len(target))))
        if not result: raise SystemExit('No usable rows')
        return result,skipped
    training,train_skipped=load(a.train); validation,val_skipped=load(a.validation)
    seed_all(a.seed); model=Probe(vocab,mode=a.mode).to(device); opt=torch.optim.AdamW(model.parameters(),lr=3e-4)
    rng=torch.Generator().manual_seed(a.seed)
    def batch(rows):
        x=[torch.tensor([r[i] for r in rows],device=device) for i in range(4)]
        return x[0].long(),x[1].bool(),x[2].long(),x[3].bool()
    def metrics(rows):
        model.eval(); total=correct=count=exact=0
        with torch.no_grad():
            for i in range(0,len(rows),a.batch_size):
                q,qmask,t,tmask=batch(rows[i:i+a.batch_size]); logits=model(q,qmask,t,tmask).float()
                ce=F.cross_entropy(logits.transpose(1,2),t,reduction='none'); pred=logits.argmax(-1)
                total+=float((ce*tmask).sum()); correct+=int(((pred==t)&tmask).sum()); count+=int(tmask.sum())
                exact+=int(((pred==t)|~tmask).all(dim=1).sum())
        return {'examples':len(rows),'tokens':count,'cross_entropy_nats':total/count,'bits_per_token':total/count/math.log(2),
                'token_accuracy':correct/count,'teacher_forced_exact':exact}
    started=time.perf_counter(); train_trace=[]
    for step in range(1,a.steps+1):
        model.train(); chosen=torch.randint(len(training),(a.batch_size,),generator=rng).tolist()
        q,qmask,t,tmask=batch([training[i] for i in chosen]); opt.zero_grad(set_to_none=True)
        logits=model(q,qmask,t,tmask).float(); ce=F.cross_entropy(logits.transpose(1,2),t,reduction='none')
        loss=(ce*tmask).sum()/tmask.sum().clamp_min(1)
        if not torch.isfinite(loss): raise RuntimeError('Nonfinite loss')
        loss.backward(); nn.utils.clip_grad_norm_(model.parameters(),1.0); opt.step()
        if step%a.eval_every==0 or step==a.steps:
            v=metrics(validation[:64]); train_trace.append({'step':step,'loss':float(loss.detach()),'validation_first64':v})
            print(json.dumps(train_trace[-1]),flush=True)
    evaluation=metrics(validation)
    out.parent.mkdir(parents=True,exist_ok=True)
    torch.save({'model':model.state_dict(),'mode':a.mode,'steps':a.steps,'seed':a.seed,
                'train_sha256':sha256_file(a.train),'validation_sha256':sha256_file(a.validation)},modelpath)
    report={'mode':a.mode,'steps':a.steps,'seed':a.seed,'training_examples':len(training),'training_skipped':train_skipped,
            'validation_skipped':val_skipped,'validation':evaluation,'training_trace':train_trace,'seconds':time.perf_counter()-started,
            'train_sha256':sha256_file(a.train),'validation_sha256':sha256_file(a.validation),'checkpoint_sha256':sha256_file(modelpath),
            'scope':'Tiny matched conditional predictor; synthetic signature prompt and true target length supplied, previous ranks are ground truth.',
            'limitations':'Teacher forcing leaks earlier correct target tokens by design; this is not free-running generation, NCM VQ, code behavior or a fresh heldout test. Model initialization and training budget are small; hierarchical positions share parallel ranks and have less context than causal positions.'}
    out.parent.mkdir(parents=True,exist_ok=True)
    with out.open('x',encoding='utf-8') as f: json.dump(report,f,indent=2); f.write('\n')
    print(json.dumps(report,indent=2),flush=True)


if __name__=='__main__': main()
