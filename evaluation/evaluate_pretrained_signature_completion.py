"""Evaluate a cached base code LM on known-signature method-body completion."""
import argparse
import json
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from omegaconf import OmegaConf
from transformers import AutoModelForCausalLM
from evaluation.godot_csharp_codec_eval import visible_text
from training.data import encode_text,load_base_tokenizer,sha256_file

TAG='Complete this C# method: '


def signature_and_suffix(prompt,target):
    if not prompt.startswith(TAG): return None
    signature=prompt[len(TAG):]
    if not signature or not target.startswith(signature): return None
    return signature,target[len(signature):]


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for n in ('config','input','probe-results','probe-predictions','output'): p.add_argument('--'+n,required=True)
    p.add_argument('--model',default='deepseek-ai/deepseek-coder-1.3b-base'); p.add_argument('--device',default='cuda'); p.add_argument('--limit',type=int,default=0)
    a=p.parse_args(); out=Path(a.output); predictions=out.with_suffix('.jsonl')
    if out.exists() or predictions.exists(): raise SystemExit('Output exists')
    if a.limit<0: p.error('Invalid limit')
    input_hash=sha256_file(a.input); prior=json.loads(Path(a.probe_results).read_text())
    if prior['input_sha256']!=input_hash: raise SystemExit('Probe input differs')
    rows=[json.loads(line) for line in Path(a.probe_predictions).read_text().splitlines() if line.strip()]
    selected=[r['id'] for r in rows if r['model']=='seed42-causal']
    if len(selected)!=prior['examples'] or len(set(selected))!=len(selected): raise SystemExit('Probe sample differs')
    if a.limit: selected=selected[:a.limit]
    source={}
    for line in Path(a.input).read_text(encoding='utf-8').splitlines():
        if line.strip():
            row=json.loads(line)
            if row['id'] in source: raise SystemExit('Duplicate source ID')
            source[row['id']]=row
    if not set(selected)<=source.keys(): raise SystemExit('Probe IDs missing')
    device=torch.device(a.device)
    if device.type=='cuda' and not torch.cuda.is_available(): raise SystemExit('GPU unavailable')
    cfg=OmegaConf.load(a.config); OmegaConf.resolve(cfg)
    if cfg.tokenizer.model_id!=a.model: raise SystemExit('Model and tokenizer identifiers differ')
    tok=load_base_tokenizer(cfg.tokenizer); eos,pad=int(tok.eos_token_id),int(tok.pad_token_id)
    examples=[]; skipped=[]
    for key in selected:
        row=source[key]; parts=signature_and_suffix(row['prompt'],row['target'])
        if parts is None: skipped.append({'id':key,'reason':'signature_not_exact_prefix'}); continue
        sig,suffix=parts; suffix_tokens=encode_text(tok,suffix,True)
        if not suffix_tokens or len(suffix_tokens)>256 or visible_text(tok,suffix_tokens,eos,pad)!=suffix:
            skipped.append({'id':key,'reason':'suffix_tokenization_not_exact_or_too_long'}); continue
        examples.append((key,row,sig,suffix_tokens))
    if not examples: raise SystemExit('No scorable examples')
    model=AutoModelForCausalLM.from_pretrained(a.model,torch_dtype=torch.bfloat16 if device.type=='cuda' else torch.float32,
                                                local_files_only=True).to(device).eval()
    if device.type=='cuda': torch.cuda.reset_peak_memory_stats(device)
    results={}; output=[]
    with torch.inference_mode():
        for mode in ('signature','class_wrapper'):
            total=teacher_correct=free_correct=exact=0; ce_sum=elapsed=0.0
            for key,row,sig,truth in examples:
                # Both prefixes contain only the supplied signature; the class wrapper is fixed text.
                prefix=sig if mode=='signature' else 'using System;\nclass Example {\n    '+sig
                pre=encode_text(tok,prefix,False)
                if not pre: raise SystemExit(f'Empty prefix: {key}')
                labels=torch.tensor(truth,device=device); ids=torch.tensor([pre+truth],device=device,dtype=torch.long)
                logits=model(input_ids=ids,use_cache=False).logits[0,len(pre)-1:-1].float()
                teacher_correct+=int((logits.argmax(-1)==labels).sum()); ce_sum+=float(F.cross_entropy(logits,labels,reduction='sum')); total+=len(truth)
                prompt=torch.tensor([pre],device=device,dtype=torch.long)
                if device.type=='cuda': torch.cuda.synchronize(device)
                start=time.perf_counter(); state=model(input_ids=prompt,use_cache=True); generated=[]
                for index in range(len(truth)):
                    token=state.logits[:,-1,:].argmax(-1,keepdim=True); generated.append(int(token.item()))
                    if index+1<len(truth): state=model(input_ids=token,past_key_values=state.past_key_values,use_cache=True)
                if device.type=='cuda': torch.cuda.synchronize(device)
                elapsed+=time.perf_counter()-start
                free_correct+=int((torch.tensor(generated,device=device)==labels).sum())
                generated_method=sig+visible_text(tok,generated,eos,pad); hit=generated_method==row['target']; exact+=hit
                output.append({'id':key,'mode':mode,'generated':generated_method,'exact_text':hit})
                print(f'{mode}: {len(output)}/{2*len(examples)}',flush=True)
            results[mode]={'examples':len(examples),'suffix_tokens':total,'teacher_forced_token_accuracy':teacher_correct/total,
                           'teacher_forced_ce_nats':ce_sum/total,'free_running_token_accuracy':free_correct/total,
                           'exact_text':exact,'generation_seconds':elapsed}
    out.parent.mkdir(parents=True,exist_ok=True)
    with predictions.open('x',encoding='utf-8') as f:
        for row in output: f.write(json.dumps(row,ensure_ascii=False)+'\n')
    report={'results':results,'selected_examples':len(selected),'skipped':skipped,'input_sha256':input_hash,
            'model':a.model,'model_revision':getattr(model.config,'_commit_hash',None),
            'peak_allocated_gib':torch.cuda.max_memory_allocated(device)/1024**3 if device.type=='cuda' else None,
            'scope':'Cached pretrained base LM completes method bodies from synthetic source signatures with true suffix-token length supplied; target body is never fed during free-running inference.',
            'limitations':'Not NCM or VQ; 12 repeatedly used examples and unknown pretraining overlap. Prefix-only cohort checked using original text. Teacher-forced scores are body-only and not directly comparable with full-target previous probe. Token-by-position exactness is not semantic quality. No compilation or behavioral test.'}
    with out.open('x',encoding='utf-8') as f: json.dump(report,f,indent=2); f.write('\n')
    print(f'Signature completion complete: {out}',flush=True)


if __name__=='__main__': main()
