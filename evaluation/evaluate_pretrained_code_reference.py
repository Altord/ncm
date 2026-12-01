"""Compare a cached pretrained causal code LM on the tiny-probe sample.

The prompt and true target token length are supplied; original target tokens
are used only for teacher forcing and scoring, never free-running prediction.
"""
import argparse
import json
import time
from pathlib import Path

import torch
from omegaconf import OmegaConf
from transformers import AutoModelForCausalLM
from evaluation.godot_csharp_codec_eval import visible_text
from training.data import encode_text,load_base_tokenizer,sha256_file


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for n in ('config','input','probe-results','probe-predictions','output'): p.add_argument('--'+n,required=True)
    p.add_argument('--model',default='deepseek-ai/deepseek-coder-1.3b-base'); p.add_argument('--device',default='cuda'); p.add_argument('--limit',type=int,default=0)
    a=p.parse_args(); out=Path(a.output); predictions=out.with_suffix('.jsonl')
    if out.exists() or predictions.exists(): raise SystemExit('Output exists')
    input_hash=sha256_file(a.input); prior=json.loads(Path(a.probe_results).read_text())
    if prior['input_sha256']!=input_hash: raise SystemExit('Probe input differs')
    selected=[json.loads(line)['id'] for line in Path(a.probe_predictions).read_text().splitlines() if line.strip()
              and json.loads(line)['model']=='seed42-causal']
    if len(selected)!=prior['examples'] or len(set(selected))!=len(selected): raise SystemExit('Probe sample differs')
    if a.limit<0: p.error('Invalid limit')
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
    if cfg.tokenizer.model_id!=a.model: raise SystemExit('Model and probe tokenizer identifiers differ')
    tok=load_base_tokenizer(cfg.tokenizer); eos,pad=int(tok.eos_token_id),int(tok.pad_token_id)
    print(f'Loading cached {a.model}',flush=True)
    model=AutoModelForCausalLM.from_pretrained(a.model,torch_dtype=torch.bfloat16 if device.type=='cuda' else torch.float32,
                                                local_files_only=True).to(device).eval()
    if device.type=='cuda': torch.cuda.reset_peak_memory_stats(device)
    total=free_correct=teacher_correct=exact=0; elapsed=0.0; output=[]
    with torch.inference_mode():
        for key in selected:
            row=source[key]; pre=encode_text(tok,row['prompt'],False); truth=encode_text(tok,row['target'],True)
            if not pre or not truth or len(pre)>64 or len(truth)>256: raise SystemExit(f'Unexpected input length: {key}')
            ids=torch.tensor([pre+truth],device=device,dtype=torch.long); labels=torch.tensor(truth,device=device)
            teacher=model(input_ids=ids,use_cache=False).logits[0,len(pre)-1:-1].argmax(-1)
            teacher_correct+=int((teacher==labels).sum()); total+=len(truth)
            prompt=torch.tensor([pre],device=device,dtype=torch.long)
            if device.type=='cuda': torch.cuda.synchronize(device)
            start=time.perf_counter(); result=model(input_ids=prompt,use_cache=True); generated=[]
            for index in range(len(truth)):
                token=result.logits[:,-1,:].argmax(-1,keepdim=True); generated.append(int(token.item()))
                if index+1<len(truth): result=model(input_ids=token,past_key_values=result.past_key_values,use_cache=True)
            if device.type=='cuda': torch.cuda.synchronize(device)
            elapsed+=time.perf_counter()-start
            prediction=torch.tensor(generated,device=device); free_correct+=int((prediction==labels).sum())
            text=visible_text(tok,generated,eos,pad); hit=text==row['target']; exact+=hit
            output.append({'id':key,'generated':text,'exact_text':hit})
            print(f'Processed {len(output)}/{len(selected)}',flush=True)
    out.parent.mkdir(parents=True,exist_ok=True)
    with predictions.open('x',encoding='utf-8') as f:
        for row in output: f.write(json.dumps(row,ensure_ascii=False)+'\n')
    report={'examples':len(selected),'tokens':total,'teacher_forced_token_accuracy':teacher_correct/total,
            'free_running_token_accuracy':free_correct/total,'exact_text':exact,'generation_seconds':elapsed,
            'peak_allocated_gib':torch.cuda.max_memory_allocated(device)/1024**3 if device.type=='cuda' else None,
            'model':a.model,'model_revision':getattr(model.config,'_commit_hash',None),'input_sha256':input_hash,
            'probe_results_sha256':sha256_file(a.probe_results),'probe_predictions_sha256':sha256_file(a.probe_predictions),
            'scope':'Cached pretrained causal code LM on the identical 12 probe examples; synthetic target signature and true target token length supplied. Greedy predictions feed back only their own tokens.',
            'limitations':'Not NCM or a learned VQ codec; pretrained model is much larger and trained on far more data than tiny probes. Sample and prompt dataset are reused; pretraining contamination is unknown. No compilation, behavioral evaluation, compressed size or complete application timing.'}
    with out.open('x',encoding='utf-8') as f: json.dump(report,f,indent=2); f.write('\n')
    print(f'Pretrained reference complete: {out}',flush=True)


if __name__=='__main__': main()
