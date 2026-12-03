"""Compare same-checkpoint CPU/GPU coding distributions on known contexts."""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from omegaconf import OmegaConf
from evaluation.evaluate_hierarchy_free_running import generation_schedule
from evaluation.measure_neural_hierarchy_archive import cumulative_from_logits
from evaluation.train_hierarchy_predictability_probe import Probe
from training.data import encode_text,load_base_tokenizer,sha256_file


def compare_logits(cpu,gpu,truth):
    """Compare CDFs and deterministic CPU-ranked token orders for two vectors."""
    if cpu.shape!=gpu.shape or cpu.ndim!=1: raise ValueError('Logit shapes differ')
    cpu_cdf=cumulative_from_logits(cpu); gpu_cdf=cumulative_from_logits(gpu)
    # Rank both numerical vectors with the same CPU implementation.
    a=torch.from_numpy(np.asarray(cpu)).topk(64,sorted=True).indices.tolist()
    b=torch.from_numpy(np.asarray(gpu)).topk(64,sorted=True).indices.tolist()
    return {'cdf_equal':bool(np.array_equal(cpu_cdf,gpu_cdf)),
            'top1_equal':a[:1]==b[:1],'top8_equal':a[:8]==b[:8],
            'top16_equal':a[:16]==b[:16],'top64_equal':a==b,
            'truth_in_cpu_top1':truth in a[:1],'truth_in_cpu_top8':truth in a[:8],
            'truth_in_cpu_top16':truth in a[:16],'truth_in_cpu_top64':truth in a,
            'max_abs_logit_delta':float(np.max(np.abs(cpu.astype(np.float64)-gpu.astype(np.float64))))}


def rounded_table_comparison(cpu, gpu, truth, step):
    """Screen rounded logits; exact equality is required by the arithmetic coder."""
    if step <= 0: raise ValueError('step must be positive')
    a = cumulative_from_logits(np.rint(np.asarray(cpu, dtype=np.float64) / step) * step)
    b = cumulative_from_logits(np.rint(np.asarray(gpu, dtype=np.float64) / step) * step)
    probability = (int(a[truth + 1]) - int(a[truth])) / int(a[-1])
    return bool(np.array_equal(a, b)), float(-np.log2(probability))


@torch.inference_mode()
def main():
    p=argparse.ArgumentParser(description=__doc__)
    for n in ('config','input','checkpoint','training-report','output'): p.add_argument('--'+n,required=True)
    p.add_argument('--limit',type=int,default=12)
    p.add_argument('--rounded-tables',action='store_true')
    a=p.parse_args(); out=Path(a.output)
    if out.exists(): raise SystemExit('Output exists')
    if a.limit<1: p.error('Invalid limit')
    if not torch.cuda.is_available(): raise SystemExit('GPU unavailable')
    torch.set_num_threads(4)
    cfg=OmegaConf.load(a.config); OmegaConf.resolve(cfg); tok=load_base_tokenizer(cfg.tokenizer)
    eos,pad=int(tok.eos_token_id),int(tok.pad_token_id); vocab=int(cfg.vqvae.in_vocab_size)
    meta=json.loads(Path(a.training_report).read_text()); digest=sha256_file(a.checkpoint)
    if meta['checkpoint_sha256']!=digest: raise SystemExit('Checkpoint hash differs')
    ckpt=torch.load(a.checkpoint,map_location='cpu',weights_only=True)
    if ckpt['mode']!='hierarchy': raise SystemExit('Expected hierarchical checkpoint')
    cpu=Probe(vocab,mode='hierarchy').cpu().eval(); cpu.load_state_dict(ckpt['model'],strict=True)
    gpu=Probe(vocab,mode='hierarchy').cuda().eval(); gpu.load_state_dict(ckpt['model'],strict=True)
    rows=[]; seen=set(); skipped=0
    for line in Path(a.input).read_text(encoding='utf-8').splitlines():
        if not line.strip(): continue
        row=json.loads(line)
        if row['id'] in seen: raise SystemExit('Duplicate ID')
        seen.add(row['id']); truth=encode_text(tok,row['target'],True)
        if not truth or len(truth)>256 or any(x<0 or x>=vocab for x in truth): skipped+=1; continue
        rows.append((row['id'],truth))
        if len(rows)>=a.limit: break
    if not rows: raise SystemExit('No eligible rows')
    names=('cdf_equal','top1_equal','top8_equal','top16_equal','top64_equal',
           'truth_in_cpu_top1','truth_in_cpu_top8','truth_in_cpu_top16','truth_in_cpu_top64')
    counts={k:0 for k in names}; per_record=[]; maximum=0.0; total=0; start=time.perf_counter()
    rounded={str(step):{'cdf_equal':0,'ideal_bits':0.0} for step in (0.01,0.1,0.5,1.0)} if a.rounded_tables else {}
    baseline_ideal_bits=0.0
    for key,truth in rows:
        length=len(truth); cpu_prompt=torch.full((1,64),pad,dtype=torch.long); cpu_pm=torch.zeros((1,64),dtype=torch.bool)
        cpu_valid=torch.tensor([[1]*length+[0]*(256-length)],dtype=torch.bool)
        gpu_prompt=cpu_prompt.cuda(); gpu_pm=cpu_pm.cuda(); gpu_valid=cpu_valid.cuda()
        cpu_context=torch.full((1,256),pad,dtype=torch.long); gpu_context=cpu_context.cuda()
        record_counts={k:0 for k in names}; record_total=0
        for group in generation_schedule(256,'hierarchy'):
            active=[i for i in group if i<length]
            if not active: continue
            pos_cpu=torch.tensor(active,dtype=torch.long); pos_gpu=pos_cpu.cuda()
            cl=cpu(cpu_prompt,cpu_pm,cpu_context,cpu_valid,query_positions=pos_cpu)[0].float().numpy()
            gl=gpu(gpu_prompt,gpu_pm,gpu_context,gpu_valid,query_positions=pos_gpu)[0].float().cpu().numpy()
            for j,position in enumerate(active):
                result=compare_logits(cl[j],gl[j],truth[position]); maximum=max(maximum,result['max_abs_logit_delta'])
                if rounded:
                    raw_cdf=cumulative_from_logits(cl[j]); idx=truth[position]
                    baseline_ideal_bits-=float(np.log2((raw_cdf[idx+1]-raw_cdf[idx])/raw_cdf[-1]))
                for step,stats in rounded.items():
                    equal,bits=rounded_table_comparison(cl[j],gl[j],truth[position],float(step))
                    stats['cdf_equal']+=equal; stats['ideal_bits']+=bits
                for name in names: counts[name]+=result[name]; record_counts[name]+=result[name]
                total+=1; record_total+=1
            vals=torch.tensor([[truth[i] for i in active]],dtype=torch.long)
            cpu_context[:,pos_cpu]=vals; gpu_context[:,pos_gpu]=vals.cuda()
        per_record.append({'id':key,'tokens':record_total,**record_counts})
        print(f'Processed {len(per_record)}/{len(rows)}',flush=True)
    result={'examples':len(rows),'tokens':total,'counts':counts,'fractions':{k:v/total for k,v in counts.items()},
            'maximum_absolute_logit_delta':maximum,'seconds':time.perf_counter()-start,'skipped':skipped,
            'rounded_logit_tables':rounded,
            'baseline_ideal_bits':baseline_ideal_bits if rounded else None,
            'input_sha256':sha256_file(a.input),'checkpoint_sha256':digest,'per_record':per_record,
            'scope':'Offline CPU/GPU comparison at the same known previous-rank tokens and true lengths, with empty prompt.',
            'limitations':'First-N reused development examples; compares one CPU and one ROCm GPU in this environment, not every platform. True tokens construct offline contexts; neither top-k nor CDF agreement ensures free-running generation quality. No archive is encoded or decoded.'}
    out.parent.mkdir(parents=True,exist_ok=True)
    with out.open('x',encoding='utf-8') as f: json.dump(result,f,indent=2); f.write('\n')
    print(f'CDF portability diagnosis complete: {out}',flush=True)


if __name__=='__main__': main()
