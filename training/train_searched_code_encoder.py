"""Train only the codec encoder against verified searched training-code latents."""
import argparse
import json
import time
from pathlib import Path
import torch
import torch.nn.functional as F
from evaluation.codec_latent_refiner_screen import load_codec
from evaluation.ensemble_codec_methods import load_rows
from evaluation.godot_csharp_codec_eval import visible_text
from training.data import encode_text,fixed_sequence,load_base_tokenizer,sha256_file
from training.engine import seed_all


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for n in ('config','checkpoint','train','teacher','validation','output'): p.add_argument('--'+n,required=True)
    p.add_argument('--weight',type=float,required=True); p.add_argument('--steps',type=int,default=500)
    p.add_argument('--batch-size',type=int,default=8); p.add_argument('--lr',type=float,default=1e-5)
    p.add_argument('--validate-every',type=int,default=250); p.add_argument('--seed',type=int,default=42); p.add_argument('--device',default='cuda')
    args=p.parse_args(); out=Path(args.output); report=out.with_suffix('.report.json')
    if out.exists() or report.exists(): raise SystemExit('Output exists')
    if args.weight<0 or min(args.steps,args.batch_size,args.validate_every)<1 or args.lr<=0: p.error('Invalid arguments')
    train,teacher,val=(load_rows(p) for p in (args.train,args.teacher,args.validation))
    meta=json.loads(Path(args.teacher).with_suffix('.report.json').read_text())
    codes_path=Path(args.teacher).with_suffix('.codes.pt')
    if train.keys()!=teacher.keys() or meta['input_sha256']!=sha256_file(args.train) or meta['codec_sha256']!=sha256_file(args.checkpoint):
        raise SystemExit('Teacher provenance differs')
    raw_codes=torch.load(codes_path,map_location='cpu',weights_only=True); codes={r['id']:r for r in raw_codes}
    if len(codes)!=len(raw_codes) or codes.keys()!=train.keys(): raise SystemExit('Teacher code IDs differ')
    device=torch.device(args.device)
    if device.type=='cuda' and not torch.cuda.is_available(): raise SystemExit('GPU unavailable')
    cfg,model=load_codec(args.config,args.checkpoint,device); seed_all(args.seed)
    if device.type=='cuda': torch.cuda.reset_peak_memory_stats(device)
    tok=load_base_tokenizer(cfg.tokenizer); eos,pad=int(tok.eos_token_id),int(tok.pad_token_id); context=int(cfg.model.context_length)
    def pack(rows):
        output=[]
        for key,row in rows.items():
            ids=encode_text(tok,row['target'],True)
            if len(ids)>context: raise SystemExit(f'Truncated input: {key}')
            fixed,mask=fixed_sequence(ids,context,pad,eos)
            output.append((key,row['target'],fixed,mask))
        return output
    training,validation=pack(train),pack(val)
    for key,_,_,mask in training:
        if int(codes[key]['valid_length'])!=sum(mask) or codes[key]['indices'].numel()!=sum(model.vq.levels):
            raise SystemExit('Teacher length or code count differs')
    def validate():
        model.eval(); correct=valid=exact=0
        with torch.no_grad():
            for start in range(0,len(validation),args.batch_size):
                rows=validation[start:start+args.batch_size]
                x=torch.tensor([r[2] for r in rows],device=device); mask=torch.tensor([r[3] for r in rows],device=device,dtype=torch.bool)
                pred=model.decode(model.encode(x)).argmax(-1)
                correct+=int(((pred==x)&mask).sum()); valid+=int(mask.sum())
                exact+=sum(visible_text(tok,pred[i].tolist(),eos,pad)==r[1] for i,r in enumerate(rows))
        return {'examples':len(validation),'correct_tokens':correct,'valid_tokens':valid,'exact_text':exact}
    model.encoder.requires_grad_(True); opt=torch.optim.AdamW(model.encoder.parameters(),lr=args.lr)
    initial=validate(); best=initial; best_step=0; started=time.perf_counter()
    out.parent.mkdir(parents=True,exist_ok=True)
    def save(metrics,step):
        torch.save({'model':model.state_dict(),'step':step,'teacher_weight':args.weight,'validation':metrics,
                    'base_sha256':sha256_file(args.checkpoint),'teacher_sha256':sha256_file(args.teacher)},out)
    save(best,0)
    print(json.dumps({'step':0,'validation':initial}),flush=True)
    generator=torch.Generator().manual_seed(args.seed)
    for step in range(1,args.steps+1):
        indices=torch.randint(len(training),(args.batch_size,),generator=generator).tolist()
        batch=[training[i] for i in indices]
        x=torch.tensor([r[2] for r in batch],device=device); mask=torch.tensor([r[3] for r in batch],device=device,dtype=torch.bool)
        model.encoder.train(); model.vq.eval(); model.decoder.eval(); opt.zero_grad(set_to_none=True)
        z=model._encode_pre_quant(x)
        zq,_,_,_,_=model.vq(z)
        logits=model.decoder(zq)
        ce=F.cross_entropy(logits.float().transpose(1,2),x,reduction='none')
        loss=(ce*mask).sum()/mask.sum().clamp_min(1)
        if args.weight:
            teacher_idx=torch.stack([codes[r[0]]['indices'] for r in batch]).to(device).long()
            with torch.no_grad(): target=model.vq.idx_to_z_q(teacher_idx)
            loss=loss+args.weight*F.mse_loss(z.float(),target.float())
        if not torch.isfinite(loss): raise RuntimeError('Nonfinite training loss')
        loss.backward(); torch.nn.utils.clip_grad_norm_(model.encoder.parameters(),1.0); opt.step()
        if step%args.validate_every==0 or step==args.steps:
            metrics=validate(); print(json.dumps({'step':step,'loss':float(loss.detach()),'validation':metrics,'seconds':time.perf_counter()-started}),flush=True)
            if (metrics['exact_text'],metrics['correct_tokens'])>(best['exact_text'],best['correct_tokens']):
                best,best_step=metrics,step; save(best,best_step)
    summary={'weight':args.weight,'selected_step':best_step,'initial':initial,'selected':best,'seconds':time.perf_counter()-started,
             'train_sha256':sha256_file(args.train),'teacher_sha256':sha256_file(args.teacher),'validation_sha256':sha256_file(args.validation),
             'base_sha256':sha256_file(args.checkpoint),'output_sha256':sha256_file(out),
             'peak_allocated_gib':torch.cuda.max_memory_allocated(device)/1024**3 if device.type=='cuda' else None,
             'scope':'Frozen codebooks and decoder; encoder-only CE with optional searched-quantized-latent MSE. Development targets select checkpoint.',
             'limitations':'One seed and bounded training subset; MSE alignment does not ensure matching discrete teacher indices. Not generation.'}
    with report.open('x',encoding='utf-8') as f: json.dump(summary,f,indent=2); f.write('\n')
    print(json.dumps(summary,indent=2),flush=True)


if __name__=='__main__': main()
