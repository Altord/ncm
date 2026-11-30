"""Screen decoder-only training on verified known-input searched code streams."""
import argparse
import json
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from evaluation.codec_latent_refiner_screen import load_codec
from evaluation.ensemble_codec_methods import load_rows
from evaluation.godot_csharp_codec_eval import visible_text
from training.data import encode_text, fixed_sequence, load_base_tokenizer, sha256_file
from training.engine import seed_all


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for n in ('config','checkpoint','train','teacher','validation','validation-search','output'):
        p.add_argument('--'+n,required=True)
    p.add_argument('--steps',type=int,default=500); p.add_argument('--batch-size',type=int,default=8)
    p.add_argument('--lr',type=float,default=1e-5); p.add_argument('--validate-every',type=int,default=250)
    p.add_argument('--seed',type=int,default=42); p.add_argument('--device',default='cuda')
    args=p.parse_args(); out=Path(args.output); report=out.with_suffix('.report.json')
    if out.exists() or report.exists(): raise SystemExit('Output exists')
    if min(args.steps,args.batch_size,args.validate_every)<1 or args.lr<=0: p.error('Invalid arguments')
    train,teacher,val,search=(load_rows(x) for x in (args.train,args.teacher,args.validation,args.validation_search))
    tmeta=json.loads(Path(args.teacher).with_suffix('.report.json').read_text())
    smeta=json.loads(Path(args.validation_search).with_suffix('.report.json').read_text())
    base_hash=sha256_file(args.checkpoint)
    if (train.keys()!=teacher.keys() or val.keys()!=search.keys() or tmeta['input_sha256']!=sha256_file(args.train)
        or tmeta['codec_sha256']!=base_hash or smeta['input_sha256']!=sha256_file(args.validation)
        or smeta['codec_sha256']!=base_hash): raise SystemExit('Training or validation provenance differs')
    raw=torch.load(Path(args.teacher).with_suffix('.codes.pt'),map_location='cpu',weights_only=True)
    codes={r['id']:r for r in raw}
    if len(codes)!=len(raw) or codes.keys()!=train.keys(): raise SystemExit('Teacher code IDs differ')
    device=torch.device(args.device)
    if device.type=='cuda' and not torch.cuda.is_available(): raise SystemExit('GPU unavailable')
    cfg,model=load_codec(args.config,args.checkpoint,device); seed_all(args.seed)
    tok=load_base_tokenizer(cfg.tokenizer); eos,pad=int(tok.eos_token_id),int(tok.pad_token_id); context=int(cfg.model.context_length)
    def pack(rows):
        result=[]
        for key,row in rows.items():
            ids=encode_text(tok,row['target'],True)
            if len(ids)>context: raise SystemExit(f'Truncated input: {key}')
            fixed,mask=fixed_sequence(ids,context,pad,eos)
            result.append((key,row['target'],fixed,mask))
        return result
    training,validation=pack(train),pack(val)
    for key,_,_,mask in training:
        if int(codes[key]['valid_length'])!=sum(mask) or codes[key]['indices'].numel()!=sum(model.vq.levels):
            raise SystemExit(f'Teacher code length differs: {key}')
    def validate():
        model.eval(); correct=valid=exact=0
        with torch.no_grad():
            for key,target,fixed,mask in validation:
                offset=int(search[key].get('offset',0)); valid_length=sum(mask)
                if offset<0 or offset+valid_length>context: raise SystemExit(f'Invalid offset: {key}')
                indices=torch.tensor([search[key]['codes']],device=device,dtype=torch.long)
                pred=model.decode(indices).argmax(-1)[0,offset:]
                truth=torch.tensor(fixed[:valid_length],device=device)
                correct+=int((pred[:valid_length]==truth).sum()); valid+=valid_length
                exact+=visible_text(tok,pred.tolist(),eos,pad)==target
        return {'examples':len(validation),'correct_tokens':correct,'valid_tokens':valid,'exact_text':exact}
    model.decoder.requires_grad_(True); opt=torch.optim.AdamW(model.decoder.parameters(),lr=args.lr)
    initial=validate(); best=initial; best_step=0; started=time.perf_counter()
    out.parent.mkdir(parents=True,exist_ok=True)
    def save(metrics,step):
        torch.save({'model':model.state_dict(),'step':step,'validation':metrics,'base_sha256':base_hash},out)
    save(best,0); print(json.dumps({'step':0,'validation':initial}),flush=True)
    generator=torch.Generator().manual_seed(args.seed)
    for step in range(1,args.steps+1):
        chosen=torch.randint(len(training),(args.batch_size,),generator=generator).tolist()
        batch=[training[i] for i in chosen]
        x=torch.tensor([r[2] for r in batch],device=device); mask=torch.tensor([r[3] for r in batch],device=device,dtype=torch.bool)
        with torch.no_grad():
            if step%2:
                indices=torch.stack([codes[r[0]]['indices'] for r in batch]).to(device).long()
            else:
                indices=model.encode(x)
            q=model.vq.idx_to_z_q(indices)
        model.decoder.train(); opt.zero_grad(set_to_none=True)
        ce=F.cross_entropy(model.decoder(q).float().transpose(1,2),x,reduction='none')
        loss=(ce*mask).sum()/mask.sum().clamp_min(1)
        if not torch.isfinite(loss): raise RuntimeError('Nonfinite training loss')
        loss.backward(); torch.nn.utils.clip_grad_norm_(model.decoder.parameters(),1.0); opt.step()
        if step%args.validate_every==0 or step==args.steps:
            metrics=validate(); print(json.dumps({'step':step,'loss':float(loss.detach()),'validation':metrics,'seconds':time.perf_counter()-started}),flush=True)
            if (metrics['exact_text'],metrics['correct_tokens'])>(best['exact_text'],best['correct_tokens']):
                best,best_step=metrics,step; save(best,best_step)
    summary={'selected_step':best_step,'initial':initial,'selected':best,'seconds':time.perf_counter()-started,
             'base_sha256':base_hash,'train_sha256':sha256_file(args.train),'teacher_sha256':sha256_file(args.teacher),
             'validation_sha256':sha256_file(args.validation),'validation_search_sha256':sha256_file(args.validation_search),
             'output_sha256':sha256_file(out),'scope':'Decoder-only training alternates verified searched training codes and deterministic codes; saved development search streams select checkpoint.',
             'limitations':'512 training chunks, one seed and reused 54-method development set. Saved search indices were optimized for the original decoder; no generation or new independent holdout.'}
    with report.open('x',encoding='utf-8') as f: json.dump(summary,f,indent=2); f.write('\n')
    print(json.dumps(summary,indent=2),flush=True)


if __name__=='__main__': main()
