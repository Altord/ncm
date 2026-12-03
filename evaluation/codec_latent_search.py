"""Encoder-side latent optimization followed by discrete VQ projection."""
import argparse
import hashlib
import json
import math
import time
from pathlib import Path
import torch
import torch.nn.functional as F
from evaluation.codec_index_search import score
from evaluation.codec_latent_refiner_screen import load_codec
from evaluation.ensemble_codec_methods import load_rows
from evaluation.godot_csharp_codec_eval import visible_text
from training.data import encode_text, fixed_sequence, load_base_tokenizer, sha256_file


def perturb_latent(z, noise_std, seed, key):
    """Apply per-record reproducible noise; zero keeps the original latent."""
    if noise_std == 0:
        return z
    stable_seed=int.from_bytes(hashlib.sha256(f'{seed}\0{key}'.encode()).digest()[:8], 'big') % (2**63-1)
    generator=torch.Generator(device=z.device).manual_seed(stable_seed)
    return z+noise_std*torch.randn(z.shape,device=z.device,dtype=z.dtype,generator=generator)


def error_weighted_loss(per, logits, target, mask, error_weight):
    """Emphasize current discrete errors without changing candidate selection."""
    if not math.isfinite(error_weight) or error_weight < 1: raise ValueError('Invalid error weight')
    with torch.no_grad():
        weights=mask.float()*(1+(error_weight-1)*(logits.argmax(-1)!=target).float())
    return (per*weights).sum()/weights.sum().clamp_min(1)


def relaxed_latent(z, q, alpha):
    """Forward interpolates quantized and continuous values; STE gradient stays identity."""
    if not 0 <= alpha <= 1: raise ValueError('Invalid relaxation')
    return z+(q-z).detach()+alpha*(z-q).detach()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('config','checkpoint','input','baseline','initial-search','output'): p.add_argument('--'+name,required=True)
    p.add_argument('--device',default='cuda'); p.add_argument('--steps',type=int,default=64); p.add_argument('--lr',type=float,default=.01)
    p.add_argument('--noise-std',type=float,default=0.0); p.add_argument('--seed',type=int,default=42)
    p.add_argument('--error-weight',type=float,default=1.0)
    p.add_argument('--relaxation',type=float,default=0.0,help='Initial continuous fraction, linearly annealed to zero')
    args=p.parse_args(); out=Path(args.output)
    if args.steps<1 or not math.isfinite(args.lr) or args.lr<=0 or not math.isfinite(args.noise_std) or args.noise_std<0 or not math.isfinite(args.error_weight) or args.error_weight<1 or not math.isfinite(args.relaxation) or not 0<=args.relaxation<=1: p.error('Invalid optimizer settings')
    if out.exists() or out.with_suffix('.report.json').exists(): raise SystemExit('Output exists')
    source,baseline,initial=(load_rows(x) for x in (args.input,args.baseline,args.initial_search))
    meta=json.loads(Path(args.baseline).with_suffix('.report.json').read_text())
    imeta=json.loads(Path(args.initial_search).with_suffix('.report.json').read_text())
    if (source.keys()!=baseline.keys() or source.keys()!=initial.keys() or meta['input_sha256']!=sha256_file(args.input)
        or imeta['input_sha256']!=meta['input_sha256'] or imeta['codec_sha256']!=sha256_file(args.checkpoint)
        or Path(meta['checkpoint']).resolve()!=Path(args.checkpoint).resolve()): raise SystemExit('Input or checkpoint differs')
    device=torch.device(args.device)
    if device.type=='cuda' and not torch.cuda.is_available(): raise SystemExit('GPU unavailable')
    cfg,model=load_codec(args.config,args.checkpoint,device)
    tok=load_base_tokenizer(cfg.tokenizer); length=int(cfg.model.context_length)
    eos,pad=int(tok.eos_token_id),int(tok.pad_token_id)
    output=[]; started=time.perf_counter(); attempts=0
    for row in source.values():
        key,target=row['id'],row['target']; tokens=encode_text(tok,target,True)
        if baseline[key]['target']!=target or len(tokens)>length: raise SystemExit('Target differs or is truncated')
        packed,valid=fixed_sequence(tokens,length,pad,eos)
        x=torch.tensor([packed],device=device,dtype=torch.long); mask=torch.tensor([valid],device=device,dtype=torch.bool)
        offset=int(initial[key].get('offset',0))
        if offset<0 or offset+int(mask.sum())>length: raise SystemExit('Invalid offset')
        if offset:
            count=int(mask.sum()); shifted=torch.full_like(x,pad); shifted[:,offset:offset+count]=x[:,:count]
            shifted_mask=torch.zeros_like(mask); shifted_mask[:,offset:offset+count]=True
            x,mask=shifted,shifted_mask
        selected=torch.tensor([initial[key]['codes']],device=device,dtype=torch.long)
        with torch.no_grad():
            init_logits=model.decode(selected); init_err,init_ce=score(init_logits,x,mask)
            text=visible_text(tok,init_logits[0].argmax(-1)[offset:].tolist(),eos,pad)
            if text!=initial[key]['selected'] or int(init_err[0])!=initial[key]['selected_token_errors']:
                raise SystemExit(f'Initial indices mismatch: {key}')
            init_errors=int(init_err[0]); best_errors=init_errors; best_ce=float(init_ce[0]); best_text=text
            z0=model.vq.idx_to_z_q(selected).detach()
        if init_errors:
            z0=perturb_latent(z0,args.noise_std,args.seed,key)
            z=z0.clone().requires_grad_(True); optimizer=torch.optim.Adam([z],lr=args.lr)
            for step in range(args.steps):
                optimizer.zero_grad(set_to_none=True)
                with torch.no_grad(): indices=model.vq.z_to_idx(z); q=model.vq.idx_to_z_q(indices)
                alpha=args.relaxation*(1-step/max(args.steps-1,1))
                logits=model.decoder(relaxed_latent(z,q,alpha))
                per=F.cross_entropy(logits.float().transpose(1,2),x,reduction='none')
                ce=(per*mask).sum()/mask.sum().clamp_min(1)
                loss=error_weighted_loss(per,logits,x,mask,args.error_weight)
                if not torch.isfinite(loss): raise RuntimeError('Nonfinite latent loss')
                with torch.no_grad():
                    # Only the actual discrete stream may be selected, even while training with relaxed latents.
                    discrete=logits if alpha==0 else model.decoder(q)
                    err_tensor,ce_tensor=score(discrete,x,mask)
                    err=int(err_tensor[0]); candidate_ce=float(ce_tensor[0])
                    if (err,candidate_ce)<(best_errors,best_ce):
                        selected=indices.clone(); best_errors=err; best_ce=candidate_ce
                        best_text=visible_text(tok,discrete[0].argmax(-1)[offset:].tolist(),eos,pad)
                    attempts+=1
                if best_errors==0: break
                loss.backward(); torch.nn.utils.clip_grad_norm_([z],1.0); optimizer.step()
        with torch.no_grad():
            check=model.decode(selected)
            if visible_text(tok,check[0].argmax(-1)[offset:].tolist(),eos,pad)!=best_text: raise SystemExit('Final indices do not decode')
        output.append({'id':key,'selected':best_text,'baseline_exact':baseline[key]['reconstructed']==target,
                       'initial_exact':initial[key]['selected']==target,'selected_exact':best_text==target,
                       'initial_token_errors':init_errors,'selected_token_errors':best_errors,
                       'offset':offset,'codes':selected[0].cpu().tolist()})
        if len(output)%16==0 or len(output)==len(source): print(f'Processed {len(output)}/{len(source)}; attempts={attempts}',flush=True)
    report={'examples':len(output),'baseline_exact':sum(r['baseline_exact'] for r in output),
            'initial_exact':sum(r['initial_exact'] for r in output),'selected_exact':sum(r['selected_exact'] for r in output),
            'initial_token_errors':sum(r['initial_token_errors'] for r in output),'selected_token_errors':sum(r['selected_token_errors'] for r in output),
            'attempts':attempts,'steps':args.steps,'lr':args.lr,'noise_std':args.noise_std,'seed':args.seed,'error_weight':args.error_weight,'relaxation':args.relaxation,'seconds':time.perf_counter()-started,
            'input_sha256':sha256_file(args.input),'codec_sha256':sha256_file(args.checkpoint),
            'scope':'Known-input encoder optimizes continuous latent with STE, projects to discrete indices, and selects by target token errors.',
            'limitations':'Requires original input at encoder, repeated gradient/quantization work, one full VQ stream plus offset metadata. Reused dataset; not generation.'}
    out.parent.mkdir(parents=True,exist_ok=True)
    with out.open('x',encoding='utf-8') as f:
        for r in output: f.write(json.dumps(r,ensure_ascii=False)+'\n')
    with out.with_suffix('.report.json').open('x',encoding='utf-8') as f: json.dump(report,f,indent=2); f.write('\n')
    print(json.dumps(report,indent=2),flush=True)


if __name__=='__main__': main()
