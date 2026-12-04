"""Train a small identity-initialized adapter on saved searched VQ latents."""
import argparse
import json
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from evaluation.codec_latent_refiner_screen import load_codec
from evaluation.ensemble_codec_methods import load_rows
from evaluation.godot_csharp_codec_eval import visible_text
from models.latent_refiner import make_latent_refiner
from training.data import encode_text,fixed_sequence,load_base_tokenizer,sha256_file
from training.engine import seed_all


def passes_preservation_gate(candidate,initial,best):
    return (candidate['exact_text']>=initial['exact_text'] and candidate['correct_tokens']>=initial['correct_tokens']
            and (candidate['exact_text'],candidate['correct_tokens'])>(best['exact_text'],best['correct_tokens']))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for n in ('config','checkpoint','train','teacher','validation','validation-search','test','test-search','output'):
        p.add_argument('--'+n,required=True)
    p.add_argument('--steps',type=int,default=500); p.add_argument('--batch-size',type=int,default=8)
    p.add_argument('--lr',type=float,default=.0001); p.add_argument('--identity-weight',type=float,default=.1)
    p.add_argument('--validate-every',type=int,default=250); p.add_argument('--seed',type=int,default=42)
    a=p.parse_args(); out=Path(a.output); report=out.with_suffix('.report.json')
    results_path=out.with_suffix('.test.jsonl')
    if out.exists() or report.exists() or results_path.exists(): raise SystemExit('Output exists')
    if min(a.steps,a.batch_size,a.validate_every)<1 or a.lr<=0 or a.identity_weight<0: p.error('Invalid settings')
    train,teacher,val,val_search,test,test_search=(load_rows(x) for x in (a.train,a.teacher,a.validation,a.validation_search,a.test,a.test_search))
    base_hash=sha256_file(a.checkpoint)
    for source,streams,input_path,stream_path in ((train,teacher,a.train,a.teacher),(val,val_search,a.validation,a.validation_search),(test,test_search,a.test,a.test_search)):
        meta=json.loads(Path(stream_path).with_suffix('.report.json').read_text())
        if source.keys()!=streams.keys() or meta['input_sha256']!=sha256_file(input_path) or meta['codec_sha256']!=base_hash:
            raise SystemExit('Input or codec provenance mismatch')
    raw=torch.load(Path(a.teacher).with_suffix('.codes.pt'),map_location='cpu',weights_only=True)
    codes={r['id']:r for r in raw}
    if len(codes)!=len(raw) or codes.keys()!=train.keys(): raise SystemExit('Teacher code IDs differ')
    if not torch.cuda.is_available(): raise SystemExit('GPU unavailable')
    device=torch.device('cuda'); cfg,model=load_codec(a.config,a.checkpoint,device); seed_all(a.seed)
    tok=load_base_tokenizer(cfg.tokenizer); eos,pad=int(tok.eos_token_id),int(tok.pad_token_id); context=int(cfg.model.context_length)
    training=[]
    for key,row in train.items():
        ids=encode_text(tok,row['target'],True)
        if len(ids)>context: raise SystemExit('Training input truncated')
        fixed,mask=fixed_sequence(ids,context,pad,eos)
        if int(codes[key]['valid_length'])!=sum(mask) or codes[key]['indices'].numel()!=sum(model.vq.levels):
            raise SystemExit(f'Teacher code mismatch: {key}')
        training.append((key,fixed,mask))
    width=int(cfg.vqvae.embed_dim); adapter=make_latent_refiner(width,width*2,'mlp',4).to(device)
    def validate(data,streams,check_saved=False):
        adapter.eval(); correct=valid=exact=0; output=[]
        with torch.no_grad():
            for key,row in data.items():
                saved=streams[key]; ids=encode_text(tok,row['target'],True); offset=int(saved.get('offset',0))
                if offset<0 or offset+len(ids)>context: raise SystemExit('Invalid target or offset')
                fixed,mask=fixed_sequence(ids,context,pad,eos); n=sum(mask)
                indices=torch.tensor([saved['codes']],device=device,dtype=torch.long); q=model.vq.idx_to_z_q(indices)
                pred=model.decoder(adapter(q)).argmax(-1)[0,offset:]
                truth=torch.tensor(fixed[:n],device=device); good=int((pred[:n]==truth).sum())
                text=visible_text(tok,pred.tolist(),eos,pad)
                if check_saved and text!=saved['selected']: raise SystemExit(f'Identity adapter differs from saved stream: {key}')
                correct+=good; valid+=n; exact+=text==row['target']
                output.append({'id':key,'text':text,'exact':text==row['target'],'correct_tokens':good,'valid_tokens':n})
        return {'examples':len(output),'correct_tokens':correct,'valid_tokens':valid,'exact_text':exact},output
    initial,_=validate(val,val_search,True); test_initial,_=validate(test,test_search,True)
    best=initial; best_step=0; started=time.perf_counter()
    optimizer=torch.optim.AdamW(adapter.parameters(),lr=a.lr); generator=torch.Generator().manual_seed(a.seed)
    out.parent.mkdir(parents=True,exist_ok=True)
    def save(metrics,step):
        torch.save({'adapter':adapter.state_dict(),'width':width,'hidden':width*2,'architecture':'mlp',
                    'step':step,'validation':metrics,'codec_sha256':base_hash,'config_sha256':sha256_file(a.config),
                    'identity_weight':a.identity_weight},out)
    save(best,0); print(json.dumps({'step':0,'validation':initial}),flush=True)
    for step in range(1,a.steps+1):
        chosen=torch.randint(len(training),(a.batch_size,),generator=generator).tolist(); batch=[training[i] for i in chosen]
        x=torch.tensor([r[1] for r in batch],device=device); mask=torch.tensor([r[2] for r in batch],device=device,dtype=torch.bool)
        with torch.no_grad():
            if step%2: indices=torch.stack([codes[r[0]]['indices'] for r in batch]).to(device).long()
            else: indices=model.encode(x)
            q=model.vq.idx_to_z_q(indices)
        adapter.train(); optimizer.zero_grad(set_to_none=True); refined=adapter(q)
        ce=F.cross_entropy(model.decoder(refined).float().transpose(1,2),x,reduction='none')
        reconstruction=(ce*mask).sum()/mask.sum().clamp_min(1); identity=(refined-q).float().square().mean()
        loss=reconstruction+a.identity_weight*identity
        if not torch.isfinite(loss): raise RuntimeError('Nonfinite adapter loss')
        loss.backward(); torch.nn.utils.clip_grad_norm_(adapter.parameters(),1.0); optimizer.step()
        if step%a.validate_every==0 or step==a.steps:
            metrics,_=validate(val,val_search)
            print(json.dumps({'step':step,'train_ce':float(reconstruction.detach()),'identity':float(identity.detach()),'validation':metrics,'seconds':time.perf_counter()-started}),flush=True)
            # Predeclared preservation gate: never promote a dev-exact or token regression versus identity.
            if passes_preservation_gate(metrics,initial,best):
                best,best_step=metrics,step; save(best,best_step)
    state=torch.load(out,map_location='cpu',weights_only=True); adapter.load_state_dict(state['adapter']); adapter.to(device)
    selected_val,_=validate(val,val_search); selected_test,rows=validate(test,test_search)
    with results_path.open('x',encoding='utf-8') as f:
        for row in rows: f.write(json.dumps(row,ensure_ascii=False)+'\n')
    summary={'selected_step':best_step,'identity_weight':a.identity_weight,'validation_initial':initial,'validation_selected':selected_val,
             'test_initial':test_initial,'test_selected':selected_test,'seconds':time.perf_counter()-started,
             'codec_sha256':base_hash,'train_sha256':sha256_file(a.train),'teacher_sha256':sha256_file(a.teacher),
             'validation_sha256':sha256_file(a.validation),'test_sha256':sha256_file(a.test),'adapter_sha256':sha256_file(out),
             'scope':'Frozen decoder and quantizer; identity-initialized adapter alternates saved searched training indices and deterministic codes. Validation selects a checkpoint under a no-regression gate.',
             'limitations':'512 training chunks, one seed, reused development datasets. Search targets require original input at encoding; adapter inference uses only decoded VQ latents. Full VQ stream remains. No independent confirmation, compilation, behavior or generation test.'}
    with report.open('x',encoding='utf-8') as f: json.dump(summary,f,indent=2); f.write('\n')
    print(json.dumps(summary,indent=2),flush=True)


if __name__=='__main__': main()
