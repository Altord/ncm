"""Screen frozen decoder blends from one known-input VQ stream."""
import argparse
import json
import time
from pathlib import Path

import torch
from evaluation.codec_latent_refiner_screen import load_codec
from evaluation.ensemble_codec_methods import load_rows
from evaluation.godot_csharp_codec_eval import visible_text
from models.latent_refiner import make_latent_refiner
from training.data import encode_text, fixed_sequence, load_base_tokenizer, sha256_file


def blend(a, b, weight):
    if not 0 <= weight <= 1: raise ValueError('Invalid weight')
    return a * (1 - weight) + b * weight


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('config', 'checkpoint', 'adapter', 'input', 'output'): p.add_argument('--'+name, required=True)
    p.add_argument('--batch-size', type=int, default=8)
    p.add_argument('--limit', type=int, default=0)
    p.add_argument('--search', help='Saved known-input searched VQ indices and offsets')
    p.add_argument('--adapter-codec', help='Adapter training checkpoint; permit decoder-only changes if other model weights match exactly')
    a = p.parse_args(); out = Path(a.output); report = out.with_suffix('.report.json')
    if out.exists() or report.exists(): raise SystemExit('Output exists')
    if a.batch_size < 1 or a.limit < 0 or not torch.cuda.is_available(): raise SystemExit('Invalid batch size, limit, or no GPU')
    device = torch.device('cuda'); cfg, model = load_codec(a.config, a.checkpoint, device)
    state = torch.load(a.adapter, map_location='cpu', weights_only=False)
    if state['config_sha256'] != sha256_file(a.config): raise SystemExit('Adapter config mismatch')
    if state['codec_sha256'] != sha256_file(a.checkpoint):
        if not a.adapter_codec or state['codec_sha256'] != sha256_file(a.adapter_codec): raise SystemExit('Adapter checkpoint mismatch')
        original=torch.load(a.adapter_codec,map_location='cpu',weights_only=False)['model']
        current=torch.load(a.checkpoint,map_location='cpu',weights_only=False)['model']
        if original.keys()!=current.keys() or any(not torch.equal(v,current[k]) for k,v in original.items() if not k.startswith('decoder.')):
            raise SystemExit('Encoder or quantizer weights differ from adapter training checkpoint')
    adapter = make_latent_refiner(state['width'], state['hidden'], state.get('architecture', 'mlp'), state.get('heads', 4)).to(device)
    adapter.load_state_dict(state['adapter'], strict=True); adapter.eval()
    tok=load_base_tokenizer(cfg.tokenizer); pad,eos=int(tok.pad_token_id),int(tok.eos_token_id)
    context=int(cfg.model.context_length); rows=list(load_rows(a.input).values()); weights=(0.0,0.25,0.5,0.75,1.0)
    search=None
    if a.search:
        search=load_rows(a.search); meta=json.loads(Path(a.search).with_suffix('.report.json').read_text())
        if set(search)!=set(r['id'] for r in rows) or meta['input_sha256']!=sha256_file(a.input) or meta['codec_sha256']!=sha256_file(a.checkpoint):
            raise SystemExit('Search stream input or codec provenance mismatch')
    if a.limit: rows=rows[:a.limit]
    if not rows: raise SystemExit('Empty input')
    totals={str(w):{'exact':0,'correct_tokens':0,'gained_exact':0,'lost_exact':0} for w in weights}
    outputs=[]; tokens=0; start=time.perf_counter()
    for off in range(0,len(rows),a.batch_size):
        group=rows[off:off+a.batch_size]; packed=[]
        for row in group:
            ids=encode_text(tok,row['target'],append_eos=True)
            if len(ids)>context: raise SystemExit(f'Truncated input: {row["id"]}')
            packed.append(fixed_sequence(ids,context,pad,eos))
        x=torch.tensor([v[0] for v in packed],device=device,dtype=torch.long)
        mask=torch.tensor([v[1] for v in packed],device=device,dtype=torch.bool); tokens+=int(mask.sum())
        if search:
            total_codes=sum(int(n) for n in model.vq.levels)
            if any(len(search[r['id']]['codes'])!=total_codes for r in group): raise SystemExit('Invalid index stream length')
            codes=torch.tensor([search[r['id']]['codes'] for r in group],device=device,dtype=torch.long)
        else: codes=model.encode(x)
        q=model.vq.idx_to_z_q(codes); base=model.decoder(q).float(); refined=model.decoder(adapter(q)).float()
        predictions={str(w):blend(base,refined,w).argmax(-1) for w in weights}
        for i,row in enumerate(group):
            results={}; base_exact=None; offset=int(search[row['id']].get('offset',0)) if search else 0
            if not 0<=offset<context or int(mask[i].sum())>context-offset: raise SystemExit('Invalid offset or truncated target')
            for weight in weights:
                key=str(weight); pred=predictions[key][i,offset:]; target=x[i,:context-offset]; valid=mask[i,:context-offset]
                decoded=visible_text(tok,pred.tolist(),eos,pad); exact=decoded==row['target']
                if search and weight==0.0 and decoded!=search[row['id']]['selected']: raise SystemExit(f'Saved search prediction mismatch: {row["id"]}')
                if base_exact is None: base_exact=exact
                stats=totals[key]; stats['exact']+=exact; stats['correct_tokens']+=int(((pred==target) & valid).sum())
                stats['gained_exact']+=bool(exact and not base_exact); stats['lost_exact']+=bool(base_exact and not exact)
                results[key]={'exact':exact,'text':decoded}
            outputs.append({'id':row['id'],'results':results})
        print(f'Processed {len(outputs)}/{len(rows)}',flush=True)
    torch.cuda.synchronize(); elapsed=time.perf_counter()-start
    for stats in totals.values(): stats['token_accuracy']=stats['correct_tokens']/tokens
    result={'examples':len(rows),'valid_tokens':tokens,'weights':totals,'seconds':elapsed,
            'input_sha256':sha256_file(a.input),'codec_sha256':sha256_file(a.checkpoint),'adapter_sha256':sha256_file(a.adapter),
            'scope':'Known-input frozen codec: one VQ stream, two decoder passes, fixed logit blends; searched indices use target at encoding when supplied.',
            'adapter_codec_sha256':state['codec_sha256'],
            'limitations':'Reused development sets, not independent selection or generator quality. Weights screened on these labels. No packing, compilation, behavior, or end-to-end speed measurement; representation length unchanged. If decoder differs from adapter training, all other codec weights were checked for equality.'}
    out.parent.mkdir(parents=True,exist_ok=True)
    with out.open('x',encoding='utf-8') as f:
        for row in outputs: f.write(json.dumps(row,ensure_ascii=False)+'\n')
    with report.open('x',encoding='utf-8') as f: json.dump(result,f,indent=2); f.write('\n')
    print(json.dumps(result,indent=2),flush=True)


if __name__=='__main__': main()
