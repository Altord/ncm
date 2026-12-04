"""Compare decoder-only ensembles that share one frozen VQ stream."""
import argparse
import json
import time
from pathlib import Path

import torch
from evaluation.codec_latent_refiner_screen import load_codec
from evaluation.ensemble_codec_methods import load_rows
from evaluation.godot_csharp_codec_eval import visible_text
from training.data import encode_text, fixed_sequence, load_base_tokenizer, sha256_file


def verify_shared_encoder(states):
    """Require every non-decoder parameter and buffer to be bit-identical."""
    if not states: raise ValueError('No states')
    reference=states[0]
    for other in states[1:]:
        if reference.keys()!=other.keys(): raise ValueError('Model state layouts differ')
        if any(not torch.equal(value,other[key]) for key,value in reference.items() if not key.startswith('decoder.')):
            raise ValueError('Encoder or quantizer state differs')


@torch.inference_mode()
def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('config','control','mix01','mix03','input','control-rows','mix01-rows','mix03-rows','output'):
        p.add_argument('--'+name,required=True)
    p.add_argument('--batch-size',type=int,default=4); p.add_argument('--limit',type=int,default=0)
    a=p.parse_args(); out=Path(a.output); report=out.with_suffix('.report.json')
    if out.exists() or report.exists(): raise SystemExit('Output exists')
    if a.batch_size<1 or a.limit<0 or not torch.cuda.is_available(): raise SystemExit('Invalid settings or GPU unavailable')
    paths=(a.control,a.mix01,a.mix03); rowpaths=(a.control_rows,a.mix01_rows,a.mix03_rows)
    states=[torch.load(path,map_location='cpu',weights_only=False)['model'] for path in paths]
    verify_shared_encoder(states); del states
    source=load_rows(a.input); references=[load_rows(path) for path in rowpaths]
    for path,checkpoint,rows in zip(rowpaths,paths,references):
        meta=json.loads(Path(path).with_suffix('.report.json').read_text())
        if source.keys()!=rows.keys() or meta['input_sha256']!=sha256_file(a.input) or Path(meta['checkpoint']).resolve()!=Path(checkpoint).resolve():
            raise SystemExit('Saved reference input or checkpoint mismatch')
    device=torch.device('cuda'); loaded=[load_codec(a.config,path,device) for path in paths]
    cfg=loaded[0][0]; models=[v[1] for v in loaded]
    tok=load_base_tokenizer(cfg.tokenizer); eos,pad=int(tok.eos_token_id),int(tok.pad_token_id); context=int(cfg.model.context_length)
    rows=list(source.values()); rows=rows[:a.limit] if a.limit else rows
    if not rows: raise SystemExit('Empty input')
    variants=('control','mix01','mix03','control_mix01','control_mix03','all_three')
    totals={v:{'exact':0,'correct_tokens':0,'gained_vs_control':0,'lost_vs_control':0} for v in variants}
    output=[]; valid_tokens=0; started=time.perf_counter()
    for off in range(0,len(rows),a.batch_size):
        group=rows[off:off+a.batch_size]; packed=[]
        for row in group:
            if any(ref[row['id']]['target']!=row['target'] for ref in references): raise SystemExit('Reference target mismatch')
            ids=encode_text(tok,row['target'],True)
            if len(ids)>context: raise SystemExit('Truncated input')
            packed.append(fixed_sequence(ids,context,pad,eos))
        x=torch.tensor([r[0] for r in packed],device=device,dtype=torch.long)
        mask=torch.tensor([r[1] for r in packed],device=device,dtype=torch.bool); valid_tokens+=int(mask.sum())
        codes=models[0].encode(x); latent=models[0].vq.idx_to_z_q(codes)
        logits=[m.decoder(latent).float() for m in models]
        mix={'control':logits[0], 'mix01':logits[1], 'mix03':logits[2],
             'control_mix01':(logits[0]+logits[1])*.5, 'control_mix03':(logits[0]+logits[2])*.5,
             'all_three':(logits[0]+logits[1]+logits[2])/3}
        predictions={name:value.argmax(-1) for name,value in mix.items()}
        for i,row in enumerate(group):
            scores={}; base_exact=None
            for name in variants:
                pred=predictions[name][i]; text=visible_text(tok,pred.tolist(),eos,pad); exact=text==row['target']
                if name in variants[:3] and text!=references[variants.index(name)][row['id']]['reconstructed']:
                    raise SystemExit(f'Endpoint differs from saved reconstruction: {name}/{row["id"]}')
                if base_exact is None: base_exact=exact
                r=totals[name]; r['exact']+=exact; r['correct_tokens']+=int(((pred==x[i])&mask[i]).sum())
                r['gained_vs_control']+=bool(exact and not base_exact); r['lost_vs_control']+=bool(base_exact and not exact)
                scores[name]={'exact':exact,'text':text}
            output.append({'id':row['id'],'results':scores})
        print(f'Processed {len(output)}/{len(rows)}',flush=True)
    torch.cuda.synchronize()
    for v in totals.values(): v['token_accuracy']=v['correct_tokens']/valid_tokens
    result={'examples':len(output),'valid_tokens':valid_tokens,'variants':totals,'seconds':time.perf_counter()-started,
            'input_sha256':sha256_file(a.input),'checkpoint_sha256':[sha256_file(path) for path in paths],
            'scope':'Known-input codec reconstruction. One shared frozen encoder and VQ stream; fixed averages of separately trained decoder logits.',
            'limitations':'Previously inspected datasets; fixed variants are screened on these results. Extra decoder parameters and passes; no packed-size, full runtime, fresh holdout, compiler, behavior or generator test.'}
    out.parent.mkdir(parents=True,exist_ok=True)
    with out.open('x',encoding='utf-8') as f:
        for row in output: f.write(json.dumps(row,ensure_ascii=False)+'\n')
    with report.open('x',encoding='utf-8') as f: json.dump(result,f,indent=2); f.write('\n')
    print(json.dumps(result,indent=2),flush=True)


if __name__=='__main__': main()
