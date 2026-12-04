"""Save deterministic VQ streams and check them against existing codec reconstructions."""
import argparse
import json
from pathlib import Path

import torch
from evaluation.codec_index_search import score
from evaluation.codec_latent_refiner_screen import load_codec
from evaluation.ensemble_codec_methods import load_rows
from evaluation.godot_csharp_codec_eval import visible_text
from training.data import encode_text, fixed_sequence, load_base_tokenizer, sha256_file


@torch.inference_mode()
def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('config','checkpoint','input','baseline','output'): p.add_argument('--'+name,required=True)
    p.add_argument('--batch-size',type=int,default=8); a=p.parse_args()
    out=Path(a.output); report=out.with_suffix('.report.json')
    if out.exists() or report.exists(): raise SystemExit('Output exists')
    if a.batch_size<1 or not torch.cuda.is_available(): raise SystemExit('Invalid batch size or GPU unavailable')
    source,baseline=load_rows(a.input),load_rows(a.baseline); meta=json.loads(Path(a.baseline).with_suffix('.report.json').read_text())
    if source.keys()!=baseline.keys() or meta['input_sha256']!=sha256_file(a.input) or Path(meta['checkpoint']).resolve()!=Path(a.checkpoint).resolve():
        raise SystemExit('Baseline input or checkpoint mismatch')
    device=torch.device('cuda'); cfg,model=load_codec(a.config,a.checkpoint,device)
    tok=load_base_tokenizer(cfg.tokenizer); eos,pad=int(tok.eos_token_id),int(tok.pad_token_id); context=int(cfg.model.context_length)
    rows=list(source.values()); output=[]
    for start in range(0,len(rows),a.batch_size):
        group=rows[start:start+a.batch_size]; packed=[]
        for row in group:
            if baseline[row['id']]['target']!=row['target']: raise SystemExit('Target mismatch')
            ids=encode_text(tok,row['target'],True)
            if len(ids)>context: raise SystemExit('Truncated input')
            packed.append(fixed_sequence(ids,context,pad,eos))
        x=torch.tensor([r[0] for r in packed],device=device,dtype=torch.long)
        mask=torch.tensor([r[1] for r in packed],device=device,dtype=torch.bool)
        codes=model.encode(x); logits=model.decode(codes); errors,_=score(logits,x,mask)
        for i,row in enumerate(group):
            text=visible_text(tok,logits[i].argmax(-1).tolist(),eos,pad)
            if text!=baseline[row['id']]['reconstructed']: raise SystemExit(f'Baseline reconstruction mismatch: {row["id"]}')
            output.append({'id':row['id'],'selected':text,'selected_exact':text==row['target'],
                           'selected_token_errors':int(errors[i]),'offset':0,'codes':codes[i].tolist()})
        print(f'Encoded {len(output)}/{len(rows)}',flush=True)
    result={'examples':len(output),'selected_exact':sum(r['selected_exact'] for r in output),
            'selected_token_errors':sum(r['selected_token_errors'] for r in output),
            'input_sha256':sha256_file(a.input),'codec_sha256':sha256_file(a.checkpoint),
            'scope':'Direct known-input VQ encoding with no search; each decoded text checked against the saved baseline.',
            'limitations':'Reused development data; full VQ indices and original input required at encoding. No generation or behavioral test.'}
    out.parent.mkdir(parents=True,exist_ok=True)
    with out.open('x',encoding='utf-8') as f:
        for row in output: f.write(json.dumps(row,ensure_ascii=False)+'\n')
    with report.open('x',encoding='utf-8') as f: json.dump(result,f,indent=2); f.write('\n')
    print(json.dumps(result,indent=2),flush=True)


if __name__=='__main__': main()
