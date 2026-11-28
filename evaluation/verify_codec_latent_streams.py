"""Independently decode saved latent-search VQ streams and score exact text."""
import argparse
import json
from pathlib import Path
import torch
from evaluation.codec_latent_refiner_screen import load_codec
from evaluation.ensemble_codec_methods import load_rows
from evaluation.godot_csharp_codec_eval import visible_text
from training.data import load_base_tokenizer, sha256_file


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('config','checkpoint','input','search','output'): p.add_argument('--'+name,required=True)
    p.add_argument('--device',default='cuda'); args=p.parse_args(); out=Path(args.output)
    if out.exists(): raise SystemExit('Output exists')
    source,search=load_rows(args.input),load_rows(args.search)
    meta=json.loads(Path(args.search).with_suffix('.report.json').read_text())
    if (source.keys()!=search.keys() or meta['input_sha256']!=sha256_file(args.input)
        or meta['codec_sha256']!=sha256_file(args.checkpoint)): raise SystemExit('Input or codec provenance differs')
    device=torch.device(args.device)
    if device.type=='cuda' and not torch.cuda.is_available(): raise SystemExit('GPU unavailable')
    cfg,model=load_codec(args.config,args.checkpoint,device); tok=load_base_tokenizer(cfg.tokenizer)
    eos,pad=int(tok.eos_token_id),int(tok.pad_token_id); total=sum(int(n) for n in model.vq.levels)
    exact=matches_saved=0; offsets={}
    with torch.inference_mode():
        for key,row in source.items():
            saved=search[key]; offset=int(saved.get('offset',0)); indices=saved['codes']
            if len(indices)!=total or not 0<=offset<int(cfg.model.context_length): raise SystemExit(f'Invalid stream: {key}')
            pred=model.decode(torch.tensor([indices],device=device,dtype=torch.long)).argmax(-1)[0,offset:]
            text=visible_text(tok,pred.tolist(),eos,pad)
            matches_saved+=text==saved['selected']; exact+=text==row['target']
            offsets[str(offset)]=offsets.get(str(offset),0)+1
    report={'examples':len(source),'saved_text_matches':matches_saved,'byte_exact':exact,'indices_per_example':total,'offset_counts':offsets,
            'input_sha256':sha256_file(args.input),'search_sha256':sha256_file(args.search),'checkpoint_sha256':sha256_file(args.checkpoint),
            'scope':'Independent VQ decode of saved encoder-selected streams; target text used only to score decoded text.',
            'limitations':'Original was required during encoder optimization. Reused stress set; offset metadata, model and length handling needed. Not generation.'}
    out.parent.mkdir(parents=True,exist_ok=True)
    with out.open('x',encoding='utf-8') as f: json.dump(report,f,indent=2); f.write('\n')
    print(json.dumps(report,indent=2),flush=True)


if __name__=='__main__': main()
