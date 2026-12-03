"""Measure whether saved VQ streams survive latent decode and re-quantization."""
import argparse
import json
import time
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
    for name in ('config','checkpoint','input','search','output'): p.add_argument('--'+name,required=True)
    a=p.parse_args(); out=Path(a.output); report=out.with_suffix('.report.json')
    if out.exists() or report.exists(): raise SystemExit('Output exists')
    source,search=load_rows(a.input),load_rows(a.search)
    meta=json.loads(Path(a.search).with_suffix('.report.json').read_text())
    if source.keys()!=search.keys() or meta['input_sha256']!=sha256_file(a.input) or meta['codec_sha256']!=sha256_file(a.checkpoint):
        raise SystemExit('Search provenance mismatch')
    if not torch.cuda.is_available(): raise SystemExit('GPU unavailable')
    device=torch.device('cuda'); cfg,model=load_codec(a.config,a.checkpoint,device)
    tok=load_base_tokenizer(cfg.tokenizer); eos,pad=int(tok.eos_token_id),int(tok.pad_token_id)
    length=int(cfg.model.context_length); output=[]; started=time.perf_counter()
    for key,row in source.items():
        saved=search[key]; ids=encode_text(tok,row['target'],True); offset=int(saved.get('offset',0))
        if offset<0 or offset+len(ids)>length: raise SystemExit('Invalid offset or truncated target')
        packed,valid=fixed_sequence(ids,length,pad,eos)
        x=torch.tensor([packed],device=device,dtype=torch.long); mask=torch.tensor([valid],device=device,dtype=torch.bool)
        if offset:
            n=int(mask.sum()); shifted=torch.full_like(x,pad); shifted[:,offset:offset+n]=x[:,:n]
            shifted_mask=torch.zeros_like(mask); shifted_mask[:,offset:offset+n]=True; x,mask=shifted,shifted_mask
        codes=torch.tensor([saved['codes']],device=device,dtype=torch.long)
        original_logits=model.decode(codes); original=visible_text(tok,original_logits[0].argmax(-1)[offset:].tolist(),eos,pad)
        if original!=saved['selected']: raise SystemExit(f'Saved prediction mismatch: {key}')
        latent=model.vq.idx_to_z_q(codes); recodes=model.vq.z_to_idx(latent); reconstructed=model.vq.idx_to_z_q(recodes)
        reprojection_logits=model.decode(recodes); reprojection=visible_text(tok,reprojection_logits[0].argmax(-1)[offset:].tolist(),eos,pad)
        before,_=score(original_logits,x,mask); after,_=score(reprojection_logits,x,mask)
        output.append({'id':key,'indices':codes.numel(),'changed_indices':int((codes!=recodes).sum()),
                       'latent_rmse':float((latent-reconstructed).float().square().mean().sqrt()),
                       'text_preserved':original==reprojection,'original_exact':original==row['target'],
                       'reprojected_exact':reprojection==row['target'],
                       'original_errors':int(before[0]),'reprojected_errors':int(after[0])})
        if len(output)%16==0 or len(output)==len(source): print(f'Processed {len(output)}/{len(source)}',flush=True)
    result={'examples':len(output),'indices':sum(x['indices'] for x in output),
            'changed_indices':sum(x['changed_indices'] for x in output),
            'identical_index_streams':sum(x['changed_indices']==0 for x in output),
            'text_preserved':sum(x['text_preserved'] for x in output),
            'original_exact':sum(x['original_exact'] for x in output),'reprojected_exact':sum(x['reprojected_exact'] for x in output),
            'original_errors':sum(x['original_errors'] for x in output),'reprojected_errors':sum(x['reprojected_errors'] for x in output),
            'mean_latent_rmse':sum(x['latent_rmse'] for x in output)/len(output),'seconds':time.perf_counter()-started,
            'input_sha256':sha256_file(a.input),'codec_sha256':sha256_file(a.checkpoint),'search_sha256':sha256_file(a.search),
            'scope':'Frozen VQ diagnostic: decode saved known-input searched indices to latents, re-quantize, and compare reconstructed text.',
            'limitations':'This characterizes one model and reused data; re-encoding is not required for ordinary decoding. No generator, compilation or behavioral test.'}
    out.parent.mkdir(parents=True,exist_ok=True)
    with out.open('x',encoding='utf-8') as f:
        for row in output: f.write(json.dumps(row)+'\n')
    with report.open('x',encoding='utf-8') as f: json.dump(result,f,indent=2); f.write('\n')
    print(json.dumps(result,indent=2),flush=True)


if __name__=='__main__': main()
