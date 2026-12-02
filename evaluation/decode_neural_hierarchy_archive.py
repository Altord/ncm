"""Decode a neural hierarchy archive without access to original source text."""
import argparse
import hashlib
import json
import time
import zlib
from pathlib import Path

import torch
from omegaconf import OmegaConf
from evaluation.godot_csharp_codec_eval import _read_varint,visible_text
from evaluation.measure_neural_hierarchy_archive import _take,decode_tokens,tokenizer_fingerprint
from evaluation.train_hierarchy_predictability_probe import Probe
from training.data import encode_text,load_base_tokenizer,sha256_file


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for n in ('config','checkpoint','archive','output'): p.add_argument('--'+n,required=True)
    p.add_argument('--device',default='cuda'); p.add_argument('--limit',type=int,default=0)
    a=p.parse_args(); out=Path(a.output); report=out.with_suffix('.report.json')
    if out.exists() or report.exists(): raise SystemExit('Output exists')
    if a.limit<0: p.error('Invalid limit')
    device=torch.device(a.device)
    if device.type=='cuda' and not torch.cuda.is_available(): raise SystemExit('GPU unavailable')
    cfg=OmegaConf.load(a.config); OmegaConf.resolve(cfg); tok=load_base_tokenizer(cfg.tokenizer)
    eos,pad=int(tok.eos_token_id),int(tok.pad_token_id); vocab=int(cfg.vqvae.in_vocab_size)
    blob=Path(a.archive).read_bytes(); pos=4
    if blob[:4]!=b'HAC1': raise ValueError('Bad archive magic')
    model_id,pos=_take(blob,pos,32); tokenizer_id,pos=_take(blob,pos,32)
    if model_id!=bytes.fromhex(sha256_file(a.checkpoint)) or tokenizer_id!=tokenizer_fingerprint(tok): raise ValueError('Decoder identity differs')
    mode_id,pos=_read_varint(blob,pos); count,pos=_read_varint(blob,pos)
    if mode_id not in (0,1): raise ValueError('Invalid hierarchy mode')
    mode='causal' if mode_id==0 else 'hierarchy'
    ckpt=torch.load(a.checkpoint,map_location='cpu',weights_only=True)
    if ckpt['mode']!=mode: raise ValueError('Checkpoint mode differs')
    model=Probe(vocab,mode=mode).to(device); model.load_state_dict(ckpt['model'],strict=True); model.eval()
    if device.type=='cuda': torch.cuda.synchronize(device)
    start=time.perf_counter(); decoded=[]; requested=min(count,a.limit) if a.limit else count
    for _ in range(requested):
        record_mode,pos=_read_varint(blob,pos)
        if record_mode==1:
            size,pos=_read_varint(blob,pos); body,pos=_take(blob,pos,size); raw=zlib.decompress(body)
        elif record_mode in (0,2):
            if record_mode==0:
                size,pos=_read_varint(blob,pos); body,pos=_take(blob,pos,size); prompt=zlib.decompress(body).decode('utf-8')
                prompt_ids=encode_text(tok,prompt,False)
            else: prompt_ids=[]
            length,pos=_read_varint(blob,pos); size,pos=_read_varint(blob,pos); coded,pos=_take(blob,pos,size)
            if (record_mode==0 and not prompt_ids) or len(prompt_ids)>64 or not 1<=length<=256: raise ValueError('Invalid record lengths')
            ids=decode_tokens(model,prompt_ids,length,coded,pad,device,mode)
            raw=visible_text(tok,ids,eos,pad).encode('utf-8')
        else: raise ValueError('Invalid record mode')
        digest,pos=_take(blob,pos,32)
        if hashlib.sha256(raw).digest()!=digest: raise ValueError(f'Decoded record checksum mismatch: index {len(decoded)}')
        decoded.append(raw.decode('utf-8'))
    if requested==count and pos!=len(blob): raise ValueError('Trailing archive bytes')
    if device.type=='cuda': torch.cuda.synchronize(device)
    seconds=time.perf_counter()-start
    out.parent.mkdir(parents=True,exist_ok=True)
    with out.open('x',encoding='utf-8') as f:
        for i,text in enumerate(decoded): f.write(json.dumps({'index':i,'text':text},ensure_ascii=False)+'\n')
    result={'archive_records':count,'decoded_records':len(decoded),'checksums_verified':len(decoded),'device':str(device),
            'decode_seconds':seconds,'archive_sha256':sha256_file(a.archive),'checkpoint_sha256':sha256_file(a.checkpoint),
            'scope':'Fresh-process decode from archive, checkpoint and tokenizer only; no source records loaded.',
            'limitations':'Limited runs verify only a prefix of records. GPU numerical reproducibility across hardware/software is not guaranteed; checksums detect mismatches.'}
    with report.open('x',encoding='utf-8') as f: json.dump(result,f,indent=2); f.write('\n')
    print(json.dumps(result,indent=2),flush=True)


if __name__=='__main__': main()
