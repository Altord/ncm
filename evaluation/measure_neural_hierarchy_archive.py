"""Losslessly arithmetic-code known source tokens with a hierarchy predictor.

This experimental codec stores the prompt and target length. The decoder uses
only the archive plus the fixed model/tokenizer; source text scores verification.
The model is a small base-token probe, not the 64-level NCM VQ model.
"""
import argparse
from collections import Counter
import hashlib
import json
import time
import zlib
from pathlib import Path

import numpy as np
import torch
from omegaconf import OmegaConf
from evaluation.arithmetic32 import Decoder,Encoder
from evaluation.evaluate_hierarchy_free_running import generation_schedule
from evaluation.godot_csharp_codec_eval import _read_varint,_varint,visible_text
from evaluation.train_hierarchy_predictability_probe import Probe
from training.data import encode_text,load_base_tokenizer,sha256_file

TOTAL=1<<20


def cumulative_from_logits(logits):
    values=np.asarray(logits,dtype=np.float64)
    if values.ndim!=1 or not np.isfinite(values).all() or len(values)>=TOTAL: raise ValueError('Invalid logits')
    probs=np.exp(values-values.max()); probs/=probs.sum()
    counts=np.floor(probs*(TOTAL-len(probs))).astype(np.int64)+1
    remaining=TOTAL-int(counts.sum())
    if remaining<0: raise ValueError('Frequency total exceeded')
    counts[int(np.argmax(values))]+=remaining
    cumulative=np.empty(len(counts)+1,dtype=np.int64); cumulative[0]=0
    np.cumsum(counts,out=cumulative[1:])
    if cumulative[-1]!=TOTAL or (counts<=0).any(): raise ValueError('Invalid frequency table')
    return cumulative


def tokenizer_fingerprint(tok):
    hf=tok.hf_tokenizer
    raw=hf.backend_tokenizer.to_str().encode('utf-8')
    extras=json.dumps({'eos':tok.eos_token_id,'pad':tok.pad_token_id,'model_id':tok.model_id},sort_keys=True).encode()
    return hashlib.sha256(raw+b'\0'+extras).digest()


def _take(blob,pos,size):
    if size>len(blob)-pos: raise ValueError('Truncated archive')
    return blob[pos:pos+size],pos+size


@torch.inference_mode()
def encode_tokens(model,prompt_ids,truth,pad,device,mode):
    plen=64; n=256; length=len(truth)
    q=torch.tensor([prompt_ids+[pad]*(plen-len(prompt_ids))],device=device,dtype=torch.long)
    qm=torch.tensor([[1]*len(prompt_ids)+[0]*(plen-len(prompt_ids))],device=device,dtype=torch.bool)
    valid=torch.tensor([[1]*length+[0]*(n-length)],device=device,dtype=torch.bool)
    context=torch.full((1,n),pad,device=device,dtype=torch.long); coder=Encoder(); calls=0
    for group in generation_schedule(n,mode):
        active=[i for i in group if i<length]
        if not active: continue
        positions=torch.tensor(active,device=device,dtype=torch.long)
        logits=model(q,qm,context,valid,query_positions=positions)[0].float().cpu().numpy(); calls+=1
        for index,position in enumerate(active): coder.encode(cumulative_from_logits(logits[index]),truth[position])
        context[:,positions]=torch.tensor([[truth[i] for i in active]],device=device)
    return coder.finish(),calls


@torch.inference_mode()
def decode_tokens(model,prompt_ids,length,payload,pad,device,mode):
    plen=64; n=256
    q=torch.tensor([prompt_ids+[pad]*(plen-len(prompt_ids))],device=device,dtype=torch.long)
    qm=torch.tensor([[1]*len(prompt_ids)+[0]*(plen-len(prompt_ids))],device=device,dtype=torch.bool)
    valid=torch.tensor([[1]*length+[0]*(n-length)],device=device,dtype=torch.bool)
    context=torch.full((1,n),pad,device=device,dtype=torch.long); coder=Decoder(payload)
    for group in generation_schedule(n,mode):
        active=[i for i in group if i<length]
        if not active: continue
        positions=torch.tensor(active,device=device,dtype=torch.long)
        logits=model(q,qm,context,valid,query_positions=positions)[0].float().cpu().numpy()
        decoded=[coder.decode(cumulative_from_logits(logits[i])) for i in range(len(active))]
        context[:,positions]=torch.tensor([decoded],device=device)
    return context[0,:length].tolist()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for n in ('config','input','checkpoint','training-report','output','mode'): p.add_argument('--'+n,required=True)
    p.add_argument('--device',default='cuda'); p.add_argument('--limit',type=int,default=0)
    p.add_argument('--omit-prompt',action='store_true',help='Encode with an empty prompt; archive stores no prompt for coded records.')
    a=p.parse_args(); root=Path(a.output); files={k:root.with_suffix('.'+k) for k in ('hac','zlib','report.json')}
    if any(p.exists() for p in files.values()): raise SystemExit('Output exists')
    if a.mode not in ('causal','hierarchy') or a.limit<0: p.error('Invalid mode or limit')
    device=torch.device(a.device)
    if device.type=='cuda' and not torch.cuda.is_available(): raise SystemExit('GPU unavailable')
    cfg=OmegaConf.load(a.config); OmegaConf.resolve(cfg); tok=load_base_tokenizer(cfg.tokenizer)
    eos,pad=int(tok.eos_token_id),int(tok.pad_token_id); vocab=int(cfg.vqvae.in_vocab_size)
    meta=json.loads(Path(a.training_report).read_text()); checkpoint_hash=sha256_file(a.checkpoint)
    if meta['checkpoint_sha256']!=checkpoint_hash: raise SystemExit('Checkpoint hash differs')
    checkpoint=torch.load(a.checkpoint,map_location='cpu',weights_only=True)
    if checkpoint['mode']!=a.mode: raise SystemExit('Checkpoint mode differs')
    model=Probe(vocab,mode=a.mode).to(device); model.load_state_dict(checkpoint['model'],strict=True); model.eval()
    rows=[]; seen=set()
    for line in Path(a.input).read_text(encoding='utf-8').splitlines():
        if not line.strip(): continue
        row=json.loads(line)
        if row['id'] in seen: raise SystemExit('Duplicate IDs')
        seen.add(row['id']); rows.append(row)
        if a.limit and len(rows)>=a.limit: break
    if not rows: raise SystemExit('Empty input')
    fingerprint=tokenizer_fingerprint(tok); mode_id=0 if a.mode=='causal' else 1
    archive=bytearray(b'HAC1'+bytes.fromhex(checkpoint_hash)+fingerprint+_varint(mode_id)+_varint(len(rows)))
    baseline=bytearray(b'ZLB2'+_varint(len(rows))); source_bytes=prompt_bytes=compressed_prompts=arithmetic_bytes=fallback=calls=0
    fallback_reasons=Counter()
    if device.type=='cuda': torch.cuda.synchronize(device)
    started=time.perf_counter()
    for idx,row in enumerate(rows,1):
        raw=row['target'].encode('utf-8'); source_bytes+=len(raw); digest=hashlib.sha256(raw).digest(); z=zlib.compress(raw)
        baseline.extend(_varint(len(z))); baseline.extend(z); baseline.extend(digest)
        prompt='' if a.omit_prompt else row['prompt']; prompt_raw=prompt.encode('utf-8')
        prompt_ids=[] if a.omit_prompt else encode_text(tok,prompt,False); truth=encode_text(tok,row['target'],True)
        reason=None
        if not truth or len(truth)>256: reason='target_length'
        elif not a.omit_prompt and (not prompt_ids or len(prompt_ids)>64): reason='prompt_length'
        elif any(x<0 or x>=vocab for x in prompt_ids+truth): reason='token_out_of_vocab'
        elif visible_text(tok,truth,eos,pad)!=row['target']: reason='tokenizer_not_byte_exact'
        if reason:
            archive.extend(_varint(1)); archive.extend(_varint(len(z))); archive.extend(z); archive.extend(digest); fallback+=1
            fallback_reasons[reason]+=1
        else:
            body,num_calls=encode_tokens(model,prompt_ids,truth,pad,device,a.mode); calls+=num_calls
            if a.omit_prompt:
                archive.extend(_varint(2))
            else:
                compressed=zlib.compress(prompt_raw); archive.extend(_varint(0)); archive.extend(_varint(len(compressed))); archive.extend(compressed)
                prompt_bytes+=len(prompt_raw); compressed_prompts+=len(compressed)
            archive.extend(_varint(len(truth))); archive.extend(_varint(len(body))); archive.extend(body); archive.extend(digest)
            arithmetic_bytes+=len(body)
        if idx%16==0 or idx==len(rows): print(f'Encoded {idx}/{len(rows)}',flush=True)
    if device.type=='cuda': torch.cuda.synchronize(device)
    encode_seconds=time.perf_counter()-started
    root.parent.mkdir(parents=True,exist_ok=True)
    for name,blob in (('hac',archive),('zlib',baseline)):
        with files[name].open('xb') as f: f.write(blob)
    # Independently decode the persisted archive; no source tokens are supplied.
    blob=files['hac'].read_bytes(); pos=4
    if blob[:4]!=b'HAC1': raise ValueError('Bad archive magic')
    model_id,pos=_take(blob,pos,32); tokenizer_id,pos=_take(blob,pos,32)
    if model_id!=bytes.fromhex(checkpoint_hash) or tokenizer_id!=fingerprint: raise ValueError('Decoder identity differs')
    stored_mode,pos=_read_varint(blob,pos); count,pos=_read_varint(blob,pos)
    if stored_mode!=mode_id or count!=len(rows): raise ValueError('Archive metadata differs')
    if device.type=='cuda': torch.cuda.synchronize(device)
    started=time.perf_counter(); decoded=[]
    for _ in range(count):
        record_mode,pos=_read_varint(blob,pos)
        if record_mode==1:
            size,pos=_read_varint(blob,pos); body,pos=_take(blob,pos,size); raw=zlib.decompress(body)
        elif record_mode in (0,2):
            if record_mode==0:
                size,pos=_read_varint(blob,pos); body,pos=_take(blob,pos,size); prompt=zlib.decompress(body).decode('utf-8')
                prompt_ids=encode_text(tok,prompt,False)
            else:
                prompt_ids=[]
            length,pos=_read_varint(blob,pos); size,pos=_read_varint(blob,pos); coded,pos=_take(blob,pos,size)
            if (record_mode==0 and not prompt_ids) or len(prompt_ids)>64 or not 1<=length<=256: raise ValueError('Invalid record lengths')
            ids=decode_tokens(model,prompt_ids,length,coded,pad,device,a.mode)
            raw=visible_text(tok,ids,eos,pad).encode('utf-8')
        else: raise ValueError('Invalid record mode')
        digest,pos=_take(blob,pos,32)
        if hashlib.sha256(raw).digest()!=digest: raise ValueError('Decoded record checksum mismatch')
        decoded.append(raw)
    if device.type=='cuda': torch.cuda.synchronize(device)
    decode_seconds=time.perf_counter()-started
    if pos!=len(blob) or any(raw!=row['target'].encode('utf-8') for raw,row in zip(decoded,rows)): raise AssertionError('Archive mismatch')
    zb=files['zlib'].read_bytes(); pos=4
    if zb[:4]!=b'ZLB2': raise ValueError('Bad zlib magic')
    count,pos=_read_varint(zb,pos); zdecoded=[]
    for _ in range(count):
        size,pos=_read_varint(zb,pos); body,pos=_take(zb,pos,size); raw=zlib.decompress(body); digest,pos=_take(zb,pos,32)
        if hashlib.sha256(raw).digest()!=digest: raise ValueError('Zlib checksum mismatch')
        zdecoded.append(raw)
    if count!=len(rows) or pos!=len(zb) or any(x!=r['target'].encode('utf-8') for x,r in zip(zdecoded,rows)): raise AssertionError('Zlib mismatch')
    report={'examples':len(rows),'byte_exact':len(decoded),'source_utf8_bytes':source_bytes,'archive_bytes':len(blob),
            'archive_to_input_ratio':len(blob)/max(1,source_bytes),'framed_checksummed_zlib_bytes':len(zb),
            'arithmetic_bytes':arithmetic_bytes,'prompt_utf8_bytes':prompt_bytes,'compressed_prompt_bytes':compressed_prompts,
            'fallback_records':fallback,'fallback_reasons':dict(fallback_reasons),'omit_prompt':a.omit_prompt,
            'forward_calls_encode':calls,'encode_seconds':encode_seconds,'decode_seconds':decode_seconds,
            'mode':a.mode,'checkpoint_sha256':checkpoint_hash,'checkpoint_bytes':Path(a.checkpoint).stat().st_size,
            'tokenizer_fingerprint':fingerprint.hex(),'input_sha256':sha256_file(a.input),
            'scope':'Lossless arithmetic coding of known source tokens using the saved token hierarchy predictor; lengths and checksums are stored, and prompts are stored only when supplied.',
            'limitations':'Not an NCM VQ model or a free-running generator test. If used, prompts are synthetic target-derived signatures and included in the archive; empty-prompt inference is out of distribution for this checkpoint. Shared model/tokenizer excluded; checkpoint size reported. GPU logits and integer CDF must match exactly across encode/decode; only same-environment verification. Previously used dataset; per-record IDs excluded. Encoding includes zlib baseline and tokenization, not model load or disk I/O.'}
    with files['report.json'].open('x',encoding='utf-8') as f: json.dump(report,f,indent=2); f.write('\n')
    print(json.dumps(report,indent=2),flush=True)


if __name__=='__main__': main()
