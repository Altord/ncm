"""Measure exact known-input archives using VQ logits, token ranks and escapes."""
import argparse
from collections import Counter
import json
import time
import zlib
from pathlib import Path

import torch
from evaluation.codec_latent_refiner_screen import load_codec
from evaluation.ensemble_codec_methods import load_rows
from evaluation.godot_csharp_codec_eval import _read_varint,_varint,pack_codes,unpack_codes,visible_text
from evaluation.measure_adaptive_vq_exact import level_widths,partial_latents
from training.data import encode_text,load_base_tokenizer,sha256_file


def encode_ranks(truth,topk):
    if len(truth)!=len(topk): raise ValueError('Token count differs')
    raw=bytearray(); hits=0; top1=0
    for token,choices in zip(truth,topk):
        try:
            rank=choices.index(token)
        except ValueError:
            raw.append(255); raw.extend(_varint(token))
        else:
            if rank>=255: raise ValueError('Rank exceeds byte format')
            raw.append(rank); hits+=1; top1+=rank==0
    return bytes(raw),hits,top1


def decode_ranks(raw,topk,vocab):
    result=[]; pos=0
    for choices in topk:
        if pos>=len(raw): raise ValueError('Truncated rank stream')
        rank=raw[pos]; pos+=1
        if rank==255:
            token,pos=_read_varint(raw,pos)
            if token>=vocab: raise ValueError('Invalid escaped token')
        else:
            if rank>=len(choices): raise ValueError('Invalid token rank')
            token=choices[rank]
        result.append(token)
    if pos!=len(raw): raise ValueError('Trailing rank data')
    return result


def make_record(level,offset,length,packed,rank_stream):
    compressed=zlib.compress(rank_stream)
    return (_varint(0)+_varint(level)+_varint(offset)+_varint(length)+_varint(len(packed))+packed
            +_varint(len(compressed))+compressed),len(compressed)


@torch.no_grad()
def decode_archive(blob,model,tok,widths,eos,pad,device,context,top_k):
    if blob[:4]!=b'RKV1': raise ValueError('Invalid archive magic')
    count,pos=_read_varint(blob,4); decoded=[]
    for _ in range(count):
        mode,pos=_read_varint(blob,pos)
        if mode==1:
            size,pos=_read_varint(blob,pos)
            if size>len(blob)-pos: raise ValueError('Truncated fallback')
            decoded.append(zlib.decompress(blob[pos:pos+size])); pos+=size; continue
        if mode!=0: raise ValueError('Invalid record mode')
        level,pos=_read_varint(blob,pos); offset,pos=_read_varint(blob,pos); length,pos=_read_varint(blob,pos)
        size,pos=_read_varint(blob,pos)
        if not 1<=level<=len(widths) or offset+length>context or size>len(blob)-pos: raise ValueError('Invalid record')
        active=[w for group in widths[:level] for w in group]
        if size!=(sum(active)+7)//8: raise ValueError('Invalid packed length')
        indices=unpack_codes(blob[pos:pos+size],active); pos+=size
        rsize,pos=_read_varint(blob,pos)
        if rsize>len(blob)-pos: raise ValueError('Truncated rank stream')
        raw=zlib.decompress(blob[pos:pos+rsize]); pos+=rsize
        full_count=sum(map(len,widths)); codes=torch.tensor([indices+[0]*(full_count-len(indices))],device=device,dtype=torch.long)
        latent=partial_latents(model.vq,codes,{level})[level]
        logits=model.decoder(latent)[0,offset:offset+length].float()
        top=logits.topk(top_k,dim=-1).indices.tolist()
        ids=decode_ranks(raw,top,int(logits.shape[-1]))
        decoded.append(visible_text(tok,ids,eos,pad).encode('utf-8'))
    if pos!=len(blob): raise ValueError('Trailing archive data')
    return decoded


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for n in ('config','checkpoint','input','search','output'): p.add_argument('--'+n,required=True)
    p.add_argument('--device',default='cuda'); p.add_argument('--limit',type=int,default=0); p.add_argument('--top-k',type=int,default=64)
    a=p.parse_args(); root=Path(a.output)
    files={name:root.with_suffix('.'+name) for name in ('adaptive','guarded','full','zlib','report.json')}
    if any(x.exists() for x in files.values()): raise SystemExit('Output exists')
    if a.limit<0 or not 1<=a.top_k<=254: p.error('Invalid limit or top-k')
    source,search=load_rows(a.input),load_rows(a.search); meta=json.loads(Path(a.search).with_suffix('.report.json').read_text())
    if source.keys()!=search.keys() or meta['input_sha256']!=sha256_file(a.input) or meta['codec_sha256']!=sha256_file(a.checkpoint):
        raise SystemExit('Source or codec provenance differs')
    device=torch.device(a.device)
    if device.type=='cuda' and not torch.cuda.is_available(): raise SystemExit('GPU unavailable')
    cfg,model=load_codec(a.config,a.checkpoint,device); tok=load_base_tokenizer(cfg.tokenizer)
    eos,pad=int(tok.eos_token_id),int(tok.pad_token_id); context=int(cfg.model.context_length)
    widths=level_widths(model.vq); widths_flat=[w for group in widths for w in group]
    if len(widths)!=64 or a.top_k>int(cfg.vqvae.in_vocab_size): raise SystemExit('Unexpected codec or top-k')
    endpoints=(1,4,8,16,32,48,64); rows=list(source.items())[:a.limit or None]
    archives={name:bytearray(b'RKV1'+_varint(len(rows))) for name in ('adaptive','guarded','full')}
    zlib_archive=bytearray(b'ZLB1'+_varint(len(rows)))
    stats={name:Counter() for name in archives}; levels={name:Counter() for name in archives}; source_bytes=fallback=0
    if device.type=='cuda': torch.cuda.synchronize(device)
    started=time.perf_counter()
    with torch.inference_mode():
        for ix,(key,row) in enumerate(rows,1):
            text=row['target']; raw=text.encode('utf-8'); source_bytes+=len(raw); compressed=zlib.compress(raw)
            zlib_archive.extend(_varint(len(compressed))); zlib_archive.extend(compressed)
            ids=encode_text(tok,text,True); saved=search[key]; offset=int(saved.get('offset',0))
            if not ids or offset<0 or offset+len(ids)>context or visible_text(tok,ids,eos,pad)!=text:
                fallback+=1; record=_varint(1)+_varint(len(compressed))+compressed
                for blob in archives.values(): blob.extend(record)
                continue
            codes=saved['codes']
            if len(codes)!=len(widths_flat): raise SystemExit(f'Index count differs: {key}')
            tensor=torch.tensor([codes],device=device,dtype=torch.long); latents=partial_latents(model.vq,tensor,set(endpoints))
            full=model.decode(tensor).argmax(-1)[0,offset:offset+len(ids)].tolist()
            if visible_text(tok,full,eos,pad)!=saved['selected']: raise SystemExit(f'Saved decode differs: {key}')
            choices=[]
            for level in endpoints:
                logits=model.decoder(latents[level])[0,offset:offset+len(ids)].float()
                pred=logits.argmax(-1).tolist(); top=logits.topk(a.top_k,dim=-1).indices.tolist(); raw_rank,hits,_=encode_ranks(ids,top)
                top1=sum(x==y for x,y in zip(ids,pred))
                if level==64 and pred!=full: raise SystemExit(f'Full-level decode differs: {key}')
                if decode_ranks(raw_rank,top,int(logits.shape[-1]))!=ids: raise SystemExit('Rank round trip failed')
                active=sum(len(g) for g in widths[:level]); packed=pack_codes(codes[:active],widths_flat[:active]); record,rbytes=make_record(level,offset,len(ids),packed,raw_rank)
                choices.append({'level':level,'record':record,'hits':hits,'top1':top1,'tokens':len(ids),'vq_indices':active,'vq_bytes':len(packed),'rank_bytes':rbytes})
            alllevels=choices[-1]; minimum=lambda c:(len(c['record']),c['level'])
            selected={'adaptive':min(choices,key=minimum),'guarded':min((c for c in choices if c['top1']>=alllevels['top1']),key=minimum),'full':alllevels}
            for name,choice in selected.items():
                archives[name].extend(choice['record']); levels[name][str(choice['level'])]+=1
                for k in ('hits','top1','tokens','vq_indices','vq_bytes','rank_bytes'): stats[name][k]+=choice[k]
            if ix%16==0 or ix==len(rows): print(f'Processed {ix}/{len(rows)}',flush=True)
    if device.type=='cuda': torch.cuda.synchronize(device)
    encode_seconds=time.perf_counter()-started
    root.parent.mkdir(parents=True,exist_ok=True)
    for name,blob in (*archives.items(),('zlib',zlib_archive)):
        with files[name].open('xb') as f: f.write(blob)
    results={}
    for name in archives:
        blob=files[name].read_bytes()
        if device.type=='cuda': torch.cuda.synchronize(device)
        start=time.perf_counter(); decoded=decode_archive(blob,model,tok,widths,eos,pad,device,context,a.top_k)
        if device.type=='cuda': torch.cuda.synchronize(device)
        elapsed=time.perf_counter()-start
        exact=sum(b==r['target'].encode('utf-8') for b,(_,r) in zip(decoded,rows))
        if len(decoded)!=len(rows) or exact!=len(rows): raise AssertionError('Archive did not restore all bytes')
        results[name]={'bytes':len(blob),'ratio':len(blob)/max(1,source_bytes),'byte_exact':exact,
                       'levels':dict(levels[name]),**dict(stats[name]),'decode_seconds':elapsed}
    zb=files['zlib'].read_bytes(); count,pos=_read_varint(zb,4); zd=[]
    if zb[:4]!=b'ZLB1': raise ValueError('Invalid zlib archive')
    for _ in range(count):
        size,pos=_read_varint(zb,pos)
        if size>len(zb)-pos: raise ValueError('Truncated zlib archive')
        zd.append(zlib.decompress(zb[pos:pos+size])); pos+=size
    if pos!=len(zb) or count!=len(rows) or any(x!=r['target'].encode('utf-8') for x,(_,r) in zip(zd,rows)):
        raise AssertionError('Zlib archive failed')
    report={'examples':len(rows),'source_bytes':source_bytes,'results':results,'zlib_bytes':len(zb),'top_k':a.top_k,
            'fallback_records':fallback,'candidate_levels':list(endpoints),'encoder_candidate_seconds':encode_seconds,
            'input_sha256':sha256_file(a.input),'search_sha256':sha256_file(a.search),'checkpoint_sha256':sha256_file(a.checkpoint),
            'scope':'Known-input encoder ranks true tokens against a VQ decoder and writes a lossless rank/escape stream; full 64-level model remains available.',
            'limitations':'Rank/escape stream requires original input at encoding and is not available for unknown generated targets. Decoder logits and top-k ordering must be reproducible; only same-environment round-trip tested. Shared model/tokenizer/config and record IDs excluded. Candidate timing excludes earlier search, model loading and file I/O. Reused sets; no generator or behavior test.'}
    with files['report.json'].open('x',encoding='utf-8') as f: json.dump(report,f,indent=2); f.write('\n')
    print(json.dumps(report,indent=2),flush=True)


if __name__=='__main__': main()
