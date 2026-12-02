"""Measure a known-input exact codec using adaptive prefixes of a saved VQ stream.

Every record carries a token-correction stream. The original text is needed by
the encoder to select and construct that stream; the decoder uses only the
archive, fixed checkpoint, tokenizer and configuration.
"""
import argparse
from collections import Counter
import json
import math
import time
import zlib
from pathlib import Path

import torch
from evaluation.codec_latent_refiner_screen import load_codec
from evaluation.ensemble_codec_methods import load_rows
from evaluation.godot_csharp_codec_eval import (_read_varint,_varint,apply_exact_residual,exact_residual,
                                                pack_codes,unpack_codes,visible_text)
from training.data import encode_text,load_base_tokenizer,sha256_file


def level_widths(vq):
    return [[max(1,math.ceil(math.log2(int(size))))]*int(count)
            for count,size in zip(vq.levels,vq.vqvae_vocab_sizes)]


def make_record(level,offset,length,packed,residual):
    return (_varint(0)+_varint(level)+_varint(offset)+_varint(length)+_varint(len(packed))+packed
            +_varint(len(residual))+residual)


def fallback_record(raw):
    compressed=zlib.compress(raw)
    return _varint(1)+_varint(len(compressed))+compressed


def select_guarded(choices):
    """Smallest exact archive record without increasing full-stream token errors."""
    full_errors=choices[-1][4]
    return min((c for c in choices if c[4]<=full_errors),key=lambda x:(x[0],x[1]))


@torch.no_grad()
def partial_latents(vq,indices,endpoints):
    result={}; start=0; length=int(vq.levels[-1]); z=None
    for i,count in enumerate(vq.levels):
        count=int(count); emb=vq.embeddings[i](indices[:,start:start+count]); start+=count
        if i!=len(vq.levels)-1: emb=vq._up_to_full(emb,i,length)
        component=vq._apply_quant_resi(emb,i)
        if z is None: z=torch.zeros_like(component)
        z=z+component
        if i+1 in endpoints: result[i+1]=z.clone()
        if i+1>=max(endpoints): break
    return result


def decode_archive(blob,model,tok,widths,eos,pad,device,context):
    if blob[:4]!=b'APV1': raise ValueError('Invalid archive magic')
    count,pos=_read_varint(blob,4); decoded=[]
    with torch.inference_mode():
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
            if rsize>len(blob)-pos: raise ValueError('Truncated correction')
            residual=blob[pos:pos+rsize]; pos+=rsize
            # Append any valid placeholder indices; partial_latents only reads prefix levels.
            full_count=sum(len(group) for group in widths)
            codes=torch.tensor([indices+[0]*(full_count-len(indices))],device=device,dtype=torch.long)
            latent=partial_latents(model.vq,codes,{level})[level]
            predicted=model.decoder(latent).argmax(-1)[0,offset:offset+length].tolist()
            corrected=apply_exact_residual(predicted,residual)
            decoded.append(visible_text(tok,corrected,eos,pad).encode('utf-8'))
    if pos!=len(blob): raise ValueError('Trailing archive data')
    return decoded


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for n in ('config','checkpoint','input','search','output'): p.add_argument('--'+n,required=True)
    p.add_argument('--device',default='cuda'); p.add_argument('--limit',type=int,default=0)
    a=p.parse_args(); root=Path(a.output)
    files={name:root.with_suffix('.'+name) for name in ('adaptive','guarded','full','zlib','report.json')}
    if any(x.exists() for x in files.values()): raise SystemExit('Output exists')
    if a.limit<0: p.error('Invalid limit')
    source,search=load_rows(a.input),load_rows(a.search)
    meta=json.loads(Path(a.search).with_suffix('.report.json').read_text())
    if source.keys()!=search.keys() or meta['input_sha256']!=sha256_file(a.input) or meta['codec_sha256']!=sha256_file(a.checkpoint):
        raise SystemExit('Source or codec provenance differs')
    device=torch.device(a.device)
    if device.type=='cuda' and not torch.cuda.is_available(): raise SystemExit('GPU unavailable')
    cfg,model=load_codec(a.config,a.checkpoint,device); tok=load_base_tokenizer(cfg.tokenizer)
    eos,pad=int(tok.eos_token_id),int(tok.pad_token_id); context=int(cfg.model.context_length)
    widths=level_widths(model.vq); total_levels=len(widths)
    if total_levels!=64: raise SystemExit('Expected 64-level reference codec')
    endpoints=(1,4,8,16,32,48,64); rows=list(source.items())[:a.limit or None]
    adaptive=bytearray(b'APV1'+_varint(len(rows))); guarded=bytearray(b'APV1'+_varint(len(rows))); full=bytearray(b'APV1'+_varint(len(rows)))
    zlib_archive=bytearray(b'ZLB1'+_varint(len(rows)))
    counts=Counter(); guarded_counts=Counter(); corrected_tokens=Counter(); correction_bytes=Counter(); raw_exact=Counter()
    vq_positions=Counter(); vq_bytes=Counter(); source_bytes=0; fallback=0
    if device.type=='cuda': torch.cuda.synchronize(device)
    start=time.perf_counter()
    with torch.inference_mode():
        for idx,(key,row) in enumerate(rows,1):
            text=row['target']; raw=text.encode('utf-8'); source_bytes+=len(raw)
            compressed=zlib.compress(raw); zlib_archive.extend(_varint(len(compressed))); zlib_archive.extend(compressed)
            ids=encode_text(tok,text,True); saved=search[key]; offset=int(saved.get('offset',0))
            if not ids or len(ids)+offset>context or offset<0 or visible_text(tok,ids,eos,pad)!=text:
                rec=fallback_record(raw); adaptive.extend(rec); guarded.extend(rec); full.extend(rec); fallback+=1; continue
            codes=saved['codes']; widths_flat=[w for group in widths for w in group]
            if len(codes)!=len(widths_flat): raise SystemExit(f'Index count differs: {key}')
            tensor=torch.tensor([codes],device=device,dtype=torch.long)
            latents=partial_latents(model.vq,tensor,set(endpoints))
            original=model.decode(tensor).argmax(-1)[0,offset:offset+len(ids)].tolist()
            if visible_text(tok,original,eos,pad)!=saved['selected']: raise SystemExit(f'Saved decode differs: {key}')
            choices=[]
            for level in endpoints:
                pred=model.decoder(latents[level]).argmax(-1)[0,offset:offset+len(ids)].tolist()
                if level==64 and pred!=original: raise SystemExit(f'Full-level decode differs: {key}')
                residual=exact_residual(ids,pred)
                if visible_text(tok,apply_exact_residual(pred,residual),eos,pad)!=text: raise SystemExit(f'Correction failed: {key}')
                active=sum(len(g) for g in widths[:level]); packed=pack_codes(codes[:active],widths_flat[:active])
                record=make_record(level,offset,len(ids),packed,residual)
                choices.append((len(record),level,record,residual,sum(x!=y for x,y in zip(ids,pred)),visible_text(tok,pred,eos,pad)==text,active,len(packed)))
            best=min(choices,key=lambda x:(x[0],x[1])); guard=select_guarded(choices); alllevels=choices[-1]
            adaptive.extend(best[2]); guarded.extend(guard[2]); full.extend(alllevels[2]); counts[str(best[1])]+=1; guarded_counts[str(guard[1])]+=1
            for name,choice in (('adaptive',best),('guarded',guard),('full',alllevels)):
                correction_bytes[name]+=len(choice[3]); corrected_tokens[name]+=choice[4]; raw_exact[name]+=choice[5]
                vq_positions[name]+=choice[6]; vq_bytes[name]+=choice[7]
            if idx%16==0 or idx==len(rows): print(f'Processed {idx}/{len(rows)}',flush=True)
    if device.type=='cuda': torch.cuda.synchronize(device)
    encode_seconds=time.perf_counter()-start
    root.parent.mkdir(parents=True,exist_ok=True)
    for name,blob in (('adaptive',adaptive),('guarded',guarded),('full',full),('zlib',zlib_archive)):
        with files[name].open('xb') as f: f.write(blob)
    results={}
    for name in ('adaptive','guarded','full'):
        blob=files[name].read_bytes()
        if device.type=='cuda': torch.cuda.synchronize(device)
        start=time.perf_counter(); decoded=decode_archive(blob,model,tok,widths,eos,pad,device,context)
        if device.type=='cuda': torch.cuda.synchronize(device)
        seconds=time.perf_counter()-start
        exact=sum(b==row['target'].encode('utf-8') for b,(_,row) in zip(decoded,rows))
        if len(decoded)!=len(rows) or exact!=len(rows): raise AssertionError('Archive did not restore all bytes')
        results[name]={'bytes':len(blob),'ratio':len(blob)/max(1,source_bytes),'byte_exact':exact,
                       'raw_decoder_exact':raw_exact[name],'correction_bytes':correction_bytes[name],
                       'corrected_tokens':corrected_tokens[name],'vq_indices':vq_positions[name],
                       'vq_payload_bytes':vq_bytes[name],'decode_seconds':seconds}
    # Verify the fully framed conventional baseline without source access.
    zb=files['zlib'].read_bytes(); count,pos=_read_varint(zb,4); decoded=[]
    if zb[:4]!=b'ZLB1': raise ValueError('Invalid zlib archive')
    for _ in range(count):
        size,pos=_read_varint(zb,pos)
        if size>len(zb)-pos: raise ValueError('Truncated zlib archive')
        decoded.append(zlib.decompress(zb[pos:pos+size])); pos+=size
    if pos!=len(zb) or count!=len(rows) or any(x!=r['target'].encode('utf-8') for x,(_,r) in zip(decoded,rows)):
        raise AssertionError('Zlib archive failed')
    report={'examples':len(rows),'source_bytes':source_bytes,'results':results,'zlib_bytes':len(zb),
            'adaptive_levels':dict(counts),'guarded_levels':dict(guarded_counts),'fallback_records':fallback,'candidate_levels':list(endpoints),
            'encoder_candidate_seconds':encode_seconds,'input_sha256':sha256_file(a.input),'search_sha256':sha256_file(a.search),
            'checkpoint_sha256':sha256_file(a.checkpoint),
            'scope':'Known-input encoder tests prefixes of one saved 64-level VQ stream and stores exact token corrections; guarded selection cannot increase per-record token errors versus all 64 levels; decoder receives archive only.',
            'limitations':'The correction stream requires original text at encoding and cannot fix unknown generated targets. Prefix selection evaluates seven decodes and occurs after the expensive saved search; timing excludes search, model loading and file I/O. Shared model/tokenizer/config and record IDs excluded. Previously used datasets; no generation or behavior test.'}
    with files['report.json'].open('x',encoding='utf-8') as f: json.dump(report,f,indent=2); f.write('\n')
    print(json.dumps(report,indent=2),flush=True)


if __name__=='__main__': main()
