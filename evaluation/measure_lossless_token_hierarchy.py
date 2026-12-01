"""Measure a lossless multilevel base-token hierarchy as a codec baseline.

This stores the original tokens themselves; it is not a learned VQ codec or
evidence that a generator can predict the tokens. The dyadic assignment visits
each token position exactly once, in coarse-to-fine order.
"""
import argparse
import json
import math
import time
import zlib
from pathlib import Path

from omegaconf import OmegaConf
from evaluation.ensemble_codec_methods import load_rows
from evaluation.godot_csharp_codec_eval import _read_varint, _varint, pack_codes, unpack_codes, visible_text
from training.data import encode_text, load_base_tokenizer, sha256_file


def hierarchy_order(length):
    if length < 0:
        raise ValueError('Invalid token length')
    def level(position):
        x=position+1
        return (x & -x).bit_length()-1
    return sorted(range(length),key=lambda i:(-level(i),i))


def pack_hierarchy(ids,width):
    order=hierarchy_order(len(ids))
    return pack_codes([ids[i] for i in order],[width]*len(ids))


def unpack_hierarchy(payload,length,width):
    order=hierarchy_order(length)
    ordered=unpack_codes(payload,[width]*length)
    values=[0]*length
    for pos,value in zip(order,ordered): values[pos]=value
    return values


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('config','input','output'): p.add_argument('--'+name,required=True)
    args=p.parse_args(); out=Path(args.output); reportpath=out.with_suffix('.report.json'); zpath=out.with_suffix('.zlib')
    if any(x.exists() for x in (out,reportpath,zpath)): raise SystemExit('Output exists')
    cfg=OmegaConf.load(args.config); OmegaConf.resolve(cfg)
    tok=load_base_tokenizer(cfg.tokenizer); eos,pad=int(tok.eos_token_id),int(tok.pad_token_id)
    vocab_bound=max(int(tok.vocab_size),int(cfg.vqvae.in_vocab_size),eos+1,pad+1)
    width=max(1,math.ceil(math.log2(vocab_bound))); context=int(cfg.model.context_length)
    source=load_rows(args.input); records=list(source.values())
    raw_payload=bytearray(b'HID1'+_varint(len(records)))
    compressed_payload=bytearray(b'ZLB1'+_varint(len(records)))
    token_positions=fallback=source_bytes=0; start=time.perf_counter()
    for row in records:
        raw=row['target'].encode('utf-8'); ids=encode_text(tok,row['target'],True)
        source_bytes+=len(raw); compressed=zlib.compress(raw)
        compressed_payload.extend(_varint(len(compressed))); compressed_payload.extend(compressed)
        if len(ids)<=context and visible_text(tok,ids,eos,pad)==row['target'] and all(0<=x<2**width for x in ids):
            mode=0; body=pack_hierarchy(ids,width); length=len(ids); token_positions+=length
        else:
            mode=1; body=compressed; length=0; fallback+=1
        raw_payload.extend(_varint(mode)); raw_payload.extend(_varint(length)); raw_payload.extend(_varint(len(body))); raw_payload.extend(body)
    encode_seconds=time.perf_counter()-start
    out.parent.mkdir(parents=True,exist_ok=True)
    with out.open('xb') as f: f.write(raw_payload)
    with zpath.open('xb') as f: f.write(compressed_payload)
    # Decode from serialized bytes alone; originals are used only for verification.
    blob=out.read_bytes(); pos=4
    if blob[:4]!=b'HID1': raise ValueError('Invalid hierarchy container')
    count,pos=_read_varint(blob,pos)
    if count!=len(records): raise ValueError('Record count differs')
    start=time.perf_counter(); decoded=[]
    for _ in range(count):
        mode,pos=_read_varint(blob,pos); length,pos=_read_varint(blob,pos); size,pos=_read_varint(blob,pos)
        if size>len(blob)-pos: raise ValueError('Truncated record')
        body=blob[pos:pos+size]; pos+=size
        if mode==0:
            if length>context or size!=(length*width+7)//8: raise ValueError('Invalid token record')
            decoded.append(visible_text(tok,unpack_hierarchy(body,length,width),eos,pad).encode('utf-8'))
        elif mode==1 and length==0:
            decoded.append(zlib.decompress(body))
        else: raise ValueError('Invalid record mode')
    if pos!=len(blob): raise ValueError('Trailing container bytes')
    decode_seconds=time.perf_counter()-start
    zblob=zpath.read_bytes(); zpos=4
    if zblob[:4]!=b'ZLB1': raise ValueError('Invalid zlib container')
    zcount,zpos=_read_varint(zblob,zpos); zdecoded=[]
    for _ in range(zcount):
        size,zpos=_read_varint(zblob,zpos)
        if size>len(zblob)-zpos: raise ValueError('Truncated zlib record')
        zdecoded.append(zlib.decompress(zblob[zpos:zpos+size])); zpos+=size
    if zpos!=len(zblob) or len(zdecoded)!=len(records): raise ValueError('Invalid zlib framing')
    exact=sum(x==r['target'].encode('utf-8') for x,r in zip(decoded,records))
    zexact=sum(x==r['target'].encode('utf-8') for x,r in zip(zdecoded,records))
    if exact!=len(records) or zexact!=len(records): raise AssertionError('Byte round-trip failure')
    report={'examples':len(records),'exact':exact,'source_utf8_bytes':source_bytes,'hierarchy_bytes':len(blob),
            'hierarchy_to_input_ratio':len(blob)/max(1,source_bytes),'zlib_framed_bytes':len(zblob),'zlib_exact':zexact,
            'token_positions':token_positions,'token_bit_width':width,'fallback_records':fallback,
            'encode_seconds':encode_seconds,'decode_seconds':decode_seconds,'input_sha256':sha256_file(args.input),
            'scope':'Lossless base-token hierarchy stores original token IDs and record lengths; byte-zlib fallback when tokenizer round-trip or context limit fails.',
            'limitations':'Not learned or VQ-based; exact source tokens are encoder inputs, not model predictions. No generator quality, compiler, semantics, or NCM concept compression. Shared tokenizer/config and record IDs excluded. Encode timing includes zlib baseline; model/tokenizer load and file I/O excluded.'}
    with reportpath.open('x',encoding='utf-8') as f: json.dump(report,f,indent=2); f.write('\n')
    print(json.dumps(report,indent=2),flush=True)


if __name__=='__main__': main()
