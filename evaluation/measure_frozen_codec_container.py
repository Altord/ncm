"""Pack saved one-stream codec searches and independently decode a container."""
import argparse
import json
import math
import time
import zlib
from pathlib import Path
import torch
from evaluation.codec_latent_refiner_screen import load_codec
from evaluation.ensemble_codec_methods import load_rows
from evaluation.godot_csharp_codec_eval import _read_varint, _varint, pack_codes, unpack_codes, visible_text
from training.data import encode_text, load_base_tokenizer, sha256_file


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for n in ('config','checkpoint','input','search','output'): p.add_argument('--'+n,required=True)
    p.add_argument('--device',default='cuda'); args=p.parse_args(); out=Path(args.output); reportpath=out.with_suffix('.report.json')
    if out.exists() or reportpath.exists(): raise SystemExit('Output exists')
    source,search=load_rows(args.input),load_rows(args.search)
    meta=json.loads(Path(args.search).with_suffix('.report.json').read_text())
    if source.keys()!=search.keys() or meta['input_sha256']!=sha256_file(args.input) or meta['codec_sha256']!=sha256_file(args.checkpoint):
        raise SystemExit('Input or codec provenance differs')
    device=torch.device(args.device)
    if device.type=='cuda' and not torch.cuda.is_available(): raise SystemExit('GPU unavailable')
    cfg,model=load_codec(args.config,args.checkpoint,device); tok=load_base_tokenizer(cfg.tokenizer)
    eos,pad=int(tok.eos_token_id),int(tok.pad_token_id); context=int(cfg.model.context_length)
    widths=[max(1,math.ceil(math.log2(int(v)))) for n,v in zip(model.vq.levels,model.vq.vqvae_vocab_sizes) for _ in range(int(n))]
    started=time.perf_counter(); payload=bytearray(b'NCM1'+_varint(len(source))); source_bytes=zlib_bytes=0
    for key,row in source.items():
        s=search[key]; indices=s['codes']; offset=int(s.get('offset',0)); length=len(encode_text(tok,row['target'],True))
        if offset<0 or length+offset>context: raise SystemExit('Invalid offset or length')
        packed=pack_codes(indices,widths)
        payload.extend(_varint(offset)); payload.extend(_varint(length)); payload.extend(_varint(len(packed))); payload.extend(packed)
        raw=row['target'].encode('utf-8'); source_bytes+=len(raw); zlib_bytes+=len(zlib.compress(raw))
    pack_seconds=time.perf_counter()-started
    out.parent.mkdir(parents=True,exist_ok=True)
    with out.open('xb') as f: f.write(payload)
    # Decoder below uses only the serialized bytes, fixed config and model; targets are read afterward for scoring.
    blob=out.read_bytes(); pos=4
    if blob[:4]!=b'NCM1': raise ValueError('Bad container magic')
    count,pos=_read_varint(blob,pos)
    if count!=len(source): raise ValueError('Record count differs')
    if device.type=='cuda': torch.cuda.synchronize(device)
    started=time.perf_counter(); decoded=[]
    with torch.inference_mode():
        for _ in range(count):
            offset,pos=_read_varint(blob,pos); length,pos=_read_varint(blob,pos); size,pos=_read_varint(blob,pos)
            if offset+length>context or size>len(blob)-pos: raise ValueError('Invalid record framing')
            indices=unpack_codes(blob[pos:pos+size],widths); pos+=size
            prediction=model.decode(torch.tensor([indices],device=device,dtype=torch.long)).argmax(-1)[0,offset:]
            decoded.append(visible_text(tok,prediction.tolist(),eos,pad))
    if device.type=='cuda': torch.cuda.synchronize(device)
    decode_seconds=time.perf_counter()-started
    if pos!=len(blob): raise ValueError('Trailing container bytes')
    exact=saved_matches=0
    for (key,row),text in zip(source.items(),decoded):
        exact+=text==row['target']; saved_matches+=text==search[key]['selected']
    report={'examples':count,'container_bytes':len(blob),'source_utf8_bytes':source_bytes,'container_to_input_ratio':len(blob)/source_bytes,
            'independent_zlib_source_bytes':zlib_bytes,'pack_seconds':pack_seconds,'unpack_decode_text_seconds':decode_seconds,
            'byte_exact':exact,'matches_saved_search':saved_matches,'input_sha256':sha256_file(args.input),
            'checkpoint_sha256':sha256_file(args.checkpoint),'search_sha256':sha256_file(args.search),
            'scope':'One actual fixed-width packed VQ stream plus per-record offset, valid length and payload framing; GPU-synchronized unpack, decode and text conversion.',
            'limitations':'Shared model, tokenizer/config, record identifiers and outer container metadata excluded. Source zlib summed independently without record framing. Packing time includes source-token length and zlib baselines; excludes encoder search, model loading, disk I/O. This is a local known-input codec, not generation.'}
    with reportpath.open('x',encoding='utf-8') as f: json.dump(report,f,indent=2); f.write('\n')
    print(json.dumps(report,indent=2),flush=True)


if __name__=='__main__': main()
