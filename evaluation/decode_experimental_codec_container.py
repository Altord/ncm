"""Decode a concatenated UTF-8 file from the experimental NCM1 container."""
import argparse
import json
import math
from pathlib import Path
import torch
from evaluation.codec_latent_refiner_screen import load_codec
from evaluation.godot_csharp_codec_eval import _read_varint,unpack_codes,visible_text
from training.data import load_base_tokenizer,sha256_file


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for n in ('config','checkpoint','input','output'): p.add_argument('--'+n,required=True)
    p.add_argument('--device',default='cuda'); args=p.parse_args(); out=Path(args.output)
    if out.exists(): raise SystemExit('Output exists')
    device=torch.device(args.device)
    if device.type=='cuda' and not torch.cuda.is_available(): raise SystemExit('GPU unavailable')
    cfg,model=load_codec(args.config,args.checkpoint,device); tok=load_base_tokenizer(cfg.tokenizer)
    context=int(cfg.model.context_length); eos,pad=int(tok.eos_token_id),int(tok.pad_token_id)
    widths=[max(1,math.ceil(math.log2(int(v)))) for n,v in zip(model.vq.levels,model.vq.vqvae_vocab_sizes) for _ in range(int(n))]
    blob=Path(args.input).read_bytes()
    if blob[:4]!=b'NCM1': raise ValueError('Bad container magic')
    count,pos=_read_varint(blob,4); pieces=[]
    if not count: raise ValueError('Empty container')
    with torch.inference_mode():
        for _ in range(count):
            offset,pos=_read_varint(blob,pos); length,pos=_read_varint(blob,pos); size,pos=_read_varint(blob,pos)
            if offset+length>context or size>len(blob)-pos: raise ValueError('Invalid framing')
            indices=unpack_codes(blob[pos:pos+size],widths); pos+=size
            prediction=model.decode(torch.tensor([indices],device=device,dtype=torch.long)).argmax(-1)[0,offset:]
            pieces.append(visible_text(tok,prediction.tolist(),eos,pad))
    if pos!=len(blob): raise ValueError('Unexpected trailing bytes')
    out.parent.mkdir(parents=True,exist_ok=True)
    with out.open('xb') as f: f.write(''.join(pieces).encode('utf-8'))
    print(json.dumps({'chunks':count,'decoded_bytes':out.stat().st_size,'decoded_sha256':sha256_file(out),
                      'scope':'Decoder uses serialized indices and metadata plus the shared model and tokenizer; no original input.'},indent=2),flush=True)


if __name__=='__main__': main()
